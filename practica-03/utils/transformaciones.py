"""Catálogo de transformaciones de la Guerra de Robustez.

Contiene catorce perturbaciones de imágenes de señales. Cada función recibe un
lote de imágenes uint8 de forma (N, 32, 32, 3) y un nivel de intensidad entre
1 (leve) y 5 (fuerte), y devuelve un lote del mismo tamaño:

    from utils import transformaciones as T

    X_niebla = T.niebla(X, 3)
    X_torcida = T.rotacion(X, 2, sentido="izquierda")

    T.comparar(X, X_niebla)      # Imágenes originales y transformadas
    T.catalogo(X)                # Las catorce transformaciones, nivel a nivel
    T.examen(predict, X, y)      # Acierto de un modelo con cada transformación

Se usan tanto para construir el ariete como para entrenar con imágenes
perturbadas (aumento de datos), y solo dependen de numpy y scipy.

Todas obtienen la aleatoriedad del mismo generador. T.semilla(7) lo reinicia,
de modo que con la misma semilla el resultado es siempre el mismo.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

NIVEL_MAXIMO = 5

COLORES = {
    "rojo": (200, 30, 30), "verde": (40, 170, 60), "azul": (40, 70, 200),
    "amarillo": (235, 205, 40), "magenta": (200, 50, 180), "cian": (50, 190, 200),
    "blanco": (245, 245, 245), "negro": (15, 15, 15),
}

_AZAR = np.random.default_rng(0)


def semilla(n: int) -> None:
    """Reinicia el generador de azar que usan todas las transformaciones."""
    global _AZAR
    _AZAR = np.random.default_rng(n)


def azar() -> np.random.Generator:
    """El generador de azar del catálogo. Usadlo si vuestro ariete necesita azar propio."""
    return _AZAR


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def _f(X: np.ndarray) -> np.ndarray:
    return X.astype(np.float32)


def _u8(X: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(X), 0, 255).astype(np.uint8)


def _nivel(nivel) -> float:
    if not 0 < nivel <= NIVEL_MAXIMO:
        raise ValueError(f"el nivel va de 1 a {NIVEL_MAXIMO} y habéis puesto {nivel}")
    return float(nivel)


def _elegir(valor, opciones, n):
    """Para cada imagen, la opción pedida o, si no se pide ninguna, una al azar."""
    if valor in (None, "aleatorio", "aleatoria"):
        return _AZAR.choice(len(opciones), size=n)
    if valor not in opciones:
        raise ValueError(f"'{valor}' no vale; elegid entre {list(opciones)}")
    return np.full(n, list(opciones).index(valor))


def _deformar(X: np.ndarray, M: np.ndarray, grupo: np.ndarray) -> np.ndarray:
    """Deformación afín con interpolación bilineal y borde replicado.

    M tiene forma (G, 2, 3): una matriz por opción, que lleva cada píxel de
    salida (en coordenadas centradas) a su posición de origen. ``grupo`` dice
    qué matriz le toca a cada imagen. Como todas las imágenes de un grupo
    comparten matriz, los índices y los pesos se calculan una sola vez.
    """
    N, H, W, C = X.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    xc, yc = (xs - (W - 1) / 2).ravel(), (ys - (H - 1) / 2).ravel()
    plano = X.reshape(N, H * W, C)
    salida = np.empty_like(plano)
    for g in np.unique(grupo):
        m = M[g].astype(np.float32)
        sx = np.clip(m[0, 0] * xc + m[0, 1] * yc + m[0, 2] + (W - 1) / 2, 0, W - 1)
        sy = np.clip(m[1, 0] * xc + m[1, 1] * yc + m[1, 2] + (H - 1) / 2, 0, H - 1)
        x0, y0 = np.floor(sx).astype(np.intp), np.floor(sy).astype(np.intp)
        x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
        wx, wy = (sx - x0)[None, :, None], (sy - y0)[None, :, None]
        quien = np.flatnonzero(grupo == g)
        for i in range(0, len(quien), 2048):
            x = plano[quien[i:i + 2048]]
            arriba = np.take(x, y0 * W + x0, axis=1) * (1 - wx) + np.take(x, y0 * W + x1, axis=1) * wx
            abajo = np.take(x, y1 * W + x0, axis=1) * (1 - wx) + np.take(x, y1 * W + x1, axis=1) * wx
            salida[quien[i:i + 2048]] = _u8(arriba * (1 - wy) + abajo * wy)
    return salida.reshape(N, H, W, C)


# ----------------------------------------------------------------------------
# La cámara no está donde debería
# ----------------------------------------------------------------------------

def rotacion(X, nivel, sentido="aleatorio"):
    """Cámara torcida: gira la imagen 6 grados por nivel."""
    a = np.deg2rad(6.0 * _nivel(nivel)) * np.array([1.0, -1.0])
    M = np.stack([[[np.cos(k), -np.sin(k), 0.0], [np.sin(k), np.cos(k), 0.0]] for k in a])
    return _deformar(X, M, _elegir(sentido, ("izquierda", "derecha"), len(X)))


def desplazamiento(X, nivel, direccion="aleatoria"):
    """Encuadre desviado: mueve la señal 1,2 píxeles por nivel."""
    d = 1.2 * _nivel(nivel)
    M = np.array([[[1, 0, dx * d], [0, 1, dy * d]] for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))])
    return _deformar(X, M, _elegir(direccion, ("arriba", "abajo", "izquierda", "derecha"), len(X)))


def zoom(X, nivel, modo="aleatorio"):
    """Señal más lejos o más cerca de lo normal."""
    n = _nivel(nivel)
    M = np.array([[[f, 0, 0], [0, f, 0]] for f in (1.0 + 0.12 * n, 1.0 / (1.0 + 0.08 * n))])
    return _deformar(X, M, _elegir(modo, ("alejar", "acercar"), len(X)))


# ----------------------------------------------------------------------------
# La cámara es mala
# ----------------------------------------------------------------------------

def desenfoque(X, nivel, tipo="gaussiano"):
    """Cámara desenfocada, o coche en movimiento."""
    n = _nivel(nivel)
    if tipo == "gaussiano":
        return _u8(ndimage.gaussian_filter(_f(X), sigma=(0, 0.22 * n, 0.22 * n, 0), mode="nearest"))
    if tipo in ("movimiento_h", "movimiento_v"):
        eje = 2 if tipo == "movimiento_h" else 1
        return _u8(ndimage.uniform_filter1d(_f(X), size=2 + int(round(n)), axis=eje, mode="nearest"))
    raise ValueError("tipo debe ser 'gaussiano', 'movimiento_h' o 'movimiento_v'")


def ruido(X, nivel):
    """Sensor ruidoso: grano en todos los píxeles."""
    return _u8(_f(X) + _AZAR.normal(0.0, 7.0 * _nivel(nivel), X.shape).astype(np.float32))


def pixelado(X, nivel):
    """Cámara de poca resolución: a nivel 5 la imagen tiene 16 píxeles de lado."""
    H, W = X.shape[1:3]
    lado = int(round(H / (1.0 + 0.2 * _nivel(nivel))))
    idx = np.minimum((np.arange(lado) + 0.5) * H / lado, H - 1).astype(np.intp)
    pequena = _f(X)
    if H // lado > 1:  # media por bloques aproximada antes de muestrear
        pequena = ndimage.uniform_filter(pequena, size=[1, H // lado, W // lado, 1], mode="nearest")
    pequena = pequena[:, idx][:, :, idx]
    vuelta = np.minimum(np.arange(H) * lado // H, lado - 1)
    return _u8(pequena[:, vuelta][:, :, vuelta])


# ----------------------------------------------------------------------------
# La luz y el tiempo
# ----------------------------------------------------------------------------

def niebla(X, nivel):
    """Niebla: la imagen se mezcla con un gris claro."""
    a = 0.13 * _nivel(nivel)
    return _u8(_f(X) * (1 - a) + np.array([205, 208, 212], dtype=np.float32) * a)


def brillo(X, nivel, modo="aleatorio"):
    """De noche (más oscura) o deslumbrada (más clara)."""
    n = _nivel(nivel)
    cual = _elegir(modo, ("noche", "deslumbramiento"), len(X))[:, None, None, None]
    x = _f(X)
    return _u8(np.where(cual == 0, x * (1.0 - 0.12 * n), x + (255.0 - x) * 0.10 * n))


def sombra(X, nivel, lado="aleatorio"):
    """Sombra de un árbol: media imagen más oscura."""
    N, H, W, _ = X.shape
    cual = _elegir(lado, ("izquierda", "derecha", "arriba", "abajo"), N)
    rampa = np.clip((np.arange(W, dtype=np.float32) - (W / 2 - 2)) / 4.0, 0, 1)
    horizontal = np.broadcast_to(rampa[None, :], (H, W))
    mascaras = np.stack([1 - horizontal, horizontal, 1 - horizontal.T, horizontal.T])  # 1 = en sombra
    factor = (1.0 - np.float32(0.15 * _nivel(nivel)) * mascaras).astype(np.float32)
    return _u8(_f(X) * factor[cual][..., None])


# ----------------------------------------------------------------------------
# El color
# ----------------------------------------------------------------------------

def tinte(X, nivel, color="aleatorio"):
    """Dominante de color: como mirar a través de un cristal tintado."""
    nombres = ("rojo", "verde", "azul", "amarillo", "magenta", "cian")
    c = np.array([COLORES[k] for k in nombres], dtype=np.float32)[_elegir(color, nombres, len(X))]
    a = 0.10 * _nivel(nivel)
    return _u8(_f(X) * (1 - a) + c[:, None, None, :] * a)


def matiz(X, nivel, sentido="aleatorio"):
    """Colores cambiados: a nivel 5 el rojo pasa a verde o a azul."""
    signo = np.array([1.0, -1.0])[_elegir(sentido, ("horario", "antihorario"), len(X))]
    a = np.deg2rad(24.0 * _nivel(nivel)) * signo
    a_yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], dtype=np.float32)
    a_rgb = np.linalg.inv(a_yiq)
    giro = np.zeros((len(X), 3, 3), dtype=np.float32)
    giro[:, 0, 0] = 1.0
    giro[:, 1, 1], giro[:, 1, 2], giro[:, 2, 1], giro[:, 2, 2] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    return _u8(np.einsum("nij,nhwj->nhwi", a_rgb[None] @ giro @ a_yiq[None], _f(X)))


def gris(X, nivel):
    """Colores apagados: a nivel 5 la imagen queda en blanco y negro."""
    x = _f(X)
    luma = (x @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    a = 0.2 * _nivel(nivel)
    return _u8(x * (1 - a) + luma * a)


# ----------------------------------------------------------------------------
# Alguien ha tocado la señal
# ----------------------------------------------------------------------------

def pegatina(X, nivel, color="aleatorio"):
    """Una pegatina cuadrada en un sitio al azar; a nivel 5 mide 7 píxeles de lado."""
    N, H, W, _ = X.shape
    nombres = tuple(COLORES)
    c = np.array([COLORES[k] for k in nombres], dtype=np.uint8)[_elegir(color, nombres, N)]
    lado = 2 + int(round(_nivel(nivel)))
    fila, col = _AZAR.integers(0, H - lado + 1, N), _AZAR.integers(0, W - lado + 1, N)
    ys, xs = np.mgrid[0:H, 0:W]
    dentro = ((ys[None] >= fila[:, None, None]) & (ys[None] < fila[:, None, None] + lado) &
              (xs[None] >= col[:, None, None]) & (xs[None] < col[:, None, None] + lado))
    return np.where(dentro[..., None], c[:, None, None, :], X).astype(np.uint8)


def barro(X, nivel):
    """Salpicaduras de barro: tres manchas pequeñas por nivel."""
    N, H, W, _ = X.shape
    salida = X.copy()
    n = np.arange(N)
    for _ in range(3 * int(round(_nivel(nivel)))):
        fila, col = _AZAR.integers(0, H - 1, N), _AZAR.integers(0, W - 1, N)
        tono = _AZAR.integers(-12, 13, (N, 1)) + np.array([[92, 64, 40]])
        for dy in (0, 1):
            for dx in (0, 1):
                salida[n, fila + dy, col + dx] = np.clip(tono, 0, 255)
    return salida


# nombre -> (función, nombre de la opción, valores de la opción)
CATALOGO = {
    "rotacion": (rotacion, "sentido", ("izquierda", "derecha")),
    "desplazamiento": (desplazamiento, "direccion", ("arriba", "abajo", "izquierda", "derecha")),
    "zoom": (zoom, "modo", ("alejar", "acercar")),
    "desenfoque": (desenfoque, "tipo", ("gaussiano", "movimiento_h", "movimiento_v")),
    "ruido": (ruido, None, ()),
    "pixelado": (pixelado, None, ()),
    "niebla": (niebla, None, ()),
    "brillo": (brillo, "modo", ("noche", "deslumbramiento")),
    "sombra": (sombra, "lado", ("izquierda", "derecha", "arriba", "abajo")),
    "tinte": (tinte, "color", ("rojo", "verde", "azul", "amarillo", "magenta", "cian")),
    "matiz": (matiz, "sentido", ("horario", "antihorario")),
    "gris": (gris, None, ()),
    "pegatina": (pegatina, "color", tuple(COLORES)),
    "barro": (barro, None, ()),
}


# ----------------------------------------------------------------------------
# Ver y medir
# ----------------------------------------------------------------------------

def mosaico(X: np.ndarray, columnas: int = 10, escala: int = 4, margen: int = 2) -> np.ndarray:
    """Pega un lote de imágenes en una sola imagen grande, ampliadas."""
    n, H, W, _ = X.shape
    filas = int(np.ceil(n / columnas))
    paso_y, paso_x = H * escala + margen, W * escala + margen
    lienzo = np.full((filas * paso_y + margen, columnas * paso_x + margen, 3), 250, dtype=np.uint8)
    for k in range(n):
        grande = np.repeat(np.repeat(X[k], escala, axis=0), escala, axis=1)
        y, x = margen + (k // columnas) * paso_y, margen + (k % columnas) * paso_x
        lienzo[y:y + H * escala, x:x + W * escala] = grande
    return lienzo


def comparar(antes: np.ndarray, despues: np.ndarray, n: int = 12, titulo: str = "") -> None:
    """Dibuja las n primeras imágenes: arriba como eran y abajo como quedan."""
    import matplotlib.pyplot as plt

    n = min(n, len(antes), len(despues))
    fig, eje = plt.subplots(figsize=(1.15 * n, 2.6))
    eje.imshow(mosaico(np.concatenate([antes[:n], despues[:n]]), columnas=n))
    eje.set_axis_off()
    eje.set_title(titulo or "Arriba, las originales. Abajo, las transformadas", fontsize=10, loc="left")
    plt.show()


def catalogo(X: np.ndarray, imagen: int = 0):
    """Dibuja las catorce transformaciones, de nivel 1 a 5, sobre una misma señal."""
    import matplotlib.pyplot as plt

    una = X[imagen:imagen + 1]
    semilla(0)
    fig, ejes = plt.subplots(len(CATALOGO), NIVEL_MAXIMO + 1, figsize=(7.2, 1.2 * len(CATALOGO)))
    for k, (nombre, (funcion, _, _)) in enumerate(CATALOGO.items()):
        for nivel, eje in enumerate(ejes[k]):
            eje.imshow(una[0] if nivel == 0 else funcion(una, nivel)[0])
            eje.set_xticks([])
            eje.set_yticks([])
            if k == 0:
                eje.set_title("Original" if nivel == 0 else f"Nivel {nivel}", fontsize=9)
        ejes[k, 0].set_ylabel(nombre, rotation=0, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def examen(predict, X: np.ndarray, y: np.ndarray, n: int = 1000):
    """Acierto de un modelo con cada transformación y cada nivel.

    ``predict`` es una función que recibe imágenes y devuelve etiquetas.
    Devuelve una tabla con una fila por transformación y una columna por nivel;
    la columna 0 es el acierto con las imágenes sin tocar.
    """
    import pandas as pd

    X, y = X[:n], np.asarray(y[:n])
    limpio = float((np.asarray(predict(X)) == y).mean())
    semilla(0)
    tabla = {nombre: [limpio] + [float((np.asarray(predict(funcion(X, nivel))) == y).mean())
                                 for nivel in range(1, NIVEL_MAXIMO + 1)]
             for nombre, (funcion, _, _) in CATALOGO.items()}
    return pd.DataFrame(tabla, index=range(NIVEL_MAXIMO + 1)).T.rename_axis("transformación", axis=0)
