"""Árbitro de la Guerra de Robustez.

Comprueba el escudo y el ariete de un equipo y genera los ficheros que se suben
a Campus Virtual:

    from utils import arbitro
    arbitro.revisar(predict, ariete, equipo="Los Almendros", emblema="🌳",
                    nombre_del_ariete="Niebla en la autovía")

Si ambos cumplen las condiciones, ``revisar`` guarda ``entrega_<equipo>.json``
junto al cuaderno. El día de la batalla,

    arbitro.responder(predict, "campo_de_batalla.npz", equipo="Los Almendros")

guarda en ``respuestas_<equipo>.json`` las clases que asigna el escudo. Tanto el
campo de batalla como la red guardada se localizan con ``arbitro.buscar``, que
los busca junto al cuaderno y en las carpetas de Colab y Kaggle.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import re
import sys
import textwrap
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy
from scipy import ndimage

AQUI = Path(__file__).resolve().parent   # kit/utils
KIT = AQUI.parent                         # Folder of the notebooks and datos/
try:                                      # Imported as utils.arbitro from the notebooks
    from . import transformaciones as T
    from .clases import CLASES
    from .sparring import SPARRING
except ImportError:                       # Imported as arbitro by the teacher scripts (kit/utils on sys.path)
    sys.path.insert(0, str(AQUI))
    import transformaciones as T  # noqa: E402
    from clases import CLASES  # noqa: E402
    from sparring import SPARRING  # noqa: E402

N_CLASES = 43
SUPERVIVENCIA = 0.85            # parte del acierto limpio que el escudo debe conservar ante su ariete
SEMILLAS = (11, 22, 33)
MAX_LINEAS_ARIETE = 40          # líneas con código, sin contar vacías, comentarios ni docstrings
MAX_CARACTERES_ARIETE = 2000    # caracteres en esas líneas, sin la sangría
MODULOS_ARIETE = {"numpy", "scipy", "math", "transformaciones"}
PROHIBIDO_EN_ARIETE = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                       "getattr", "setattr", "delattr", "dir", "breakpoint", "help", "exit", "quit", "memoryview"}
# Atributos que llevan al sistema de ficheros o a otros módulos a través de numpy, scipy o el catálogo
# (np.load, np.f2py.os, scipy.io...). El ariete solo transforma imágenes y no los necesita.
ATRIBUTOS_PROHIBIDOS = {"os", "sys", "subprocess", "shutil", "pathlib", "importlib", "builtins", "ctypes",
                        "ctypeslib", "f2py", "testing", "lib", "io", "load", "save", "savez", "savez_compressed",
                        "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap", "fromregex",
                        "DataSource", "dump", "datasets", "LowLevelCallable"}
# Prefijos de los atributos de marcos de pila, generadores, corrutinas, trazas y código: por
# gen.gi_frame.f_back.f_globals se llega a los módulos de quien llama al ariete
PREFIJOS_PROHIBIDOS = ("gi_", "cr_", "ag_", "f_", "tb_", "co_", "func_")
# Y cualquier nombre que contenga esto: las funciones de ficheros van por familias (save_npz, fromtextfile...)
TROZOS_PROHIBIDOS = ("save", "load", "file", "txt", "include", "path", "dump")
LIMPIO_MINIMO = 0.80            # acierto con las limpias que necesita el escudo para que su ariete cuente
N_LECTURA, MINIMO_LECTURA = 20, 16
N_HUELLA = 500                  # imágenes de la sonda cuyas respuestas identifican a un escudo
VAL = KIT / "datos" / "senales_val.npz"


@dataclass
class Informe:
    equipo: str = ""
    identificador: str = ""
    errores: list = field(default_factory=list)
    avisos: list = field(default_factory=list)
    limpio: float | None = None
    propio: list = field(default_factory=list)
    sparring: dict = field(default_factory=dict)
    ariete: str = ""
    entrega: Path | None = None      # el fichero para subir, si todo está en orden
    datos: dict | None = None        # lo que lleva ese fichero

    @property
    def valido(self) -> bool:
        return not self.errores

    def __str__(self) -> str:
        t = [f"== {self.equipo or 'Equipo sin nombre'} =="]
        if self.limpio is not None:
            t += ["", "Escudo", f"  con señales limpias ........ {self.limpio:.3f}"]
            if self.propio:
                minimo = SUPERVIVENCIA * self.limpio
                marca = "bien" if min(self.propio) >= minimo else "NO LLEGA"
                t.append(f"  contra vuestro ariete ...... {min(self.propio):.3f}   "
                         f"(hace falta {minimo:.3f}: {marca})")
            for nombre, valor in self.sparring.items():
                t.append(f"  sparring · {nombre:<15s} {valor:.3f}")
        if self.avisos:
            t += [""] + [f"Aviso: {a}" for a in self.avisos]
        if self.errores:
            t += ["", "Hay que arreglar esto antes de entregar:"] + [f"  - {e}" for e in self.errores]
        elif self.entrega:
            t += ["", f"Todo en orden. Subid el fichero {self.entrega.name} a su tarea de Campus Virtual"]
        return "\n".join(t)


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def identificador(nombre: str) -> str:
    """Nombre del equipo en minúsculas, sin acentos y con guiones: sirve de nombre de fichero."""
    plano = unicodedata.normalize("NFKD", nombre).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", plano.lower()).strip("-")


def buscar(nombre: str | Path, raices=(Path("/content"), Path("/content/drive/MyDrive"), Path("/kaggle/working"))
           ) -> Path:
    """Encuentra un fichero subido por vosotros (la red guardada, el campo de batalla) esté donde esté.

    Mira primero junto al cuaderno; después donde lo dejan Colab (el panel de archivos o vuestro
    Drive) y Kaggle (lo que se añade con Add Input acaba en /kaggle/input).
    """
    ruta = Path(nombre)
    candidatos = [ruta, KIT / ruta.name] +[raiz / ruta.name for raiz in raices]
    for candidato in candidatos:
        if candidato.is_file():
            return candidato
    if Path("/kaggle/input").is_dir():
        encontrados = sorted(Path("/kaggle/input").rglob(ruta.name))
        if encontrados:
            return encontrados[0]
    raise FileNotFoundError(f"No encuentro {ruta.name}. Dejadlo en la carpeta de la práctica, junto al cuaderno "
                            "(en Kaggle, añadidlo con Add Input → Upload)")


def para_subir(ruta: Path) -> str:
    """Dice dónde ha quedado un fichero que hay que subir a Campus Virtual, y en Colab lo descarga."""
    if "google.colab" in sys.modules:
        try:
            from google.colab import files
            files.download(str(ruta))
            return f"Se está descargando {ruta.name} en vuestro ordenador (también queda en vuestro Drive)."
        except Exception:
            return f"{ruta.name} está en vuestro Drive, en la carpeta de la práctica."
    if str(ruta.resolve()).startswith("/kaggle/"):
        return f"{ruta.name} está en el panel Output de la derecha (/kaggle/working): descargadlo desde ahí."
    return f"{ruta.name} está junto al cuaderno, en {ruta.resolve().parent}."


def por_trozos(predict, tamano: int = 1000):
    """Envuelve un predict para pasarle las imágenes de mil en mil y no llenar la memoria."""
    def envuelto(X):
        trozos = []
        for i in range(0, len(X), tamano):
            respuesta = predict(X[i:i + tamano])
            if respuesta is None:
                raise ValueError("no devuelve nada (¿le falta el return?)")
            trozos.append(np.asarray(respuesta).reshape(-1))
        return np.concatenate(trozos)
    return envuelto


def acierto(predict, X: np.ndarray, y: np.ndarray) -> float:
    return float((np.asarray(predict(X)) == y).mean())


def aplicar(ariete, X: np.ndarray, semilla: int) -> np.ndarray:
    """Ejecuta un ariete con una semilla fija y comprueba lo que devuelve."""
    T.semilla(semilla)
    salida = np.asarray(ariete(X.copy()))
    if salida.shape != X.shape or salida.dtype != np.uint8:
        raise ValueError("el ariete tiene que devolver imágenes uint8 con la misma forma que recibe")
    return salida


def sonda() -> np.ndarray:
    """Quinientas imágenes fijas: cien de validación limpias y cuatrocientas con arietes de sparring.

    Lo que un escudo responde a la sonda es su huella. Lleva imágenes estropeadas porque ahí es
    donde dos redes distintas se diferencian; con las limpias, dos redes buenas responden casi igual.
    """
    X = np.load(VAL)["X"][:N_HUELLA]
    rivales = list(SPARRING.values())[:4]
    return np.concatenate([X[:100]] + [aplicar(r, X[100 * (k + 1):100 * (k + 2)], 7) for k, r in enumerate(rivales)])


# ----------------------------------------------------------------------------
# El ariete
# ----------------------------------------------------------------------------

def revisar_ariete(fuente: str) -> list[str]:
    """Revisión del código del ariete sin ejecutarlo."""
    try:
        arbol = ast.parse(fuente)
    except SyntaxError as exc:
        return [f"el código del ariete no es Python válido: {exc}"]
    pegas = []
    docstrings = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Expr) and isinstance(nodo.value, ast.Constant) and isinstance(nodo.value.value, str):
            docstrings.update(range(nodo.lineno, (nodo.end_lineno or nodo.lineno) + 1))
    utiles = [i for i, linea in enumerate(fuente.splitlines(), start=1)
              if linea.strip() and not linea.strip().startswith("#") and i not in docstrings]
    if len(utiles) > MAX_LINEAS_ARIETE:
        pegas.append(f"el ariete tiene {len(utiles)} líneas de código y el máximo son {MAX_LINEAS_ARIETE}")
    # También en caracteres: en una sola línea cabe una tabla enorme de números (un patrón calculado fuera)
    caracteres = sum(len(linea.strip()) for i, linea in enumerate(fuente.splitlines(), start=1) if i in utiles)
    if caracteres > MAX_CARACTERES_ARIETE:
        pegas.append(f"el ariete tiene {caracteres} caracteres de código y el máximo son {MAX_CARACTERES_ARIETE}")
    def prohibido(nombre: str) -> bool:
        return (nombre in ATRIBUTOS_PROHIBIDOS or nombre.startswith("_") or nombre.startswith(PREFIJOS_PROHIBIDOS)
                or any(trozo in nombre.lower() for trozo in TROZOS_PROHIBIDOS))

    for nodo in ast.walk(arbol):
        modulos, piezas = [], []       # piezas: cada trozo de lo importado (numpy.lib -> numpy, lib; from x import y -> y)
        if isinstance(nodo, ast.Import):
            modulos = [a.name.split(".")[0] for a in nodo.names]
            piezas = [p for a in nodo.names for p in a.name.split(".")]
        elif isinstance(nodo, ast.ImportFrom):
            modulos = [(nodo.module or "").split(".")[0]]
            piezas = (nodo.module or "").split(".") + [a.name for a in nodo.names]
            if any(a.name == "*" for a in nodo.names):
                pegas.append("el ariete no puede usar 'import *'; importad lo que uséis por su nombre")
            if nodo.module in ("numpy", "np") and any(a.name == "random" for a in nodo.names):
                pegas.append("el ariete usa np.random; para el azar usad T.azar()")
        pegas += [f"el ariete importa '{m}'; solo puede usar {sorted(MODULOS_ARIETE)}"
                  for m in modulos if m not in MODULOS_ARIETE]
        pegas += [f"el ariete importa '{p}', que no está permitido: solo puede transformar imágenes"
                  for p in piezas if p != "*" and prohibido(p)]
        if isinstance(nodo, ast.Name) and nodo.id in PROHIBIDO_EN_ARIETE:
            pegas.append(f"el ariete usa '{nodo.id}', que no está permitido")
        # Por __builtins__, __class__ o los módulos privados se llega a todo Python
        if (isinstance(nodo, ast.Name) and nodo.id.startswith("__")) or \
                (isinstance(nodo, ast.Attribute) and nodo.attr.startswith("_")):
            nombre = nodo.id if isinstance(nodo, ast.Name) else nodo.attr
            pegas.append(f"el ariete usa '{nombre}'; no se puede usar nada privado (que empiece por _)")
        if isinstance(nodo, ast.Attribute) and not nodo.attr.startswith("_") and prohibido(nodo.attr):
            pegas.append(f"el ariete usa '.{nodo.attr}', que no está permitido: solo puede transformar imágenes")
        if isinstance(nodo, ast.Attribute) and nodo.attr == "random" and isinstance(nodo.value, ast.Name) \
                and nodo.value.id in ("np", "numpy"):
            pegas.append("el ariete usa np.random; para el azar usad T.azar()")
    if not any(isinstance(n, ast.FunctionDef) for n in arbol.body):
        pegas.append("el ariete tiene que ser una función definida con def")
    elif any(not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.Expr)) for n in arbol.body):
        pegas.append("fuera de la función del ariete solo puede haber imports")
    return pegas


def _builtins_del_ariete() -> dict:
    """Las funciones de Python que ve el ariete: todas menos las prohibidas, y un import que solo
    deja traer los módulos permitidos. Es una segunda barrera por si algo se escapa de revisar_ariete."""
    import builtins

    def importar(nombre, *args, **kwargs):
        if nombre.split(".")[0] not in MODULOS_ARIETE:
            raise ImportError(f"el ariete no puede importar '{nombre}'")
        if nombre == "transformaciones":   # The same catalogue the referee uses, however it was imported
            return T
        return builtins.__import__(nombre, *args, **kwargs)

    seguras = {k: v for k, v in vars(builtins).items() if k not in PROHIBIDO_EN_ARIETE and not k.startswith("_")}
    return {**seguras, "__import__": importar, "__build_class__": builtins.__build_class__, "__name__": "ariete"}


def compilar_ariete(fuente: str):
    """Convierte el código de un ariete en una función que solo conoce numpy, scipy y el catálogo.

    Es lo que hará el profesor el día de la batalla, así que el árbitro mide con esta versión:
    si el ariete usa algo definido en otra celda, falla aquí y no en la batalla.
    """
    entorno = {"np": np, "numpy": np, "T": T, "transformaciones": T, "math": math, "scipy": scipy, "ndimage": ndimage,
               "__builtins__": _builtins_del_ariete()}
    exec(compile(fuente, "<ariete>", "exec"), entorno)  # noqa: S102 - código ya revisado por revisar_ariete
    nombre = next(n.name for n in ast.parse(fuente).body if isinstance(n, ast.FunctionDef))
    return entorno[nombre]


def preparar_ariete(ariete, errores: list):
    """De la función del cuaderno a (función independiente, código). (None, '') si no vale."""
    try:
        fuente = textwrap.dedent(inspect.getsource(ariete))
    except (OSError, TypeError):
        errores.append("no encuentro el código del ariete: tiene que ser una función definida con def")
        return None, ""
    pegas = revisar_ariete(fuente)
    if pegas:
        errores.extend(pegas)
        return None, fuente
    try:
        funcion = compilar_ariete(fuente)
        X = np.load(VAL)["X"][:200]
        a, b = aplicar(funcion, X, 1), aplicar(funcion, X, 1)
    except NameError as exc:
        errores.append(f"el ariete usa algo definido fuera de la función ({exc}). Todo lo que necesite, "
                       "salvo np y T, tiene que estar dentro")
        return None, fuente
    except Exception as exc:  # noqa: BLE001 - el motivo se le cuenta al equipo
        errores.append(f"el ariete falla: {type(exc).__name__}: {exc}")
        return None, fuente
    if not np.array_equal(a, b):
        errores.append("el ariete no da el mismo resultado dos veces con la misma semilla; para el azar usad T.azar()")
        return None, fuente
    return funcion, fuente


# ----------------------------------------------------------------------------
# El escudo
# ----------------------------------------------------------------------------

def probar_escudo(predict, X: np.ndarray, errores: list) -> bool:
    """Formato de la salida, determinismo e independencia entre imágenes."""
    try:
        base = np.asarray(predict(X))
    except Exception as exc:  # noqa: BLE001
        errores.append(f"predict falla: {type(exc).__name__}: {exc}")
        return False
    if base.shape != (len(X),):
        errores.append(f"predict tiene que devolver una clase por imagen: {len(X)} números, y ha devuelto "
                       f"algo de forma {base.shape}")
        return False
    if not np.issubdtype(base.dtype, np.integer) or base.min() < 0 or base.max() >= N_CLASES:
        errores.append("predict tiene que devolver clases, es decir, enteros entre 0 y 42 (no probabilidades)")
        return False
    if (np.asarray(predict(X)) != base).mean() > 0.01:
        errores.append("predict da resultados distintos si se le llama dos veces con lo mismo")
        return False
    # La misma imagen debe recibir la misma clase vaya sola, barajada o entre imágenes de la clase más frecuente.
    orden = np.random.default_rng(0).permutation(len(X))
    parecidas = np.flatnonzero(base == np.bincount(base).argmax())[:64]
    try:
        iguales = min((np.asarray(predict(X[orden])) == base[orden]).mean(),
                      (np.asarray(predict(X[parecidas])) == base[parecidas]).mean(),
                      float(np.asarray(predict(X[:1]))[0] == base[0]))
    except Exception as exc:  # noqa: BLE001
        errores.append(f"predict falla con pocas imágenes: {type(exc).__name__}: {exc}")
        return False
    if iguales < 0.99:
        errores.append("la clase de una imagen cambia según qué otras imágenes la acompañan; "
                       "el escudo no puede usar estadísticas del lote")
        return False
    return True


# ----------------------------------------------------------------------------
# Revisar y entregar
# ----------------------------------------------------------------------------

def examinar(predict, ariete, equipo: str, emblema: str = "⚔️", nombre_del_ariete: str = "Sin nombre",
             carpeta: str | Path = ".") -> Informe:
    """Hace todas las comprobaciones y devuelve el informe. ``revisar`` es esto mismo, pero lo enseña."""
    val = np.load(VAL)
    X, y = val["X"], val["y"]
    informe = Informe(equipo=str(equipo).strip(), ariete=nombre_del_ariete)
    informe.identificador = identificador(informe.equipo)
    if not informe.identificador or informe.equipo == "Nombre del equipo" or len(informe.equipo) > 30:
        informe.errores.append("poned el nombre de vuestro equipo (30 caracteres como mucho)")

    funcion, fuente = preparar_ariete(ariete, informe.errores)
    predict = por_trozos(predict)
    if not probar_escudo(predict, X, informe.errores):
        return informe

    respuestas = np.asarray(predict(X))
    informe.limpio = float((respuestas == y).mean())
    if funcion is not None:
        informe.propio = [acierto(predict, aplicar(funcion, X, s), y) for s in SEMILLAS]
        if informe.limpio < LIMPIO_MINIMO:
            informe.errores.append(f"vuestro escudo acierta {informe.limpio:.3f} con las señales limpias y hace "
                                   f"falta {LIMPIO_MINIMO:.2f} para que el ariete cuente")
        elif min(informe.propio) < SUPERVIVENCIA * informe.limpio:
            informe.errores.append("vuestro escudo no sobrevive a vuestro ariete: o suavizáis el ariete "
                                   "o entrenáis el escudo para aguantarlo")
        elif min(informe.propio) < (SUPERVIVENCIA + 0.03) * informe.limpio:
            informe.avisos.append("vais muy justos contra vuestro ariete. En la batalla las imágenes son "
                                  "otras y el acierto puede bajar un par de puntos: dejad margen")
    informe.sparring = {nombre: acierto(predict, aplicar(rival, X, SEMILLAS[0]), y)
                        for nombre, rival in SPARRING.items()}
    if fuente:
        entrega = {"version": 2, "equipo": {"nombre": informe.equipo, "emblema": str(emblema).strip()},
                   "id": informe.identificador, "ariete": {"nombre": nombre_del_ariete, "codigo": fuente},
                   "huella": np.asarray(predict(sonda())).astype(int).tolist(),
                   "arbitro": {"limpio": informe.limpio, "propio": informe.propio, "sparring": informe.sparring,
                               "valido": informe.valido}}
        if informe.valido:
            informe.entrega = Path(carpeta) / f"entrega_{informe.identificador}.json"
            informe.entrega.write_text(json.dumps(entrega, ensure_ascii=False, indent=1), encoding="utf-8")
        informe.datos = entrega
    return informe


def revisar(predict, ariete, equipo: str, emblema: str = "⚔️", nombre_del_ariete: str = "Sin nombre") -> None:
    """Comprueba el escudo y el ariete, enseña el resultado y, si todo está bien, deja la entrega."""
    import matplotlib.pyplot as plt

    informe = examinar(predict, ariete, equipo, emblema, nombre_del_ariete)
    funcion, _ = preparar_ariete(ariete, [])
    if funcion is not None:
        val = np.load(VAL)
        X, y = val["X"], val["y"]
        T.comparar(X, aplicar(funcion, X[:12], SEMILLAS[0]), titulo=f"«{nombre_del_ariete}»: antes y después")
        trozo = slice(100, 100 + N_LECTURA)
        fig, eje = plt.subplots(figsize=(12, 2.8))
        eje.imshow(T.mosaico(aplicar(funcion, X[trozo], SEMILLAS[0]), columnas=10, escala=6))
        eje.set_axis_off()
        eje.set_title(f"Prueba de lectura: enseñad estas {N_LECTURA} a alguien de fuera del equipo. "
                      f"Tiene que reconocer {MINIMO_LECTURA}", fontsize=10, loc="left")
        fig.savefig("prueba_de_lectura.png", dpi=120, bbox_inches="tight")
        plt.show()
        print("Soluciones, de izquierda a derecha y de arriba abajo:",
              "; ".join(CLASES[c] for c in y[trozo]), "\n")
    print(informe)
    if informe.entrega:
        print(para_subir(informe.entrega))


def responder(predict, campo: str | Path, equipo: str, carpeta: str | Path = ".") -> None:
    """El día de la batalla: guarda lo que contesta el escudo a las imágenes de la batalla."""
    predict = por_trozos(predict)
    X = np.load(buscar(campo))["X"]
    clave = identificador(str(equipo).strip())
    salida = Path(carpeta) / f"respuestas_{clave}.json"
    salida.write_text(json.dumps({
        "equipo": str(equipo).strip(), "id": clave,
        "huella": np.asarray(predict(sonda())).astype(int).tolist(),
        "etiquetas": np.asarray(predict(X)).astype(int).tolist()}), encoding="utf-8")
    print(f"{len(X)} respuestas guardadas en {salida.name}. Subid ese fichero a la tarea de la batalla "
          f"en Campus Virtual.\n{para_subir(salida)}")
