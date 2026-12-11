"""Cinco arietes de prueba.

El árbitro mide el escudo con estos arietes, que no participan en la batalla,
para dar una referencia antes de conocer los arietes de los demás equipos.
Siguen el mismo formato que debe tener el ariete de cada equipo.
"""
try:                                  # Imported as utils.sparring from the notebooks
    from . import transformaciones as T
except ImportError:                   # Imported as sparring by the teacher scripts
    import transformaciones as T


def niebla_matinal(X):
    X = T.niebla(X, 4)
    return T.desenfoque(X, 2)


def camara_torcida(X):
    X = T.rotacion(X, 4)
    return T.desplazamiento(X, 2)


def noche_de_feria(X):
    X = T.brillo(X, 3, modo="noche")
    return T.tinte(X, 3, color="magenta")


def sensor_barato(X):
    X = T.ruido(X, 4)
    return T.pixelado(X, 2)


def gamberro(X):
    X = T.pegatina(X, 3)
    return T.barro(X, 3)


SPARRING = {
    "Niebla matinal": niebla_matinal,
    "Cámara torcida": camara_torcida,
    "Noche de feria": noche_de_feria,
    "Sensor barato": sensor_barato,
    "El gamberro": gamberro,
}
