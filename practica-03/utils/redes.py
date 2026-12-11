"""Entrenamiento de redes de PyTorch sin escribir el bucle a mano.

    from utils.redes import entrenar, curvas, predecir

    historia = entrenar(red, X, y, X_val, y_val, epocas=10)
    curvas(historia)
    clases = predecir(red, X_val)

`entrenar` hace lo mismo que `fit` en Keras: recorre las imágenes por lotes
barajados durante varias épocas, ajusta los pesos con Adam y mide el acierto en
validación al final de cada época. Las imágenes se pasan tal cual vienen en
`datos/`, en uint8 y con forma (N, 32, 32, 3): la conversión al formato de
PyTorch y el envío a la GPU se hacen aquí.

Con Keras, `curvas` dibuja también lo que devuelve `fit`, y `con_aumento` aplica
una función de aumento (por ejemplo, del catálogo) a cada lote:

    modelo.fit(con_aumento(X, y, aumento), validation_data=(X_val, y_val), epochs=10)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"


def a_tensor(X):
    """De imágenes uint8 (N, 32, 32, 3) a un tensor (N, 3, 32, 32) con valores entre 0 y 1."""
    return torch.as_tensor(np.asarray(X), device=dispositivo).permute(0, 3, 1, 2).float() / 255


def predecir(red, X, lote=1000):
    """Clase que da la red a cada imagen, por trozos para no llenar la memoria."""
    red.to(dispositivo).eval()
    with torch.no_grad():
        return np.concatenate([red(a_tensor(X[i:i + lote])).argmax(1).cpu().numpy()
                               for i in range(0, len(X), lote)])


def parametros(red):
    """Número de pesos que se ajustan al entrenar."""
    return sum(p.numel() for p in red.parameters() if p.requires_grad)


def entrenar(red, X, y, X_val=None, y_val=None, epocas=10, lote=128, lr=1e-3, aumento=None):
    """Entrena la red y devuelve una tabla con la pérdida y el acierto de cada época.

    aumento: función opcional que recibe y devuelve imágenes (N, 32, 32, 3). Se aplica a las
    imágenes de entrenamiento al principio de cada época, así que cada época ve una versión distinta.
    """
    red.to(dispositivo)
    optimizador = torch.optim.Adam([p for p in red.parameters() if p.requires_grad], lr=lr)
    historia, inicio = [], time.time()
    for epoca in range(1, epocas + 1):
        X_epoca = aumento(X) if aumento is not None else X
        orden = np.random.permutation(len(X))
        red.train()
        perdida, aciertos = 0.0, 0
        for i in range(0, len(X), lote):
            idx = orden[i:i + lote]
            clases = torch.as_tensor(y[idx], device=dispositivo, dtype=torch.long)
            salida = red(a_tensor(X_epoca[idx]))
            error = F.cross_entropy(salida, clases)
            optimizador.zero_grad()
            error.backward()
            optimizador.step()
            perdida += error.item() * len(idx)
            aciertos += (salida.argmax(1) == clases).sum().item()
        fila = {"Época": epoca, "Pérdida": perdida / len(X), "Entrenamiento": aciertos / len(X)}
        if X_val is not None:
            fila["Validación"] = float((predecir(red, X_val) == y_val).mean())
        historia.append(fila)
        print(f"Época {epoca:2d}/{epocas} · pérdida {fila['Pérdida']:.3f} · entrenamiento {fila['Entrenamiento']:.3f}"
              + (f" · validación {fila['Validación']:.3f}" if "Validación" in fila else "")
              + f" · {time.time() - inicio:.0f} s")
    return pd.DataFrame(historia)


def con_aumento(X, y, aumento, lote=128):
    """Para Keras: lotes barajados de (aumento(imágenes), clases), distintos en cada época."""
    import keras

    class ConAumento(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.orden = np.random.permutation(len(X))

        def __len__(self):
            return int(np.ceil(len(X) / lote))

        def __getitem__(self, i):
            idx = self.orden[i * lote:(i + 1) * lote]
            return aumento(X[idx]), y[idx]

        def on_epoch_end(self):
            self.orden = np.random.permutation(len(X))

    return ConAumento()


def curvas(historia, titulo=""):
    """Pérdida y acierto por época, a partir de la tabla que devuelve entrenar o de lo que devuelve fit en Keras."""
    if hasattr(historia, "history"):
        h = historia.history
        historia = pd.DataFrame({"Época": range(1, len(h["loss"]) + 1), "Pérdida": h["loss"],
                                 "Entrenamiento": h["accuracy"], **({"Validación": h["val_accuracy"]}
                                                                    if "val_accuracy" in h else {})})
    with plt.style.context("seaborn-v0_8-darkgrid"):
        fig, (izq, dcha) = plt.subplots(1, 2, figsize=(11, 3.5))
        izq.plot(historia["Época"], historia["Pérdida"])
        izq.set(xlabel="Época", ylabel="Pérdida de entrenamiento")
        dcha.plot(historia["Época"], historia["Entrenamiento"], label="Entrenamiento")
        if "Validación" in historia:
            dcha.plot(historia["Época"], historia["Validación"], label="Validación")
        dcha.set(xlabel="Época", ylabel="Acierto")
        dcha.legend()
        if titulo:
            fig.suptitle(titulo)
        plt.tight_layout()
        plt.show()
