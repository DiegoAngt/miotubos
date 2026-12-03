"""Mide en el conjunto de prueba los modelos ya entrenados.

Uso:
    python -m scripts.segmentacion.evaluate
    python -m scripts.segmentacion.evaluate unet

Para cada modelo carga best_<modelo>.pt, elige el umbral con mejor Dice en
validación y con ese umbral mide una sola vez en prueba. También mide la
línea base de Otsu en los mismos recortes. Guarda:

    results/<modelo>/test_metrics.json
    results/<modelo>/test_examples.jpg   imagen | anotación | probabilidad | predicción
    results/<modelo>/curves.png          pérdidas y Dice de validación por época
    results/test_metrics.csv             tabla con todos los modelos y la línea base

Las anotaciones de vt son parciales: un miotubo real sin anotar cuenta como
falso positivo, así que la precisión queda subestimada.
"""

import argparse
import csv
import json

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from common.config import RESULTADOS
from common.data import RECORTES_POR_IMAGEN, Miotubos, cargar_division
from common.training import evaluar, metricas, metricas_de_conteos
from models import MODELOS

UMBRALES = [round(0.05 * i, 2) for i in range(1, 20)]
EJEMPLOS = 4


def otsu(cargador):
    """Línea base: suavizar, Otsu por recorte, marcar lo oscuro y limpiar.

    La apertura quita puntos sueltos y el cierre rellena huecos chicos. El
    tamaño del núcleo es fijo; no se ajustó con ningún conjunto.
    """
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tp = fp = fn = 0
    for x, y, validos in cargador:
        for imagen, objetivo, region in zip(x[:, 0].numpy(), y[:, 0].numpy() == 1, validos[:, 0].numpy() == 1):
            gris = cv2.GaussianBlur((imagen * 255).astype(np.uint8), (0, 0), 1)
            _, binaria = cv2.threshold(gris, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, nucleo)
            binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, nucleo)
            pred = binaria == 1
            tp += int((pred & objetivo & region).sum())
            fp += int((pred & ~objetivo & region).sum())
            fn += int((~pred & objetivo & region).sum())
    return metricas_de_conteos(tp, fp, fn)


def guardar_curvas(carpeta):
    """Pérdida de entrenamiento y validación, y Dice de validación, por época."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (carpeta / "history.csv").open() as archivo:
        filas = list(csv.DictReader(archivo))
    epocas = [int(f["epoca"]) for f in filas]
    fig, (izquierda, derecha) = plt.subplots(1, 2, figsize=(10, 3.5))
    izquierda.plot(epocas, [float(f["loss_train"]) for f in filas], label="entrenamiento")
    izquierda.plot(epocas, [float(f["loss_val"]) for f in filas], label="validación")
    izquierda.set(xlabel="época", ylabel="pérdida")
    izquierda.legend()
    derecha.plot(epocas, [float(f["dice_val_recortes_anotaciones"]) for f in filas])
    derecha.set(xlabel="época", ylabel="Dice de validación (umbral 0.5)")
    fig.tight_layout()
    fig.savefig(carpeta / "curves.png", dpi=120)
    plt.close(fig)


def guardar_ejemplos(modelo, datos, umbral, device, destino):
    """Un recorte de cada una de las primeras imágenes de prueba."""
    filas = []
    with torch.no_grad():
        for i in range(EJEMPLOS):
            x, y, _ = datos[i * RECORTES_POR_IMAGEN]
            probabilidad = torch.sigmoid(modelo(x[None].to(device)))[0, 0].cpu().numpy()
            columnas = [x[0].numpy(), y[0].numpy(), probabilidad, probabilidad >= umbral]
            filas.append(np.hstack([(c * 255).astype(np.uint8) for c in columnas]))
    Image.fromarray(np.vstack(filas)).save(destino, quality=90)


def main():
    parser = argparse.ArgumentParser(description="Evalúa los modelos en el conjunto de prueba.")
    parser.add_argument("modelos", nargs="*", choices=list(MODELOS), help="por defecto, todos")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    partes = cargar_division()
    datos_test = Miotubos(partes["test"])
    val = DataLoader(Miotubos(partes["val"]), batch_size=args.batch, num_workers=args.workers)
    test = DataLoader(datos_test, batch_size=args.batch, num_workers=args.workers)
    print(f"Validación: {len(partes['val'])} imágenes | Prueba: {len(partes['test'])} imágenes "
          f"| {RECORTES_POR_IMAGEN} recortes fijos por imagen")

    tabla = [{"modelo": "otsu", "umbral": "", "epoca": "", **otsu(test)}]
    for nombre in args.modelos or MODELOS:
        punto = torch.load(RESULTADOS / nombre / f"best_{nombre}.pt", map_location="cpu", weights_only=True)
        modelo = MODELOS[nombre]().to(device)
        modelo.load_state_dict(punto["pesos"])
        modelo.eval()

        resultados, _, _, _ = evaluar(modelo, val, UMBRALES, device)
        umbral = max(resultados, key=lambda r: r[2])[0]
        resultado = {
            "modelo": nombre, "umbral": umbral, "epoca": punto["epoca"],
            "imagenes_val": len(partes["val"]), "imagenes_test": len(partes["test"]),
            "val": metricas(modelo, val, umbral, device),
            "test": metricas(modelo, test, umbral, device),
        }
        (RESULTADOS / nombre / "test_metrics.json").write_text(json.dumps(resultado, indent=2))
        guardar_ejemplos(modelo, datos_test, umbral, device, RESULTADOS / nombre / "test_examples.jpg")
        guardar_curvas(RESULTADOS / nombre)
        tabla.append({"modelo": nombre, "umbral": umbral, "epoca": punto["epoca"], **resultado["test"]})

    print(f"\n{'modelo':<17}{'umbral':>7}{'época':>7}{'Dice':>8}{'precisión':>11}{'sensibilidad':>14}")
    for fila in tabla:
        print(f"{fila['modelo']:<17}{fila['umbral']:>7}{fila['epoca']:>7}{fila['dice']:>8.3f}"
              f"{fila['precision']:>11.3f}{fila['sensibilidad']:>14.3f}")
    with (RESULTADOS / "test_metrics.csv").open("w", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(tabla[0]))
        escritor.writeheader()
        escritor.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in fila.items()} for fila in tabla)
    print("\nMétricas en prueba, por píxel, en recortes centrados en anotaciones.")


if __name__ == "__main__":
    main()
