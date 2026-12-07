"""Cuenta miotubos en subset_10GB con los tres modelos de segmentación.

Estos modelos marcan píxeles, no individuos: el conteo es el número de regiones
conectadas de la máscara. Dos miotubos que se tocan cuentan como uno y un
miotubo partido cuenta como varios. Sirve para comparar contra YOLO, no como
conteo exacto.

Ejemplo: python -m scripts.segmentacion.count_cnn --device cuda
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common.config import RAIZ, RESULTADOS, TAMANO
from common.counts import resumir
from common.yolo.prediction import imagenes_en
from models.encoder_decoder import EncoderDecoder
from models.unet import UNet
from models.unet_residual import UNetResidual
from scripts.segmentacion.predict_subset import PASO, UMBRAL, posiciones

MODELOS = {"encoder_decoder": EncoderDecoder, "unet": UNet, "unet_residual": UNetResidual}
# Percentil 1 del área de los polígonos anotados en vt (en píxeles). Regiones
# menores son más chicas que casi cualquier miotubo anotado.
AREA_MINIMA = 578
MARGEN = 2  # mismo criterio de borde que el conteo de YOLO
COLORES = np.random.default_rng(42).integers(60, 255, (4096, 3)).tolist()


def predecir(modelo, imagen):
    """Igual que predict_subset.predecir, con todos los recortes en un lote."""
    alto, ancho = imagen.shape
    recortes = [(y, x) for y in posiciones(alto) for x in posiciones(ancho)]
    lote = torch.stack([imagen[y:y+TAMANO, x:x+TAMANO] for y, x in recortes]).unsqueeze(1)
    probabilidades = torch.sigmoid(modelo(lote))[:, 0]
    suma = torch.zeros_like(imagen)
    veces = torch.zeros_like(imagen)
    for probabilidad, (y, x) in zip(probabilidades, recortes):
        suma[y:y+TAMANO, x:x+TAMANO] += probabilidad
        veces[y:y+TAMANO, x:x+TAMANO] += 1
    return suma / veces


def contar(mascara, area_minima):
    """Regiones conectadas (8 vecinos) con al menos area_minima píxeles."""
    _, etiquetas, datos, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    alto, ancho = mascara.shape
    validas = [i for i in range(1, len(datos)) if datos[i, cv2.CC_STAT_AREA] >= area_minima]
    borde = 0
    for i in validas:
        x, y, w, h = datos[i, :4]
        borde += bool(x <= MARGEN or y <= MARGEN or x+w >= ancho-MARGEN or y+h >= alto-MARGEN)
    return etiquetas, validas, borde, len(datos) - 1 - len(validas)


def guardar_vista(gris, etiquetas, validas, borde, destino):
    vista = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    for numero, i in enumerate(validas, 1):
        region = etiquetas == i
        color = COLORES[numero % len(COLORES)]
        vista[region] = (vista[region]*0.6 + np.array(color)*0.4).astype(np.uint8)
        contornos, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vista, contornos, -1, color, 2)
    escala = min(1, 1600/max(vista.shape[:2]))
    if escala < 1:
        vista = cv2.resize(vista, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    cabecera = np.full((44, vista.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(cabecera, f"Regiones: {len(validas)} | Borde: {borde}",
                (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destino), np.vstack([cabecera, vista])):
        raise OSError(f"No se pudo guardar {destino}.")


def leer(ruta):
    gris = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise ValueError(f"No se pudo leer {ruta}.")
    if min(gris.shape) < TAMANO:
        raise ValueError(f"{ruta} es menor que un recorte de {TAMANO}.")
    return gris


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAIZ / "subset_10GB")
    parser.add_argument("--output", type=Path, default=RESULTADOS / "cnn_counts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-area", type=int, default=AREA_MINIMA)
    parser.add_argument("--limit", type=int, default=0, help="0 procesa todo")
    parser.add_argument("--views", type=int, default=20, help="imágenes con vista de revisión; misma muestra que el piloto de YOLO")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    origen = args.source.resolve()
    rutas = imagenes_en(origen, args.limit, args.seed)
    con_vista = set(imagenes_en(origen, args.views, args.seed)) if args.views else set()
    modelos = {}
    for nombre, clase in MODELOS.items():
        punto = torch.load(RESULTADOS / nombre / f"best_{nombre}.pt", map_location="cpu", weights_only=True)
        modelo = clase().to(args.device)
        modelo.load_state_dict(punto["pesos"])
        modelos[nombre] = modelo.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    campos = ["imagen", "conteo", "en_borde", "interiores", "regiones_descartadas", "area_predicha"]
    archivos = {n: (args.output / n / "conteos.csv") for n in modelos}
    for ruta in archivos.values():
        ruta.parent.mkdir(parents=True, exist_ok=True)
    abiertos = {n: r.open("w", newline="", encoding="utf-8") for n, r in archivos.items()}
    escritores = {n: csv.DictWriter(a, fieldnames=campos) for n, a in abiertos.items()}
    for escritor in escritores.values():
        escritor.writeheader()
    conteos = {n: [] for n in modelos}
    print(f"Dispositivo: {args.device} | Imágenes: {len(rutas)} | Salida: {args.output}", flush=True)
    with ThreadPoolExecutor(8) as lectores, torch.inference_mode():
        # map() lee por adelantado todo lo que recibe: se le da un bloque a la
        # vez para no tener el subset completo descomprimido en RAM.
        leidas = (par for inicio in range(0, len(rutas), 64)
                  for par in zip(rutas[inicio:inicio+64], lectores.map(leer, rutas[inicio:inicio+64])))
        for numero, (ruta, gris) in enumerate(leidas, 1):
            relativa = str(ruta.relative_to(origen))
            imagen = torch.from_numpy(gris).to(args.device).float() / 255.0
            for nombre, modelo in modelos.items():
                mascara = (predecir(modelo, imagen) >= UMBRAL).cpu().numpy().astype(np.uint8)
                etiquetas, validas, borde, descartadas = contar(mascara, args.min_area)
                escritores[nombre].writerow({
                    "imagen": relativa, "conteo": len(validas), "en_borde": borde,
                    "interiores": len(validas) - borde, "regiones_descartadas": descartadas,
                    "area_predicha": round(float(mascara.mean()), 4)})
                conteos[nombre].append(len(validas))
                if ruta in con_vista:
                    guardar_vista(gris, etiquetas, validas, borde,
                                  args.output / nombre / "imagenes" / relativa / "revision.jpg")
            if numero % 100 == 0 or numero == len(rutas):
                print(f"[{numero}/{len(rutas)}]", flush=True)
    for nombre, archivo in abiertos.items():
        archivo.close()
        resumen = resumir(conteos[nombre]) | {
            "umbral": UMBRAL, "area_minima": args.min_area, "paso": PASO,
            "criterio": "Regiones conectadas de la máscara; no separa miotubos que se tocan."}
        (args.output / nombre / "resumen.json").write_text(
            json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(nombre, json.dumps(resumen, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
