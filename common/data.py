"""Revisión de etiquetas, partición train/val/test y recortes para entrenar."""

import csv
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .config import AREA_MAXIMA, PARTICION, SEMILLA, TAMANO, VT

PROPORCIONES = {"train": 0.70, "val": 0.15, "test": 0.15}
RECORTES_POR_IMAGEN = 4


def area_poligono(puntos):
    """Área relativa mediante la fórmula del cordón."""
    x = puntos[:, 0]
    y = puntos[:, 1]
    return 0.5 * abs(
        np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
    )


def revisar_etiquetas():
    """Devuelve las imágenes aceptadas y las excluidas con su motivo."""
    aceptadas = []
    excluidas = []

    for imagen in sorted((VT / "images").glob("*.png")):
        mascara = VT / "masks_png" / imagen.name
        etiqueta = VT / "labels" / f"{imagen.stem}.txt"

        if not mascara.exists() or not etiqueta.exists():
            excluidas.append((imagen.name, "Falta máscara o etiqueta"))
            continue

        areas = []
        try:
            for linea in etiqueta.read_text().splitlines():
                if not linea.strip():
                    continue

                valores = np.array(linea.split(), dtype=float)
                coordenadas = valores[1:]

                if (
                    len(coordenadas) < 6
                    or len(coordenadas) % 2 != 0
                    or not np.isfinite(valores).all()
                    or (coordenadas < 0).any()
                    or (coordenadas > 1).any()
                    or valores[0] != 0
                ):
                    raise ValueError("Etiqueta inválida")

                areas.append(area_poligono(coordenadas.reshape(-1, 2)))

            if areas and max(areas) > AREA_MAXIMA:
                excluidas.append((imagen.name, "Polígono mayor al 70 %"))
                continue

            with Image.open(imagen) as foto, Image.open(mascara) as mask:
                if foto.size != mask.size:
                    raise ValueError("Dimensiones distintas")
                pixeles = np.asarray(mask.convert("L"))

            if not np.isin(pixeles, [0, 1]).all():
                raise ValueError("Máscara con valores distintos de 0 y 1")

            # Las máscaras vacías tienen supervisión desconocida.
            if not np.any(pixeles == 1):
                excluidas.append((imagen.name, "Máscara sin anotaciones"))
                continue

            aceptadas.append(imagen.name)

        except (ValueError, OSError) as error:
            excluidas.append((imagen.name, str(error)))

    return aceptadas, excluidas


def grupo(nombre):
    """Código que comparten las imágenes de un mismo origen.

    `ec2161d7-4bbba11f-..._B2_02_04_Best.png` -> `4bbba11f-...`
    `499a7cf6-cell3.png` -> `cell3`

    No está confirmado qué identifica ese código (placa, adquisición...).
    Agrupar por él también deja juntas las copias exactas de una imagen.
    """
    resto = nombre.removesuffix(".png").split("-", 1)[1]
    return resto.split("_")[0]


def crear_division():
    """Crea la partición 70/15/15 por grupos y la guarda en PARTICION.

    Se baraja la lista de grupos con SEMILLA y cada grupo completo va a la
    parte a la que más imágenes le faltan para llegar a su proporción.
    """
    aceptadas, excluidas = revisar_etiquetas()
    grupos = {}
    for nombre in aceptadas:
        grupos.setdefault(grupo(nombre), []).append(nombre)

    orden = sorted(grupos)
    random.Random(SEMILLA).shuffle(orden)
    metas = {k: v * len(aceptadas) for k, v in PROPORCIONES.items()}
    partes = {k: [] for k in PROPORCIONES}
    for codigo in orden:
        destino = max(partes, key=lambda k: metas[k] - len(partes[k]))
        partes[destino] += grupos[codigo]

    PARTICION.mkdir(parents=True, exist_ok=True)
    for nombre, lista in partes.items():
        (PARTICION / f"{nombre}.txt").write_text("\n".join(sorted(lista)) + "\n")
    with (PARTICION / "excluded.csv").open("w", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["imagen", "motivo"])
        escritor.writerows(excluidas)
    return partes


def cargar_division():
    """Lee train, val y test de PARTICION y comprueba que no se mezclen."""
    partes = {}
    for nombre in PROPORCIONES:
        ruta = PARTICION / f"{nombre}.txt"
        if not ruta.is_file():
            raise FileNotFoundError(
                f"Falta {ruta}. Créala con: python -m scripts.segmentacion.split"
            )
        partes[nombre] = ruta.read_text().split()
    vistos = {}
    for nombre, lista in partes.items():
        for imagen in lista:
            anterior = vistos.setdefault(grupo(imagen), nombre)
            if anterior != nombre:
                raise ValueError(f"El grupo de {imagen} está en {anterior} y en {nombre}.")
    return partes


class Miotubos(Dataset):
    """Recortes centrados en anotaciones: al azar en train, fijos al evaluar."""
    def __init__(self, nombres, entrenamiento=False):
        self.nombres = nombres
        self.entrenamiento = entrenamiento

    def __len__(self):
        return len(self.nombres) * RECORTES_POR_IMAGEN

    def __getitem__(self, indice):
        nombre = self.nombres[indice % len(self.nombres)]
        with Image.open(VT / "masks_png" / nombre) as archivo:
            mascara = np.array(archivo.convert("L"))
        with Image.open(VT / "images" / nombre) as archivo:
            imagen = np.array(archivo.convert("L"), dtype=np.float32) / 255.0

        alto, ancho = mascara.shape
        # Un generador fijo produce siempre los mismos recortes al evaluar.
        rng = random if self.entrenamiento else random.Random(SEMILLA + indice)
        filas, columnas = np.nonzero(mascara == 1)
        elegido = rng.randrange(len(filas))
        arriba = max(0, min(int(filas[elegido]) - TAMANO // 2, alto - TAMANO))
        izquierda = max(0, min(int(columnas[elegido]) - TAMANO // 2, ancho - TAMANO))
        x = imagen[arriba:arriba + TAMANO, izquierda:izquierda + TAMANO]
        y = mascara[arriba:arriba + TAMANO, izquierda:izquierda + TAMANO]
        relleno = ((0, TAMANO - x.shape[0]), (0, TAMANO - x.shape[1]))
        validos = np.pad(np.ones_like(y, dtype=np.float32), relleno)
        x = np.pad(x, relleno, mode="edge")
        y = np.pad(y, relleno)
        return (
            torch.from_numpy(x[None].copy()),
            torch.from_numpy(y[None].astype(np.float32)),
            torch.from_numpy(validos[None]),
        )
