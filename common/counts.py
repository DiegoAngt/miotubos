"""Resumen de un conteos.csv, separando las imágenes sin miotubos."""

import csv
import statistics


def leer_conteos(ruta):
    with ruta.open(newline="", encoding="utf-8") as archivo:
        return {fila["imagen"]: int(fila["conteo"]) for fila in csv.DictReader(archivo)}


def resumir(conteos):
    """El promedio se calcula solo sobre imágenes con al menos un miotubo.

    Las imágenes en cero se reportan aparte: mezclarlas en el promedio lo
    diluye con campos vacíos y bordes del pozo.
    """
    valores = list(conteos)
    positivos = [v for v in valores if v > 0]
    return {
        "imagenes": len(valores),
        "sin_miotubos": len(valores) - len(positivos),
        "con_miotubos": len(positivos),
        "miotubos": sum(positivos),
        "promedio_con_miotubos": round(statistics.fmean(positivos), 2) if positivos else 0.0,
        "mediana_con_miotubos": statistics.median(positivos) if positivos else 0,
        "maximo": max(valores, default=0),
        "promedio_todas": round(statistics.fmean(valores), 2) if valores else 0.0,
    }
