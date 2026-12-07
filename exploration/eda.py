"""Exploración breve del conjunto vt.

Uso:
    python -m exploration.eda

Revisa las 306 imágenes de vt (tamaño, modo, brillo, área anotada, polígonos
por imagen y copias exactas) y describe la partición guardada. Guarda:

    docs/figuras_entrega4/eda_resumen.json
    docs/figuras_entrega4/eda_ejemplos.png
    docs/figuras_entrega4/eda_distribuciones.png
"""

import csv
import hashlib
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common.config import PARTICION, RAIZ, VT
from common.data import Miotubos, cargar_division, grupo

SALIDA = RAIZ / "docs" / "figuras_entrega4"
AZUL = "#2a78d6"
TINTA = "#1f2430"
GRIS = "#6b7280"


def revisar(nombre):
    """Datos de una imagen y de su máscara."""
    ruta = VT / "images" / nombre
    with Image.open(ruta) as archivo:
        modo, tamano = archivo.mode, archivo.size
        gris = np.asarray(archivo.convert("L"))
    with Image.open(VT / "masks_png" / nombre) as archivo:
        anotado = float((np.asarray(archivo.convert("L")) == 1).mean())
    etiqueta = VT / "labels" / f"{ruta.stem}.txt"
    poligonos = sum(1 for linea in etiqueta.read_text().splitlines() if linea.strip())
    return {
        "nombre": nombre, "modo": modo, "tamano": tamano,
        "brillo": float(gris.mean()), "contraste": float(gris.std()),
        "minimo": int(gris.min()), "maximo": int(gris.max()),
        "anotado": 100 * anotado, "poligonos": poligonos,
        "hash": hashlib.md5(ruta.read_bytes()).hexdigest(),
    }


def resumen(valores):
    valores = np.asarray(valores, dtype=float)
    return {
        "minimo": round(float(valores.min()), 2), "mediana": round(float(np.median(valores)), 2),
        "media": round(float(valores.mean()), 2), "maximo": round(float(valores.max()), 2),
    }


def anotado_en_recortes(nombres):
    """Porcentaje de píxeles anotados en los recortes fijos de evaluación."""
    datos = Miotubos(nombres)
    positivos = total = 0
    for i in range(len(datos)):
        _, y, validos = datos[i]
        positivos += float((y * validos).sum())
        total += float(validos.sum())
    return round(100 * positivos / total, 1)


def figura_ejemplos(filas):
    """Tres imágenes útiles: poca, mediana y mucha área anotada."""
    orden = sorted(filas, key=lambda f: f["anotado"])
    elegidas = [orden[len(orden) // 10], orden[len(orden) // 2], orden[-len(orden) // 10]]
    fig, ejes = plt.subplots(1, 3, figsize=(12, 3.4))
    for eje, fila in zip(ejes, elegidas):
        with Image.open(VT / "images" / fila["nombre"]) as archivo:
            imagen = np.asarray(archivo.convert("L"))[::3, ::3]
        with Image.open(VT / "masks_png" / fila["nombre"]) as archivo:
            mascara = np.asarray(archivo.convert("L"))[::3, ::3] == 1
        eje.imshow(imagen, cmap="gray")
        eje.contour(mascara, levels=[0.5], colors="#e34948", linewidths=1.2)
        eje.set_title(f"{fila['poligonos']} polígonos, {fila['anotado']:.1f} % anotado",
                      fontsize=10, color=TINTA)
        eje.axis("off")
    fig.tight_layout()
    fig.savefig(SALIDA / "eda_ejemplos.png", dpi=150)
    plt.close(fig)


def figura_distribuciones(filas):
    """Área anotada y polígonos por imagen en las imágenes útiles."""
    fig, (izquierda, derecha) = plt.subplots(1, 2, figsize=(10, 3.4))
    paneles = [
        (izquierda, [f["anotado"] for f in filas], np.arange(0, 10.5, 0.5), "área anotada por imagen (%); la última barra agrupa 10 % o más"),
        (derecha, [f["poligonos"] for f in filas],
         np.arange(0.5, max(f["poligonos"] for f in filas) + 1.5), "polígonos por imagen"),
    ]
    for eje, valores, cortes, etiqueta in paneles:
        eje.hist(np.clip(valores, None, cortes[-1] - 1e-9), bins=cortes, color=AZUL,
                 edgecolor="white", linewidth=1)
        eje.axvline(np.median(valores), color=TINTA, linewidth=1, linestyle="--")
        eje.text(np.median(valores), eje.get_ylim()[1] * 0.93, f"  mediana {np.median(valores):.1f}",
                 color=TINTA, fontsize=9)
        eje.set_xlabel(etiqueta, color=TINTA)
        eje.set_ylabel("imágenes", color=TINTA)
        eje.spines[["top", "right"]].set_visible(False)
        eje.spines[["left", "bottom"]].set_color(GRIS)
        eje.tick_params(colors=GRIS)
        eje.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        eje.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(SALIDA / "eda_distribuciones.png", dpi=150)
    plt.close(fig)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    nombres = sorted(p.name for p in (VT / "images").glob("*.png"))
    todas = {nombre: revisar(nombre) for nombre in nombres}
    partes = cargar_division()
    with (PARTICION / "excluded.csv").open() as archivo:
        excluidas = {f["imagen"]: f["motivo"] for f in csv.DictReader(archivo)}
    utiles = [todas[n] for lista in partes.values() for n in lista]

    copias = [g for g in Counter(f["hash"] for f in todas.values()).items() if g[1] > 1]
    en_parte = {n: parte for parte, lista in partes.items() for n in lista}
    por_hash = {}
    for fila in utiles:
        por_hash.setdefault(fila["hash"], set()).add(en_parte[fila["nombre"]])
    grupos = Counter(grupo(f["nombre"]) for f in utiles)

    datos = {
        "imagenes": len(todas),
        "tamanos": dict(Counter(f"{f['tamano'][0]}x{f['tamano'][1]}" for f in todas.values())),
        "modos": dict(Counter(f["modo"] for f in todas.values())),
        "intensidad_minima": min(f["minimo"] for f in todas.values()),
        "intensidad_maxima": max(f["maximo"] for f in todas.values()),
        "brillo_medio_por_imagen": resumen([f["brillo"] for f in todas.values()]),
        "desviacion_por_imagen": resumen([f["contraste"] for f in todas.values()]),
        "excluidas": dict(Counter(excluidas.values())),
        "utiles": len(utiles),
        "anotado_por_imagen": resumen([f["anotado"] for f in utiles]),
        "poligonos_por_imagen": resumen([f["poligonos"] for f in utiles]),
        "poligonos_total": sum(f["poligonos"] for f in utiles),
        "copias_exactas": {"conjuntos": len(copias), "imagenes": sum(c for _, c in copias)},
        "copias_repartidas_entre_partes": sum(1 for p in por_hash.values() if len(p) > 1),
        "grupos": {
            "total": len(grupos),
            "de_una_imagen": sum(1 for c in grupos.values() if c == 1),
            "mayor": max(grupos.values()),
            "imagenes_cell": sum(1 for f in utiles if grupo(f["nombre"]).startswith("cell")),
        },
        "particion": {
            parte: {
                "imagenes": len(lista),
                "grupos": len({grupo(n) for n in lista}),
                "poligonos": sum(todas[n]["poligonos"] for n in lista),
                "anotado_medio": round(float(np.mean([todas[n]["anotado"] for n in lista])), 2),
                "brillo_medio": round(float(np.mean([todas[n]["brillo"] for n in lista])), 1),
            }
            for parte, lista in partes.items()
        },
        "anotado_en_recortes": {p: anotado_en_recortes(partes[p]) for p in ("val", "test")},
    }
    (SALIDA / "eda_resumen.json").write_text(json.dumps(datos, indent=2, ensure_ascii=False))
    figura_ejemplos(utiles)
    figura_distribuciones(utiles)
    print(json.dumps(datos, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
