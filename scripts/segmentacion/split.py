"""Crea la partición 70/15/15 de vt, una sola vez, en annotations/particion_vt/.

Uso: python -m scripts.segmentacion.split

Todos los modelos leen esas listas. Volver a correrlo da el mismo resultado
mientras no cambien las imágenes ni las etiquetas de vt.
"""

from common.config import PARTICION
from common.data import crear_division, grupo

partes = crear_division()
total = sum(len(lista) for lista in partes.values())
for nombre, lista in partes.items():
    grupos = len({grupo(imagen) for imagen in lista})
    print(f"{nombre:<5} {len(lista):>4} imágenes ({100 * len(lista) / total:.1f} %) en {grupos} grupos")
print("Guardada en:", PARTICION)
