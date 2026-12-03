"""Resume uno o varios conteos: promedio sin ceros e imágenes sin miotubos aparte.

Ejemplo: python -m scripts.summarize_counts results/yolo_counts/subset_completo results/cnn_counts/*
"""

import argparse
import json
from pathlib import Path

from common.counts import leer_conteos, resumir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="carpetas con conteos.csv")
    args = parser.parse_args()
    print(f"{'corrida':<28}{'imágenes':>9}{'sin miotubos':>14}{'con miotubos':>14}{'miotubos':>10}{'promedio':>10}{'mediana':>9}")
    for run in args.runs:
        ruta = run / "conteos.csv"
        if not ruta.is_file():
            parser.error(f"No existe {ruta}")
        r = resumir(leer_conteos(ruta).values())
        destino = run / "resumen.json"
        previo = json.loads(destino.read_text(encoding="utf-8")) if destino.is_file() else {}
        destino.write_text(json.dumps(previo | r, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{run.name:<28}{r['imagenes']:>9}{r['sin_miotubos']:>14}{r['con_miotubos']:>14}"
              f"{r['miotubos']:>10}{r['promedio_con_miotubos']:>10}{r['mediana_con_miotubos']:>9}")
    print("El promedio y la mediana cuentan solo imágenes con al menos un miotubo.")


if __name__ == "__main__":
    main()
