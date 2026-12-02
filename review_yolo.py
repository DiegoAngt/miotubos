"""Prepara anotaciones editables y compila solamente imágenes revisadas."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from common.config import RAIZ, VT
from common.yolo.review import compilar_revision, preparar_revision, verificar_revision, restaurar_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="accion",required=True)
    preparar = subs.add_parser("prepare",help="copia un lote de vt para corregir polígonos individuales")
    preparar.add_argument("--output",type=Path,default=RAIZ/"data"/f"yolo_review_{datetime.now():%Y%m%d_%H%M%S_%f}")
    preparar.add_argument("--limit",type=int,default=20)
    preparar.add_argument("--seed",type=int,default=42)
    compilar = subs.add_parser("build",help="verifica la revisión y exporta un dataset portable")
    compilar.add_argument("carpeta",type=Path)
    compilar.add_argument("--split-by-image",action="store_true",help="exporta un piloto por imagen sin certificar independencia biológica")
    verificar = subs.add_parser("check",help="valida polígonos y huecos sin entrenar ni cambiar la revisión")
    verificar.add_argument("carpeta",type=Path)
    restaurar = subs.add_parser("restore",help="reconstruye las 20 revisadas con las anotaciones del repo y los originales de vt")
    restaurar.add_argument("anotaciones",type=Path)
    restaurar.add_argument("--images",type=Path,default=VT/"images",help="carpeta con las imágenes originales")
    restaurar.add_argument("--output",type=Path,default=RAIZ/"data/revision_instancias_20_compartida")
    args=parser.parse_args()
    try:
        if args.accion == "prepare":
            salida = preparar_revision(args.output,args.limit,args.seed)
        elif args.accion == "check":
            salida = json.dumps(verificar_revision(args.carpeta), indent=2, ensure_ascii=False)
        elif args.accion == "restore":
            salida = restaurar_revision(args.anotaciones,args.images,args.output)
        else:
            salida = compilar_revision(args.carpeta,particion_por_imagen=args.split_by_image)
    except ValueError as error:
        parser.error(str(error))
    print(salida)


if __name__ == "__main__":
    main()
