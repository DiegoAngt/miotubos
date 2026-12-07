"""Lotes de anotación por individuo y exportación de un dataset revisado."""

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image

from ..config import RESULTADOS, VT
from .data import leer_lista
from .annotations import etiquetas_anotacion, ruta_anotacion


def preparar_revision(destino, limite=20, semilla=42):
    if limite < 2:
        raise ValueError("El lote debe incluir al menos dos imágenes.")
    seleccion = []
    rng = random.Random(semilla)
    for split, cantidad in [("train", (limite+1)//2), ("val", limite//2)]:
        nombres = leer_lista(RESULTADOS / "unet" / f"{split}.txt")
        seleccion.extend((split,n) for n in rng.sample(nombres, min(cantidad,len(nombres))))
    destino.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "labels", "overlays"):
        (destino / folder).mkdir()
    filas = []
    for split, nombre in seleccion:
        origen = VT / "images" / nombre
        shutil.copy2(origen, destino / "images" / nombre)
        with Image.open(origen) as im:
            ancho, alto = im.size
        formas = []
        vista = cv2.imread(str(origen))
        for i,linea in enumerate((VT/"labels"/f"{Path(nombre).stem}.txt").read_text().splitlines(),1):
            if not linea.strip():
                continue
            valores = [float(v) for v in linea.split()]
            if valores[0] != 0:
                raise ValueError(f"Clase inesperada en {nombre}.")
            puntos = [[x*ancho,y*alto] for x,y in zip(valores[1::2],valores[2::2])]
            formas.append({"label":"miotubo", "points":puntos, "group_id":None,
                           "shape_type":"polygon", "flags":{}})
            cv2.polylines(vista,[np.rint(puntos).astype(np.int32)],True,(0,0,255),3)
            x,y = map(round,puntos[0])
            cv2.putText(vista,str(i),(x,max(20,y)),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
        anotacion = {"version":"5.5.0", "flags":{}, "shapes":formas,
                     "imagePath":f"../images/{nombre}", "imageData":None,
                     "imageHeight":alto, "imageWidth":ancho}
        (destino/"labels"/f"{Path(nombre).stem}.json").write_text(json.dumps(anotacion,indent=2),encoding="utf-8")
        escala = min(1,1600/max(ancho,alto))
        vista = cv2.resize(vista,None,fx=escala,fy=escala)
        cv2.imwrite(str(destino/"overlays"/f"{Path(nombre).stem}.jpg"),vista)
        filas.append({"imagen":nombre,"split":split,"grupo_biologico":"",
                      "anotaciones_completas":"no","comentarios":""})
    with (destino/"revision.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    (destino/"INSTRUCCIONES.txt").write_text(
        "Cada polígono debe describir un miotubo individual visible completo dentro de la imagen.\n"
        "Contar también los miotubos cortados por el borde. No convertir automáticamente componentes de la máscara binaria en individuos.\n"
        "Abrir los JSON de labels/ con un editor compatible con LabelMe y completar o corregir TODOS los miotubos visibles. Etiqueta: miotubo.\n"
        "Cada forma debe ser un polígono independiente, con group_id vacío. Acordar con el responsable biológico cómo resolver cruces y ramificaciones.\n"
        "En revision.csv, asignar grupo_biologico real y split=train, val o test; el mismo grupo no puede aparecer en particiones distintas.\n"
        "El split inicial copia el anterior y NO certifica independencia biológica. Reservar grupos distintos para test antes de entrenar.\n"
        "Marcar anotaciones_completas=si solo después de revisar y corregir la imagen. Se admiten imágenes sin miotubos si fueron revisadas.\n"
        "Las imágenes pendientes se excluyen de la exportación; se necesitan train, val y test con grupos distintos.\n",
        encoding="utf-8")
    return destino


def verificar_revision(carpeta):
    """Comprueba las anotaciones sin declarar revisiones ni inventar grupos."""
    carpeta = carpeta.resolve()
    with (carpeta/"revision.csv").open(newline="", encoding="utf-8-sig") as f:
        filas = list(csv.DictReader(f))
    archivos = []
    for fila in filas:
        nombre = fila["imagen"]
        if Path(nombre).name != nombre:
            raise ValueError("revision.csv debe contener nombres de archivo, sin rutas.")
        with Image.open(carpeta/"images"/nombre) as imagen:
            ancho, alto = imagen.size
        ruta = ruta_anotacion(carpeta, nombre)
        _, resumen = etiquetas_anotacion(ruta, ancho, alto)
        archivos.append(dict(imagen=nombre, anotacion=str(ruta.relative_to(carpeta)), **resumen))
    return {"imagenes": len(archivos),
            "instancias": sum(a["instancias"] for a in archivos),
            "huecos": sum(a["huecos"] for a in archivos), "archivos": archivos}


def restaurar_revision(anotaciones, origen, destino):
    """Reconstruye un lote compartido con imágenes originales, sin sobrescribir."""
    anotaciones, origen, destino = map(lambda p: p.resolve(), (anotaciones, origen, destino))
    if destino.exists():
        raise ValueError(f"Ya existe {destino}. Conserva tus cambios o usa otra carpeta --output.")
    manifiesto = json.loads((anotaciones/"manifest.json").read_text(encoding="utf-8"))
    revision = anotaciones/"revision.csv"
    if hashlib.sha256(revision.read_bytes()).hexdigest() != manifiesto["sha256_revision_csv"]:
        raise ValueError("revision.csv no coincide con el manifiesto compartido.")
    with revision.open(newline="", encoding="utf-8-sig") as f:
        nombres = [r["imagen"] for r in csv.DictReader(f)]
    archivos = manifiesto["imagenes"]
    if len(nombres) != len(set(nombres)) or sorted(nombres) != sorted(a["nombre"] for a in archivos):
        raise ValueError("El manifiesto y revision.csv deben contener las mismas imágenes sin duplicados.")
    # Verificar todos los originales y etiquetas antes de crear el destino.
    for archivo in archivos:
        nombre = archivo["nombre"]
        if Path(nombre).name != nombre:
            raise ValueError("El manifiesto debe contener nombres de archivo sin rutas.")
        imagen = origen/nombre
        etiqueta = anotaciones/"labels"/f"{Path(nombre).stem}.json"
        if not imagen.is_file():
            raise ValueError(f"Falta {imagen}. Indica con --images la carpeta vt/images original.")
        if hashlib.sha256(imagen.read_bytes()).hexdigest() != archivo["sha256_imagen"]:
            raise ValueError(f"La imagen {nombre} no coincide con la original revisada.")
        if hashlib.sha256(etiqueta.read_bytes()).hexdigest() != archivo["sha256_anotacion"]:
            raise ValueError(f"La anotación de {nombre} no coincide con el manifiesto.")
        with Image.open(imagen) as im:
            etiquetas_anotacion(etiqueta, *im.size)
    (destino/"images").mkdir(parents=True)
    (destino/"labels").mkdir()
    for archivo in archivos:
        nombre = archivo["nombre"]
        shutil.copy2(origen/nombre, destino/"images"/nombre)
        etiqueta = f"{Path(nombre).stem}.json"
        shutil.copy2(anotaciones/"labels"/etiqueta, destino/"labels"/etiqueta)
    for nombre in ("revision.csv", "particion.json", "manifest.json"):
        shutil.copy2(anotaciones/nombre, destino/nombre)
    return destino


def compilar_revision(carpeta, *, particion_por_imagen=False):
    carpeta = carpeta.resolve()
    with (carpeta/"revision.csv").open(newline="",encoding="utf-8-sig") as f:
        todas = list(csv.DictReader(f))
    filas = [r for r in todas if r.get("anotaciones_completas","").strip().lower() in {"si","sí","true","1"}]
    if not filas:
        raise ValueError("No hay imágenes con anotaciones completas revisadas. Completa revision.csv antes de entrenar.")
    nombres = [r["imagen"] for r in filas]
    if len(nombres) != len(set(nombres)):
        raise ValueError("Hay imágenes duplicadas en revision.csv.")
    grupos, contenidos, listos = {}, {}, []
    for fila in filas:
        nombre = fila["imagen"]
        if Path(nombre).name != nombre:
            raise ValueError("revision.csv debe contener nombres de archivo, sin rutas.")
        split, grupo = fila["split"].strip(), fila.get("grupo_biologico","").strip()
        if split not in {"train","val","test"} or (not grupo and not particion_por_imagen):
            raise ValueError(f"Falta split válido o grupo biológico en {nombre}.")
        if grupo:
            if grupo in grupos and grupos[grupo] != split:
                raise ValueError(f"El grupo biológico {grupo} aparece en particiones distintas.")
            grupos[grupo] = split
        imagen = carpeta/"images"/nombre
        digest = hashlib.sha256(imagen.read_bytes()).hexdigest()
        if digest in contenidos and contenidos[digest] != split:
            raise ValueError(f"La imagen {nombre} está duplicada entre particiones.")
        contenidos[digest] = split
        with Image.open(imagen) as im:
            ancho,alto = im.size
        etiquetas = ruta_anotacion(carpeta, nombre)
        lineas, resumen = etiquetas_anotacion(etiquetas, ancho, alto)
        detalle = dict(resumen, anotacion=str(etiquetas.relative_to(carpeta)),
                       sha256_anotacion=hashlib.sha256(etiquetas.read_bytes()).hexdigest())
        listos.append((fila,imagen,lineas,digest,detalle))
    if {r[0]["split"].strip() for r in listos} != {"train","val","test"}:
        raise ValueError("Se necesitan imágenes revisadas en train, val y test.")
    if not any(lineas for fila,_,lineas,_,_ in listos if fila["split"].strip()=="train"):
        raise ValueError("El entrenamiento necesita al menos una instancia anotada.")
    salida = carpeta / f"dataset_{datetime.now():%Y%m%d_%H%M%S_%f}"
    for split in ("train","val","test"):
        (salida/"images"/split).mkdir(parents=True)
        (salida/"labels"/split).mkdir(parents=True)
    for fila,imagen,lineas,_,_ in listos:
        split = fila["split"].strip()
        shutil.copy2(imagen,salida/"images"/split/imagen.name)
        (salida/"labels"/split/f"{imagen.stem}.txt").write_text("\n".join(lineas)+("\n" if lineas else ""))
    # Sin path absoluto: la carpeta se puede copiar a Windows o Linux con CUDA.
    yaml = salida/"miotubos.yaml"
    hay_tejido = any(l.startswith("1 ") for _,_,lineas,_,_ in listos for l in lineas)
    yaml.write_text("train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: miotubo\n"
                    + ("  1: tejido\n" if hay_tejido else ""))
    protocolo = {
        "anotaciones_completas":True, "criterio_borde":"contar todos los visibles y marcar los del borde",
        "criterio_instancia":"Cada polígono miotubo cuenta como un individuo, incluidas sus ramificaciones.",
        "huecos":"Fondo dentro de una única instancia; recorrido de contornos con puentes de ida y vuelta.",
        "tipo_particion":"imagen_provisional" if particion_por_imagen else "grupo_biologico",
        "particion_por_grupo_biologico":not particion_por_imagen,
        "independencia_biologica":"no_verificada" if particion_por_imagen else "declarada_en_revision.csv",
        "imagenes":[dict(fila,sha256=digest,**detalle) for fila,_,_,digest,detalle in listos],
    }
    if particion_por_imagen:
        protocolo["advertencia"] = (
            "Piloto dividido por imagen; sin metadatos de cultivo, placa o experimento. "
            "Las métricas no certifican generalización a muestras biológicas independientes.")
        print(protocolo["advertencia"], flush=True)
    # Guardar la división exacta y, si existe, el procedimiento que la generó.
    for split in ("train", "val", "test"):
        nombres = [fila["imagen"] for fila,_,_,_,_ in listos if fila["split"].strip()==split]
        (salida/f"{split}.txt").write_text("\n".join(nombres)+"\n", encoding="utf-8")
    plan = carpeta/"particion.json"
    if plan.is_file():
        shutil.copy2(plan, salida/"particion.json")
    (salida/"protocolo.json").write_text(json.dumps(protocolo,indent=2,ensure_ascii=False),encoding="utf-8")
    return yaml
