"""Lee instancias LabelMe y conserva sus huecos al exportar etiquetas YOLO."""

import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon


def ruta_anotacion(carpeta, nombre):
    """LabelMe puede guardar junto a la imagen; esos JSON son los revisados."""
    nombre_json = f"{Path(nombre).stem}.json"
    for subcarpeta in ("images", "labels"):
        ruta = carpeta / subcarpeta / nombre_json
        if ruta.is_file():
            return ruta
    raise ValueError(f"Falta la anotación LabelMe de {nombre}.")


def leer_instancias(ruta, ancho, alto):
    anotacion = json.loads(ruta.read_text(encoding="utf-8"))
    if (anotacion["imageWidth"], anotacion["imageHeight"]) != (ancho, alto):
        raise ValueError(f"Dimensiones incompatibles en {ruta.name}.")
    instancias, huecos = [], []
    for numero, forma in enumerate(anotacion["shapes"], 1):
        etiqueta = forma.get("label")
        if etiqueta not in {"miotubo", "tejido", "hueco"} or forma.get("shape_type") != "polygon":
            raise ValueError(f"Forma {numero} en {ruta.name}: usa polígonos miotubo, tejido o hueco.")
        if forma.get("group_id") is not None:
            raise ValueError(f"Forma {numero} en {ruta.name}: conserva group_id vacío.")
        coords = np.asarray(forma["points"], dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3 or not np.isfinite(coords).all():
            raise ValueError(f"Coordenadas inválidas en {ruta.name}, forma {numero}.")
        if (coords < 0).any() or (coords > [ancho, alto]).any():
            raise ValueError(f"Polígono fuera de {ruta.name}, forma {numero}.")
        poligono = Polygon(coords)
        if not poligono.is_valid or poligono.area <= 0:
            raise ValueError(f"Polígono vacío o con cruces en {ruta.name}, forma {numero}.")
        # tejido: capa de células sin individuos distinguibles; se segmenta pero no se cuenta.
        datos = {"forma": numero, "puntos": coords, "geometria": poligono, "huecos": [],
                 "clase": 1 if etiqueta == "tejido" else 0}
        (huecos if etiqueta == "hueco" else instancias).append(datos)
    for hueco in huecos:
        padres = [i for i in instancias if i["geometria"].covers(hueco["geometria"])]
        if len(padres) != 1:
            raise ValueError(
                f"Hueco {hueco['forma']} en {ruta.name}: debe quedar dentro de exactamente un miotubo o tejido "
                f"(se encontraron {len(padres)}).")
        padres[0]["huecos"].append(hueco["puntos"])
    return instancias


def rasterizar_instancia(instancia, ancho, alto):
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    cv2.fillPoly(mascara, [np.rint(instancia["puntos"]).astype(np.int32)], 1)
    for puntos in instancia["huecos"]:
        cv2.fillPoly(mascara, [np.rint(puntos).astype(np.int32)], 0)
    if not mascara.any():
        raise ValueError(f"La forma {instancia['forma']} queda vacía al descontar los huecos.")
    return mascara


def _vertices_cercanos(a, b):
    # Limitar memoria incluso con contornos de miles de puntos.
    mejor = (float("inf"), 0, 0)
    for inicio in range(0, len(a), 128):
        distancias = ((a[inicio:inicio+128, None, :].astype(float) - b[None, :, :])**2).sum(2)
        i, j = np.unravel_index(distancias.argmin(), distancias.shape)
        mejor = min(mejor, (float(distancias[i, j]), inicio + int(i), int(j)))
    return mejor


def segmento_con_huecos(mascara):
    """Un recorrido con puentes de ida y vuelta conserva huecos con cv2.fillPoly.

    YOLO guarda una fila por instancia, sin anillos interiores explícitos. Los
    puentes recorren dos veces la misma arista; no convierten huecos en objetos.
    Se verifica la rasterización antes de aceptar el TXT. El remuestreo y resize
    del cargador de entrenamiento pueden variar píxeles del borde.
    """
    contornos, jerarquia = cv2.findContours(mascara, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if jerarquia is None or sum(jerarquia[0, :, 3] == -1) != 1:
        raise ValueError("Los huecos desconectan la instancia; revisa su contorno y sus huecos.")
    exterior = int(np.flatnonzero(jerarquia[0, :, 3] == -1)[0])
    recorrido = contornos[exterior][:, 0, :]
    pendientes = [c[:, 0, :] for i, c in enumerate(contornos) if i != exterior]
    while pendientes:
        opciones = [(*_vertices_cercanos(recorrido, c), n) for n, c in enumerate(pendientes)]
        _, i, j, n = min(opciones)
        anillo = pendientes.pop(n)
        recorrido = np.concatenate((recorrido[:i+1], anillo[j:], anillo[:j+1],
                                    recorrido[i:i+1], recorrido[i+1:]))
    restaurada = np.zeros_like(mascara)
    cv2.fillPoly(restaurada, [recorrido], 1)
    if not np.array_equal(restaurada, mascara):
        raise ValueError("No se pudieron conservar los huecos en una sola instancia YOLO.")
    return recorrido


def etiquetas_anotacion(ruta, ancho, alto):
    instancias = leer_instancias(ruta, ancho, alto)
    lineas = []
    for instancia in instancias:
        puntos = instancia["puntos"]
        if instancia["huecos"]:
            try:
                puntos = segmento_con_huecos(rasterizar_instancia(instancia, ancho, alto))
            except ValueError as error:
                raise ValueError(f"{ruta.name}, forma {instancia['forma']}: {error}") from error
        normalizadas = puntos / [ancho, alto]
        lineas.append(f"{instancia['clase']} " + " ".join(f"{v:.12g}" for v in normalizadas.flat))
    resumen = {"instancias": sum(i["clase"] == 0 for i in instancias),
               "huecos": sum(len(i["huecos"]) for i in instancias)}
    tejido = sum(i["clase"] == 1 for i in instancias)
    if tejido:
        resumen["tejido"] = tejido
    return lineas, resumen
