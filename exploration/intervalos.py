"""Intervalos de confianza del Dice en prueba, por bootstrap.

Uso:
    python -m exploration.intervalos

Calcula verdaderos positivos, falsos positivos y falsos negativos por imagen
de prueba (cuatro recortes fijos por imagen) para Otsu y las tres redes, con
el umbral ya elegido en validación. Después remuestrea las imágenes con
reemplazo 10,000 veces y recalcula el Dice cada vez. Guarda:

    docs/figuras_entrega4/intervalos.json
"""

import json

import cv2
import numpy as np
import torch

from common.config import RAIZ, RESULTADOS
from common.data import RECORTES_POR_IMAGEN, Miotubos, cargar_division, grupo
from models import MODELOS

REPETICIONES = 10_000
SEMILLA = 42


def conteos(pred, objetivo, region):
    return [int((pred & objetivo & region).sum()), int((pred & ~objetivo & region).sum()),
            int((~pred & objetivo & region).sum())]


def otsu(imagen):
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gris = cv2.GaussianBlur((imagen * 255).astype(np.uint8), (0, 0), 1)
    _, binaria = cv2.threshold(gris, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, nucleo)
    return cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, nucleo) == 1


def dice(c):
    tp, fp, fn = c.sum(axis=-2).T if c.ndim == 3 else c.sum(axis=0)
    return 2 * tp / (2 * tp + fp + fn)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombres = cargar_division()["test"]
    datos = Miotubos(nombres)
    redes = {}
    for nombre in MODELOS:
        punto = torch.load(RESULTADOS / nombre / f"best_{nombre}.pt", map_location="cpu", weights_only=True)
        modelo = MODELOS[nombre]().to(device).eval()
        modelo.load_state_dict(punto["pesos"])
        umbral = json.loads((RESULTADOS / nombre / "test_metrics.json").read_text())["umbral"]
        redes[nombre] = (modelo, umbral)

    por_imagen = {m: np.zeros((len(nombres), 3)) for m in ["otsu", *redes]}
    with torch.no_grad():
        for i in range(len(datos)):
            x, y, validos = datos[i]
            objetivo, region = y[0].numpy() == 1, validos[0].numpy() == 1
            imagen = i // RECORTES_POR_IMAGEN
            por_imagen["otsu"][imagen] += conteos(otsu(x[0].numpy()), objetivo, region)
            for nombre, (modelo, umbral) in redes.items():
                prob = torch.sigmoid(modelo(x[None].to(device)))[0, 0].cpu().numpy()
                por_imagen[nombre][imagen] += conteos(prob >= umbral, objetivo, region)

    rng = np.random.default_rng(SEMILLA)
    grupos = sorted({grupo(n) for n in nombres})
    de_grupo = [[i for i, n in enumerate(nombres) if grupo(n) == g] for g in grupos]
    salida = {"imagenes": len(nombres), "grupos": len(grupos), "repeticiones": REPETICIONES}
    for unidad in ("imagen", "grupo"):
        if unidad == "imagen":
            muestras = [rng.integers(0, len(nombres), len(nombres)) for _ in range(REPETICIONES)]
        else:
            muestras = [np.concatenate([de_grupo[g] for g in rng.integers(0, len(grupos), len(grupos))])
                        for _ in range(REPETICIONES)]
        valores = {m: np.array([dice(c[idx]) for idx in muestras]) for m, c in por_imagen.items()}
        bloque = {}
        for m, v in valores.items():
            bloque[m] = {"dice": round(float(dice(por_imagen[m])), 3),
                         "ic95": [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]}
        for a, b in [("unet_residual", "otsu"), ("unet_residual", "unet"), ("unet_residual", "encoder_decoder"),
                     ("encoder_decoder", "unet"), ("encoder_decoder", "otsu"), ("unet", "otsu")]:
            d = valores[a] - valores[b]
            bloque[f"{a} - {b}"] = {
                "diferencia": round(float(dice(por_imagen[a]) - dice(por_imagen[b])), 3),
                "ic95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)],
                "fraccion_positiva": round(float((d > 0).mean()), 3),
            }
        salida[f"por_{unidad}"] = bloque
    destino = RAIZ / "docs" / "figuras_entrega4" / "intervalos.json"
    destino.write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
