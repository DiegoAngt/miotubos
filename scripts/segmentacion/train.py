"""Entrena uno de los modelos y guarda todo en results/<modelo>/.

Uso:
    python -m scripts.segmentacion.train encoder_decoder
    python -m scripts.segmentacion.train unet
    python -m scripts.segmentacion.train unet_residual

Con GPU NVIDIA:
    python -m scripts.segmentacion.train unet --epochs 60 --batch 16 --workers 8

Usa train y val de annotations/particion_vt/. El conjunto de prueba no se
toca aquí: se mide después con scripts.segmentacion.evaluate.
"""

import argparse
import random

import numpy as np
import torch

from common.config import BATCH, EPOCAS, RESULTADOS, SEMILLA
from common.data import cargar_division
from common.training import entrenar
from models import MODELOS

parser = argparse.ArgumentParser(description="Entrena un modelo de miotubos.")
parser.add_argument("modelo", choices=MODELOS, help="modelo a entrenar")
parser.add_argument("--epochs", type=int, default=EPOCAS)
parser.add_argument("--batch", type=int, default=BATCH)
parser.add_argument("--workers", type=int, default=0, help="procesos que leen imágenes")
args = parser.parse_args()
nombre = args.modelo

salida = RESULTADOS / nombre
salida.mkdir(parents=True, exist_ok=True)

random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
if device.type != "cuda":
    torch.set_num_threads(2)
print("Modelo:", nombre)
print("Dispositivo:", device)

partes = cargar_division()
print("Entrenamiento:", len(partes["train"]), "| Validación:", len(partes["val"]))
modelo = MODELOS[nombre]().to(device)
entrenar(modelo, nombre, partes["train"], partes["val"], salida, device,
         epocas=args.epochs, batch=args.batch, workers=args.workers)
