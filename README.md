# Segmentación de miotubos

Tres modelos entrenados con las mismas imágenes de `vt/`, la misma partición
train/val/test y la misma pérdida, para poder compararlos directamente.

| Nombre            | Arquitectura                               | Código                       | Resultados                   |
|-------------------|--------------------------------------------|------------------------------|------------------------------|
| `encoder_decoder` | Encoder-decoder sin conexiones de salto    | `models/encoder_decoder.py` | `results/encoder_decoder/`|
| `unet`            | U-Net simple (con conexiones de salto)     | `models/unet.py`            | `results/unet/`           |
| `unet_residual`   | U-Net con bloques residuales y GroupNorm   | `models/unet_residual.py`   | `results/unet_residual/`  |

## Cómo se corre

Instala PyTorch según tu equipo y después `python -m pip install -r requirements.txt`.
Todos los scripts se ejecutan como módulo desde la raíz del repositorio:

```bash
python -m scripts.segmentacion.split                    # crea la partición (ya está en git)
python -m scripts.segmentacion.train unet_residual      # entrena con train, elige pesos con val
python -m scripts.segmentacion.evaluate                 # mide una vez en prueba
```

Con GPU NVIDIA: `python -m scripts.segmentacion.train unet --epochs 80 --batch 8 --workers 8`.

El nombre del modelo es el mismo en el comando, en el archivo de `models/` y
en la carpeta de `results/`.

## Partición

`annotations/particion_vt/` tiene `train.txt`, `val.txt` y `test.txt` (70/15/15,
semilla 42) y `excluded.csv` con las imágenes descartadas y su motivo. Todos los
modelos, incluido YOLO, leen esas listas.

La partición es por grupos: las imágenes que comparten el segundo código del
nombre (`4bbba11f-...` en `ec2161d7-4bbba11f-..._B2_02_04_Best.png`, o `cell3` en
`499a7cf6-cell3.png`) quedan en la misma parte. No está confirmado qué identifica
ese código; es un supuesto. Agrupar así también mantiene juntas las 19 imágenes
de `vt` que son copias exactas de otra con distinto nombre. Por los tamaños de
los grupos, la proporción real es 164/42/37 imágenes.

## Estructura

```
scripts/           puntos de entrada; cada uno se corre con python -m
  segmentacion/
    split.py           crea la partición train/val/test
    train.py           entrena encoder_decoder, unet o unet_residual
    evaluate.py        umbral con validación y métricas en prueba, con línea base de Otsu con morfología
    predict_subset.py  predicción por recortes con la U-Net entrenada
    count_cnn.py       conteo por regiones conectadas con las tres redes
  yolo/
    train_yolo.py      entrena yolo y yolo_recortes
    predict_yolo.py    instancias y conteo por imagen con recortes superpuestos
    review_yolo.py     preparación y exportación de anotaciones revisadas
    evaluate_yolo_counts.py  comparación contra conteos manuales
  summarize_counts.py  resumen de cualquier conteos.csv
models/            una arquitectura por archivo (blocks.py tiene las piezas comunes)
common/            lo que es igual para todos los modelos
  config.py          rutas, semilla, tamaño de recorte, épocas
  data.py            revisión de etiquetas, partición, recortes
  training.py        pérdida, métricas y ciclo de entrenamiento
  counts.py          resumen de conteos
  yolo/              todo lo específico de YOLO
    data.py            preparación de imágenes completas y recortes
    training.py        entrenamiento y validación
    annotations.py     lectura de polígonos, huecos y exportación a TXT
    counting.py        recortes superpuestos, fusión de máscaras y exportación
    prediction.py      conteo sobre una carpeta de imágenes, con reanudación
    review.py          lotes de anotaciones revisadas
    evaluation.py      error de conteo contra conteos manuales
    device.py          selección de CUDA, MPS o CPU
exploration/       scripts sueltos: explore.py (ver una imagen) y baseline.py (Otsu)
tests/             pruebas: python -m unittest discover -s tests
results/           una carpeta por modelo
  _old/              corridas exploratorias con la partición anterior (no se sube a git)
annotations/       partición de vt y anotaciones revisadas, compartidas en Git
data/              datasets YOLO generados (no se sube a git)
vt/                datos originales (no se sube a git)
subset_10GB/       imágenes para predicción (no se sube a git)
```

Cada carpeta de resultados de los tres modelos contiene `history.csv`,
`diagnostics.csv`, `best_<modelo>.pt`, `last_<modelo>.pt`, `test_metrics.json`,
`test_examples.jpg` y `curves.png`. `results/test_metrics.csv` reúne los tres modelos y la línea base.

Las métricas de prueba son por píxel, en cuatro recortes fijos por imagen
centrados en anotaciones. Como las anotaciones de `vt` son parciales, un miotubo
real sin anotar cuenta como falso positivo y la precisión queda subestimada.

`results/unet_old/` es una corrida de la U-Net con una versión
previa del script; solo conserva los pesos y la división.

## YOLO11n-seg

Dos pruebas de segmentación de instancias usan las listas `train.txt` y
`val.txt` de `annotations/particion_vt/`: `yolo` usa imágenes completas a 640 y
`yolo_recortes` usa cuatro recortes nativos de 512 por imagen de entrenamiento
y uno fijo por imagen de validación, centrados en anotaciones, más cuatro
recortes de fondo (sin píxeles anotados) por imagen de entrenamiento y uno por
imagen de validación. Sin los de fondo, el modelo nunca ve un campo vacío y
marca recortes enteros como miotubo al predecir. Las imágenes fuente no se mezclan entre
entrenamiento y validación.

```bash
python -m pip install ultralytics shapely
python -m scripts.yolo.train_yolo yolo --epochs 10
python -m scripts.yolo.train_yolo yolo_recortes --epochs 10
```

En una GPU NVIDIA conviene un lote grande y más épocas; con parada temprana
tarda unos minutos:

```bash
python -m scripts.yolo.train_yolo yolo_recortes --epochs 150 --device 0 --batch 32 --workers 8 --cache ram --patience 40
```

Se puede añadir `--device cpu`, `--device mps`, `--device 0` (NVIDIA) o `--solo-preparar`.
Los datasets se generan en `data/yolo/` y `data/yolo_recortes/`, con una carpeta
por ejecución. Los pesos iniciales están en `models/weights/yolo11n-seg.pt`.
Las corridas, pesos entrenados, gráficas y métricas se guardan en
`results/yolo/` y `results/yolo_recortes/`.

Las anotaciones son parciales: el fondo sin marcar se trata como negativo
provisional. El mAP de máscaras de YOLO no equivale al Dice de U-Net; tampoco
se comparan directamente los mAP de imágenes completas y recortes.

## Predicción con U-Net

```bash
python -m scripts.segmentacion.predict_subset
```

Usa `models/unet.py` y los pesos `results/unet/best_unet.pt`. Procesa las primeras
cinco imágenes PNG de `subset_10GB/` mediante ventanas de 256 con paso 128 y
promedia las probabilidades en las zonas superpuestas. Guarda máscaras, mapas
de probabilidad y superposiciones en `results/predictions_subset/`, conservando
las subcarpetas de origen.

## Separar y contar miotubos con YOLO

El criterio es contar todos los miotubos visibles, incluidos los cortados por el
borde de la imagen. Cada instancia que toca el borde queda marcada por separado.
Los conteos de los pesos actuales son provisionales: no hay todavía una evaluación
contra anotaciones completas ni contra conteos manuales.

### Preparar NVIDIA

Instala primero PyTorch y torchvision con CUDA siguiendo el
[selector oficial de PyTorch](https://pytorch.org/get-started/locally/), de acuerdo
con el sistema operativo y el controlador del equipo. Después:

```bash
python -m pip install -r requirements-yolo.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

`--device 0` exige que la primera GPU CUDA esté disponible; un error de CUDA no
se convierte silenciosamente en una ejecución en CPU. Sin especificar dispositivo,
se elige CUDA, MPS o CPU, en ese orden. El tamaño de lote depende de la VRAM de la
tarjeta; `--batch 8` es un punto de partida ajustable, no un requisito de memoria
garantizado. Si falta VRAM, reduce el lote y reanuda la carpeta de salida.

`vt/`, `subset_10GB/` y `data/` son locales y no viajan con Git. Copia al equipo
NVIDIA el subset para predecir y el lote revisado para entrenar. Los pesos existentes
sí están en el repositorio. El dataset compilado no contiene rutas absolutas de Mac.

### Continuar en NVIDIA después del pull

Las **20 anotaciones terminadas** están en `annotations/yolo_revision_20/`, junto
con `revision.csv`, la partición reproducible y los hashes de las imágenes. Son
57 instancias `miotubo` y 30 polígonos `hueco` que se descuentan como fondo.
La división es provisional por imagen: 14 train, 3 val y 3 test, semilla 42.
No se conocen los grupos biológicos de origen.

Se necesita la carpeta original `vt/images/` y PyTorch/torchvision con CUDA
instalados en el equipo NVIDIA. Desde la raíz del repositorio:

```bash
git pull
python -m pip install -r requirements-yolo.txt
python -m scripts.yolo.review_yolo restore annotations/yolo_revision_20 --images vt/images --output data/revision_instancias_20_compartida
python -m scripts.yolo.review_yolo check data/revision_instancias_20_compartida
python -m scripts.yolo.train_yolo yolo --review-dir data/revision_instancias_20_compartida --split-by-image --epochs 50 --device 0 --batch 4 --workers 4 --cache ram --imgsz 1024 --patience 10
```

`restore` copia las 20 imágenes originales y las etiquetas corregidas a un lote
local, verifica sus hashes y conserva los originales. No sobrescribe un destino
existente: si ya lo restauraste, continúa con `check` o elige otro `--output`.
Para otra ubicación del dataset, cambia `--images`. Si falta VRAM, reduce `--batch`
a 2 o 1; en Windows puedes usar `--workers 0` si falla la carga paralela.

Los mejores pesos y métricas quedan en una corrida nueva bajo `results/yolo/`.
Al predecir, pasa ese `weights/best.pt` con `--weights`, porque el valor por
defecto de `predict_yolo.py` todavía apunta a una corrida anterior. Para evaluar
redes grandes revisa también `--max-area`: el filtro predeterminado descarta
máscaras mayores al 25 % del recorte y puede omitir estructuras legítimas.

### Revisar las instancias antes del nuevo entrenamiento

```bash
python -m scripts.yolo.review_yolo prepare --limit 20 --output data/revision_instancias_20
```

Esto copia 20 imágenes de `vt`, sus polígonos en JSON compatible con LabelMe,
vistas de las anotaciones y `revision.csv`. Las anotaciones originales no se
modifican. El lote inicial combina imágenes de las particiones actuales; esas
particiones todavía no garantizan independencia biológica.

1. Corrige los polígonos de `labels/` con un editor compatible con LabelMe. Cada
   polígono con etiqueta `miotubo` debe representar un individuo. Completa todos
   los miotubos visibles; conserva `group_id` vacío. Cada polígono exterior cuenta
   como un individuo, incluidas sus ramificaciones. Este es el criterio de anotación
   acordado para el lote; la conexión visual por sí sola no certifica identidad biológica.
   Puedes marcar fondo interior con polígonos `hueco`, contenidos completamente
   dentro de un único `miotubo`. Los huecos se descuentan de su máscara y no crean
   una segunda clase ni individuos adicionales. Un hueco fuera de las instancias
   o con más de un posible padre se rechaza.
2. En `revision.csv`, asigna el grupo biológico real y las particiones `train`,
   `val` y `test`. Un grupo no puede aparecer en más de una partición. Reserva los
   grupos de prueba antes de entrenar y mantén esas imágenes fuera de los ajustes.
3. Marca `anotaciones_completas=si` únicamente después de corregir cada imagen.
   Se admiten imágenes realmente vacías si fueron revisadas. El exportador excluye
   las pendientes y rechaza grupos compartidos, duplicados entre particiones y
   polígonos inválidos. Un lote de 20 es un piloto de revisión, no una garantía
   de que haya suficientes ejemplos para un modelo confiable.

```bash
python -m scripts.yolo.review_yolo check data/revision_instancias_20
python -m scripts.yolo.review_yolo build data/revision_instancias_20
python -m scripts.yolo.train_yolo yolo --review-dir data/revision_instancias_20 --epochs 50 --device 0 --batch 4 --workers 4 --cache ram --imgsz 1024 --patience 10
```

Si no existe correspondencia con cultivos, placas o experimentos, se puede
preparar un piloto provisional por imagen con `--split-by-image`. Ese modo deja
`grupo_biologico` vacío y registra explícitamente que la independencia biológica
no está verificada; los nombres de PNG no se interpretan como grupos. Los grupos
conocidos y las imágenes duplicadas siguen sin poder cruzar particiones.

El lote revisado de 20 imágenes tiene una división provisional fija de 14 para
entrenamiento, 3 para validación y 3 para prueba (70/15/15, semilla 42). Su selección
se guarda en `data/revision_instancias_20/particion.json` y en `revision.csv`. No
permite afirmar generalización a cultivos independientes. Para este piloto:

```bash
python -m scripts.yolo.train_yolo yolo --review-dir data/revision_instancias_20 --split-by-image --solo-preparar
python -m scripts.yolo.train_yolo yolo --review-dir data/revision_instancias_20 --split-by-image --epochs 50 --device 0 --batch 4 --workers 4 --cache ram --imgsz 1024 --patience 10
```

El ejemplo parte de los pesos iniciales de COCO (`models/weights/yolo11n-seg.pt`).
No reutilices pesos de las corridas anteriores para medir la nueva partición:
algunas imágenes ahora reservadas pudieron formar parte de esos entrenamientos.
Cada exportación conserva las listas `train.txt`, `val.txt` y `test.txt`.

Si LabelMe guarda los JSON junto a las imágenes en `images/`, el verificador y el
exportador priorizan esos archivos sobre las copias iniciales de `labels/`. Evita
mantener dos versiones editadas: continúa corrigiendo los JSON de `images/` cuando
ya existan allí. El protocolo exportado registra la ruta y el hash de cada JSON
utilizado. `check` valida las anotaciones sin modificar `revision.csv` ni entrenar.

El TXT de segmentación YOLO no tiene un campo para anillos interiores. Para
instancias con huecos se rasteriza el exterior, se restan los huecos y se recorren
los contornos mediante puentes de ida y vuelta, manteniendo una sola fila por
instancia de clase `0: miotubo`. Antes de exportar se comprueba que ese recorrido
reconstruya exactamente la máscara rasterizada. El remuestreo y cambio de tamaño
de Ultralytics pueden variar píxeles del borde, como en cualquier polígono.
Esta codificación se verifica con el cargador de Ultralytics fijado en
`requirements-yolo.txt`; otros conversores que reparen polígonos pueden rellenar
los huecos. Conserva los JSON originales. Se rechazan huecos que dejan la máscara
vacía o desconectan una instancia en varias componentes.

El entrenamiento vuelve a compilar las anotaciones revisadas en una nueva carpeta
y el ejemplo procesa campos completos a 1024. Mantiene las imágenes fuente
separadas por grupo. AMP se activa por defecto en CUDA y puede desactivarse con
`--no-amp`. Los pesos iniciales se pueden elegir con `--weights`; se trata de una
nueva corrida, no de restaurar el optimizador de una corrida anterior. `test`
queda reservado: el script selecciona los mejores pesos con `val` y no consulta
automáticamente el conjunto de prueba.

Opcionalmente se puede usar `--imgsz 512 --train-tile 512 --tile-overlap 0.5`.
El cargador nativo descarta un objeto en un recorte si conserva menos del 10 % del
área de su caja original: esto puede excluir las redes grandes de este lote. Para
esas anotaciones, comienza con campos completos. Al activar recortes, el mAP de
validación usa la combinación nativa de recortes de Ultralytics.
El conteo de `predict_yolo.py` usa la fusión de máscaras descrita abajo. Para medir
su error hay que evaluar este mismo flujo con conteos manuales, no deducirlo del mAP.

El comando anterior necesita la revisión humana. Si ejecutas el entrenamiento
original sin `--review-dir`, sigue usando las anotaciones parciales de `vt` y
sus resultados no certifican la precisión del conteo.

### Generar predicciones y revisar un piloto

Con los pesos actuales, o pasando los del nuevo entrenamiento mediante `--weights`:

```bash
python -m scripts.yolo.predict_yolo --device 0 --batch 8 --cache ram --limit 20 --output results/yolo_counts/revision_20
```

Elige una muestra reproducible con semilla 42. Procesa recortes nativos de 512 con
50 % de solapamiento. Tras trasladar las máscaras a la imagen completa, agrupa
duplicados de recortes distintos cuando la intersección cubre al menos el 50 %
de la máscara menor (`--merge-ios`). Cada grupo admite como máximo una predicción
por recorte para evitar colapsar dos instancias que ese recorte ya distinguió.
La fusión sigue siendo una heurística: puede unir miotubos distintos o dejar un
miotubo largo fragmentado. Hay que revisar los resultados, especialmente en cruces.

Las máscaras que cubren más del 25 % de un recorte se descartan (`--max-area`):
ante texturas que no vio al entrenar, el modelo puede marcar el recorte entero
como un miotubo. En los recortes de entrenamiento, el 99 % de los polígonos queda
por debajo de ese tamaño.

El umbral inicial `--conf 0.25` filtra candidatos de baja confianza. Bajar el umbral
produce más candidatos y puede aumentar falsos positivos; elígelo con la validación
revisada, sin ajustarlo con el conjunto de prueba. Un conteo de cero solo indica
que no quedaron predicciones con esos parámetros y pesos.

La salida incluye:

- `conteos.csv`: total por imagen, cuántos tocan el borde, cuántos son interiores,
  predicciones antes de fusionar, recortes saturados y duración.
- `imagenes/<nombre>/revision.jpg`: máscaras coloreadas con IDs. Un asterisco marca
  una instancia que toca el borde de la imagen completa, no un borde interno del recorte.
- `instancias.json`: geometrías y confianza de cada individuo predicho.
- `mascaras.npz`: máscaras binarias por instancia recortadas a sus cajas `bbox`.
  Preserva objetos superpuestos; se lee sin permitir pickle.
- `ids.png`: mapa de 16 bits para inspección. En un solapamiento muestra la instancia
  de mayor confianza; el JSON y el NPZ conservan las máscaras individuales completas.
- `conteo_manual.csv`: plantilla para anotar el total manual, los individuos del
  borde y `revisado=si`. Los campos manuales se dejan vacíos deliberadamente.
- `config.json`: pesos, hash, parámetros y selección exacta de imágenes para reproducir
  la corrida. La confianza y la fusión son parámetros distintos del modelo.

Los recortes se envían a la GPU por lotes; `--cache ram` mantiene las imágenes en la
RAM del equipo. Las 3,113 imágenes actuales ocupan aproximadamente **43.83 GiB** al
descomprimirse a tres canales de 8 bits, antes del modelo, recortes y demás procesos.
El tamaño de los PNG en disco no equivale al consumo de RAM. `--cache none` permite
leer una imagen cada vez si se prefiere ahorrar memoria.

```bash
python -m scripts.yolo.predict_yolo --limit 0 --estimate-memory
```

Después de revisar el piloto, el mismo flujo puede recorrer todo el subset:

```bash
python -m scripts.yolo.predict_yolo --device 0 --batch 8 --cache ram --limit 0 --output results/yolo_counts/subset_completo
```

Una ejecución interrumpida se continúa con los mismos parámetros y `--resume`:

```bash
python -m scripts.yolo.predict_yolo --device 0 --batch 4 --cache ram --limit 0 --output results/yolo_counts/subset_completo --resume
```

Se puede cambiar el lote o el dispositivo al reanudar; los pesos, imágenes y parámetros
de conteo deben coincidir. Los resultados completos se reutilizan y los incompletos
se conservan en otra carpeta antes de repetirlos. El CSV manual existente se conserva.

### Promedio sin ceros y comparación con las otras redes

```bash
python -m scripts.segmentacion.count_cnn
python -m scripts.summarize_counts results/yolo_counts/subset_completo results/cnn_counts/*
```

`summarize_counts.py` reporta aparte las imágenes sin miotubos y calcula el
promedio y la mediana solo sobre las imágenes con al menos uno; guarda
`resumen.json` en cada carpeta. `predict_yolo.py` escribe el mismo resumen al
terminar. Un cero indica que el modelo no detectó nada, no que el campo esté vacío.

`count_cnn.py` recorre el subset con `encoder_decoder`, `unet` y `unet_residual`
(mismos recortes y umbral que `predict_subset.py`) y cuenta las regiones
conectadas de cada máscara con al menos 578 px, el percentil 1 del área de los
polígonos anotados. Estas redes marcan píxeles, no individuos: miotubos que se
tocan cuentan como uno, y las células sueltas o el borde del pozo que la red
marque también cuentan. Guarda `results/cnn_counts/<modelo>/conteos.csv` y vistas
de revisión de las mismas 20 imágenes del piloto de YOLO.

### Medir el error del conteo

Revisa las imágenes originales y las vistas con IDs, completa `conteo_manual.csv`
y ejecuta:

```bash
python -m scripts.yolo.evaluate_yolo_counts results/yolo_counts/revision_20
python -m unittest discover -s tests -v
```

La evaluación calcula MAE, RMSE, sesgo y MAE del borde únicamente para imágenes
marcadas como revisadas. No utiliza anotaciones parciales como si fueran conteos
exhaustivos. Un error de conteo pequeño no demuestra una separación correcta:
omisiones y falsos positivos pueden compensarse, por lo que también hay que
inspeccionar la correspondencia de cada instancia.
