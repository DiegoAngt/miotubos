# Resumen: revisión de 20 imágenes y preparación del nuevo entrenamiento YOLO

**Fecha:** 2 de diciembre de 2026.

Este resumen abarca la conversación desde la corrección manual de las 20 imágenes en LabelMe hasta el push al repositorio y las instrucciones para entrenar en una GPU NVIDIA.

## 1. Objetivo de la revisión

El objetivo es **separar y contar los miotubos**, usando YOLO11n-seg para segmentación por instancia. Las anotaciones anteriores eran parciales y algunas representaban solamente fragmentos de las estructuras visibles. Por eso se preparó un lote pequeño para corregir sus etiquetas antes de volver a entrenar.

Se aclaró que **las 20 imágenes preparadas pertenecen a `vt`, no al subset de 10 GB**. El subset se utilizará posteriormente para realizar predicciones. Tener imágenes sin anotaciones no equivale a disponer de nuevos ejemplos supervisados para entrenar.

Las imágenes del lote local quedaron en `data/revision_instancias_20/images/`.

## 2. Qué se hizo en LabelMe

Se explicó que dibujar un polígono consiste en colocar puntos alrededor del contorno de una estructura. Cada punto tiene coordenadas `(x, y)`. El color que muestra LabelMe sirve para visualizar la selección; no modifica ni pinta la imagen original.

El flujo acordado fue:

1. Abrir la imagen en LabelMe.
2. Corregir las anotaciones existentes o dibujar los contornos que faltaban.
3. Usar la etiqueta `miotubo` para cada instancia.
4. Guardar las anotaciones como archivos `.json` con el mismo nombre base que la imagen.

LabelMe guardó los nuevos JSON automáticamente junto a las imágenes, dentro de `images/`. Las copias iniciales de `labels/` conservaron las anotaciones antiguas. Se adaptó el programa para reconocer los JSON nuevos de `images/` y darles prioridad cuando existen.

Después, el exportador convierte esas anotaciones al TXT de segmentación que necesita YOLO: clase `0` y coordenadas normalizadas entre 0 y 1.

## 3. Criterio acordado para miotubos y huecos

Se revisaron polígonos grandes que cubrían estructuras conectadas y ramificadas. El usuario confirmó que los había dibujado de esa manera porque quería contar la estructura conectada como una sola instancia.

Para este piloto se adoptó el siguiente criterio de anotación:

- **Un polígono exterior `miotubo` representa una instancia**, incluidas sus ramificaciones.
- Un polígono `hueco` representa fondo dentro de esa instancia.
- Los huecos se descuentan de la máscara y no aumentan el conteo.
- Se mantiene el criterio de contar los miotubos visibles cortados por el borde de la imagen y señalarlos aparte en las predicciones.

Esta es la convención acordada para el lote. La conexión visual, por sí sola, no demuestra la identidad biológica de una estructura.

## 4. Resultado de la revisión y cambios en el programa

La revisión encontró:

| Elemento | Cantidad |
| --- | ---: |
| Imágenes revisadas | 20 |
| Polígonos etiquetados como `miotubo` | 57 |
| Polígonos etiquetados como `hueco` | 30 |

Las anotaciones tenían coordenadas válidas, estaban dentro de sus imágenes y sus polígonos no se cruzaban consigo mismos. Los 30 huecos estaban contenidos dentro de un miotubo identificable.

Se implementaron estos cambios:

- Lectura de las etiquetas `miotubo` y `hueco`.
- Asignación de cada hueco a un único miotubo que lo contiene.
- Descuento de los huecos de la máscara, manteniendo una sola instancia exterior.
- Rechazo de huecos sin un padre claro, máscaras vacías y conversiones que no conservan correctamente la máscara.
- Reconocimiento de los JSON guardados por LabelMe junto a las imágenes.
- Un comando `check` para verificar las anotaciones sin entrenar.

El TXT de YOLO no contiene un campo explícito para anillos interiores. Por ello, la conversión utiliza un recorrido de contornos con puentes de ida y vuelta, conservando una sola fila por instancia. Antes de aceptarlo, se comprueba que el recorrido reconstruya la máscara rasterizada. El remuestreo durante la carga puede variar píxeles del borde.

También se verificó el lote con el cargador real de Ultralytics: **se conservaron las 57 instancias y los puntos interiores comprobados de los 30 huecos permanecieron como fondo**. Estos números describen las anotaciones, no la precisión de un modelo reentrenado.

## 5. Registro de imágenes terminadas y división del lote

Por indicación del usuario, se marcaron las 20 imágenes con `anotaciones_completas=si` en `revision.csv`.

Inicialmente se investigó si los códigos `A1`, `A2`, `A3`, `B2` y los nombres `cell3`, `cell21` y `cell33` identificaban cultivos o experimentos. Esos textos ya estaban en los nombres originales de los PNG; no eran etiquetas de los polígonos.

Se revisó el documento del proyecto, `MyotubesAug_2026.pdf`. Su sección 4.3, página 3, propone una división inicial 70/15/15 y advierte sobre mantener juntas las imágenes de la misma placa, pozo, día experimental o muestra biológica. **El documento no explica el significado de esos códigos de archivo.**

Como no se dispone de una correspondencia verificada con el origen biológico, se preparó una **división provisional por imagen**, sin interpretar los nombres como grupos:

| Partición | Imágenes | Instancias anotadas | Huecos |
| --- | ---: | ---: | ---: |
| Entrenamiento (`train`) | 14 | 34 | 23 |
| Validación (`val`) | 3 | 10 | 3 |
| Prueba (`test`) | 3 | 13 | 4 |
| **Total** | **20** | **57** | **30** |

Se fijó la **semilla 42**. El procedimiento consiste en ordenar los nombres, barajarlos con esa semilla y asignar los primeros 14 a entrenamiento, los siguientes 3 a validación y los últimos 3 a prueba.

La selección quedó guardada en `revision.csv` y `particion.json`. El campo de grupo biológico permanece vacío. El modo `--split-by-image` permite ejecutar este piloto y registra expresamente que **la independencia biológica no está verificada**. Sus métricas no deben presentarse como demostración de generalización entre cultivos independientes.

## 6. Qué se subió al repositorio

Se hizo push a la rama **`main`** con el commit:

[`14557ff3707c5034213dec0b6bbb8f0c5af05201`](https://github.com/DiegoAngt/miotubos/commit/14557ff3707c5034213dec0b6bbb8f0c5af05201)

El commit incluye:

- El soporte de huecos como fondo y la exportación para YOLO.
- Los 20 JSON corregidos en `annotations/yolo_revision_20/labels/`.
- El CSV de revisión y la división provisional 14/3/3.
- Un manifiesto con hashes para comprobar las imágenes y anotaciones.
- Los comandos `restore` y `check`.
- Las instrucciones de entrenamiento NVIDIA en el README.

La carpeta `data/` está excluida de Git. Para que el compañero pueda reconstruir el lote después del pull, se compartieron las anotaciones en `annotations/` y se añadió `restore`, que utiliza sus imágenes originales de `vt/images/`. No hace falta descargar el ZIP local para seguir este flujo.

Se verificó la restauración a partir de los archivos exactos del commit. **Pasaron las 25 pruebas automatizadas**, y el lote reconstruido pudo exportarse para entrenamiento.

## 7. Instrucciones para el compañero en NVIDIA

Debe tener el repositorio actualizado, las imágenes originales en `vt/images/` y un entorno de Python con PyTorch/torchvision y CUDA adecuados para su GPU.

Desde la raíz del repositorio, en `main` y con su entorno activado:

```bash
git pull
python -m pip install -r requirements-yolo.txt
python review_yolo.py restore annotations/yolo_revision_20 --images vt/images --output data/revision_instancias_20_compartida
python review_yolo.py check data/revision_instancias_20_compartida
python train_yolo.py yolo --review-dir data/revision_instancias_20_compartida --split-by-image --epochs 50 --device 0 --batch 4 --workers 4 --cache ram --imgsz 1024 --patience 10
```

El último comando realiza el nuevo entrenamiento con:

- YOLO11n-seg y los pesos iniciales de COCO incluidos en el repositorio.
- Imágenes completas con tamaño de entrada 1024.
- Hasta 50 épocas y parada temprana con paciencia 10.
- GPU NVIDIA `0`, lote de 4 y caché en RAM.
- Validación para seleccionar los mejores pesos; el conjunto de prueba se mantiene fuera de ese ajuste.

Se eligieron campos completos porque el recorte nativo puede descartar partes de las redes grandes según el área visible de su caja.

Si falta memoria de GPU, reducir `--batch` a `2` o `1`. En Windows, si falla la carga paralela, usar `--workers 0`. Si el lote ya fue restaurado, omitir `restore` y continuar con `check`; el comando no sobrescribe carpetas existentes.

Los resultados se guardarán en una nueva corrida bajo `results/yolo/`, incluidos los mejores pesos en `weights/best.pt`.

## 8. Estado al terminar la conversación

**Completado:** anotación manual, soporte de huecos, registro de las 20 imágenes terminadas, división provisional, exportación del dataset, pruebas, instrucciones y push a `main`.

**Pendiente:** ejecutar el nuevo entrenamiento en el equipo NVIDIA y revisar sus resultados. La sesión local estaba en una Mac sin CUDA; el nuevo entrenamiento no se ejecutó durante esta conversación.

Al predecir después del entrenamiento, se deben indicar explícitamente los pesos nuevos con `--weights`, porque el valor por defecto del script apunta a una corrida anterior. También habrá que revisar el filtro `--max-area`, cuyo valor predeterminado de 0.25 puede descartar máscaras grandes legítimas.

Los cambios de etiquetas preparan al modelo para aprender el nuevo criterio al reentrenarlo; no modifican automáticamente los pesos ya entrenados ni demuestran todavía una mejora del conteo. Después habrá que evaluar el nuevo modelo y utilizarlo para predecir el subset de 10 GB.

## Referencias del repositorio

- [README e instrucciones NVIDIA del commit compartido](https://github.com/DiegoAngt/miotubos/blob/14557ff3707c5034213dec0b6bbb8f0c5af05201/README.md).
- [Anotaciones revisadas y particiones compartidas](https://github.com/DiegoAngt/miotubos/tree/14557ff3707c5034213dec0b6bbb8f0c5af05201/annotations/yolo_revision_20).
- [Documento del proyecto](pdf/MyotubesAug_2026.pdf), sección 4.3, página 3.
