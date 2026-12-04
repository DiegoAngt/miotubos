# Pendientes para cerrar el reto de miotubos

3 de diciembre de 2026.

## Dónde estamos

| Tema | Estado |
| --- | --- |
| Segmentación (encoder-decoder, U-Net, U-Net residual) | Reentrenadas el 3 de diciembre con la partición nueva (80 épocas, lote 8) y medidas en prueba. Dice en prueba: Otsu 0.32, encoder-decoder 0.50, U-Net 0.49, U-Net residual 0.55. Tabla completa en `results/test_metrics.csv`. Falta pasarlo al reporte. |
| Partición de `vt` | Nueva, en `annotations/particion_vt/`: 164 train, 42 validación, 37 prueba (semilla 42), por grupos según el segundo código del nombre. Es un supuesto sin confirmar con el profesor. La vieja (80/20) tenía 3 imágenes de validación que eran copias exactas de imágenes de train. |
| Anotaciones revisadas (versión compartida) | 20 imágenes de `vt` en `annotations/yolo_revision_20`: una red conectada es un miotubo y los huecos se descuentan (57 miotubos, 30 huecos). |
| Problema de esas anotaciones | 12 de los 57 polígonos cubren más del 10 % de la imagen (hasta 80 %), uno en cada una de 12 imágenes. Son capas de muchas células pegadas, no un miotubo. Contarlas como "1" hace que el conteo baje justo cuando el cultivo está más denso. |
| Propuesta: clase `tejido` | Copia en `data/revision_instancias_20_tejido` con esos 12 polígonos reetiquetados como `tejido` (se segmenta, no se cuenta): 45 miotubos, 12 tejidos, 30 huecos. El corte del 10 % es provisional. Las vistas con los polígonos dibujados están en `data/revision_instancias_20_particion_vt/vistas`. |
| Mejor YOLO con `miotubo` + `tejido` | `results/_old/yolo/miotubos_yolo11n-6`: imagen completa a 1024 px, partiendo de `recortes-2`. En prueba, `miotubo`: recall 0.80, precisión 0.32, mAP50 0.73; `tejido`: mAP50 0.68. Encuentra casi todos los miotubos pero marca muchos de más, así que hoy inflaría el conteo. Solo 10 miotubos y 4 tejidos en prueba. |
| YOLO con el criterio "red = un miotubo" | `results/_old/yolo/miotubos_yolo11n-5`: mAP50 0.36 en validación y 0.59 en prueba. Mide acuerdo con las manchas grandes, no un conteo correcto. |
| Organización del código | Los scripts están en `scripts/segmentacion/` y `scripts/yolo/` y se corren con `python -m`. Requisitos, arquitectura y objetivos en `specs/`. Sin commit. |
| Código para `tejido` | Sin commit: `common/yolo/annotations.py`, `review.py` y `prediction.py` aceptan la etiqueta `tejido` como clase 1. El conteo solo toma la clase `miotubo`. Las 25 pruebas pasan. |
| YOLO con `tejido`, partición nueva (3 de diciembre) | `results/yolo/miotubos_yolo11n-3`: preentrenado en `recortes-5` y afinado 400 épocas a 1024 px con `data/revision_20_tejido_70_15_15` (13/4/3). Validación: mAP50 de máscaras 0.68, con solo 4 imágenes. En las 3 de prueba: encontró 1 de 8 miotubos y 1 de 2 tejidos con confianza 0.25. Sirve para mostrar la idea, no para contar todavía. |
| YOLO con imágenes vacías y filtro de borde (3 de diciembre) | `results/yolo/miotubos_yolo11n-4`: misma receta que `-3`, más 11 imágenes de `vt` sin miotubos confirmadas a mano (`data/revision_20_tejido_vacias`: 22/5/4). `predict_yolo` ahora no analiza las imágenes con 10 % o más de píxeles casi negros (borde de pozo, `--edge-dark`) y les pone conteo 0. Piloto de 20: 12 marcadas como borde; en las 18 con conteo manual (todas en 0) el error es 0. En las 3 imágenes revisadas de prueba no detectó ninguno de los 8 miotubos ni de los 2 tejidos: quedó conservador. Eso fue con confianza 0.25; el modelo sí los detecta, pero con confianza baja. Con `--conf 0.10` cuenta 3 de 8 en prueba y 6 de 9 en validación, y el piloto sigue con error 0 en las 18 con conteo manual (`A2_05_04`: 4 miotubos más tejido; `B1_04_03`: 5). El 0.10 no está validado: las 5 imágenes de validación prefieren 0.20 por una sola imagen, y se eligió mirando también prueba y piloto. Sexto del subset con 0.10 (`results/yolo_counts/vacias_conf10_subset_sexto`): 382 de 519 son borde de pozo; de las 137 analizadas, 35 con miotubos (107 en total) y 20 con tejido. |
| YOLO con el criterio final (3 de diciembre) | Criterio del equipo: solo estructuras alargadas y gruesas; una estructura fusionada (ramificada o capa grande) cuenta como una y va en naranja. `data/revision_20_fusionados`: polígonos con 10 % o más del campo o solidez menor a 0.5 pasan a la clase `tejido` (30 simples, 27 fusionados). `results/yolo/miotubos_yolo11n-5`, confianza 0.25 elegida en validación. Error medio por imagen: 0.8 en validación (5), 2.0 en prueba (4), 0.06 en el piloto (18 en cero), 0.56 contra 16 imágenes del subset contadas con ayuda de un LLM (`data/conteo_llm_16`). 6 GB del subset (1868 imágenes) en `results/yolo_counts/fusionados_subset_6GB`: 1393 borde de pozo; de las 475 analizadas, 141 con miotubos (374 estructuras: 197 simples, 177 fusionadas). `conteo` en `conteos.csv` ahora es simples más fusionados. Ya está en el documento de la Entrega 4 (`docs/build_entrega4.js`). |
| Predicción con `tejido` | `predict_yolo` predice y dibuja el tejido siempre que los pesos tengan esa clase (naranja, no se cuenta) y guarda `tejidos` y `tejido_fraccion` en `conteos.csv`. Campo completo: `--tile-size 2592 --imgsz 1024`. Ejemplos en `results/yolo_counts/tejido_prueba_3`, `tejido_val_4` y `tejido_piloto_20`. |
| Conteo del subset de 10 GB | Hecho el 27 de noviembre con `recortes-4` y el criterio viejo (fragmentos). No sirve para ningún criterio revisado. |
| Conteo manual del piloto de 20 imágenes del subset | `conteo_manual.csv` está vacío: 0 de 20 revisadas. |

Lo que ya sabemos y no hay que volver a probar:

- Entrenar YOLO desde COCO con 14 imágenes no aprende (mAP50 0.03).
- Con el criterio nuevo, entrenar por recortes de 512 px sale peor que con imagen completa (0.21 a 0.30 contra 0.59 en prueba), porque las redes grandes no caben en un recorte.
- Los modelos de recortes anteriores dan casi cero contra el criterio nuevo.
- La partición de `particion.json` (14/3/3) tiene fuga: 3 de sus 6 imágenes de validación y prueba están en el train con que se entrenó `recortes-2`. Las corridas `-4` a `-6` usan nuestras listas de `vt`, con el val dividido en 5 de validación y 5 de prueba.
- En estas imágenes en gris no se puede confirmar qué es un miotubo (haría falta tinción de núcleos); solo se juzga por forma alargada, grosor y textura.

## Paso 1. Decisiones del equipo (personas)

- [ ] Decidir el criterio final, de preferencia con el profesor y con dos o tres vistas de `vistas/aglomerados_12` en la mano. Todo lo demás depende de esto. Opciones:
  - "Red conectada = un miotubo" (lo que está en `annotations/yolo_revision_20`).
  - `miotubo` solo para estructuras alargadas separables, y `tejido` para las capas grandes, que no se cuentan (recomendada).
- [ ] Si se adopta `tejido`: decidir si además del conteo se reporta el área cubierta por tejido, que sí crece con el cultivo.
- [ ] Preguntar al profesor qué identifica el segundo código de los nombres de `vt` (por ejemplo `4bbba11f-35de-...` en `ec2161d7-4bbba11f-..._B2_02_04_Best.png`). 200 de las 243 imágenes útiles comparten ese código con otras (27 códigos distintos); las otras 43 son `cell*.png`. Si es la placa o la adquisición, sirve para agrupar la partición.
- [ ] Preguntar también qué resultado se espera del subset de 10 GB. Sus nombres son una serie de tiempo: mismos pozos cada 3 horas, del 13 al 15 de agosto de 2024. Probablemente lo que interesa es el conteo por pozo a lo largo del tiempo, no un promedio global.

## Paso 2. Una sola partición definitiva 70/15/15

- [x] Partición de las 243 imágenes útiles de `vt` con semilla 42, por grupos: 164/42/37 (`python -m scripts.segmentacion.split`).
- [x] Listas en el repo (`annotations/particion_vt/`); YOLO ya lee de ahí.
- [ ] Las 20 imágenes revisadas quedaron 13 en train, 4 en validación y 3 en prueba. Para YOLO hay que revisar más de validación y prueba (paso 3) y reemplazar `annotations/yolo_revision_20/particion.json`, que contradice esta partición.
- [ ] No usar ningún peso entrenado con la partición vieja (`recortes-2`, `recortes-4`, `miotubos_yolo11n-2` a `-6` y `cnn_counts`, que ya están en `results/_old/`). Todos vieron imágenes que ahora son de prueba.
- [ ] Si el profesor dice que el código no identifica la placa o la muestra, rehacer la partición y reentrenar.

## Paso 3. Más anotaciones con el criterio nuevo (personas)

- [ ] Si se adopta `tejido`: revisar a ojo los 12 polígonos reetiquetados, sobre todo los 3 cercanos al corte (10 a 13 %: `f3799df6-cell33`, `2431c34b`, `4584680c`), y los 6 dudosos de 5 a 10 % (`429ecf67-cell21`, `52f898da`, `c4691de8`, `54011802` con dos, `4584680c`). El área no detecta ramificados chicos; esos solo se ven a ojo.
- [ ] Pasar la versión acordada a `annotations/` con su manifiesto, para que sea la compartida.
- [ ] Revisar en LabelMe más imágenes de validación y prueba de la partición nueva, hasta tener unas 10 en cada una. Con 5 por parte, un solo miotubo mueve mucho las métricas.
- [ ] Si alcanza el tiempo, revisar también más de train. Cada imagen revisada cuenta: hoy el modelo aprende el criterio con 10 a 14 imágenes.

## Paso 4. Reentrenar la segmentación y reportar en prueba

- [x] Reentrenar las tres redes con el train nuevo; pesos y umbral elegidos solo con validación.
- [x] Evaluar en prueba: Dice, precisión y sensibilidad, junto con la línea base (`python -m scripts.segmentacion.evaluate`).
- [x] Panel de ejemplos con imágenes de prueba: `results/<modelo>/test_examples.jpg`.
- [ ] No volver a ajustar nada mirando estos números de prueba; si se cambia el entrenamiento, decidir con validación.
- [ ] Escribir el análisis de errores con ejemplos del panel.

## Paso 5. Reentrenar YOLO para el conteo

- [ ] Preentrenar por recortes de 512 px con el train nuevo y las anotaciones viejas (la receta de `recortes-2`: 120 épocas, lote 32).
- [ ] Afinar con imagen completa a 1024 px sobre las imágenes revisadas de train, 150 épocas, sin parada temprana. Con `tejido`, el modelo tiene dos clases.
- [ ] Elegir pesos y umbral de confianza con validación. Con `miotubos_yolo11n-6` la precisión fue 0.17 a 0.32 con el umbral por defecto: hay que subirlo o el conteo sale inflado.
- [ ] Reportar una sola vez en las imágenes revisadas de prueba, por clase.

## Paso 6. Validar el conteo y predecir el subset de 10 GB

- [ ] Predecir las 20 imágenes del piloto (`results/yolo_counts/piloto_20`) con los pesos nuevos, pasando `--weights` explícito. Revisar `--max-area`: el 0.25 por defecto puede descartar las redes grandes (con `tejido` importa menos, porque las capas grandes ya no se cuentan).
- [ ] Llenar `conteo_manual.csv` de esas 20 imágenes con el criterio acordado en el paso 1 (personas).
- [ ] Correr `evaluate_yolo_counts.py` y reportar el error de conteo.
- [ ] Solo si ese error es aceptable: predecir las 3113 imágenes del subset, correr `summarize_counts.py` y, según la respuesta del paso 1, agregar el conteo por pozo y por hora. Si se decidió reportar área de tejido, calcularla también.

## Paso 7. Reporte, presentación y repositorio

- [ ] Actualizar el reporte: partición 70/15/15, métricas en prueba, criterio de anotación nuevo, error de conteo y resultado del subset.
- [ ] En la presentación, cambiar "20 imágenes de prueba" por "20 imágenes del piloto" para que no se lea como conjunto de prueba.
- [ ] Mantener las limitaciones que sigan siendo ciertas: pocas imágenes revisadas, anotaciones parciales en el resto de `vt`, y el supuesto de agrupación si no se confirmó.
- [ ] Actualizar el README con la receta final y hacer commit de lo pendiente (`count_cnn.py`, `summarize_counts.py`, `common/counts.py` y, si se adopta `tejido`, los tres archivos de `common/yolo/`; si no, revertirlos).
- [x] Las corridas exploratorias (`miotubos_yolo11n-2` a `-6` y `cnn_counts`) están en `results/_old/`, fuera de git.
- [ ] Cuando las anotaciones acordadas estén en `annotations/`, borrar `data/revision_instancias_20_particion_vt` y `data/revision_instancias_20_tejido`.

## Orden y dependencias

Los pasos 1 y 3 son de personas y se pueden empezar hoy en paralelo. El paso 2 es rápido y desbloquea el 3, 4 y 5. Los entrenamientos de los pasos 4 y 5 tardan minutos en la RTX 5090, así que el cuello de botella es anotar (paso 3) y contar a mano el piloto (paso 6).

Si el tiempo no alcanza, lo mínimo para cumplir el enunciado es: pasos 2 y 4 (partición con prueba y métricas en prueba), y del conteo reportar el paso 5 con sus limitaciones, sin predecir el subset completo.
