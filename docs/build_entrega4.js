// Genera docs/Entrega4_Reto2.docx.
// Uso: npm install docx && node docs/build_entrega4.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak,
  HeadingLevel, Footer, PageNumber,
} = require("docx");

const REPO = path.resolve(__dirname, "..");
const FIG = path.join(__dirname, "figuras_entrega4");
const FONT = "Times New Roman";
const AZUL = "1F3864";

// "**negritas**" dentro de un texto normal.
const partes = (texto) => texto.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
  t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true }) : new TextRun({ text: t }));
const p = (texto) => new Paragraph({ spacing: { after: 120, line: 276 }, children: partes(texto) });
const h1 = (texto) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, children: [new TextRun(texto)] });
const h2 = (texto) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(texto)] });
const vineta = (texto) => new Paragraph({ numbering: { reference: "vinetas", level: 0 }, spacing: { after: 60, line: 276 }, children: partes(texto) });
const pie = (texto) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [new TextRun({ text: texto, italics: true, size: 18, color: "555555" })],
});
const codigo = (texto) => new Paragraph({ spacing: { after: 40 }, indent: { left: 360 }, children: [new TextRun({ text: texto, font: "Courier New", size: 19 })] });

function imagen(ruta, ancho, alto, anchoPx = 620) {
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
    children: [new ImageRun({ type: ruta.endsWith(".png") ? "png" : "jpg", data: fs.readFileSync(ruta), transformation: { width: anchoPx, height: Math.round(anchoPx * alto / ancho) } })],
  });
}

const borde = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
// texto = true: todas las columnas a la izquierda y la primera en negritas.
function tabla(anchos, filas, titulo, texto = false) {
  const t = new Table({
    width: { size: anchos.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: anchos,
    alignment: AlignmentType.CENTER,
    rows: filas.map((fila, f) => new TableRow({
      tableHeader: f === 0, cantSplit: true,
      children: fila.map((valor, i) => new TableCell({
        borders: { top: borde, bottom: borde, left: borde, right: borde },
        width: { size: anchos[i], type: WidthType.DXA },
        shading: f === 0 ? { fill: "E3EAF5", type: ShadingType.CLEAR } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({
          keepNext: true,
          alignment: texto || i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: String(valor), bold: f === 0 || (texto && i === 0), size: 20 })],
        })],
      })),
    })),
  });
  return [t, pie(titulo)];
}

const portada = [
  new Paragraph({ spacing: { before: 1400 }, alignment: AlignmentType.CENTER,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(FIG, "logo.png")), transformation: { width: 360, height: 102 } })] }),
  new Paragraph({ spacing: { before: 900, after: 120 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Entrega 4, Reto B2-2", bold: true, size: 44, color: AZUL })] }),
  new Paragraph({ spacing: { after: 1100 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Segmentación de miotubos", bold: true, size: 28, color: AZUL })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Integrantes", bold: true })] }),
  ...["Diego Angulo - A01643797", "Gael Castillo - A01638638", "Diego Ibarra - A01644350", "Eugenio Loeza - A01067846"]
    .map((n) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun(n)] })),
  new Paragraph({ children: [new PageBreak()] }),
];

const cuerpo = [
  h1("Resumen"),
  p("Entrenamos tres redes para marcar, píxel por píxel, dónde hay miotubos en imágenes de microscopía, y las comparamos con un método clásico (Otsu). En la Entrega 3 usamos una partición 80/20 para dejar la mayor cantidad posible de imágenes al entrenamiento, porque el conjunto es pequeño. En esta entrega pasamos a 70/15/15 por grupos, reentrenamos las tres redes y las medimos en un conjunto de prueba aparte."),
  p("En prueba, la U-Net residual llega a un Dice de 0.55 contra 0.32 de Otsu. El encoder–decoder (0.50) y la U-Net pequeña (0.49) quedan empatados. Los números son más bajos que los de la Entrega 3 (0.59) porque aquellos son de validación y con otra partición, así que no son comparables."),
  p("También agregamos una exploración breve de los datos. Las anotaciones cubren una parte muy pequeña de cada imagen (mediana de 1 %) y son parciales, y hay copias exactas de imágenes, por lo que la partición se hace por grupos."),
  p("Como extensión, reentrenamos YOLO11n-seg con la partición nueva para contar miotubos y marcarlos sobre la imagen. Para contar se necesitan imágenes con todos los miotubos anotados y solo tenemos 31, de las cuales 4 quedan en prueba; por eso también lo comparamos con 34 imágenes del subset contadas aparte y lo aplicamos a 1868 imágenes del subset. Funciona como prototipo: reconoce bien las imágenes sin miotubos y marca en naranja las estructuras fusionadas, pero el conteo por imagen todavía falla (error medio de 2 estructuras en las imágenes de prueba)."),

  h1("Datos"),
  p("Revisamos las 306 imágenes del conjunto anotado (vt) con el script exploration/eda.py. Las cifras de esta sección salen de ese script."),
  h2("Imágenes"),
  vineta("Las 306 imágenes miden 2592 × 1944 píxeles y están en escala de grises de 8 bits, con valores de 0 a 255."),
  vineta("El brillo es parecido entre imágenes: la media por imagen va de 99 a 165, con mediana de 154. Además tienen poco contraste."),
  vineta("Por eso solo dividimos entre 255 para llevar los valores al rango de 0 a 1, sin otra normalización."),
  h2("Anotaciones"),
  imagen(path.join(FIG, "eda_ejemplos.png"), 1800, 510),
  pie("Figura 1. Tres imágenes con poca, mediana y mucha área anotada. En rojo, los polígonos anotados."),
  p("La figura 1 muestra el rasgo principal de los datos: cada anotación es un rectángulo sobre un tramo de una estructura, y hay estructuras parecidas sin anotar. Las anotaciones son parciales."),
  imagen(path.join(FIG, "eda_distribuciones.png"), 1500, 510, 560),
  pie("Figura 2. Área anotada y número de polígonos por imagen en las 243 imágenes útiles. La línea punteada es la mediana."),
  vineta("**Área anotada:** la mediana es 1.0 % de la imagen y la media 1.7 %. Solo unas pocas imágenes pasan de 10 %; el máximo es 47 %."),
  vineta("**Polígonos:** hay 1896 en total, con mediana de 7 por imagen y máximo de 34."),
  vineta("**Desbalance:** con 1 % de píxeles anotados, entrenar con la imagen completa sería casi todo fondo. Por eso usamos recortes centrados en anotaciones, donde lo anotado sube a 13 % (12.9 % en validación y 13.9 % en prueba)."),
  h2("Imágenes excluidas"),
  ...tabla([5200, 1800], [
    ["Motivo", "Imágenes"],
    ["Máscara sin ninguna anotación", 34],
    ["Etiqueta inválida (coordenadas fuera de rango o polígono incompleto)", 28],
    ["Un polígono cubre más del 70 % de la imagen", 1],
    ["Total excluidas", 63],
    ["Imágenes útiles", 243],
  ], "Tabla 1. Imágenes excluidas de las 306. La lista completa está en annotations/particion_vt/excluded.csv."),
  p("Excluimos las máscaras vacías porque no sabemos si la imagen no tiene miotubos o si nadie la anotó. No corregimos ninguna etiqueta."),
  h2("Copias y grupos"),
  vineta("Hay 11 conjuntos de imágenes que son copias exactas (23 imágenes en total), con nombres distintos."),
  vineta("El nombre de cada archivo trae un segundo código que comparten varias imágenes. Las 243 imágenes útiles forman 64 grupos; 32 tienen una sola imagen y el mayor tiene 25."),
  vineta("No tenemos documentación de qué identifica ese código (placa, adquisición o muestra). Agrupar por él es un supuesto, pero deja juntas todas las copias."),

  h1("Partición"),
  p("Barajamos los 64 grupos con semilla 42 y mandamos cada grupo completo a la parte a la que más imágenes le faltaban. Ningún grupo ni copia queda en dos partes. Las listas están en annotations/particion_vt/."),
  ...tabla([2200, 1500, 1500, 1700, 2460], [
    ["Parte", "Imágenes", "Grupos", "Polígonos", "Área anotada media"],
    ["Entrenamiento", "164 (67 %)", 37, 1231, "1.8 %"],
    ["Validación", "42 (17 %)", 15, 287, "1.0 %"],
    ["Prueba", "37 (15 %)", 12, 378, "2.0 %"],
  ], "Tabla 2. Composición de la partición. Los porcentajes no son exactos porque los grupos no se dividen."),
  p("En la Entrega 3 usamos 80/20 al azar para aprovechar más imágenes en el entrenamiento. Con la exploración de esta entrega encontramos que 3 de las 49 imágenes de validación eran copias exactas de imágenes de entrenamiento y que 43 compartían código de origen con alguna de entrenamiento. Por eso ahora partimos por grupos y no comparamos directamente los números de las dos entregas."),

  h1("Datos de entrada"),
  vineta("**Entrada:** recortes en escala de grises de 256 × 256 píxeles, en lotes de 8. El tensor es [8, 1, 256, 256]. No cambiamos la resolución original."),
  vineta("**Salida:** una máscara del mismo tamaño, donde cada píxel dice “miotubo” o “fondo”."),
  vineta("**Recortes:** en entrenamiento, cuatro por imagen y época, al azar y centrados en un píxel anotado. En validación y prueba, cuatro fijos por imagen, para medir siempre lo mismo."),
  vineta("**Aumentos:** ninguno, aparte de la posición al azar del recorte."),

  h1("Modelos"),
  p("Las tres redes tienen los mismos canales (16, 32 y 64) y se entrenaron igual. Así, cualquier diferencia viene de la arquitectura."),
  imagen(path.join(FIG, "arquitecturas.png"), 2000, 1639, 520),
  pie("Figura 3. Las tres arquitecturas. El umbral de 0.5 del diagrama ahora se elige en validación."),
  vineta("**Encoder–decoder:** comprime la imagen y reconstruye la máscara, sin conexiones de salto."),
  vineta("**U-Net pequeña:** agrega conexiones de salto para recuperar los detalles que se pierden al achicar."),
  vineta("**U-Net residual:** agrega además conexiones dentro de cada bloque y normalización por grupos."),
  p("**Entrenamiento:** desde cero, 80 épocas, lote de 8, optimizador Adam, tasa de aprendizaje 0.001, semilla 42. La pérdida es 0.5 · BCE ponderada (peso 5 para los miotubos) + 0.5 · (1 − Dice). Guardamos los pesos de la época con mejor Dice de validación."),
  p("**Línea base:** suavizado gaussiano, umbral de Otsu por recorte, y apertura y cierre con un núcleo fijo de 5 píxeles. No se entrena."),

  h1("Resultados"),
  p("Para cada red elegimos en validación el umbral con mejor Dice y, con ese umbral, medimos una sola vez en prueba. Las métricas son por píxel, sobre 148 recortes (cuatro por cada una de las 37 imágenes de prueba)."),
  ...tabla([2500, 1100, 1100, 1300, 1300, 1500], [
    ["Método", "Umbral", "Época", "Dice", "Precisión", "Sensibilidad"],
    ["Otsu (línea base)", "–", "–", "0.315", "0.329", "0.303"],
    ["Encoder–decoder", "0.70", 64, "0.495", "0.449", "0.553"],
    ["U-Net pequeña", "0.65", 78, "0.487", "0.412", "0.594"],
    ["U-Net residual", "0.70", 67, "0.551", "0.529", "0.575"],
  ], "Tabla 3. Resultados en el conjunto de prueba. No reportamos IoU porque da la misma información que el Dice."),
  vineta("Las tres redes superan a la línea base por 0.17 a 0.24 de Dice."),
  vineta("La U-Net residual es la mejor en Dice y en precisión. Su ventaja sobre las otras dos es de unos 0.06."),
  vineta("El encoder–decoder y la U-Net pequeña quedan prácticamente empatados (0.495 y 0.487)."),
  ...tabla([3000, 2000, 2000, 2000], [
    ["Método", "Dice en validación", "Dice en prueba", "Diferencia"],
    ["Encoder–decoder", "0.581", "0.495", "−0.086"],
    ["U-Net pequeña", "0.572", "0.487", "−0.085"],
    ["U-Net residual", "0.619", "0.551", "−0.068"],
  ], "Tabla 4. Dice en validación y en prueba con el mismo umbral."),
  p("El Dice de prueba es entre 0.07 y 0.09 más bajo que el de validación. Es normal que baje un poco, porque el umbral se eligió con validación. El número que reportamos es el de prueba."),
  h2("Curvas"),
  imagen(path.join(REPO, "results/unet_residual/curves.png"), 1200, 420, 580),
  pie("Figura 4. U-Net residual: pérdida de entrenamiento y validación, y Dice de validación, por época. Las curvas de las otras dos redes están en results/<modelo>/curves.png."),
  vineta("Las dos pérdidas bajan durante las 80 épocas y la de validación no se separa hacia arriba: no hay señal de sobreajuste."),
  vineta("El Dice de validación todavía subía al final, así que la red probablemente mejoraría con más épocas."),
  h2("Errores"),
  imagen(path.join(REPO, "results/unet_residual/test_examples.jpg"), 1024, 1024, 400),
  pie("Figura 5. U-Net residual en cuatro recortes de prueba. Columnas: imagen, anotación, probabilidad y predicción con umbral de 0.70."),
  vineta("**Miotubo grueso y oscuro (fila 1):** la red lo encuentra casi completo. El error está en los bordes, que salen irregulares frente al rectángulo de la anotación."),
  vineta("**Anotación parcial (filas 2 y 3):** la anotación es un rectángulo sobre un tramo de la estructura. La red marca el resto de la misma estructura y eso cuenta como falso positivo, aunque puede ser tejido real. Esto baja la precisión de todas las redes."),
  vineta("**Poco contraste (filas 2 y 3):** dentro del rectángulo anotado la red deja huecos donde la textura se parece al fondo. Esto baja la sensibilidad."),
  vineta("**Miotubo delgado (fila 4):** la red marca bien la parte ancha y pierde la punta delgada, que mide pocos píxeles."),

  h1("Ventana y desbalance"),
  p("**Ventana (tamaño del recorte).** Usamos 256 × 256 porque conserva el detalle original de la imagen. No probamos otros tamaños en estas tres redes."),
  p("**Desbalance.** En los recortes de prueba solo el 13.9 % de los píxeles está anotado. Por eso un miotubo no detectado cuenta 5 veces más en la BCE y sumamos la pérdida Dice."),
  p("**Tiempo de anticipación.** No aplica a nuestro reto: los datos anotados son imágenes sueltas, sin alertas ni fallas."),

  h1("Discusión"),
  p("El deep learning sí supera a la línea base, y ahora con un conjunto de prueba independiente: 0.55 de Dice de la U-Net residual contra 0.32 de Otsu. Otsu solo mira el brillo de cada píxel, y las imágenes tienen poco contraste; las redes aprenden bordes y texturas."),
  p("Limitaciones de esta comparación:"),
  vineta("**Anotaciones parciales.** Cada miotubo real que la red marca y nadie anotó cuenta como error, así que las métricas salen más bajas de lo que deberían."),
  vineta("**Un entrenamiento por red.** Diferencias muy pequeñas entre redes pueden deberse al azar."),
  vineta("**La agrupación es un supuesto.** Si el código del nombre no identifica la placa o la muestra, habría que rehacer la partición."),

  h1("Conteo con YOLO"),
  p("Las redes anteriores marcan píxeles, no individuos. Para contar y mostrar dónde está cada miotubo entrenamos YOLO11n-seg, que entrega una máscara por estructura."),
  h2("Criterio"),
  p("El criterio es de forma y lo fijó el equipo:"),
  vineta("Se cuentan las estructuras alargadas y gruesas. No se cuentan las células redondas ni las células delgadas en huso."),
  vineta("Una estructura fusionada (ramificada, o una capa grande de células) cuenta como una sola y se marca en naranja."),
  vineta("En las anotaciones, una estructura es “fusionada” si cubre 10 % o más de la imagen o si su forma es ramificada. Los umbrales los fijamos nosotros."),
  h2("Entrenamiento"),
  vineta("**Anotaciones completas:** 20 imágenes de vt revisadas a mano, con 30 miotubos simples y 27 estructuras fusionadas."),
  vineta("**Imágenes sin miotubos:** revisamos a mano las 34 imágenes de máscara vacía; 11 se confirmaron sin miotubos y se agregaron como ejemplos negativos. Las otras 23 tienen estructuras o son dudosas y siguen excluidas."),
  vineta("**Partición:** la misma por grupos de la tabla 2. Quedan 22 imágenes en entrenamiento, 5 en validación y 4 en prueba."),
  vineta("**Entrenamiento:** primero 120 épocas con recortes de 512 px y las anotaciones parciales de entrenamiento; después 400 épocas con las imágenes revisadas completas a 1024 px, lote de 4."),
  vineta("**Borde de pozo:** muchas imágenes del subset muestran el borde del pozo, que no existe en vt. Si 10 % o más de la imagen es casi negra (nivel menor a 40), no se analiza y su conteo es 0."),
  vineta("**Umbral de confianza:** 0.25, el de menor error de conteo en validación."),
  h2("Resultados"),
  ...tabla([4300, 1500, 1500, 2060], [
    ["Conjunto", "Real", "Predicho", "Error medio por imagen"],
    ["Validación de vt (5 imágenes)", 10, 8, "0.8"],
    ["Prueba de vt (4 imágenes)", 10, 8, "2.0"],
    ["Subset, piloto con conteo manual (18 imágenes, todas en 0)", 0, 1, "0.06"],
    ["Subset, 16 imágenes contadas con ayuda de un LLM", 16, 13, "0.56"],
  ], "Tabla 5. Estructuras contadas (simples más fusionadas) contra el conteo de referencia."),
  vineta("**Reconoce las imágenes vacías.** En el piloto acierta 17 de 18 imágenes sin miotubos, y en las 16 imágenes del subset acierta 7 de las 8 que no tienen."),
  vineta("**El total oculta errores por imagen.** En prueba predice 8 de 10, pero por imagen predice 1, 5, 0 y 2 donde hay 5, 2, 0 y 3: los errores se compensan."),
  vineta("**Omite estructuras.** En las 16 imágenes del subset detecta algo en 4 de las 8 que tienen miotubos."),
  vineta("**mAP50 de máscaras en validación:** 0.34 (0.29 en miotubos simples y 0.40 en fusionadas)."),
  imagen(path.join(FIG, "yolo_ejemplos.jpg"), 2400, 622),
  pie("Figura 6. Tres imágenes del subset marcadas por el modelo. En naranja, las estructuras fusionadas (cuentan como una); en otros colores, los miotubos simples. En la tercera no detecta la estructura ramificada de abajo y cuenta un cúmulo oscuro."),
  h2("Subset"),
  p("Aplicamos el modelo a 1868 imágenes del subset de 10 GB (6 GB), elegidas al azar con semilla 42. La predicción tarda menos de dos minutos."),
  vineta("1393 imágenes (75 %) son borde de pozo y no se analizaron."),
  vineta("De las 475 analizadas, 334 no tienen miotubos y 141 sí: 374 estructuras en total, 197 simples y 177 fusionadas."),
  p("Estos números describen lo que el modelo marca, no un conteo validado. Cada imagen tiene su vista marcada en results/yolo_counts/fusionados_subset_6GB/."),
  h2("Limitaciones"),
  vineta("**Pocos datos.** El modelo aprende de 13 imágenes con miotubos y se evalúa con 4 de validación y 3 de prueba. Un solo miotubo cambia las métricas."),
  vineta("**Referencia sin validar por un experto.** Los conteos del subset los hizo el equipo, y los de las 16 imágenes se hicieron con ayuda de un LLM aplicando el criterio de forma."),
  vineta("**El filtro de borde descarta imágenes con células.** Algunas imágenes de borde tienen estructuras en su parte interior que se pierden."),
  vineta("**No es comparable con la Entrega 3.** Aquellos mAP se midieron con otra partición y otro criterio."),

  h1("Reproducción"),
  p("El código está en el repositorio, con dependencias en requirements.txt y requirements-yolo.txt. Los resultados de este documento se generan con:"),
  codigo("python -m exploration.eda"),
  codigo("python -m scripts.segmentacion.split"),
  codigo("python -m scripts.segmentacion.train unet_residual --epochs 80 --batch 8"),
  codigo("python -m scripts.segmentacion.evaluate"),
  codigo("python -m scripts.yolo.predict_yolo --tile-size 2592 --imgsz 1024 --limit 1868 \\"),
  codigo("    --weights results/yolo/miotubos_yolo11n-5/weights/best.pt"),
  new Paragraph({ spacing: { before: 120, after: 120, line: 276 }, children: [new TextRun("Las métricas de segmentación quedan en results/test_metrics.csv y, por red, en results/<modelo>/. Los conteos quedan en conteos.csv dentro de cada carpeta de results/yolo_counts/.")] }),
];

const doc = new Document({
  creator: "Equipo Reto B2-2",
  title: "Entrega 4, Reto B2-2: Segmentación de miotubos",
  styles: {
    default: {
      document: { run: { font: FONT, size: 22 } },
      heading1: { run: { font: FONT, size: 28, bold: true, color: "000000" }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true } },
      heading2: { run: { font: FONT, size: 24, bold: true, color: "000000" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true } },
    },
  },
  numbering: { config: [{ reference: "vinetas", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { titlePage: true, page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children: [...portada, ...cuerpo],
  }],
});

Packer.toBuffer(doc).then((b) => fs.writeFileSync(path.join(__dirname, "Entrega4_Reto2.docx"), b));
