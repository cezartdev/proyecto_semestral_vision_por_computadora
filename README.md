# Clasificación de patologías foliares

**Integrantes:** Cesar Salazar, Joaquin Avila

Pipeline de visión por computadora en dos etapas para detectar, segmentar y clasificar hojas
de manzana y uva en cuatro clases (`manzana_enferma`, `manzana_sana`, `uva_enferma`,
`uva_sana`):

1. **Segmentación de hojas (`YOLO26n-seg`, Ultralytics)**: entrenado sobre el dataset base
   de segmentación (`301` imágenes) enriquecido automáticamente con `120` polígonos GrabCut
   extraídos de hojas de manzana y uva (sanas y enfermas) más aumentación `copy_paste` y
   variación HSV. Aísla cada hoja eliminando el fondo con OpenCV (`cv.fillPoly` +
   `cv.bitwise_and` + recorte con margen).
2. **Clasificación (`ResNet50`, PyTorch)**: clasifica únicamente la hoja segmentada sobre
   fondo negro, entrenada con aumentación *online* exclusiva sobre `train`, muestreo
   balanceado por clase y dominio (`PlantVillage` + `PlantDoc`, vía `WeightedRandomSampler`)
   y *early stopping* por `val_loss`.
3. **Inferencia con OpenCV (Avance 4)**: dibuja máscaras semitransparentes, contornos,
   cajas delimitadoras, etiquetas y confianza exclusivamente con OpenCV sobre imágenes
   externas de campo.

Notebook principal ejecutado: [trabajo_semestral_vision.ipynb](notebooks/trabajo_semestral_vision.ipynb).

## Estructura del repositorio

```text
├── data/
│   └── clasification/
│       └── external/        # 8 imágenes externas de prueba (campo) para inferencia Avance 4
├── inferencia_externa/      # Salidas visuales generadas con OpenCV sobre external/
├── notebooks/
│   └── trabajo_semestral_vision.ipynb
├── resultados_externos.csv  # Predicciones y confianzas (clasificación y segmentación) en external/
└── README.md
```

*(Los datasets completos de entrenamiento `data/clasification/{train,valid,test}` y
`data/segmentation` se descargan automáticamente desde Google Drive al ejecutar el notebook
en Google Colab.)*

## Librerías necesarias

El entrenamiento e inferencia se ejecutaron en Google Colab (GPU NVIDIA Tesla T4):

- `ultralytics` (`YOLO26n-seg`)
- `torch`, `torchvision` (`ResNet50` y aumentación *online*)
- `opencv-python` (`cv2`, segmentación por máscara y dibujo exclusivo de inferencia)
- `grad-cam` (`pytorch_grad_cam`, explicabilidad visual con Grad-CAM)
- `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `Pillow`, `PyYAML`, `gdown`

## Cómo ejecutar en Google Colab

1. Subir a la carpeta de Google Drive (`trabajo_semestral_vision`):
   - `clasificacion_patologias_foliares.zip` (versión depurada desde Roboflow con PlantVillage + PlantDoc e incluyendo `external/`).
   - `segmentacion_hojas.zip` (`Leaf segmentation.v4i.yolo26.zip` exportado desde Roboflow).
2. Abrir [trabajo_semestral_vision.ipynb](notebooks/trabajo_semestral_vision.ipynb) en Colab con GPU activada.
3. Ejecutar las celdas en orden:
   - Enriquece `data/segmentation/train` (`301 + 120 = 421` imágenes) y entrena `yolo26n-seg.pt`.
   - Segmenta las `2,394` imágenes de clasificación (`train`, `valid`, `test`) sobre fondo negro.
   - Entrena `ResNet50` con aumentación *online* y balanceo de dominio solo en `train`.
   - Evalúa en `test` (global y desglosado PlantVillage vs. PlantDoc), visualiza Grad-CAM y
     ejecuta la inferencia OpenCV sobre `data/clasification/external/`, exportando
     `inferencia_externa/` y `resultados_externos.csv`.

## Fuentes de datos

Las imágenes de clasificación se integraron en Roboflow a partir de **3 fuentes**:

1. **Dataset original y principal (extracto de PlantVillage):** [emir-baran/leaves-nowtv (Roboflow Universe)](https://universe.roboflow.com/emir-baran/leaves-nowtv)
2. **Dataset de refuerzo (extracto adicional de PlantVillage):** [aakash-c7tgi/plant-disease-lktfd (Roboflow Universe)](https://universe.roboflow.com/aakash-c7tgi/plant-disease-lktfd)
3. **Dataset adicional de imágenes de campo (PlantDoc):** [nirmalsankalana/plantdoc-dataset (Kaggle)](https://www.kaggle.com/datasets/nirmalsankalana/plantdoc-dataset) — se filtraron únicamente las clases de manzana y uva, descartando el resto de especies fuera del alcance del proyecto.

Para el bloque de segmentación de hojas (`YOLO26n-seg`) se utilizó además como base:

- **Segmentación de hojas (CC BY 4.0):** [giovi/leaf-segmentation-uxlob (Roboflow Universe)](https://universe.roboflow.com/giovi/leaf-segmentation-uxlob) (`351` imágenes en formato YOLO26), enriquecido en entrenamiento con `120` máscaras GrabCut de manzana y uva.

## Depuración de datos y prevención de fugas

Antes del entrenamiento final se realizó una auditoría y limpieza del conjunto de datos:

- **Detección de duplicados y fugas entre particiones:** se identificaron duplicados y
  casi-duplicados entre particiones y dentro de cada partición (mediante pHash y similitud
  coseno RGB con giros cada 10° y reflejos), eliminando en Roboflow las fugas heredadas de
  versiones anteriores.
- **Filtrado y deduplicación de PlantDoc:** se filtraron únicamente las 5 clases de manzana
  y uva de PlantDoc (`441` imágenes), se eliminaron `8` duplicados internos (incluidas `2`
  fugas entre `train` y `test` del PlantDoc original) y se integraron `433` imágenes limpias
  en Roboflow conservando el prefijo `plantdoc_`.

El dataset final depurado queda en **`2,394` imágenes** (`1,961` PlantVillage + `433` PlantDoc):
`1,662` en `train`, `484` en `valid` y `248` en `test`, sin solapamiento con las `8` imágenes
de `external/`.

---

## Resultados cuantitativos

### 1. Segmentación (`YOLO26n-seg`) y clasificación (`ResNet50`)

| Etapa / Evaluación | Conjunto | Métrica principal | Detalle |
| :--- | :--- | :--- | :--- |
| **Segmentación (`YOLO26n-seg`)** | `valid` (`30` imgs) | **mAP50 = 0.994 / mAP50-95 = 0.967** | Precision = `0.937`, Recall = `1.000`, `10.6 ms/img` |
| **Segmentación del dataset** | `2,394` imgs | **100% segmentadas con YOLO** | `2,394` YOLO / `0` GrabCut / `0` fallback (`52.4 s`) |
| **Clasificación (`ResNet50`)** | `valid` (`484` imgs) | **Valid Acc = 99.17%** | Mejor `val_loss = 0.2420` (época 13, early stop época 18, `7.0 min`) |
| **Test global** | `248` imgs | **Accuracy = 98.8% / mAP = 0.998** | `245/248` aciertos, Macro F1 = `0.987` |
| ↳ **Test PlantVillage (estudio)** | `199` imgs | **Accuracy = 100.00%** | `199/199` aciertos |
| ↳ **Test PlantDoc (campo)** | `49` imgs | **Accuracy = 93.88%** | `46/49` aciertos, Macro F1 = `0.941` (`0` errores entre especies) |
| **Inferencia externa (OpenCV)** | `8` imgs | **Accuracy = 87.50%** | `7/8` aciertos en hoja principal, Macro F1 = `0.867` |

### 2. Evolución de generalización en imágenes externas

| Iteración del pipeline | Accuracy externo | Hojas sanas | Diagnóstico clave |
| :--- | :---: | :---: | :--- |
| Baseline (`ResNet50` sin segmentación, solo PlantVillage) | `37.50%` (3/8) | `0/4` | Fuerte sesgo al fondo de estudio; clasificaba hojas sanas de campo como enfermas |
| 2 etapas (`YOLO26n-seg` + `ResNet50`, solo PlantVillage limpio) | `50.00%` (4/8) | `3/4` | Aislar la hoja recuperó las hojas sanas, pero persistió la brecha de dominio y hubo `sin_deteccion` en lesiones severas |
| **Pipeline final (`YOLO26n-seg` enriquecido + PlantVillage + PlantDoc balanceado)** | **`87.50%` (7/8)** | **`4/4`** | Salto sustancial en generalización real de campo con `100%` de acierto en clases sanas |

### 3. Detalle por imagen en `data/clasification/external/`

| Imagen | Real | Predicción | Confianza (`ResNet50`) | `Conf_seg` (`YOLO`) | Hojas detectadas | Resultado |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `manzana_enferma_sarna_externa_1.JPG` | `manzana_enferma` | `manzana_enferma` | `96.7%` | `0.938` | 1 | Acierto limpio |
| `manzana_sana_externa_1.jpg` | `manzana_sana` | `manzana_sana` | `96.5%` | `0.878` | 3 | Acierto limpio |
| `manzana_sana_externa_2.jpg` | `manzana_sana` | `manzana_sana` | `84.0%` | `0.909` | 1 | Acierto limpio |
| `uva_sana_externa_1.jpg` | `uva_sana` | `uva_sana` | `98.2%` | `0.420` | 5 | Acierto (con sobresegmentación) |
| `uva_sana_externa_2.jpg` | `uva_sana` | `uva_sana` | `66.5%` | `0.804` | 2 | Acierto limpio |
| `uva_enferma_tizon_externa_1.JPG` | `uva_enferma` | `uva_enferma` | `82.2%` | `0.885` | 3 | Acierto en hoja principal |
| `manzana_enferma_podredumbre_externa_2.JPG` | `manzana_enferma` | `manzana_enferma` | `88.8%` | `0.057` | 3 | Acierto tabular con fallo de máscara* |
| `uva_enferma_podredumbre_externa_2.jpg` | `uva_enferma` | `manzana_enferma` | `66.9%` | `0.882` | 2 | **Error (confusión de especie)** |

---

## Ejemplos de inferencia (OpenCV)

| Acierto: hoja de manzana con sarna (`96.7%`) | Acierto: múltiples hojas sanas de manzana (`96.5%` / `90.8%`) |
| :---: | :---: |
| ![Inferencia manzana enferma](inferencia_externa/pred_manzana_enferma_sarna_externa_1.jpg) | ![Inferencia manzana sana](inferencia_externa/pred_manzana_sana_externa_1.jpg) |

| Acierto: hojas de vid sanas en interior (`66.5%` / `93.5%`) | Error analizado: segmentación parcial en hoja de vid enferma (`66.9%`) |
| :---: | :---: |
| ![Inferencia uva sana](inferencia_externa/pred_uva_sana_externa_2.jpg) | ![Inferencia uva enferma error](inferencia_externa/pred_uva_enferma_podredumbre_externa_2.jpg) |

---

## Análisis crítico de las predicciones

### Aciertos y fortalezas

1. **Reducción efectiva del sesgo de fondo:** combinar `YOLO26n-seg` (que remueve tierra,
   hojarasca, ramas y fondos urbanos antes de clasificar) con el balanceo 50/50 entre
   PlantVillage y PlantDoc elevó la precisión en campo de `37.5%` a `87.5%` en `external/`
   y alcanzó **`93.88%`** (`46/49`) en el subconjunto de prueba real de PlantDoc.
2. **Separación sólida entre especies en condiciones limpias:** en el conjunto `test` completo
   (`248` imágenes), los únicos `3` errores ocurrieron dentro de la misma especie (`manzana_sana`
   ↔ `manzana_enferma`), con `0` confusiones entre manzana y uva y `100%` de acierto en las
   `20` muestras de uva de PlantDoc.
3. **Detección robusta sobre fondos complejos:** en casos como `manzana_sana_externa_2.jpg`
   (hoja verde rodeada de hojas secas marrones) y `manzana_enferma_sarna_externa_1.JPG`
   (iluminación natural con desenfoque de fondo), `YOLO26n-seg` obtuvo máscaras muy precisas
   (`Conf_seg > 0.90`) que permitieron clasificaciones confiables (`84.0%`–`96.7%`).

### Errores y hallazgos visuales críticos

La inspección directa de las 8 imágenes en `inferencia_externa/` revela tres modos de fallo
importantes que las métricas agregadas por sí solas no muestran:

1. **Propagación de error de segmentación a clasificación (`uva_enferma_podredumbre_externa_2.jpg`):**
   es el único error de la hoja principal (`uva_enferma` → `manzana_enferma`, `66.9%`). Como
   se observa en la figura de arriba, la hoja de vid está muy necrosada y doblada; `YOLO26n-seg`
   segmentó únicamente el lóbulo central (que aislado adopta una silueta ovalada parecida a una
   hoja de manzana), dejó fuera los lóbulos exteriores aserrados y generó además un falso positivo
   sobre el pulgar en la esquina superior derecha. `ResNet50` detectó correctamente la patología
   (**enferma**), pero al perder la morfología lobulada completa confundió la especie.
2. **Acierto tabular con fallo de localización (`manzana_enferma_podredumbre_externa_2.JPG`):**
   aunque en [resultados_externos.csv](resultados_externos.csv) figura como acierto (`88.8%`),
   la inspección visual muestra que `YOLO26n-seg` no logró detectar la hoja central densamente
   cubierta de manchas púrpuras con el umbral estándar (`0.15`). Al activarse el reintento con
   umbral `0.05` (`Conf_seg = 0.057`), el segmentador marcó tres parches en los bordes/fondo y
   `ResNet50` acertó la clase a partir de fragmentos periféricos. Este caso expone la principal
   fragilidad del segmentador ante patologías que sustituyen casi por completo el color verde
   típico de la hoja, y demuestra por qué las métricas de clasificación deben auditarse siempre
   junto con la calidad visual de la máscara.
3. **Sobresegmentación en hojas lobuladas y fragmentos en los bordes de imagen:**
   - En `uva_sana_externa_1.jpg` (follaje denso de vid), `YOLO26n-seg` dividió una misma hoja
     muy lobulada en `5` máscaras superpuestas (`Conf_seg = 0.420`), provocando solapamiento de
     etiquetas en el borde superior aunque todas las instancias se clasificaran bien (`uva_sana`).
   - En `uva_enferma_tizon_externa_1.JPG`, la hoja principal se segmentó y clasificó bien
     (`uva_enferma`, `82.2%`), pero dos fragmentos pequeños cortados en el borde derecho de la
     imagen fueron clasificados como `manzana_enferma`, confirmando que los recortes parciales
     pierden la forma característica de la especie.

### Limitaciones y trabajo futuro

- **Dependencia secuencial del pipeline:** al ser una arquitectura en cascada, cualquier máscara
  incompleta o falso positivo en `YOLO26n-seg` degrada directamente la entrada de `ResNet50`.
  Anotar polígonos reales sobre hojas de vid lobuladas y hojas severamente necrosadas/púrpuras
  (en lugar de depender principalmente del dataset base de 301 hojas lisas + GrabCut) cerraría
  el principal cuello de botella actual.
- **Tamaño acotado de la muestra externa (`n = 8`) y brecha de dominio:** aunque el salto de
  `37.5%` a `87.5%` y el `93.88%` en PlantDoc (`n = 49`) validan el enfoque, cada imagen en
  `external/` pesa `12.5` puntos porcentuales. Una evaluación en producción requeriría decenas
  de fotografías por clase bajo distintas horas del día, oclusiones y variedades.
- **Postprocesamiento en inferencia:** aplicar un filtro por área mínima, descartar detecciones
  con `Conf_seg < 0.25` (mostrando aviso de baja confianza en vez de forzar umbral `0.05`) y
  fusionar o suprimir máscaras altamente solapadas (NMS más estricto por máscara) mejoraría la
  limpieza visual y evitaría clasificaciones sobre recortes parciales en los bordes.
