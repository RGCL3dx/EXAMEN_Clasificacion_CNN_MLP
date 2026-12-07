# EXAMEN_Clasificacion_CNN_MLP
# Clasificación de Razas Caninas mediante Deep Learning

## 1. Descripción del proyecto

Este proyecto consiste en el desarrollo de un sistema de clasificación automática de razas caninas mediante técnicas de Deep Learning y redes neuronales.

El objetivo es recibir una imagen de un perro y predecir a cuál de las 25 razas seleccionadas pertenece.

Para su desarrollo se utiliza el conjunto de datos **Oxford-IIIT Pet Dataset**, del cual se seleccionaron exclusivamente las imágenes correspondientes a perros.

El proyecto contempla un proceso de exploración y preparación de datos, construcción de modelos, experimentación con técnicas de regularización, evaluación de resultados y análisis de explicabilidad.

Este trabajo se desarrolla en el contexto de la asignatura **Técnicas Avanzadas de Machine Learning I (TLY1102)**, correspondiente a la Evaluación Final Transversal.

---

## 2. Objetivos

### Objetivo general

Desarrollar y evaluar modelos de Deep Learning capaces de clasificar imágenes de perros en 25 razas diferentes, comparando distintas arquitecturas y técnicas de regularización para mejorar su capacidad de generalización.

### Objetivos específicos

- Explorar y analizar el conjunto de datos Oxford-IIIT Pet.
- Evaluar la distribución y el balance de las clases.
- Preparar y normalizar las imágenes para el entrenamiento.
- Implementar modelos MLP y CNN.
- Experimentar con técnicas de regularización.
- Comparar el rendimiento mediante métricas de clasificación.
- Analizar las predicciones correctas e incorrectas.
- Aplicar técnicas de explicabilidad como LIME y Grad-CAM.

---

## 3. Dataset utilizado

**Oxford-IIIT Pet Dataset**

El conjunto de datos original contiene imágenes de perros y gatos con diferentes condiciones de iluminación, posturas, fondos y características visuales.

Para este proyecto se seleccionaron exclusivamente las razas de perros.

| Característica | Cantidad |
|---|---:|
| Imágenes originales | 7.390 |
| Imágenes de perros seleccionadas | 4.990 |
| Razas de perros | 25 |
| Imágenes por raza | 199–200 |
| Resolución de entrada | 164 × 164 |
| Canales | RGB |

### Balance de clases

El conjunto de datos presenta una distribución prácticamente uniforme entre las 25 razas.

Cada clase contiene entre 199 y 200 imágenes, por lo que no fue necesario aplicar técnicas de sobremuestreo, submuestreo ni ponderación de clases.

Esta distribución permite realizar una comparación equilibrada entre los modelos implementados.

---

## 4. Preparación de los datos

Se aplicaron los siguientes procedimientos:

1. Filtrado de las imágenes correspondientes a las 25 razas caninas.
2. División estratificada del conjunto de datos.
3. Redimensionamiento de imágenes a 164 × 164 píxeles.
4. Conversión de imágenes al formato `float32`.
5. Normalización de los valores de píxeles al rango [0, 1].
6. Codificación de las etiquetas mediante `LabelEncoder`.
7. Aplicación de Data Augmentation durante el entrenamiento.

### División del dataset

| Conjunto | Imágenes |
|---|---:|
| Entrenamiento | 3.992 |
| Prueba | 998 |
| Validación | 15 % del conjunto de entrenamiento |

Se utilizó una partición estratificada para conservar la proporción de las diferentes razas en los conjuntos de datos.

### Data Augmentation

Se utilizaron las siguientes transformaciones para aumentar la diversidad de las imágenes:

- Flip horizontal.
- Rotación de hasta ±0,15.
- Zoom de hasta ±10 %.
- Ajuste de contraste de 0,1.

Estas transformaciones se aplican durante el entrenamiento con el propósito de mejorar la capacidad de generalización de los modelos.

---

## 5. Modelos implementados

Se desarrollaron tres modelos principales para comparar diferentes enfoques de clasificación.

### 5.1. MLP Base

Modelo basado en una red neuronal de capas densas.

Arquitectura general:

- Flatten.
- Dense de 256 neuronas.
- Dense de 128 neuronas.
- Capa de salida Softmax.

Cuenta con aproximadamente 20,7 millones de parámetros entrenables.

Se utiliza como modelo de referencia para comparar su rendimiento frente a las redes convolucionales.

### 5.2. CNN Base

Red neuronal convolucional diseñada para aprender características espaciales de las imágenes.

Características principales:

- Cuatro bloques convolucionales.
- Filtros desde 32 hasta 256.
- Capas de pooling.
- Clasificación mediante Softmax.
- Aproximadamente 6,9 millones de parámetros entrenables.

Este modelo permite aprender patrones visuales como texturas, formas y características propias de las razas.

### 5.3. CNN Regularizada – Experimento 2

Modelo convolucional que incorpora técnicas de regularización para reducir el sobreajuste y mejorar la generalización.

Configuración:

- Arquitectura CNN.
- Dropout de 0,25 y 0,35.
- Learning Rate de 0,0003.
- Batch Size de 32.
- Data Augmentation.
- Early Stopping.
- ReduceLROnPlateau.
- Máximo de 25 épocas.

Cuenta con aproximadamente 6,9 millones de parámetros entrenables.

Esta configuración fue seleccionada como la mejor alternativa del laboratorio de regularización debido a sus resultados de validación.

---

## 6. Experimentos de regularización

Se compararon diferentes configuraciones de regularización para identificar una alternativa que permitiera mejorar el rendimiento de la CNN.

El Experimento 2, configurado con Dropout de 0,25 y 0,35, obtuvo el mejor resultado de validación y fue seleccionado para la comparación final.

La experimentación permitió evaluar el efecto de las técnicas de regularización sobre el aprendizaje y la capacidad de generalización del modelo.

---

## 7. Resultados y evaluación

Para evaluar los modelos se utilizaron diferentes métricas de clasificación, permitiendo analizar tanto la precisión general como el comportamiento de las predicciones.

### Comparación final de modelos

| Modelo | Accuracy | Top-5 | F1 Macro | ROC-AUC |
|---|---:|---:|---:|---:|
| MLP Base | 14,2 % | 43,1 % | 10,0 % | 0,70 |
| CNN Base | 20,1 % | 59,2 % | 18,1 % | 0,80 |
| CNN Regularizada Exp 2 | **24,6 %** | **66,1 %** | **22,6 %** | **0,83** |

Los resultados corresponden a la comparación final reportada para los tres modelos sobre el conjunto de prueba.

### Interpretación de los resultados

La CNN Regularizada Exp 2 obtuvo el mejor rendimiento general.

Entre los principales resultados se destacan:

- Superó al MLP Base en 10,3 puntos porcentuales de Accuracy.
- Superó a la CNN Base en 4,4 puntos porcentuales de Accuracy.
- Alcanzó un Top-5 Accuracy de 66,1 %.
- Obtuvo un F1 Macro de 22,6 %.
- Presentó un ROC-AUC OVR de 0,83.

A pesar de las mejoras obtenidas, el rendimiento todavía presenta limitaciones para realizar una clasificación automática confiable de las 25 razas.

---

## 8. Análisis de errores y confusiones

Se realizó una auditoría visual de las predicciones para identificar las razas que el modelo confunde con mayor frecuencia.

Entre las principales confusiones identificadas se encuentran:

| Raza real | Raza predicha | Casos |
|---|---|---:|
| Great Pyrenees | Samoyed | 22 |
| Newfoundland | Scottish Terrier | 15 |
| Scottish Terrier | Newfoundland | 13 |
| Beagle | Saint Bernard | 10 |

Estos errores permiten observar que algunas razas presentan características visuales similares, especialmente en el pelaje, la coloración, las proporciones y los rasgos faciales.

También se analizaron fotografías de predicciones correctas e incorrectas para comprender mejor el comportamiento de los modelos.

---

## 9. Explicabilidad mediante XAI

Se incorporaron técnicas de inteligencia artificial explicable (Explainable Artificial Intelligence, XAI) para comprender qué regiones de las imágenes influyen en las predicciones.

### LIME

Permite identificar las regiones relevantes de una imagen para explicar una predicción del modelo.

### Grad-CAM

Genera mapas de activación que permiten visualizar las zonas de la imagen que influyen en las decisiones de una red neuronal convolucional.

Estas técnicas se utilizaron para comparar el comportamiento de los modelos y analizar si prestan atención al animal o a elementos del entorno.

---

## 10. Tecnologías utilizadas

Las principales herramientas y bibliotecas utilizadas en el desarrollo del proyecto son:

- Python.
- Jupyter Notebook.
- TensorFlow / Keras.
- NumPy.
- Pandas.
- Scikit-learn.
- Matplotlib.
- Deep Learning.
- Redes neuronales convolucionales.
- LIME.
- Grad-CAM.

---

## 11. Reproducibilidad

Para mantener la reproducibilidad del experimento se estableció una semilla global:

```python
SEED = 36
```

Se fijaron las semillas de las siguientes bibliotecas:

- Random.
- NumPy.
- TensorFlow.

También se mantuvieron las mismas condiciones de división y preprocesamiento para comparar los modelos.

---

## 12. Estructura del proyecto

La siguiente estructura representa una organización recomendada para el repositorio:

```text
Clasificacion-Razas-Caninas/
│
├── README.md
│
├── notebooks/
│   └── TAML_examen_final_modelos_clasificacion.ipynb
│
├── presentacion/
│   └── Clasificacion_Razas_Caninas.pptx
│
├── resultados/
│   ├── graficos/
│   ├── metricas/
│   └── visualizaciones_xai/
│
└── requirements.txt
```

Los directorios de resultados deben contener los archivos generados durante la ejecución del notebook, cuando estén disponibles.

---

## 13. Ejecución del proyecto

### Requisitos previos

- Python instalado.
- Jupyter Notebook.
- Bibliotecas necesarias para ejecutar el notebook.
- Acceso al dataset Oxford-IIIT Pet.

### Instalación

Clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
```

Ingresar al directorio:

```bash
cd Clasificacion-Razas-Caninas
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Abrir Jupyter Notebook:

```bash
jupyter notebook
```

Abrir el notebook principal y ejecutar las celdas en orden.

**Nota:** Es necesario disponer del dataset Oxford-IIIT Pet y configurar su ruta de acceso de acuerdo con las indicaciones del notebook.

---

## 14. Limitaciones y mejoras futuras

El proyecto presenta oportunidades de mejora que podrían explorarse en futuras etapas:

- Incorporar una mayor cantidad de imágenes por raza.
- Utilizar modelos preentrenados mediante Transfer Learning.
- Experimentar con arquitecturas como ResNet o EfficientNet.
- Aumentar la resolución de las imágenes.
- Mejorar los recortes centrados en el animal.
- Ajustar los hiperparámetros.
- Realizar validación cruzada.
- Evaluar el modelo con nuevos conjuntos de imágenes independientes.

---

## 15. Conclusiones

Este proyecto permitió desarrollar y comparar diferentes arquitecturas de Deep Learning para la clasificación de 25 razas de perros.

Los resultados muestran que las redes convolucionales presentan un mejor rendimiento que el modelo MLP, destacando la CNN Regularizada Exp 2 como la mejor alternativa de la comparación final.

Además, mediante el análisis de errores y las técnicas LIME y Grad-CAM fue posible estudiar el comportamiento de los modelos y comprender algunas de las dificultades que aparecen durante la clasificación.

El trabajo demuestra la importancia de combinar métricas cuantitativas con análisis visual y técnicas de explicabilidad para evaluar modelos de inteligencia artificial.

---

## Información académica

**Asignatura:** TLY1102 – Técnicas Avanzadas de Machine Learning I.

**Evaluación:** Evaluación Final Transversal.

**Dataset:** Oxford-IIIT Pet Dataset.

**Área:** Inteligencia Artificial y Deep Learning.
