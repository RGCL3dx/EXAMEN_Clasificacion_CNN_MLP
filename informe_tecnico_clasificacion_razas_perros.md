# Informe técnico: Pipeline de clasificación de razas de perros (MLP vs CNN)

**Alumnos:** Ronald Cerda, Francisco Fierro e Ignacio Rodríguez
**Profesora:** Jazna Meza
**Asignatura:** Técnicas avanzadas de machine learning
**Dataset:** Oxford-IIIT Pet
**Notebook de referencia:** `TAML_examen_final_modelos_clasificacion.ipynb`

---

## 1. Descripción del problema de negocio

La empresa ya tenía dos modelos de clasificación de imágenes, un **MLP** y una **CNN**. Ambos estaban en cuadernos distintos y desorganizados, por lo que no se podían comparar de forma justa ni reproducir.

El problema no es solo entrenar un clasificador. Se necesita **un pipeline único y reproducible** que cargue los datos, los analice, los preprocese, entrene y evalúe los modelos, audite su comportamiento (XAI) y permita elegir el mejor.

La tarea de clasificación concreta es identificar la **raza de un perro** a partir de una imagen (25 razas).

## 2. Objetivos del proyecto

**Objetivo general:** construir un pipeline integrado que permita comparar MLP y CNN bajo las mismas condiciones y seleccionar el mejor modelo.

**Objetivos específicos:**

- Cargar y analizar el dataset Oxford-IIIT Pet.
- Preprocesar imágenes y etiquetas sin fuga de datos.
- Construir modelos base (MLP y CNN) como referencia.
- Probar técnicas de regularización en la CNN y elegir la mejor configuración.
- Evaluar los modelos con métricas de clasificación y curvas de aprendizaje.
- Auditar su comportamiento con matrices de confusión, LIME y Grad-CAM.

## 3. Definición de KPIs

El notebook no fija metas numéricas. Las métricas utilizadas para medir el desempeño fueron:

| KPI | Para qué se usa |
| :--- | :--- |
| Accuracy (Top-1) | Porcentaje de imágenes con la raza correcta. |
| Top-5 Accuracy | Porcentaje de casos donde la raza correcta está entre las 5 más probables. |
| Precision, Recall y F1 (macro) | Desempeño promedio entre las 25 razas. El F1 Macro se usó para ordenar la tabla final. |
| ROC-AUC (OVR, macro) | Capacidad de separar cada raza del resto. |
| Brecha Train–Validation | Indicador de sobreajuste. |
| Tiempo de entrenamiento y parámetros | Costo computacional de cada modelo. |

Para elegir la CNN regularizada se dio prioridad al rendimiento en validación, luego a la pérdida de validación y a la brecha.

## 4. Fuentes de datos

- **Oxford-IIIT Pet Dataset**, descargado con `kagglehub` (`tanlikesmath/the-oxfordiiit-pet-dataset`).
- Incluye imágenes y *trimaps* (máscaras de segmentación). Los trimaps se asociaron a las 7.390 imágenes, pero **no se usaron para entrenar**.
- La raza y la especie se obtienen del nombre del archivo (mayúscula inicial = gato, minúscula = perro).

## 5. Preparación y análisis exploratorio (EDA)

**Hallazgos del EDA**

| Aspecto | Resultado |
| :--- | :--- |
| Imágenes totales | 7.390 (4.990 perros y 2.400 gatos) |
| Razas totales | 37 (25 de perro y 12 de gato) |
| Imagen de muestra | 333 × 500 px, 3 canales, `uint8` |
| Clases objetivo | 25 razas de perro |
| Balance de clases | Casi balanceado: las razas más frecuentes tienen 200 imágenes y el conjunto de prueba tiene 40 por raza (38 en una) |

**Preparación**

1. Se filtraron solo las imágenes de perros (4.990).
2. Se redimensionaron a **164 × 164 × 3**.
3. División estratificada **80/20** (semilla 36): **3.992 en entrenamiento y 998 en prueba**.
4. Normalización de píxeles a [0, 1].
5. `LabelEncoder` ajustado **solo con el entrenamiento**, para evitar fuga de datos.
6. En el entrenamiento se reservó un **15 % para validación**.
7. *Data Augmentation* (volteo, rotación, zoom y contraste), activo solo al entrenar la CNN regularizada.

## 6. Metodología (CRISP-DM)

El notebook no nombra CRISP-DM de forma explícita. Su desarrollo se puede ordenar en estas fases:

| Fase CRISP-DM | Qué se hizo en el notebook |
| :--- | :--- |
| Comprensión del negocio | Necesidad de unificar MLP y CNN en un solo pipeline. |
| Comprensión de los datos | Carga, EDA, distribución de razas y muestras visuales. |
| Preparación de los datos | Filtro de perros, redimensionado, normalización, split estratificado y codificación. |
| Modelado | MLP Base, CNN Base y tres experimentos de CNN regularizada. |
| Evaluación | Métricas, curvas, matrices de confusión, diagnóstico de generalización y XAI. |
| Despliegue | No se realizó. |

## 7. Desarrollo de los modelos

Todos los modelos usan Adam, pérdida `sparse_categorical_crossentropy` y salida softmax de 25 clases.

| Modelo | Arquitectura | Parámetros |
| :--- | :--- | :--- |
| **MLP Base** | Flatten → Dense 256 → Dense 128 → Softmax | 20.692.505 |
| **CNN Base** | 4 bloques Conv2D (32, 64, 128, 256 filtros) con pooling → Dense 256 → Softmax | 6.948.697 |
| **CNN Regularizada** | Misma CNN, más Data Augmentation y Dropout (BatchNorm opcional) | 6.948.697 (6.950.617 con BatchNorm) |

Los modelos base usaron learning rate de 1e-4, sin regularización.

## 8. Optimización de hiperparámetros

Se hicieron **tres experimentos manuales** sobre la CNN regularizada (máximo 25 épocas, con EarlyStopping y ReduceLROnPlateau). No se usó búsqueda automática.

| Experimento | Dropout (conv/densa) | Aumento de datos (rot./zoom/contraste) | Learning rate | Batch | BatchNorm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Exp 1 | 0.30 / 0.40 | 0.15 / 0.10 / 0.10 | Adam por defecto | 32 | No |
| Exp 2 | 0.25 / 0.35 | 0.15 / 0.10 / 0.10 | 3e-4 | 32 | No |
| Exp 3 | 0.35 / 0.50 | 0.20 / 0.15 / 0.15 | 5e-4 | 64 | Sí |

**Resultados de los experimentos**

| Experimento | Épocas | Mejor época | Val. Acc | Val. Loss | Brecha | Test Acc | F1 Macro | Tiempo (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Exp 1 | 25/25 | 23 | 22,04 % | 2,6127 | 3,40 pp | 24,65 % | 22,76 % | 159,1 |
| **Exp 2** | 23/25 | 17 | **28,21 %** | **2,4557** | 3,17 pp | **27,66 %** | **25,88 %** | 148,6 |
| Exp 3 | 25/25 | 25 | 20,37 % | 2,7422 | 3,36 pp | 21,14 % | 19,52 % | 249,4 |

Se eligió el **Exp 2** por tener la mejor accuracy y la menor pérdida en validación.

Exp 1 y Exp 3 llegaron al límite de 25 épocas con su mejor resultado en las últimas épocas. Esto puede deberse a que aún estaban aprendiendo cuando se detuvo el entrenamiento.

## 9. Evaluación de resultados

Se entrenaron de nuevo los tres modelos y se evaluaron en las **998 imágenes de prueba**.

| Modelo | Accuracy | Top-5 | Precision | Recall | F1 Macro | ROC-AUC | Val. Acc | Brecha | Tiempo (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNN Regularizada Exp 2** | **24,55 %** | **66,13 %** | **24,73 %** | **24,53 %** | **22,59 %** | **0,829** | **26,04 %** | 2,96 pp | 158,6 |
| CNN Base | 20,14 % | 59,22 % | 19,51 % | 20,12 % | 18,13 % | 0,797 | 21,54 % | 5,02 pp | 88,6 |
| MLP Base | 14,23 % | 43,09 % | 12,05 % | 14,20 % | 9,98 % | 0,701 | 11,35 % | 16,97 pp | 42,4 |

La CNN regularizada obtuvo 245 aciertos, la CNN Base 201 y el MLP Base 142.

**Comentarios sobre los resultados**

- La CNN Regularizada fue la mejor en todas las métricas. Esto puede deberse a que las convoluciones capturan mejor la forma de la imagen que un MLP, y a que la regularización ayuda a generalizar.
- El MLP Base mostró la mayor brecha entre entrenamiento y validación (16,97 pp).
- En la ejecución final el Exp 2 bajó de 27,66 % a 24,55 % en prueba respecto de la etapa de experimentos. Esto puede deberse a la aleatoriedad del entrenamiento, ya que los modelos se construyeron antes de fijar la semilla dentro del ciclo de entrenamiento.

**Diagnóstico de generalización (orientativo)**

| Modelo | Mejor época | Train Acc | Val. Acc | Brecha | Diagnóstico |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MLP Base | 13 | 28,32 % | 11,35 % | 16,97 pp | Posible sobreajuste |
| CNN Base | 5 | 26,55 % | 21,54 % | 5,02 pp | Posible subajuste |
| CNN Regularizada Exp 2 | 16 | 29,00 % | 26,04 % | 2,96 pp | Posible subajuste |

**Errores más frecuentes**

- **CNN Regularizada Exp 2:** Great Pyrenees → Samoyed (22 casos), Newfoundland → Scottish Terrier (15), Scottish Terrier → Newfoundland (13), Beagle → Saint Bernard (10) y Havanese → Samoyed (10).
- **MLP Base:** la mayoría de sus errores frecuentes terminan predichos como Pomeranian o Newfoundland.

**Auditoría XAI**

Se generó una explicación por modelo: LIME para el MLP y Grad-CAM (última capa convolucional, `Convolucion_3`) para las dos CNN. Son ejemplos puntuales sobre una sola imagen de prueba, por lo que **no son concluyentes** sobre el comportamiento general. El propio notebook advierte que estas explicaciones son aproximaciones.

## 10. Conclusiones, limitaciones y recomendaciones

### Conclusiones

- Se logró un pipeline único y reproducible que cubre desde la carga de datos hasta la comparación final y la auditoría XAI.
- La **CNN Regularizada Exp 2** fue el mejor modelo, seguida de la CNN Base y del MLP Base.
- El mejor modelo alcanza 24,55 % de accuracy en 25 clases. Es superior al azar (≈ 4 %), pero sigue siendo un desempeño bajo.
- Esto justifica tratar el resultado como una **línea base del pipeline** y no como una solución final.

### Limitaciones

- Rendimiento absoluto bajo en todos los modelos.
- Modelos entrenados desde cero, con 3.992 imágenes de entrenamiento y un máximo de 25 épocas.
- Solo tres experimentos manuales, con una ejecución por configuración.
- Una única partición entrenamiento/prueba.
- Explicaciones XAI basadas en una sola imagen por modelo.
- Los trimaps no se aprovecharon y no hubo fase de despliegue.

### Recomendaciones

Las mejoras propuestas en el notebook son:

1. **Aumentar la cantidad y diversidad de datos** por raza (ángulos, fondos, iluminación y posturas).
2. **Optimizar hiperparámetros** (learning rate, batch size, Dropout y aumento de datos).
3. **Aumentar la resolución de entrada** para conservar detalles de pelaje, rostro y proporciones.
4. **Usar hardware con mayor capacidad** (GPU y memoria) para entrenamientos más largos y más experimentos.

Esto justifica continuar el proyecto con nuevas iteraciones antes de considerar el modelo para un uso real.
