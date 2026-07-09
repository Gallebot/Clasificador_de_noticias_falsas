# Clasificador de noticias falsas en español

Este proyecto implementa un sistema para clasificar noticias en español en dos categorías:

- `real`
- `fake`

El objetivo es comparar distintos enfoques de procesamiento de lenguaje natural para detectar noticias falsas a partir del contenido textual.

## Enfoques del proyecto

El repositorio trabaja con tres familias de modelos:

- modelos clásicos con `TF-IDF`
- modelos secuenciales con `Word2Vec`, `LSTM` y `BiLSTM`
- un modelo Transformer basado en `BETO`

Esto permite contrastar soluciones tradicionales de aprendizaje automático con arquitecturas neuronales más modernas.

## Tipo de datos que usa

El proyecto está preparado para trabajar con datasets en formato `CSV`.

Las columnas principales son:

- `Text`: contiene el texto de la noticia
- `class`: contiene la etiqueta numérica

La codificación usada en el proyecto es:

- `0 = real`
- `1 = fake`

Cada fila representa una noticia independiente.

## Dataset activo

La configuración actual del repositorio apunta al dataset balanceado:

`Datasets_Prueba/dataset_final_minimo.csv`

Ese archivo funciona como base principal para entrenamiento y evaluación.

## Organización general

```text
Clasificador de noticias/
├─ Datasets_Prueba/
│  ├─ dataset_final.csv
│  ├─ dataset_final_minimo.csv
│  └─ datasets fuente
├─ Proyecto/
│  ├─ Archivos/
│  │  ├─ loader.py
│  │  ├─ preprocesamiento.py
│  │  ├─ TF-IDF.py
│  │  ├─ word2vec.py
│  │  ├─ visuales_td.py
│  │  └─ Modelos/
│  │     ├─ Clasicos/
│  │     ├─ Secuenciales/
│  │     └─ Transformers/
│  ├─ Data/
│  └─ Prueba/
├─ Colab_pipeline.ipynb
├─ requirements.txt
├─ requirements_colab.txt
└─ README.md
```

## Componentes principales

- [loader.py](C:/Users/luisl/Documents/Clasificador%20de%20noticias/Proyecto/Archivos/loader.py): carga el dataset y separa textos y etiquetas.
- [preprocesamiento.py](C:/Users/luisl/Documents/Clasificador%20de%20noticias/Proyecto/Archivos/preprocesamiento.py): limpia y normaliza texto en español.
- `TF-IDF.py`: genera representaciones vectoriales clásicas.
- `word2vec.py`: entrena embeddings distribucionales.
- `Modelos/Clasicos/`: contiene entrenamiento y visualización de modelos clásicos.
- `Modelos/Secuenciales/`: contiene entrenamiento y visualización de LSTM y BiLSTM.
- `Modelos/Transformers/`: contiene el ajuste fino del modelo BETO.
- `Prueba/`: contiene scripts para probar noticias nuevas con el modelo entrenado.

## Alcance del sistema

El sistema está diseñado para recibir texto en español y producir una predicción binaria acompañada por probabilidades de confianza. Puede utilizarse para:

- experimentar con distintos enfoques de clasificación
- comparar desempeño entre modelos
- probar noticias nuevas de forma individual o por lote
- reutilizar datasets en formato estructurado

## Cómo ejecutar la clasificación desde cero

Si solo quieres clasificar noticias nuevas y no volver a entrenar los modelos, necesitas contar con la carpeta:

`Proyecto/Data/Salidas`

Esa carpeta debe contener los archivos generados del modelo ya entrenado, especialmente los pesos y reportes del modelo Transformer. Si esa carpeta no existe o está incompleta, el proyecto no podrá hacer inferencia directamente y tendrías que volver a entrenar.

### 1. Clonar o descargar el proyecto

Descarga el repositorio completo en tu equipo y colócate dentro de la carpeta principal:

```powershell
cd "C:\ruta\al\proyecto\Clasificador de noticias"
```

### 2. Crear y activar un entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instalar dependencias

```powershell
pip install -r requirements.txt
```

### 4. Verificar que exista la carpeta de salidas

Antes de clasificar, confirma que el proyecto ya tenga los artefactos entrenados en:

`Proyecto/Data/Salidas`

En particular, debe existir la ruta del modelo Transformer y sus checkpoints dentro de:

`Proyecto/Data/Salidas/modelos/Transformers`

### 5. Clasificar una sola noticia por texto

Usa este comando:

```powershell
python Proyecto/Prueba/predict_beto.py --text "Aquí va el texto de la noticia"
```

El script devuelve:

- el texto enviado
- la clase predicha
- la etiqueta `real` o `fake`
- la probabilidad para cada clase

### 6. Clasificar varias noticias desde un CSV

El archivo de entrada debe estar en formato `CSV` y tener una columna llamada `Text`.

Ejemplo:

```csv
Text
"El gobierno anunció nuevas medidas económicas."
"Circula en redes una supuesta cura milagrosa sin evidencia."
```

Luego ejecuta:

```powershell
python Proyecto/Prueba/predict_beto.py --input-csv Proyecto/Prueba/noticias_ejemplo.csv --output-csv Proyecto/Prueba/predicciones_ejemplo.csv
```

El archivo de salida contendrá:

- `Text`
- `pred_class`
- `pred_label`
- `prob_real`
- `prob_fake`

## Nota sobre la carpeta de salidas

Las salidas de entrenamiento, reportes y modelos generados se almacenan dentro de `Proyecto/Data/Salidas`, pero esos artefactos no forman parte central de la explicación del repositorio y pueden regenerarse cuando se entrena nuevamente o descargándolos de 
https://drive.google.com/drive/folders/1juR9jQg-03hZys3oTN--vV5FjWH14BAF?usp=sharing
