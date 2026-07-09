# Clasificador de noticias falsas en español

Este proyecto compara tres enfoques para clasificar noticias falsas en español:

- modelos clásicos con `TF-IDF`
- modelos secuenciales con `Word2Vec + LSTM / BiLSTM`
- un Transformer basado en `BETO`

La configuración actual del repositorio ya está ajustada para trabajar con el dataset balanceado:

`Datasets_Prueba/dataset_final_minimo.csv`

## Estructura

```text
Clasificador de noticias/
├─ Datasets_Prueba/
│  ├─ dataset_final.csv
│  ├─ dataset_final_minimo.csv
│  └─ otros datasets fuente
├─ Proyecto/
│  ├─ Archivos/
│  │  ├─ TF-IDF.py
│  │  ├─ word2vec.py
│  │  ├─ BETO.py
│  │  ├─ loader.py
│  │  ├─ runtime_config.py
│  │  └─ Modelos/
│  │     ├─ Clasicos/
│  │     ├─ Secuenciales/
│  │     └─ Transformers/
│  └─ Data/
│     ├─ fakes1000.csv
│     └─ Salidas/   (generado al entrenar; ignorado por git)
├─ Colab_pipeline.ipynb
├─ requirements.txt
├─ requirements_colab.txt
└─ README.md
```

## Recomendación de uso

La ruta más práctica para este repositorio es:

- `VS Code / Python local` para revisar y editar código
- `Google Colab` para entrenar, sobre todo `Transformers`

El archivo recomendado para Colab es:

- `Colab_pipeline.ipynb`

## Preparación en Colab

1. Sube toda la carpeta `Clasificador de noticias` a tu Google Drive.
2. Abre `Colab_pipeline.ipynb` en Colab.
3. Selecciona:
   - `Python 3`
   - `GPU T4` si es la disponible
4. Ejecuta primero las celdas de preparación:
   - montar Drive
   - `cd` a la carpeta del proyecto
   - `nvidia-smi`
   - instalación de dependencias
   - verificación del entorno

La instalación correcta en Colab es:

```bash
!pip install -q -r requirements_colab.txt
```

No uses `requirements.txt` en Colab, porque ese archivo viene de un entorno local y puede chocar con paquetes preinstalados de Google Colab.

## Verificación del entorno

Después de instalar dependencias, ejecuta:

```bash
!python Proyecto/Archivos/check_runtime.py
```

La salida esperada debe confirmar:

- dataset encontrado
- `PyTorch CUDA: True`
- GPU visible, por ejemplo `Tesla T4`
- TensorFlow viendo una GPU

## Orden de ejecución

### 1. Modelos clásicos

```bash
!python Proyecto/Archivos/TF-IDF.py
!python Proyecto/Archivos/Modelos/Clasicos/train.py
!python Proyecto/Archivos/Modelos/Clasicos/visual.py
```

### 2. Modelos secuenciales

```bash
!python Proyecto/Archivos/word2vec.py
!python Proyecto/Archivos/Modelos/Secuenciales/train.py
!python Proyecto/Archivos/Modelos/Secuenciales/visual.py
```

### 3. Transformers

Antes de entrenar Transformers en Colab, desactiva `wandb`:

```python
%env WANDB_DISABLED=true
```

Luego ejecuta:

```bash
!python Proyecto/Archivos/Modelos/Transformers/train.py
!python Proyecto/Archivos/Modelos/Transformers/visual.py
```

### 4. Comparativa global

```bash
!python Proyecto/Archivos/visuales_td.py
```

## Dónde se guardan las salidas

Las salidas generadas se escriben en:

- `Proyecto/Data/Salidas/modelos`
- `Proyecto/Data/Salidas/reportes_clasicos`
- `Proyecto/Data/Salidas/reportes_secuenciales`
- `Proyecto/Data/Salidas/reportes_transformers`

Esas salidas están ignoradas por git en este repositorio para no subir artefactos pesados generados automáticamente.

## Dataset usado por defecto

La ruta del dataset activo se centraliza en:

- `Proyecto/Archivos/runtime_config.py`

El valor por defecto es:

`Datasets_Prueba/dataset_final_minimo.csv`

Si quieres usar otro dataset en Colab y tiene columnas `Text` y `class`, puedes cambiarlo temporalmente así:

```python
%env NEWS_DATASET_PATH=/content/drive/MyDrive/Clasificador de noticias/Datasets_Prueba/mi_dataset.csv
```

## Archivos importantes

- `Proyecto/Archivos/loader.py`: carga dataset y etiquetas
- `Proyecto/Archivos/TF-IDF.py`: genera la representación TF-IDF
- `Proyecto/Archivos/word2vec.py`: entrena Word2Vec
- `Proyecto/Archivos/Modelos/Clasicos/train.py`: entrena SVM, Regresión Logística y Random Forest
- `Proyecto/Archivos/Modelos/Secuenciales/train.py`: entrena LSTM y BiLSTM
- `Proyecto/Archivos/Modelos/Transformers/train.py`: fine-tuning de BETO

## Qué subir al repositorio

Conviene subir:

- código fuente
- datasets base que sí quieras compartir
- `Colab_pipeline.ipynb`
- `requirements.txt`
- `requirements_colab.txt`
- este `README.md`

No conviene subir:

- `.venv`
- `.agents`
- `__pycache__`
- `Proyecto/Data/Salidas`
- artefactos pesados de entrenamiento generados automáticamente

## Nota final

El notebook antiguo:

- `Proyecto/Archivos/Modelos/Transformers/Transforme_0.ipynb`

queda como referencia histórica. La ruta recomendada actualmente es usar los scripts `train.py` y `visual.py`, que ya fueron ajustados para este repositorio.
