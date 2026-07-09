from pathlib import Path
import sys
import pandas as pd
from joblib import dump
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.loader import load_dataset
from Archivos.preprocesamiento import preprocess_spanish
from Archivos.runtime_config import OUTPUT_ROOT, ensure_output_tree


def identity(x):
    return x

def passthrough(x):
    return x

TEXT_COL = "Text"

ensure_output_tree()
df = load_dataset()
texts = df[TEXT_COL].astype(str)


tokens = texts.apply(preprocess_spanish)


vectorizer = TfidfVectorizer(
    tokenizer=identity,        
    preprocessor=passthrough,
    token_pattern=None,        
    lowercase=False,
    ngram_range=(1, 2),
    max_features=50000,
    sublinear_tf=True,
    min_df=2
)

X_tfidf = vectorizer.fit_transform(tokens)


dump(vectorizer, OUTPUT_ROOT / "tfidf_vectorizer.joblib")
sparse.save_npz(OUTPUT_ROOT / "tfidf_X.npz", X_tfidf)

print("Proceso terminado: ")
print(" - Vectorizador: tfidf_vectorizer.joblib")
print(" - Matriz:       tfidf_X.npz")
print(" - Shape:", X_tfidf.shape)
