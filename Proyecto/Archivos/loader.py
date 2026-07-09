import pandas as pd
from scipy import sparse
from Archivos.runtime_config import DATASET_PATH, OUTPUT_ROOT

TFIDF_PATH = OUTPUT_ROOT / "tfidf_X.npz"

def load_dataset():
    df = pd.read_csv(DATASET_PATH)
    df["Text"] = df["Text"].astype(str)
    df["class"] = df["class"].astype(int)
    return df


def load_texts_and_labels():
    df = load_dataset()
    return df["Text"].tolist(), df["class"].values


def load_tfidf_and_labels():
    X = sparse.load_npz(TFIDF_PATH)
    _, y = load_texts_and_labels()
    return X, y
