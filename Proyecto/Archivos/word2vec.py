from pathlib import Path
import sys
import numpy as np
from tqdm import tqdm
from gensim.models import Word2Vec

PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.loader import load_dataset
from Archivos.preprocesamiento import preprocess_spanish
from Archivos.runtime_config import OUTPUT_ROOT, ensure_output_tree



TEXT_COL    = "Text"


VEC_SIZE   = 700
WINDOW     = 5
MIN_CNT    = 2
EPOCHS     = 10
SG         = 1       
NEG        = 10
SEED       = 42
N_WORKERS  = 4



def ensure_output_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def doc_embedding_mean(tokens, w2v: Word2Vec):

    vecs = []
    for w in tokens:
        if w in w2v.wv:
            vecs.append(w2v.wv[w])
    if not vecs:
        return np.zeros(w2v.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)



def main():
    ensure_output_tree()
    ensure_output_dir(OUTPUT_ROOT)


    df = load_dataset()
    texts = df[TEXT_COL].astype(str).tolist()
    tokens_all = [preprocess_spanish(t) for t in texts]


    w2v = Word2Vec(
        sentences=tokens_all,
        vector_size=VEC_SIZE,
        window=WINDOW,
        min_count=MIN_CNT,
        workers=N_WORKERS,
        sg=SG,
        negative=NEG,
        epochs=EPOCHS,
        seed=SEED
    )


    w2v_path = OUTPUT_ROOT / "word2vec_model.bin"
    w2v.save(str(w2v_path))
    print("Modelo W2V guardado en:", w2v_path)


    X_w2v_mean = np.vstack([
        doc_embedding_mean(t, w2v) for t in tqdm(tokens_all, desc="W2V mean")
    ])


    out_path = OUTPUT_ROOT / "w2v_mean.npy"
    np.save(out_path, X_w2v_mean)
    print("Embeddings W2V (promedio) guardados en:", out_path, "| Shape:", X_w2v_mean.shape)


if __name__ == "__main__":
    main()
