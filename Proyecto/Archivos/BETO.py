from pathlib import Path
import sys
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.loader import load_dataset
from Archivos.preprocesamiento import preprocess_spanish
from Archivos.runtime_config import OUTPUT_ROOT, ensure_output_tree


TEXT_COL   = "Text"
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"

ensure_output_tree()


df = load_dataset()
texts = df[TEXT_COL].astype(str).tolist()


texts = [" ".join(preprocess_spanish(t)) for t in texts]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()


@torch.no_grad()
def get_beto_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding="max_length"
    ).to(device)

    outputs = model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
    return embedding


embeddings = []
for text in tqdm(texts, desc="Generando embeddings BETO"):
    emb = get_beto_embedding(text)
    embeddings.append(emb)

X_beto = np.vstack(embeddings)
print("BETO embeddings shape:", X_beto.shape)


output_path = OUTPUT_ROOT / "beto_embeddings.npy"
np.save(output_path, X_beto)
print("Embeddings BETO guardados en:", output_path)
