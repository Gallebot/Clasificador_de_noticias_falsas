from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.runtime_config import OUTPUT_ROOT


REPORT_PATH = OUTPUT_ROOT / "reportes_transformers" / "report_transformers.csv"
DEFAULT_MODEL_DIR = OUTPUT_ROOT / "modelos" / "Transformers" / "beto_lr5e-05_bs8" / "final"
LABEL_MAP = {0: "real", 1: "fake"}
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"


def has_any_tokenizer_files(path: Path) -> bool:
    return any(
        (path / filename).exists()
        for filename in ("tokenizer.json", "vocab.txt")
    )


def has_model_weights(path: Path) -> bool:
    return any(
        (path / filename).exists()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )


def has_full_transformers_bundle(path: Path) -> bool:
    return (path / "config.json").exists() and has_model_weights(path) and has_any_tokenizer_files(path)


def select_checkpoint_dir(model_dir: Path) -> Path:
    if has_model_weights(model_dir):
        return model_dir

    parent_dir = model_dir.parent
    checkpoints = sorted(
        (
            candidate for candidate in parent_dir.glob("checkpoint-*")
            if candidate.is_dir() and has_model_weights(candidate)
        ),
        key=lambda path: int(path.name.split("-")[-1]) if path.name.split("-")[-1].isdigit() else -1,
    )
    if checkpoints:
        return checkpoints[-1]
    return model_dir


def resolve_model_dir() -> Path:
    if REPORT_PATH.exists():
        report_df = pd.read_csv(REPORT_PATH)
        if not report_df.empty and "model_dir" in report_df.columns:
            model_dir = OUTPUT_ROOT / str(report_df.iloc[0]["model_dir"])
            if model_dir.exists():
                return model_dir
    return DEFAULT_MODEL_DIR


def load_model(model_dir: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = select_checkpoint_dir(model_dir)

    tokenizer_source = MODEL_NAME
    if has_full_transformers_bundle(model_dir):
        tokenizer_source = str(model_dir)
    elif has_full_transformers_bundle(checkpoint_dir):
        tokenizer_source = str(checkpoint_dir)

    config_source = str(model_dir) if (model_dir / "config.json").exists() else MODEL_NAME
    weights_source = str(checkpoint_dir)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    config = AutoConfig.from_pretrained(config_source, num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(weights_source, config=config)
    model.to(device)
    model.eval()
    return tokenizer, model, device, checkpoint_dir


@torch.no_grad()
def predict_texts(
    texts: Iterable[str],
    tokenizer,
    model,
    device,
    max_length: int = 256,
):
    texts = list(texts)
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length,
    ).to(device)

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

    rows = []
    for text, prob in zip(texts, probs):
        pred_id = int(prob.argmax())
        rows.append(
            {
                "Text": text,
                "pred_class": pred_id,
                "pred_label": LABEL_MAP[pred_id],
                "prob_real": float(prob[0]),
                "prob_fake": float(prob[1]),
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prueba noticias nuevas con el modelo BETO entrenado."
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Texto de una noticia para clasificar.",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="CSV de entrada con columna Text.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Ruta para guardar predicciones en CSV cuando se usa --input-csv.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Ruta manual al modelo final de BETO.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Longitud máxima de tokenización.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.text and not args.input_csv:
        raise SystemExit("Debes pasar --text o --input-csv.")

    model_dir = args.model_dir or resolve_model_dir()
    if not model_dir.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo BETO entrenado en: {model_dir}"
        )

    tokenizer, model, device, checkpoint_dir = load_model(model_dir)
    print(f"Usando dispositivo: {device}")
    print(f"Modelo cargado desde: {model_dir}")
    if checkpoint_dir != model_dir:
        print(f"Pesos cargados desde checkpoint: {checkpoint_dir}")

    if args.text:
        results = predict_texts([args.text], tokenizer, model, device, args.max_length)
        print(json.dumps(results[0], ensure_ascii=False, indent=2))
        return

    df = pd.read_csv(args.input_csv)
    if "Text" not in df.columns:
        raise ValueError("El CSV debe contener una columna llamada Text.")

    results = predict_texts(df["Text"].astype(str).tolist(), tokenizer, model, device, args.max_length)
    out_df = pd.DataFrame(results)

    if args.output_csv:
        out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        print(f"Predicciones guardadas en: {args.output_csv}")
    else:
        print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
