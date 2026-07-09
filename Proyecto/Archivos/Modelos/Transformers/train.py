from pathlib import Path
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    set_seed,
)

PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.loader import load_texts_and_labels
from Archivos.runtime_config import OUTPUT_ROOT

REPORT_DIR  = OUTPUT_ROOT / "reportes_transformers"
MODELOS_DIR = OUTPUT_ROOT / "modelos" / "Transformers"
GRAF_DIR    = MODELOS_DIR / "graficas"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODELOS_DIR.mkdir(parents=True, exist_ok=True)
GRAF_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME   = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LENGTH   = 256
EPOCHS       = 3
SEED         = 42
LRS          = [5e-5, 3e-5, 2e-5]    
BATCH_SIZES  = [8, 16]               

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Usando dispositivo:", device)


@dataclass
class TextDataset(Dataset):
    encodings: Dict[str, torch.Tensor]
    labels: List[int]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

def tokenize_texts(tokenizer, texts: List[str], max_length: int):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )

def compute_clf_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

def trainer_compute_metrics(eval_pred):
    logits, labels = eval_pred
    y_pred = logits.argmax(axis=-1)
    return compute_clf_metrics(labels, y_pred)

def predict_with_trainer(trainer: "Trainer", dataset: Dataset):
    preds_output = trainer.predict(dataset)
    logits = preds_output.predictions
    y_pred = logits.argmax(axis=-1)
    return y_pred


def build_trainer(*, model, args=None, train_dataset=None, eval_dataset=None, tokenizer=None, compute_metrics=None):
    trainer_kwargs = {"model": model}
    if args is not None:
        trainer_kwargs["args"] = args
    if train_dataset is not None:
        trainer_kwargs["train_dataset"] = train_dataset
    if eval_dataset is not None:
        trainer_kwargs["eval_dataset"] = eval_dataset
    if compute_metrics is not None:
        trainer_kwargs["compute_metrics"] = compute_metrics

    if tokenizer is not None:
        try:
            return Trainer(tokenizer=tokenizer, **trainer_kwargs)
        except TypeError:
            try:
                return Trainer(processing_class=tokenizer, **trainer_kwargs)
            except TypeError:
                pass

    return Trainer(**trainer_kwargs)


def make_training_args(output_dir, lr, bs, epochs, seed):

    from transformers import TrainingArguments
    try:

        return TrainingArguments(
            output_dir=output_dir,
            learning_rate=lr,
            per_device_train_batch_size=bs,
            per_device_eval_batch_size=bs,
            num_train_epochs=epochs,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_f1",
            logging_steps=50,
            report_to=[], 
            seed=seed,
        )
    except TypeError:
        try:

            return TrainingArguments(
                output_dir=output_dir,
                learning_rate=lr,
                per_device_train_batch_size=bs,
                per_device_eval_batch_size=bs,
                num_train_epochs=epochs,
                logging_steps=50,
                seed=seed,
            )
        except TypeError:

            return TrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=bs,
                per_device_eval_batch_size=bs,
                num_train_epochs=epochs,
                seed=seed,
            )


def train_and_select_best(tokenizer, X_train, y_train, X_val, y_val):
    enc_train = tokenize_texts(tokenizer, X_train, MAX_LENGTH)
    enc_val   = tokenize_texts(tokenizer, X_val, MAX_LENGTH)

    ds_train = TextDataset(enc_train, y_train)
    ds_val   = TextDataset(enc_val, y_val)

    best_f1 = -1.0
    best_cfg = None
    best_model_dir = None

    for lr in LRS:
        for bs in BATCH_SIZES:
            run_name = f"beto_lr{lr}_bs{bs}"
            output_dir = MODELOS_DIR / run_name
            output_dir.mkdir(parents=True, exist_ok=True)

            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
            model.to(device)

            args = make_training_args(output_dir, lr, bs, EPOCHS, SEED)


            trainer = build_trainer(
                model=model,
                args=args,
                train_dataset=ds_train,
                eval_dataset=ds_val,
                tokenizer=tokenizer,
                compute_metrics=trainer_compute_metrics,
            )

            trainer.train()


            try:
                eval_res = trainer.evaluate(eval_dataset=ds_val)
                f1_val = float(
                    eval_res.get("eval_f1") or
                    eval_res.get("f1") or
                    0.0
                )
            except Exception:

                y_val_pred = predict_with_trainer(trainer, ds_val)
                f1_val = f1_score(y_val, y_val_pred)

            print(f"[{run_name}] F1 val = {f1_val:.4f}")

            if f1_val > best_f1:
                final_dir = output_dir / "final"
                final_dir.mkdir(parents=True, exist_ok=True)
                trainer.save_model(str(final_dir))
                tokenizer.save_pretrained(str(final_dir))
                best_f1 = f1_val
                best_cfg = {"lr": lr, "batch_size": bs}
                best_model_dir = final_dir

    print("Mejor config:", best_cfg, " | Mejor F1 val:", best_f1)
    return best_cfg, best_model_dir


def main():

    texts, labels = load_texts_and_labels()

    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.20, random_state=SEED, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=SEED, stratify=y_temp
    )


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


    best_cfg, best_model_dir = train_and_select_best(tokenizer, X_train, y_train, X_val, y_val)


    best_model = AutoModelForSequenceClassification.from_pretrained(str(best_model_dir), num_labels=2).to(device)

    enc_train = tokenize_texts(tokenizer, X_train, MAX_LENGTH)
    enc_test  = tokenize_texts(tokenizer, X_test,  MAX_LENGTH)
    ds_train  = TextDataset(enc_train, y_train)
    ds_test   = TextDataset(enc_test,  y_test)

    pred_trainer = build_trainer(model=best_model, tokenizer=tokenizer)
    y_pred_train = predict_with_trainer(pred_trainer, ds_train)
    y_pred_test  = predict_with_trainer(pred_trainer, ds_test)


    m_train = compute_clf_metrics(y_train, y_pred_train)
    m_test  = compute_clf_metrics(y_test,  y_pred_test)

    cm = confusion_matrix(y_test, y_pred_test)
    cm_name = "cm_beto.npy"
    np.save(REPORT_DIR / cm_name, cm)
    tn, fp, fn, tp = cm.ravel()


    row = {
        "modelo": "beto_finetuned",
        "acc_train": m_train["accuracy"],
        "prec_train": m_train["precision"],
        "rec_train": m_train["recall"],
        "f1_train": m_train["f1"],
        "acc_test": m_test["accuracy"],
        "prec_test": m_test["precision"],
        "rec_test": m_test["recall"],
        "f1_test": m_test["f1"],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "cm_path": cm_name,
        "best_lr": best_cfg["lr"],
        "best_batch_size": best_cfg["batch_size"],
        "model_dir": best_model_dir.relative_to(OUTPUT_ROOT).as_posix(),
    }

    report_path = REPORT_DIR / "report_transformers.csv"
    pd.DataFrame([row]).to_csv(report_path, index=False, encoding="utf-8")

    print("\nReporte guardado en:", report_path)
    print(pd.DataFrame([row]))
    print("Mejor modelo en:", best_model_dir)

if __name__ == "__main__":
    main()
