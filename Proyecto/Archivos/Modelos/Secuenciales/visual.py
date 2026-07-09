from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.runtime_config import OUTPUT_ROOT


REPORT_DIR = OUTPUT_ROOT / "reportes_secuenciales"
MODELOS_DIR = OUTPUT_ROOT / "modelos" / "secuenciales"
GRAF_DIR = MODELOS_DIR / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "report_secuenciales.csv"


def plot_bar_metric(df, metric_col, title, fname):
    modelos = df["modelo"].tolist()
    valores = df[metric_col].tolist()

    plt.figure()
    plt.bar(modelos, valores)
    plt.title(title)
    plt.ylabel(metric_col)
    plt.tight_layout()
    out_path = GRAF_DIR / fname
    plt.savefig(out_path)
    plt.close()
    print("Guardado:", out_path)


def plot_confusion(cm, labels, title, fname):
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.xlabel("Prediccion")
    plt.ylabel("Real")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    out_path = GRAF_DIR / fname
    plt.savefig(out_path)
    plt.close()
    print("Guardado:", out_path)


def plot_training_curves(history_file, model_name):
    history_path = REPORT_DIR / history_file
    if not history_path.exists():
        print(f"No se encontro {history_path}")
        return

    history = np.load(history_path, allow_pickle=True).item()
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title(f"Loss por epoca - {model_name}")
    plt.xlabel("Epocas")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_path = GRAF_DIR / f"loss_{model_name}.png"
    plt.savefig(out_path)
    plt.close()
    print("Guardado:", out_path)

    plt.figure()
    plt.plot(epochs, history["accuracy"], label="Train Acc")
    plt.plot(epochs, history["val_accuracy"], label="Val Acc")
    plt.title(f"Accuracy por epoca - {model_name}")
    plt.xlabel("Epocas")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    out_path = GRAF_DIR / f"accuracy_{model_name}.png"
    plt.savefig(out_path)
    plt.close()
    print("Guardado:", out_path)


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"No se encontro {REPORT_PATH}. Corre primero train.py")

    df = pd.read_csv(REPORT_PATH)
    print("Reporte leido:")
    print(df)

    plot_bar_metric(df, "f1_test", "F1 (test) modelos secuenciales", "f1_test_secuenciales.png")
    plot_bar_metric(df, "prec_test", "Precision (test) modelos secuenciales", "precision_test_secuenciales.png")
    plot_bar_metric(df, "rec_test", "Recall (test) modelos secuenciales", "recall_test_secuenciales.png")
    plot_bar_metric(df, "acc_test", "Accuracy (test) modelos secuenciales", "accuracy_test_secuenciales.png")

    for _, row in df.iterrows():
        modelo = row["modelo"]
        cm_path = REPORT_DIR / row["cm_path"]
        if cm_path.exists():
            cm = np.load(cm_path)
            plot_confusion(cm, ["Real", "Fake"], f"Matriz de confusion - {modelo}", f"cm_{modelo}.png")
        else:
            print(f"No se encontro la matriz de confusion para {modelo}: {cm_path}")

    plot_training_curves("history_lstm.npy", "lstm_w2v")
    plot_training_curves("history_bilstm.npy", "bilstm_w2v")


if __name__ == "__main__":
    main()
