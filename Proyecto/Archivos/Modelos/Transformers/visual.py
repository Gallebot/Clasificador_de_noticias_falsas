from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.runtime_config import OUTPUT_ROOT


REPORT_DIR = OUTPUT_ROOT / "reportes_transformers"
MODELOS_DIR = OUTPUT_ROOT / "modelos" / "Transformers"
GRAF_DIR = MODELOS_DIR / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "report_transformers.csv"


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
    plt.imshow(cm, cmap="gray")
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


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"No se encontro {REPORT_PATH}. Corre primero train.py")

    df = pd.read_csv(REPORT_PATH)
    print("Reporte leido:")
    print(df)

    plot_bar_metric(df, "f1_test", "F1 (test) - Transformers", "f1_test_transformers.png")
    plot_bar_metric(df, "prec_test", "Precision (test) - Transformers", "precision_test_transformers.png")
    plot_bar_metric(df, "rec_test", "Recall (test) - Transformers", "recall_test_transformers.png")
    plot_bar_metric(df, "acc_test", "Accuracy (test) - Transformers", "accuracy_test_transformers.png")

    for _, row in df.iterrows():
        modelo = row["modelo"]
        cm_path = REPORT_DIR / row["cm_path"]
        if cm_path.exists():
            cm = np.load(cm_path)
            plot_confusion(cm, ["Real", "Fake"], f"Matriz de confusion - {modelo}", f"cm_{modelo}.png")
        else:
            print(f"No se encontro la matriz de confusion de {modelo}: {cm_path}")


if __name__ == "__main__":
    main()
