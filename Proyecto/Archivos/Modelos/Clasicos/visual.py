from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import load
from sklearn.model_selection import learning_curve


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.loader import load_tfidf_and_labels
from Archivos.runtime_config import OUTPUT_ROOT


CLASICOS_DIR = OUTPUT_ROOT / "modelos" / "clasicos"
REPORT_PATH = OUTPUT_ROOT / "reportes_clasicos" / "report_clasicos.csv"
CM_DIR = OUTPUT_ROOT / "reportes_clasicos"
GRAF_DIR = CLASICOS_DIR / "graficas"
GRAF_DIR.mkdir(parents=True, exist_ok=True)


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


def plot_learning_curve_model(model_filename, model_name, scoring="f1"):
    print(f"\n=== Curva de aprendizaje para {model_name} ({model_filename}) ===")

    X, y = load_tfidf_and_labels()
    model_path = CLASICOS_DIR / model_filename
    if not model_path.exists():
        print(f"No se encontro el modelo {model_path}")
        return

    est = load(model_path)
    train_sizes, train_scores, val_scores = learning_curve(
        est,
        X,
        y,
        cv=5,
        train_sizes=np.linspace(0.1, 1.0, 5),
        scoring=scoring,
        n_jobs=-1,
        shuffle=True,
        random_state=42,
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure()
    plt.plot(train_sizes, train_mean, marker="o", label="Train")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)

    plt.plot(train_sizes, val_mean, marker="s", label="Validacion")
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2)

    plt.title(f"Curva de aprendizaje ({scoring}) - {model_name}")
    plt.xlabel("Tamano del conjunto de entrenamiento")
    plt.ylabel(scoring)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = GRAF_DIR / f"learning_curve_{model_name}_{scoring}.png"
    plt.savefig(out_path)
    plt.close()
    print("Guardado:", out_path)


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"No se encontro {REPORT_PATH}. Corre primero train.py")

    df = pd.read_csv(REPORT_PATH)
    print("Reporte leido:")
    print(df)

    plot_bar_metric(df, "f1_test", "Comparativa F1 (test) modelos clasicos", "f1_test_clasicos.png")
    plot_bar_metric(df, "prec_test", "Comparativa Precision (test)", "precision_test_clasicos.png")
    plot_bar_metric(df, "rec_test", "Comparativa Recall (test)", "recall_test_clasicos.png")
    plot_bar_metric(df, "acc_test", "Comparativa Accuracy (test)", "accuracy_test_clasicos.png")

    for _, row in df.iterrows():
        modelo = row["modelo"]
        cm_path = CM_DIR / row["cm_path"]

        if cm_path.exists():
            cm = np.load(cm_path)
            plot_confusion(cm, ["Real", "Fake"], f"Matriz de confusion - {modelo}", f"cm_{modelo}.png")
        else:
            print(f"No se encontro la matriz de confusion para {modelo}: {cm_path}")

    modelos_joblib = [
        ("svm_tfidf.joblib", "svm_tfidf"),
        ("logreg_tfidf.joblib", "logreg_tfidf"),
        ("rf_tfidf.joblib", "rf_tfidf"),
    ]

    for fname, nombre in modelos_joblib:
        plot_learning_curve_model(fname, nombre, scoring="f1")


if __name__ == "__main__":
    main()
