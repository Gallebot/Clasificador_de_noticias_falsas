from pathlib import Path
import sys
import os

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.runtime_config import OUTPUT_ROOT


def graficar_curvas_modelo(path_csv, save_dir=OUTPUT_ROOT / "graficas_comparativas"):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(path_csv)

    modelo_col = [c for c in df.columns if "modelo" in c.lower()]
    if not modelo_col:
        print("No se encontro una columna de modelo.")
        return
    modelo_col = modelo_col[0]

    metricas = ["acc", "prec", "rec", "f1"]
    for _, fila in df.iterrows():
        modelo = fila[modelo_col]
        valores_train, valores_test = [], []
        etiquetas = []

        for m in metricas:
            col_train = [c for c in df.columns if m in c and "train" in c]
            col_test = [c for c in df.columns if m in c and "test" in c]
            if col_train and col_test:
                valores_train.append(fila[col_train[0]])
                valores_test.append(fila[col_test[0]])
                etiquetas.append(m.upper())

        if not etiquetas:
            continue

        plt.figure(figsize=(6, 4))
        plt.plot(etiquetas, valores_train, marker="o", label="Entrenamiento", color="royalblue")
        plt.plot(etiquetas, valores_test, marker="o", label="Test", color="darkorange")

        plt.title(f"Desempeno del modelo: {modelo}")
        plt.xlabel("Metrica")
        plt.ylabel("Valor")
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()

        filename = f"{modelo}_curvas.png"
        plt.savefig(Path(save_dir) / filename, dpi=300)
        plt.close()

    print(f"Graficas guardadas en: {save_dir}")


def main():
    clasicos = OUTPUT_ROOT / "reportes_clasicos" / "report_clasicos.csv"
    secuenciales = OUTPUT_ROOT / "reportes_secuenciales" / "report_secuenciales.csv"
    transformers = OUTPUT_ROOT / "reportes_transformers" / "report_transformers.csv"

    graficar_curvas_modelo(clasicos)
    graficar_curvas_modelo(secuenciales)
    graficar_curvas_modelo(transformers)


if __name__ == "__main__":
    main()
