from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
OUTPUT_ROOT = DATA_ROOT / "Salidas"

DEFAULT_DATASET_PATH = REPO_ROOT / "Datasets_Prueba" / "dataset_final_minimo.csv"
DATASET_PATH = Path(os.environ.get("NEWS_DATASET_PATH", DEFAULT_DATASET_PATH))


def ensure_output_tree() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
