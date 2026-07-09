from pathlib import Path
import sys


PROJECT_CODE_ROOT = next(parent for parent in Path(__file__).resolve().parents if parent.name == "Proyecto")
if str(PROJECT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_CODE_ROOT))

from Archivos.runtime_config import DATASET_PATH


def main():
    print("Dataset:", DATASET_PATH)

    try:
        import torch

        print("PyTorch:", torch.__version__)
        print("PyTorch CUDA:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("PyTorch GPU:", torch.cuda.get_device_name(0))
    except Exception as exc:
        print("PyTorch error:", exc)

    try:
        import tensorflow as tf

        print("TensorFlow:", tf.__version__)
        print("TensorFlow GPUs:", tf.config.list_physical_devices("GPU"))
    except Exception as exc:
        print("TensorFlow error:", exc)


if __name__ == "__main__":
    main()
