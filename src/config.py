"""Central settings. Change values here, not inside other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"        # data/raw/<class_name>/*.jpg
SPLIT_CSV = ROOT / "data" / "splits.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

CLASSES = ["one", "two", "three", "four", "five", "six"]
IMG_SIZE = 96
SEED = 42
BATCH_SIZE = 32
EPOCHS = 25          # same for EVERY model so the comparison is fair
LR = 1e-3            # same for EVERY model
