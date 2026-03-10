from pathlib import Path

import torch


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"
RESULTS_PATH = PLOTS_DIR / "results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLE_RATE = 16000
AUDIO_LEN = SAMPLE_RATE
LABEL_TO_IDX = {"yes": 0, "no": 1}
TARGET_LABELS = tuple(LABEL_TO_IDX.keys())
MODEL_CHANNELS = (64, 64)
N_MELS_VALUES = (20, 40, 80)
GROUP_VALUES = (2, 4, 8, 16)
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
SEED = 42
