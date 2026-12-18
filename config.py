from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

DATASET_DIR = ROOT_DIR / "FER-2013"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

MODEL_PATH = ROOT_DIR / "emotion_cnn.keras"

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
)

IMAGE_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 40
VALIDATION_SPLIT = 0.15
RANDOM_SEED = 42