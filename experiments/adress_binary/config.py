
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset directories
DATASET_ROOT = PROJECT_ROOT / "dataset" / "processed" / "ADReSS"

AUDIO_DIR = DATASET_ROOT / "participant_audio"
REFERENCE_TRANSCRIPT_DIR = DATASET_ROOT / "reference_transcripts"
ASR_TRANSCRIPT_DIR = DATASET_ROOT / "asr_transcripts"

FEATURE_DIR = DATASET_ROOT / "features"

# Dataset split files
MANIFEST_DIR = PROJECT_ROOT / "dataset" / "manifests"

TRAIN_CSV = MANIFEST_DIR / "adress_train.csv"
VALIDATION_CSV = MANIFEST_DIR / "adress_validation.csv"
TEST_CSV = MANIFEST_DIR / "adress_test.csv"

# Model settings
AUDIO_MODEL_NAME = "openai/whisper-small"
TEXT_MODEL_NAME = "bert-base-uncased"

AUDIO_HIDDEN_SIZE = 768
TEXT_HIDDEN_SIZE = 768
FUSION_HIDDEN_SIZE = 256

ATTENTION_HEADS = 4
NUM_CLASSES = 1
DROPOUT = 0.3

# Training settings
BATCH_SIZE = 2
LEARNING_RATE = 2e-5
NUM_EPOCHS = 20
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42

# Audio settings
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 30

# Text settings
MAX_TEXT_LENGTH = 512

# Device
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
