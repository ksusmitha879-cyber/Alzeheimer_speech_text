from pathlib import Path

# Project root: the folder containing main.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "dataset"
RAW_ROOT = DATASET_ROOT / "raw"
PROCESSED_ROOT = DATASET_ROOT / "processed"
MANIFEST_ROOT = DATASET_ROOT / "manifests"

# Raw dataset locations
ADRESS_RAW = RAW_ROOT / "ADReSS"
VAS_RAW = RAW_ROOT / "VAS"
LU_RAW = RAW_ROOT / "English_Lu"

# Processed dataset locations
ADRESS_PROCESSED = PROCESSED_ROOT / "ADReSS"
VAS_PROCESSED = PROCESSED_ROOT / "VAS"
LU_PROCESSED = PROCESSED_ROOT / "English_Lu"

# Manifest files
ADRESS_MANIFEST = MANIFEST_ROOT / "adress_manifest.csv"
VAS_MANIFEST = MANIFEST_ROOT / "vas_manifest.csv"
LU_MANIFEST = MANIFEST_ROOT / "lu_manifest.csv"

ADRESS_TRAIN = MANIFEST_ROOT / "adress_train.csv"
ADRESS_VALIDATION = MANIFEST_ROOT / "adress_validation.csv"
ADRESS_TEST = MANIFEST_ROOT / "adress_test.csv"

VAS_FOLDS = MANIFEST_ROOT / "vas_cv_folds.csv"
LU_EXTERNAL_TEST = MANIFEST_ROOT / "lu_external_test.csv"

# Supported audio extensions
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a"}

# Standard audio settings
TARGET_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1