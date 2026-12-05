# Pretrained model names
WHISPER_MODEL_NAME = "openai/whisper-small"
BERT_MODEL_NAME = "bert-base-uncased"

# Model dimensions
WHISPER_HIDDEN_SIZE = 768
BERT_HIDDEN_SIZE = 768
FUSION_HIDDEN_SIZE = 768

# Training settings
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 10
DROPOUT = 0.3

# Classification settings
ADRESS_NUM_CLASSES = 2
VAS_NUM_CLASSES = 3

# Reproducibility
RANDOM_SEED = 42

# Transcript settings
MAX_TEXT_LENGTH = 256

# Experiment settings
NUM_ADRESS_RUNS = 5
VAS_FOLDS = 10
VAS_REPEATS = 3