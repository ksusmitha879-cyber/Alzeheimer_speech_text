
import torch

from training.train_utils import create_dataloader
from models.multimodal_model import MultimodalClassifier


loader = create_dataloader(
    "dataset/manifests/adress_train.csv",
    batch_size=1,
    transcript_type="reference"
)

batch = next(iter(loader))

model = MultimodalClassifier()
model.eval()

print("Testing participant:", batch["participant_id"][0])

with torch.no_grad():
    output, audio_weights, text_weights = model(
        batch["audio_features"],
        batch["input_ids"],
        batch["attention_mask"]
    )

print("Logits:", output.shape)
print("Audio attention:", audio_weights.shape)
print("Text attention:", text_weights.shape)

print("Multimodal test successful")
