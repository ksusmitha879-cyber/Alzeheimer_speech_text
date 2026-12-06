
import torch
from torch.optim import AdamW

from training.train_utils import (
    create_dataloader,
    train_model
)

from training.loss_functions import get_classification_loss
from models.multimodal_model import MultimodalClassifier


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Dataset
train_loader = create_dataloader(
    "dataset/manifests/adress_train.csv",
    batch_size=1,
    shuffle=True,
    transcript_type="reference"
)

validation_loader = create_dataloader(
    "dataset/manifests/adress_validation.csv",
    batch_size=1,
    shuffle=False,
    transcript_type="reference"
)

# Model
model = MultimodalClassifier(
    freeze_encoders=True
).to(device)

# Loss
criterion = get_classification_loss()

# Optimizer
optimizer = AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=2e-5,
    weight_decay=0.01
)

# Checkpoint
checkpoint_path = "outputs/checkpoints/best_multimodal_model.pth"

# Training
train_model(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    optimizer=optimizer,
    criterion=criterion,
    device=device,
    epochs=20,
    checkpoint_path=checkpoint_path
)
