
import torch
from torch.optim import AdamW

from training.cached_data import create_cached_dataloader
from training.loss_functions import get_classification_loss
from training.train_utils import calculate_metrics
from models.cached_multimodal_model import CachedMultimodalClassifier


# Configuration
DEVICE = torch.device("cpu")

TRAIN_CSV = "dataset/manifests/adress_train.csv"
VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = (
    "outputs/checkpoints/best_cached_multimodal_model.pth"
)

BATCH_SIZE = 1
LEARNING_RATE = 2e-5
EPOCHS = 20


def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    for batch in loader:

        audio = batch["audio_embeddings"].to(DEVICE)
        text = batch["text_embeddings"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE).view(-1, 1)

        optimizer.zero_grad()

        logits, audio_weights, text_weights = model(
            audio,
            text,
            mask
        )

        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = (
            torch.sigmoid(logits) >= 0.5
        ).float()

        all_labels.extend(labels.detach().cpu().numpy().flatten())
        all_predictions.extend(
            predictions.detach().cpu().numpy().flatten()
        )

    average_loss = total_loss / len(loader)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return average_loss, metrics


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for batch in loader:

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE).view(-1, 1)

            logits, audio_weights, text_weights = model(
                audio,
                text,
                mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item()

            predictions = (
                torch.sigmoid(logits) >= 0.5
            ).float()

            all_labels.extend(labels.cpu().numpy().flatten())
            all_predictions.extend(
                predictions.cpu().numpy().flatten()
            )

    average_loss = total_loss / len(loader)

    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    return average_loss, metrics


def main():

    print("Loading cached datasets...")

    train_loader = create_cached_dataloader(
        TRAIN_CSV,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = create_cached_dataloader(
        VALIDATION_CSV,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Training participants:", len(train_loader.dataset))
    print("Validation participants:", len(validation_loader.dataset))

    print("\nInitializing cached multimodal model...")

    model = CachedMultimodalClassifier().to(DEVICE)

    criterion = get_classification_loss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_validation_loss = float("inf")

    print("\nStarting training...")

    for epoch in range(EPOCHS):

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        validation_loss, validation_metrics = evaluate(
            model,
            validation_loader,
            criterion
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")

        print("Training metrics:")
        for name, value in train_metrics.items():
            print(f"{name}: {value:.4f}")

        print("Validation metrics:")
        for name, value in validation_metrics.items():
            print(f"{name}: {value:.4f}")

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Best model checkpoint saved.")

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
