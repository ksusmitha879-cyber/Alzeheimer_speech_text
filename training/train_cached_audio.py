
import torch
import torch.nn as nn
from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from training.cached_data import create_cached_dataloader
from models.cached_audio_only_model import CachedAudioOnlyClassifier


DEVICE = torch.device("cpu")

TRAIN_CSV = "dataset/manifests/adress_train.csv"
VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = "outputs/checkpoints/best_cached_audio_model.pth"

EPOCHS = 20
LEARNING_RATE = 2e-5


def evaluate(model, loader, criterion):

    model.eval()

    losses = []
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in loader:

            audio = batch["audio_embeddings"].to(DEVICE)
            labels = batch["label"].float().to(DEVICE).view(-1, 1)

            logits = model(audio)

            loss = criterion(logits, labels)

            losses.append(loss.item())

            predictions = (
                torch.sigmoid(logits) >= 0.5
            ).int()

            actual_labels.extend(labels.cpu().numpy().flatten())
            predicted_labels.extend(predictions.cpu().numpy().flatten())

    tn, fp, fn, tp = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    return {
        "loss": sum(losses) / len(losses),
        "accuracy": accuracy_score(actual_labels, predicted_labels),
        "precision": precision_score(actual_labels, predicted_labels, zero_division=0),
        "recall": recall_score(actual_labels, predicted_labels, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0,
        "f1": f1_score(actual_labels, predicted_labels, zero_division=0)
    }


def main():

    print("Loading cached audio data...")

    train_loader = create_cached_dataloader(
        TRAIN_CSV,
        batch_size=1,
        shuffle=True
    )

    validation_loader = create_cached_dataloader(
        VALIDATION_CSV,
        batch_size=1,
        shuffle=False
    )

    print("Training participants:", len(train_loader.dataset))
    print("Validation participants:", len(validation_loader.dataset))

    model = CachedAudioOnlyClassifier().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_validation_loss = float("inf")

    print("\nStarting audio-only training...\n")

    for epoch in range(EPOCHS):

        model.train()

        train_losses = []

        for batch in train_loader:

            audio = batch["audio_embeddings"].to(DEVICE)
            labels = batch["label"].float().to(DEVICE).view(-1, 1)

            optimizer.zero_grad()

            logits = model(audio)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            train_losses.append(loss.item())

        train_loss = sum(train_losses) / len(train_losses)

        metrics = evaluate(
            model,
            validation_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {metrics['loss']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Specificity: {metrics['specificity']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

        if metrics["loss"] < best_validation_loss:

            best_validation_loss = metrics["loss"]

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Best audio-only checkpoint saved.")

    print("\nAudio-only training completed.")
    print("Best validation loss:", round(best_validation_loss, 4))


if __name__ == "__main__":
    main()
