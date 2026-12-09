
import torch
import torch.nn as nn
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from training.cached_asr_data import create_asr_dataloader
from models.cached_multimodal_model import CachedMultimodalClassifier


DEVICE = torch.device("cpu")

TRAIN_CSV = "dataset/manifests/adress_train.csv"
VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = (
    "outputs/checkpoints/best_cached_multimodal_asr_model.pth"
)


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in loader:

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].float().to(DEVICE).view(-1, 1)

            logits, _, _ = model(audio, text, mask)

            loss = criterion(logits, labels)
            total_loss += loss.item()

            predictions = (
                torch.sigmoid(logits) >= 0.5
            ).int()

            actual_labels.extend(labels.cpu().numpy().flatten())
            predicted_labels.extend(predictions.cpu().numpy().flatten())

    accuracy = accuracy_score(actual_labels, predicted_labels)

    precision = precision_score(
        actual_labels, predicted_labels, zero_division=0
    )

    recall = recall_score(
        actual_labels, predicted_labels, zero_division=0
    )

    f1 = f1_score(
        actual_labels, predicted_labels, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    return (
        total_loss / len(loader),
        accuracy,
        precision,
        recall,
        specificity,
        f1
    )


def main():

    print("Loading ASR-based multimodal data...")

    train_loader = create_asr_dataloader(
        TRAIN_CSV,
        batch_size=1,
        shuffle=True
    )

    validation_loader = create_asr_dataloader(
        VALIDATION_CSV,
        batch_size=1,
        shuffle=False
    )

    print("Training participants:", len(train_loader.dataset))
    print("Validation participants:", len(validation_loader.dataset))

    model = CachedMultimodalClassifier().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
        weight_decay=0.01
    )

    epochs = 20
    best_validation_loss = float("inf")

    checkpoint_path = Path(CHECKPOINT_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print("\nStarting ASR multimodal training...")

    for epoch in range(epochs):

        model.train()
        total_train_loss = 0

        for batch in train_loader:

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].float().to(DEVICE).view(-1, 1)

            optimizer.zero_grad()

            logits, _, _ = model(audio, text, mask)

            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = total_train_loss / len(train_loader)

        (
            validation_loss,
            accuracy,
            precision,
            recall,
            specificity,
            f1
        ) = evaluate(model, validation_loader, criterion)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {average_train_loss:.4f} "
            f"Val Loss: {validation_loss:.4f} "
            f"Accuracy: {accuracy:.4f} "
            f"Precision: {precision:.4f} "
            f"Recall: {recall:.4f} "
            f"Specificity: {specificity:.4f} "
            f"F1: {f1:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Best ASR multimodal checkpoint saved.")

    print("\nASR multimodal training completed.")
    print("Best validation loss:", round(best_validation_loss, 4))
    print("Checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()
