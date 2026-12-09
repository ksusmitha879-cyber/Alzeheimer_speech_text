
from pathlib import Path

import pandas as pd
import torch
import whisper

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "dataset" / "processed" / "ADReSS"
MANIFEST_ROOT = PROJECT_ROOT / "dataset" / "manifests"

AUDIO_DIR = DATA_ROOT / "participant_audio"
REFERENCE_DIR = DATA_ROOT / "reference_transcripts"
ASR_DIR = DATA_ROOT / "asr_transcripts"

TOKENIZER_NAME = "bert-base-uncased"
MAX_TEXT_LENGTH = 512

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS


def extract_whisper_features(audio_path):

    # Load participant-only audio at 16 kHz
    audio = whisper.load_audio(str(audio_path))

    # Divide the complete recording into 30-second chunks
    chunks = [
        audio[i:i + CHUNK_SAMPLES]
        for i in range(0, len(audio), CHUNK_SAMPLES)
    ]

    mel_features = []

    for chunk in chunks:

        # Convert waveform to 80-bin log-Mel features
        mel = whisper.log_mel_spectrogram(
            chunk,
            n_mels=80
        )

        # Pad or trim to Whisper's expected 3000 frames
        mel = whisper.pad_or_trim(
            mel,
            length=3000
        )

        mel_features.append(mel)

    # [number_of_chunks, 80, 3000]
    return torch.stack(mel_features)


class ADReSSDataset(Dataset):

    def __init__(self, manifest_path, transcript_type="reference"):

        self.data = pd.read_csv(manifest_path)

        self.transcript_type = transcript_type

        if transcript_type == "reference":
            self.transcript_dir = REFERENCE_DIR
        elif transcript_type == "asr":
            self.transcript_dir = ASR_DIR
        else:
            raise ValueError(
                "transcript_type must be reference or asr"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_NAME
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        participant_id = row["participant_id"]

        # Load complete audio and convert to Mel chunks
        audio_path = AUDIO_DIR / f"{participant_id}.wav"

        audio_features = extract_whisper_features(
            audio_path
        )

        # Convert labels to binary values
        if row["label"] == "AD":
            label = 1.0
        elif row["label"] == "HC":
            label = 0.0
        else:
            raise ValueError(
                f"Unexpected label for {participant_id}: {row['label']}"
            )

        # Load processed transcript
        transcript_path = (
            self.transcript_dir / f"{participant_id}.txt"
        )

        transcript = transcript_path.read_text(
            encoding="utf-8"
        )

        # Tokenize transcript for BERT
        tokens = self.tokenizer(
            transcript,
            max_length=MAX_TEXT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "participant_id": participant_id,
            "audio_features": audio_features,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.float32)
        }


def create_dataloader(
    manifest_path,
    batch_size=1,
    shuffle=False,
    transcript_type="reference"
):

    dataset = ADReSSDataset(
        manifest_path,
        transcript_type=transcript_type
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0
    )
def train_one_batch(model, batch, optimizer, criterion, device):

    model.train()

    audio_features = batch["audio_features"].to(device)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device).unsqueeze(1)

    optimizer.zero_grad()

    logits, audio_weights, text_weights = model(
        audio_features,
        input_ids,
        attention_mask
    )

    loss = criterion(logits, labels)

    loss.backward()

    optimizer.step()

    predictions = (torch.sigmoid(logits) >= 0.5).float()

    correct = (predictions == labels).sum().item()

    return loss.item(), correct
def validate_model(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for batch in loader:

            audio_features = batch["audio_features"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device).unsqueeze(1)

            logits, audio_weights, text_weights = model(
                audio_features,
                input_ids,
                attention_mask
            )

            loss = criterion(logits, labels)

            predictions = (
                torch.sigmoid(logits) >= 0.5
            ).float()

            total_loss += loss.item()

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
def train_model(
    model,
    train_loader,
    validation_loader,
    optimizer,
    criterion,
    device,
    epochs,
    checkpoint_path
):

    best_validation_loss = float("inf")

    for epoch in range(epochs):

        model.train()

        total_train_loss = 0.0

        for batch in train_loader:

            loss, correct = train_one_batch(
                model,
                batch,
                optimizer,
                criterion,
                device
            )

            total_train_loss += loss

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        validation_loss, metrics = validate_model(
            model,
            validation_loader,
            criterion,
            device
        )

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Training Loss: {average_train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        for name, value in metrics.items():
            print(f"{name.capitalize()}: {value:.4f}")

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Best model checkpoint saved.")

def calculate_metrics(all_labels, all_predictions):

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels, all_predictions, zero_division=0
    )

    recall = recall_score(
        all_labels, all_predictions, zero_division=0
    )

    f1 = f1_score(
        all_labels, all_predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1
    }
if __name__ == "__main__":

    train_path = MANIFEST_ROOT / "adress_train.csv"

    loader = create_dataloader(
        train_path,
        batch_size=1,
        shuffle=False,
        transcript_type="reference"
    )

    sample = next(iter(loader))

    print("Data loader test successful")
    print("Participant:", sample["participant_id"][0])
    print("Audio Mel shape:", sample["audio_features"].shape)
    print("Input IDs shape:", sample["input_ids"].shape)
    print("Attention mask shape:", sample["attention_mask"].shape)
    print("Label:", sample["label"].item())

