
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
import numpy as np

from training.cached_data import create_cached_dataloader
from models.cached_multimodal_model import CachedMultimodalClassifier


DEVICE = torch.device("cpu")

VALIDATION_CSV = "dataset/manifests/adress_validation.csv"

CHECKPOINT_PATH = (
    "outputs/checkpoints/best_cached_multimodal_model.pth"
)

OUTPUT_DIR = Path(
    "outputs/results/explainability/cross_attention"
)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ADReSS validation data...")

    loader = create_cached_dataloader(
        VALIDATION_CSV,
        batch_size=1,
        shuffle=False
    )

    print("Participants:", len(loader.dataset))

    print("\nLoading trained multimodal checkpoint...")

    model = CachedMultimodalClassifier().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    summary_rows = []

    print("\nExtracting attention weights...")

    with torch.no_grad():

        for index, batch in enumerate(loader, start=1):

            participant_id = batch["participant_id"][0]

            audio = batch["audio_embeddings"].to(DEVICE)
            text = batch["text_embeddings"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)

            logits, audio_weights, text_weights = model(
                audio,
                text,
                mask
            )

            probability = torch.sigmoid(logits).item()

            # Remove batch dimension.
            audio_attention = audio_weights[0].cpu().numpy()
            text_attention = text_weights[0].cpu().numpy()

            # Save both attention matrices separately.
            np.save(
                OUTPUT_DIR / f"{participant_id}_audio_to_text.npy",
                audio_attention
            )

            np.save(
                OUTPUT_DIR / f"{participant_id}_text_to_audio.npy",
                text_attention
            )

            summary_rows.append({
                "participant_id": participant_id,
                "actual_label": int(batch["label"].item()),
                "AD_probability": probability,
                "audio_attention_shape": str(audio_attention.shape),
                "text_attention_shape": str(text_attention.shape)
            })

            print(
                f"{index}/{len(loader)} | "
                f"{participant_id} | "
                f"AD probability: {probability:.4f} | "
                f"Audio attention: {audio_attention.shape} | "
                f"Text attention: {text_attention.shape}"
            )

    summary = pd.DataFrame(summary_rows)

    summary_path = OUTPUT_DIR / "attention_summary.csv"

    summary.to_csv(summary_path, index=False)

    print("\nATTENTION EXTRACTION COMPLETED")
    print("Participants processed:", len(summary))
    print("Output directory:", OUTPUT_DIR)
    print("Summary saved:", summary_path)


if __name__ == "__main__":
    main()
