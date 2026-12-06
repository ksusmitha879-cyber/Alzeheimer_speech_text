
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PARTICIPANT_ID = "S017"

TRANSCRIPT_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "reference_transcripts"
    / f"{PARTICIPANT_ID}.txt"
)

ATTENTION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "results"
    / "explainability"
    / "cross_attention"
)

OUTPUT_DIR = ATTENTION_DIR / "heatmaps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("Loading BERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    transcript = TRANSCRIPT_PATH.read_text(
        encoding="utf-8"
    )

    # Recreate the original tokenization settings.
    encoded = tokenizer(
        transcript,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"][0]
    attention_mask = encoded["attention_mask"][0]

    valid_count = int(attention_mask.sum().item())

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids[:valid_count].tolist()
    )

    print("Valid BERT tokens:", valid_count)
    print("First 20 tokens:", tokens[:20])

    # Load saved attention matrices.
    audio_attention = np.load(
        ATTENTION_DIR
        / f"{PARTICIPANT_ID}_audio_to_text.npy"
    )

    text_attention = np.load(
        ATTENTION_DIR
        / f"{PARTICIPANT_ID}_text_to_audio.npy"
    )

    # Exclude padding positions.
    audio_attention = audio_attention[:, :valid_count]

    # Transpose for the same axis orientation.
    text_attention = text_attention[:valid_count, :].T

    print("Audio-to-text shape:", audio_attention.shape)
    print("Text-to-audio shape:", text_attention.shape)

    # Create separate heatmaps.
    visualizations = [
        (
            audio_attention,
            "Audio-to-Text Attention",
            "audio_to_text"
        ),
        (
            text_attention,
            "Text-to-Audio Attention",
            "text_to_audio"
        )
    ]

    for matrix, title, filename in visualizations:

        plt.figure(figsize=(max(16, valid_count * 0.28), 7))

        plt.imshow(
            matrix,
            aspect="auto",
            cmap="viridis",
            interpolation="nearest"
        )

        plt.colorbar(label="Attention weight")

        plt.xticks(
            range(len(tokens)),
            tokens,
            rotation=90,
            fontsize=8
        )

        plt.yticks(
            range(16),
            [f"Audio prototype {i + 1}" for i in range(16)]
        )

        plt.xlabel("BERT transcript tokens")
        plt.ylabel("Learned audio prototypes")
        plt.title(f"{title} - {PARTICIPANT_ID}")

        plt.tight_layout()

        output_path = OUTPUT_DIR / f"{PARTICIPANT_ID}_{filename}.png"

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", output_path)

    print("\nS017 attention visualizations completed.")


if __name__ == "__main__":
    main()
