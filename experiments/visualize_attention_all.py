
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRANSCRIPT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "reference_transcripts"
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

    attention_files = sorted(
        ATTENTION_DIR.glob("*_audio_to_text.npy")
    )

    print("Participants found:", len(attention_files))

    for index, audio_file in enumerate(attention_files, start=1):

        participant_id = audio_file.name.replace(
            "_audio_to_text.npy", ""
        )

        transcript_path = (
            TRANSCRIPT_DIR / f"{participant_id}.txt"
        )

        text_attention_file = (
            ATTENTION_DIR
            / f"{participant_id}_text_to_audio.npy"
        )

        if not transcript_path.exists():
            print("Transcript missing:", participant_id)
            continue

        if not text_attention_file.exists():
            print("Text attention missing:", participant_id)
            continue

        transcript = transcript_path.read_text(
            encoding="utf-8"
        )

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

        audio_attention = np.load(audio_file)
        text_attention = np.load(text_attention_file)

        audio_attention = audio_attention[:, :valid_count]
        text_attention = text_attention[:valid_count, :].T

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

            plt.figure(
                figsize=(max(16, valid_count * 0.28), 7)
            )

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
            plt.title(f"{title} - {participant_id}")

            plt.tight_layout()

            output_path = (
                OUTPUT_DIR
                / f"{participant_id}_{filename}.png"
            )

            plt.savefig(
                output_path,
                dpi=200,
                bbox_inches="tight"
            )

            plt.close()

        print(
            f"{index}/{len(attention_files)} | "
            f"{participant_id} | "
            f"Tokens: {valid_count} | "
            "2 heatmaps saved"
        )

    print("\nALL PARTICIPANT HEATMAPS COMPLETED")


if __name__ == "__main__":
    main()
