
from pathlib import Path
import re
import pandas as pd
from collections import Counter

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRANSCRIPT_DIR = (
    ROOT / "dataset" / "processed" / "VAS" / "transcripts"
)

MANIFEST_PATH = (
    ROOT / "dataset" / "manifests" / "vas_manifest.csv"
)

OUTPUT_DIR = (
    ROOT / "dataset" / "processed" / "VAS" / "features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "vas_linguistic_features.csv"
ERROR_PATH = OUTPUT_DIR / "vas_linguistic_errors.csv"

# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FILLERS = {
    "um", "uh", "erm", "hmm", "mm", "mhm"
}

PRONOUNS = {
    "i", "me", "my", "mine", "we", "us", "our",
    "you", "your", "he", "him", "his", "she",
    "her", "it", "they", "them", "their"
}

REPETITION_PATTERN = re.compile(
    r"\b(\w+)\s+\1\b",
    re.IGNORECASE
)


def extract_linguistic_features(text):

    text = str(text).lower().strip()

    words = re.findall(r"\b[\w']+\b", text)

    word_count = len(words)
    unique_words = set(words)
    unique_word_count = len(unique_words)

    ttr = (
        unique_word_count / word_count
        if word_count > 0 else 0
    )

    average_word_length = (
        sum(len(word) for word in words) / word_count
        if word_count > 0 else 0
    )

    sentences = [
        sentence.strip()
        for sentence in re.split(r"[.!?]+", text)
        if sentence.strip()
    ]

    sentence_count = len(sentences)

    average_sentence_length = (
        word_count / sentence_count
        if sentence_count > 0 else 0
    )

    filler_count = sum(
        1 for word in words if word in FILLERS
    )

    filler_rate = (
        filler_count / word_count
        if word_count > 0 else 0
    )

    pronoun_count = sum(
        1 for word in words if word in PRONOUNS
    )

    pronoun_rate = (
        pronoun_count / word_count
        if word_count > 0 else 0
    )

    repetitions = REPETITION_PATTERN.findall(text)
    repetition_count = len(repetitions)

    repetition_rate = (
        repetition_count / word_count
        if word_count > 0 else 0
    )

    word_frequency = Counter(words)

    repeated_word_count = sum(
        count - 1
        for count in word_frequency.values()
        if count > 1
    )

    repeated_word_rate = (
        repeated_word_count / word_count
        if word_count > 0 else 0
    )

    return {
        "word_count": word_count,
        "unique_word_count": unique_word_count,
        "type_token_ratio": ttr,
        "average_word_length": average_word_length,
        "sentence_count": sentence_count,
        "average_sentence_length": average_sentence_length,
        "filler_count": filler_count,
        "filler_rate": filler_rate,
        "pronoun_count": pronoun_count,
        "pronoun_rate": pronoun_rate,
        "repetition_count": repetition_count,
        "repetition_rate": repetition_rate,
        "repeated_word_count": repeated_word_count,
        "repeated_word_rate": repeated_word_rate
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("VAS LINGUISTIC FEATURE EXTRACTION")
    print("=" * 60)

    manifest = pd.read_csv(MANIFEST_PATH)

    manifest["participant_id"] = (
        manifest["participant_id"]
        .astype(str)
        .str.upper()
    )

    manifest_lookup = (
        manifest.set_index("participant_id").to_dict("index")
    )

    transcript_files = sorted(
        TRANSCRIPT_DIR.glob("*.txt"),
        key=lambda path: int(path.stem)
        if path.stem.isdigit() else path.stem
    )

    print(f"Transcript files found: {len(transcript_files)}")

    results = []
    errors = []
    unmatched = []

    for file_path in transcript_files:

        participant_id = "VAS" + file_path.stem.upper()

        try:

            if participant_id not in manifest_lookup:
                unmatched.append(participant_id)
                continue

            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            features = extract_linguistic_features(text)

            metadata = manifest_lookup[participant_id]

            features["participant_id"] = participant_id
            features["dataset"] = "VAS"
            features["split"] = metadata["split"]
            features["label"] = metadata["label"]

            results.append(features)

        except Exception as error:

            errors.append({
                "participant_id": participant_id,
                "error": str(error)
            })

    if results:

        dataframe = pd.DataFrame(results)

        columns = [
            "participant_id",
            "dataset",
            "split",
            "label"
        ] + [
            column for column in dataframe.columns
            if column not in {
                "participant_id", "dataset", "split", "label"
            }
        ]

        dataframe = dataframe[columns]
        dataframe.to_csv(OUTPUT_PATH, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(ERROR_PATH, index=False)

    print("\nEXTRACTION SUMMARY")
    print(f"Successfully processed: {len(results)}")
    print(f"Errors: {len(errors)}")
    print(f"Unmatched participants: {len(unmatched)}")

    print(f"Feature file: {OUTPUT_PATH}")

    if unmatched:
        print("Unmatched IDs:", unmatched)

    if errors:
        print(f"Error report: {ERROR_PATH}")

    print("\nVAS LINGUISTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":
    main()
