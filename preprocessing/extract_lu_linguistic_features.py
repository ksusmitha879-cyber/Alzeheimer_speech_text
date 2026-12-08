
from pathlib import Path
import re

import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT / "dataset" / "manifests" / "lu_manifest.csv"
)

TRANSCRIPT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "transcript"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed"
    / "English_Lu" / "features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "linguistic_features.csv"

ERROR_FILE = OUTPUT_DIR / "linguistic_feature_errors.csv"


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FILLERS = {
    "um", "uh", "erm", "er", "ah", "mm", "hmm"
}

PRONOUNS = {
    "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "they",
    "them", "their", "theirs"
}


def tokenize(text):

    return re.findall(
        r"\b[\w']+\b",
        str(text).lower()
    )


# ============================================================
# EXTRACT FEATURES
# ============================================================

def extract_linguistic_features(text):

    words = tokenize(text)

    word_count = len(words)

    unique_words = set(words)

    unique_word_count = len(unique_words)

    type_token_ratio = (
        unique_word_count / word_count
        if word_count else 0.0
    )

    average_word_length = (
        sum(len(word) for word in words) / word_count
        if word_count else 0.0
    )

    sentences = [
        sentence.strip()
        for sentence in re.split(r"[.!?]+", str(text))
        if sentence.strip()
    ]

    sentence_count = len(sentences)

    average_sentence_length = (
        word_count / sentence_count
        if sentence_count else 0.0
    )

    filler_count = sum(
        word in FILLERS
        for word in words
    )

    pronoun_count = sum(
        word in PRONOUNS
        for word in words
    )

    adjacent_repeated_word_count = sum(
        words[i] == words[i - 1]
        for i in range(1, word_count)
    )

    global_repeated_word_count = (
        word_count - unique_word_count
    )

    return {

        "word_count": word_count,

        "unique_word_count": unique_word_count,

        "type_token_ratio": type_token_ratio,

        "average_word_length": average_word_length,

        "sentence_count": sentence_count,

        "average_sentence_length": average_sentence_length,

        "filler_count": filler_count,

        "filler_rate": (
            filler_count / word_count
            if word_count else 0.0
        ),

        "pronoun_count": pronoun_count,

        "pronoun_rate": (
            pronoun_count / word_count
            if word_count else 0.0
        ),
        "repetition_count": adjacent_repeated_word_count,

        "repetition_rate": (
            adjacent_repeated_word_count / word_count
            if word_count else 0.0
        ),

        "repeated_word_count": global_repeated_word_count,

        "repeated_word_rate": (
            global_repeated_word_count / word_count
            if word_count else 0.0
        )       
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)

    print("ENGLISH LU LINGUISTIC FEATURE EXTRACTION")

    print("=" * 60)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "participant_id",
        "dataset",
        "split",
        "label",
        "transcript_path"
    ]

    for column in required_columns:

        if column not in manifest.columns:

            raise ValueError(
                f"Missing manifest column: {column}"
            )

    manifest = manifest[
        (manifest["dataset"] == "English_Lu")
        & (manifest["split"] == "external")
    ].copy()

    manifest["participant_id"] = (
        manifest["participant_id"]
        .astype(str)
        .str.upper()
    )

    if manifest["participant_id"].duplicated().any():

        raise ValueError(
            "Duplicate participant IDs in manifest."
        )

    results = []

    errors = []

    for _, row in manifest.iterrows():

        participant_id = row["participant_id"]

        transcript_path = Path(
            row["transcript_path"]
        )

        try:

            if not transcript_path.exists():

                # Use the known transcript directory as a fallback.
                transcript_path = (
                    TRANSCRIPT_DIR
                    / f"{participant_id}.txt"
                )

            if not transcript_path.exists():

                raise FileNotFoundError(
                    f"Transcript not found for {participant_id}"
                )

            with open(
                transcript_path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as file:

                text = file.read().strip()

            if not text:

                raise ValueError(
                    "Transcript is empty."
                )

            features = extract_linguistic_features(text)

            features["participant_id"] = participant_id

            features["dataset"] = row["dataset"]

            features["split"] = row["split"]

            features["label"] = row["label"]

            results.append(features)

        except Exception as error:

            errors.append({

                "participant_id": participant_id,

                "error": str(error)

            })

    if results:

        dataframe = pd.DataFrame(results)

        columns = ["participant_id"] + [
            column
            for column in dataframe.columns
            if column != "participant_id"
        ]

        dataframe = dataframe[columns]

        dataframe.to_csv(
            OUTPUT_FILE,
            index=False
        )

    if errors:

        pd.DataFrame(errors).to_csv(
            ERROR_FILE,
            index=False
        )

    print("\n" + "=" * 60)

    print("LINGUISTIC FEATURE EXTRACTION SUMMARY")

    print("=" * 60)

    print("Successfully processed:", len(results))

    print("Errors:", len(errors))

    print("Output:", OUTPUT_FILE)

    if errors:
        print("Error report:", ERROR_FILE)

    print("\nENGLISH LU LINGUISTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":

    main()
