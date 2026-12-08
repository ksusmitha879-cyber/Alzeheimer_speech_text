
from pathlib import Path
import re
import pandas as pd
from collections import Counter

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_DIR = ROOT / "dataset" / "processed" / "ADReSS" / "reference_transcripts"
ASR_DIR = ROOT / "dataset" / "processed" / "ADReSS" / "asr_transcripts"

MANIFEST_PATH = ROOT / "dataset" / "manifests" / "adress_manifest.csv"

OUTPUT_DIR = ROOT / "dataset" / "processed" / "ADReSS" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LINGUISTIC FEATURE DEFINITIONS
# ============================================================

FILLERS = {
    "um", "uh", "erm", "hmm", "mm", "mhm"
}

PRONOUNS = {
    "i", "me", "my", "mine", "we", "us", "our",
    "you", "your", "he", "him", "his", "she",
    "her", "it", "they", "them", "their"
}

REPETITION_PATTERN = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)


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
# PROCESS TRANSCRIPT DIRECTORY
# ============================================================

def process_transcripts(transcript_dir, manifest_lookup, output_name):

    results = []
    errors = []

    transcript_files = list(transcript_dir.rglob("*.txt"))

    print(f"\nProcessing: {transcript_dir.name}")
    print(f"Transcript files found: {len(transcript_files)}")

    for file_path in transcript_files:

        participant_id = file_path.stem.upper()

        try:

            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            features = extract_linguistic_features(text)

            features["participant_id"] = participant_id

            if participant_id in manifest_lookup:

                metadata = manifest_lookup[participant_id]

                for column in ["split", "label"]:
                    if column in metadata:
                        features[column] = metadata[column]

            results.append(features)

        except Exception as error:

            errors.append({
                "participant_id": participant_id,
                "error": str(error)
            })

    if results:

        dataframe = pd.DataFrame(results)

        columns = ["participant_id"] + [
            col for col in dataframe.columns
            if col != "participant_id"
        ]

        dataframe = dataframe[columns]

        output_path = OUTPUT_DIR / output_name

        dataframe.to_csv(output_path, index=False)

        print(f"Successfully processed: {len(results)}")
        print(f"Saved: {output_path}")

    if errors:

        error_path = OUTPUT_DIR / (
            output_name.replace(".csv", "_errors.csv")
        )

        pd.DataFrame(errors).to_csv(
            error_path,
            index=False
        )

        print(f"Errors: {len(errors)}")
        print(f"Error report: {error_path}")

    return len(results), len(errors)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("ADReSS LINGUISTIC FEATURE EXTRACTION")
    print("=" * 60)

    manifest = pd.read_csv(MANIFEST_PATH)

    possible_columns = [
        "participant_id", "participant",
        "speaker_id", "subject_id", "id", "filename"
    ]

    id_column = next(
        (
            column for column in possible_columns
            if column in manifest.columns
        ),
        None
    )

    if id_column is None:
        raise ValueError(
            f"Participant ID column not found. "
            f"Available columns: {list(manifest.columns)}"
        )

    manifest[id_column] = (
        manifest[id_column]
        .astype(str)
        .str.upper()
        .str.replace(r"\.(WAV|CHA|TXT)$", "", regex=True)
    )

    manifest_lookup = (
        manifest.set_index(id_column).to_dict("index")
    )

    ref_success, ref_errors = process_transcripts(
        REFERENCE_DIR,
        manifest_lookup,
        "reference_linguistic_features.csv"
    )

    asr_success, asr_errors = process_transcripts(
        ASR_DIR,
        manifest_lookup,
        "asr_linguistic_features.csv"
    )

    print("\n" + "=" * 60)
    print("LINGUISTIC FEATURE EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Reference transcripts processed: {ref_success}")
    print(f"Reference errors: {ref_errors}")

    print(f"ASR transcripts processed: {asr_success}")
    print(f"ASR errors: {asr_errors}")

    print("\nLINGUISTIC FEATURE EXTRACTION FINISHED")


if __name__ == "__main__":
    main()
