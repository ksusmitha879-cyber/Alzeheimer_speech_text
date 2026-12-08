
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset" / "raw" / "ADReSS"
OUTPUT = ROOT / "dataset" / "processed" / "ADReSS" / "reference_transcripts"

OUTPUT.mkdir(parents=True, exist_ok=True)


def clean_chat_text(text):
    """Remove CHAT annotations while preserving speech information."""
     
def clean_chat_text(text):
    """Clean CHAT notation while preserving participant speech."""

    # Handle CHAT replacement notation.
    # Example: overspilling [: overflowing] -> overflowing
    text = re.sub(
        r"\S+\s+\[:\s*(.*?)\]",
        r"\1",
        text
    )

    # Remove CHAT error coding
    text = re.sub(r"\[\*.*?\]", "", text)

    # Remove remaining square-bracket annotations
    text = re.sub(r"\[.*?\]", "", text)

    # Remove CHAT pause notation
    text = text.replace("(.)", " ")

    # Expand optional sounds in parentheses
    # Example: sayin(g) -> saying
    # Example: an(d) -> and
    text = re.sub(r"\(([^()]*)\)", r"\1", text)

    # Remove CHAT interruption and trailing-off markers
    text = re.sub(r"\+\s*/\.", "", text)
    text = text.replace("+...", "")

    # Remove CHAT symbols
    # Remove CHAT ampersand markers but preserve the following word
    text = re.sub(r"&(?=[a-zA-Z])", "", text)
    text = text.replace("&=", "")
    text = re.sub(r"[<>]", "", text)

    # Remove timestamps
    text = re.sub(r"\b\d+_\d+\b", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()



def extract_participant_speech(chat_file):
    """Extract only *PAR utterances, including continuation lines."""

    participant_lines = []
    collecting = False

    with open(
        chat_file, "r", encoding="utf-8", errors="replace"
    ) as file:

        for line in file:
            line = line.rstrip()

            # Start of a new utterance
            if line.startswith("*"):
                collecting = line.startswith("*PAR:")
                
                if collecting:
                    speech = line.split(":", 1)[1].strip()
                    participant_lines.append(speech)

            # Continuation of a PAR utterance
            elif collecting:
                if line.startswith("%") or line.startswith("@"):
                    collecting = False
                else:
                    participant_lines.append(line.strip())

    raw_text = " ".join(participant_lines)

    return clean_chat_text(raw_text)


# Locate all original transcripts
transcript_folders = [
    DATA / "train" / "transcripts" / "transcription" / "cc",
    DATA / "train" / "transcripts" / "transcription" / "cd",
    DATA / "test" / "transcripts" / "transcription"
]

processed = 0
errors = []

print("=" * 55)
print("ADReSS CHAT TRANSCRIPT PREPROCESSING")
print("=" * 55)

for folder in transcript_folders:

    if not folder.exists():
        errors.append(f"Folder not found: {folder}")
        continue

    for chat_file in sorted(folder.glob("*.cha")):

        try:
            clean_text = extract_participant_speech(chat_file)

            output_file = OUTPUT / f"{chat_file.stem}.txt"

            with open(
                output_file, "w", encoding="utf-8"
            ) as file:
                file.write(clean_text)

            processed += 1

        except Exception as e:
            errors.append(f"{chat_file.name}: {e}")

print("\nPREPROCESSING SUMMARY")
print("Successfully processed:", processed)
print("Errors:", len(errors))

if errors:
    for error in errors:
        print(error)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT)

print("\nPREPROCESSING COMPLETED")
