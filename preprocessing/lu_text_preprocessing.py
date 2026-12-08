
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "dataset" / "raw" / "English_Lu"
OUTPUT = ROOT / "dataset" / "processed" / "English_Lu" / "transcript"

OUTPUT.mkdir(parents=True, exist_ok=True)


def clean_chat_text(text):
    """Clean CHAT notation while preserving participant speech."""

    # Use replacement wording where CHAT provides an explicit correction.
    text = re.sub(r"\S+\s+\[:\s*(.*?)\]", r"\1", text)

    # Remove CHAT error codes and bracketed annotations.
    text = re.sub(r"\[\*.*?\]", " ", text)
    text = re.sub(r"\[.*?\]", " ", text)

    # Remove CHAT pause notation.
    text = text.replace("(.)", " ")

    # Expand optional sounds: sayin(g) -> saying.
    text = re.sub(r"\(([^()]*)\)", r"\1", text)

    # Remove CHAT interruption and trailing-off markers.
    text = re.sub(r"\+\s*/\.", " ", text)
    text = text.replace("+...", " ")

    # Remove CHAT prefixes while retaining the spoken word.
    # Examples: &-um -> um, &+w -> w.
    text = re.sub(r"&[-+](?=[a-zA-Z])", "", text)
    text = text.replace("&=", " ")

    # Remove remaining CHAT symbols.
    text = re.sub(r"[<>]", " ", text)

    # Remove CHAT timing information.
    text = re.sub(r"\b\d+_\d+\b", " ", text)

    # Remove CHAT codes attached to words, e.g. right$co.
    text = re.sub(r"\$[A-Za-z]+", "", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_participant_speech(chat_file):
    """Extract only participant (*PAR) utterances."""

    participant_lines = []
    collecting = False

    with open(
        chat_file, "r", encoding="utf-8", errors="replace"
    ) as file:

        for line in file:
            line = line.rstrip()

            # A new speaker or CHAT header starts a new section.
            if line.startswith("*"):
                collecting = line.startswith("*PAR:")

                if collecting:
                    speech = line.split(":", 1)[1].strip()
                    participant_lines.append(speech)

            # Continue a participant utterance if it spans lines.
            elif collecting:
                if line.startswith("%") or line.startswith("@"):
                    collecting = False
                else:
                    participant_lines.append(line.strip())

    raw_text = " ".join(participant_lines)

    return clean_chat_text(raw_text)


# Find all English Lu CHAT transcripts recursively.
chat_files = sorted(DATA.rglob("*.cha"))

processed = 0
empty = 0
errors = []

print("=" * 55)
print("ENGLISH LU CHAT TRANSCRIPT PREPROCESSING")
print("=" * 55)

print("CHAT files found:", len(chat_files))

for chat_file in chat_files:

    try:
        clean_text = extract_participant_speech(chat_file)

        output_file = OUTPUT / f"{chat_file.stem}.txt"

        with open(
            output_file, "w", encoding="utf-8"
        ) as file:
            file.write(clean_text)

        processed += 1

        if not clean_text:
            empty += 1

    except Exception as e:
        errors.append(f"{chat_file.name}: {e}")


print("\nPREPROCESSING SUMMARY")
print("Successfully processed:", processed)
print("Empty transcripts:", empty)
print("Errors:", len(errors))

if errors:
    for error in errors:
        print(error)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT)

print("\nPREPROCESSING COMPLETED")
