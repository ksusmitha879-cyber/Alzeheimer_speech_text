
import re
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = (
    PROJECT_ROOT / "dataset" / "raw" / "VAS" /
    "transcript" / "transcripts.zip"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "VAS" /
    "transcripts"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_participant_speech(chat_text):
    participant_utterances = []

    for line in chat_text.splitlines():

        # Keep participant speech only
        if not line.startswith("*PAR:"):
            continue

        text = line.split(":", 1)[1].strip()

        # Remove CHAT timestamps such as 340_2442
        # Remove CHAT timestamps and their surrounding control characters
        text = re.sub(r"\x15\d+_\d+\x15", "", text)

        # Remove CHAT annotations in square brackets
        text = re.sub(r"\[[^\]]*\]", "", text)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Fix spaces before punctuation
        text = re.sub(r"\s+([?.!,])", r"\1", text)

        if text:
            participant_utterances.append(text)

    return " ".join(participant_utterances)


success_count = 0
error_count = 0

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    chat_files = [
        name for name in archive.namelist()
        if name.lower().endswith(".cha")
    ]

    print("CHAT files found:", len(chat_files))

    for member in chat_files:
        try:
            content = archive.read(member).decode(
                "utf-8", errors="replace"
            )

            transcript = extract_participant_speech(content)

            filename = Path(member).stem + ".txt"
            output_path = OUTPUT_DIR / filename

            output_path.write_text(
                transcript,
                encoding="utf-8"
            )

            success_count += 1

        except Exception as error:
            error_count += 1
            print("ERROR:", member, "|", error)


print("\nTranscript preprocessing completed.")
print("Successful:", success_count)
print("Errors:", error_count)
print("Output folder:", OUTPUT_DIR)

# Display one processed transcript for inspection
sample_path = OUTPUT_DIR / "001.txt"

if sample_path.exists():
    print("\nSample processed transcript (001.txt):")
    print(sample_path.read_text(encoding="utf-8")[:1500])
