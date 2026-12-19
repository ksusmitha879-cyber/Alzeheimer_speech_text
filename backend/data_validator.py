
from pathlib import Path


ALLOWED_AUDIO_FORMATS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac"
}


MAX_AUDIO_SIZE_MB = 100


def validate_audio(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            "Uploaded audio file does not exist."
        )

    if not path.is_file():
        raise ValueError(
            "The supplied path is not a file."
        )

    if path.suffix.lower() not in ALLOWED_AUDIO_FORMATS:
        raise ValueError(
            "Unsupported audio format. "
            "Upload WAV, MP3, M4A or FLAC."
        )

    if path.stat().st_size == 0:
        raise ValueError(
            "The uploaded audio file is empty."
        )

    file_size_mb = path.stat().st_size / (1024 * 1024)

    if file_size_mb > MAX_AUDIO_SIZE_MB:
        raise ValueError(
            f"Audio file exceeds {MAX_AUDIO_SIZE_MB} MB."
        )

    return True


def validate_transcript(transcript):

    if transcript is None:
        raise ValueError("Transcript is required.")

    if not isinstance(transcript, str):
        raise TypeError("Transcript must be a string.")

    if not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    return True

