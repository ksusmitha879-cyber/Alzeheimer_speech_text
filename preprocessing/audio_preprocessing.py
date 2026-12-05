import librosa
import numpy as np

def load_audio(file_path):
    audio, sample_rate = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    audio = audio.astype(np.float32)

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    return audio, sample_rate


if __name__ == "__main__":
    audio, sr = load_audio("dataset/audio/sample.wav")

    print("Sample rate:", sr)
    print("Audio duration:", len(audio) / sr)