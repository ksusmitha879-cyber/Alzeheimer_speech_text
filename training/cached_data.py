
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "cached_embeddings"
)


class CachedADReSSDataset(Dataset):

    def __init__(self, manifest_path):

        self.data = pd.read_csv(manifest_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]
        participant_id = row["participant_id"]

        cache_path = CACHE_DIR / f"{participant_id}.pt"

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Cached embeddings not found: {cache_path}"
            )

        data = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True
        )

        return {
            "participant_id": participant_id,
            "audio_embeddings": data["audio_embeddings"],
            "text_embeddings": data["text_embeddings"],
            "attention_mask": data["attention_mask"],
            "label": data["label"]
        }


def create_cached_dataloader(
    manifest_path,
    batch_size=1,
    shuffle=False
):

    dataset = CachedADReSSDataset(manifest_path)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0
    )
