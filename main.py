import argparse
import random

import numpy as np
import torch

from config.config import create_project_directories
from config.dataset_config import (
    ADRESS_RAW,
    VAS_RAW,
    LU_RAW,
    MANIFEST_ROOT,
)
from config.model_config import RANDOM_SEED


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_dataset_folders():
    print("\nChecking raw dataset folders...\n")

    folders = {
        "ADReSS": ADRESS_RAW,
        "VAS": VAS_RAW,
        "English Lu": LU_RAW,
    }

    for name, path in folders.items():
        if path.exists():
            print(f"[FOUND] {name}: {path}")
        else:
            print(f"[MISSING] {name}: {path}")

    if MANIFEST_ROOT.exists():
        print(f"\n[FOUND] Manifest directory: {MANIFEST_ROOT}")
    else:
        print("\n[MISSING] Manifest directory")


def main():
    parser = argparse.ArgumentParser(
        description="Alzheimer's Speech-Text Multimodal Project"
    )

    parser.add_argument(
        "--stage",
        choices=["setup", "check"],
        default="setup",
        help="Project stage to execute",
    )

    args = parser.parse_args()

    set_seed()
    create_project_directories()

    if args.stage == "setup":
        print("Project output directories created successfully.")

    elif args.stage == "check":
        check_dataset_folders()


if __name__ == "__main__":
    main()