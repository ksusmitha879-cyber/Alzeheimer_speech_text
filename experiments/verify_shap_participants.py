
import pandas as pd


manifest_train = pd.read_csv(
    "dataset/manifests/adress_train.csv"
)

manifest_validation = pd.read_csv(
    "dataset/manifests/adress_validation.csv"
)

acoustic = pd.read_csv(
    "dataset/processed/ADReSS/features/acoustic_features.csv"
)

linguistic = pd.read_csv(
    "dataset/processed/ADReSS/features/reference_linguistic_features.csv"
)


train_ids = set(
    manifest_train["participant_id"].astype(str)
)

validation_ids = set(
    manifest_validation["participant_id"].astype(str)
)

acoustic_ids = set(
    acoustic["participant_id"].astype(str)
)

linguistic_ids = set(
    linguistic["participant_id"].astype(str)
)


print("Training manifest:", len(train_ids))
print("Validation manifest:", len(validation_ids))

print("\nAcoustic feature matching:")
print("Training missing:", sorted(train_ids - acoustic_ids))
print("Validation missing:", sorted(validation_ids - acoustic_ids))

print("\nLinguistic feature matching:")
print("Training missing:", sorted(train_ids - linguistic_ids))
print("Validation missing:", sorted(validation_ids - linguistic_ids))

print("\nTraining/validation overlap:")
print(sorted(train_ids & validation_ids))

print("\nAll checks complete.")
