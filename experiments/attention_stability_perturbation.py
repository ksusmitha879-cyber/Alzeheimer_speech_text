
import sys
import random
import re
import csv

from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from scipy.stats import spearmanr
from transformers import AutoTokenizer, AutoModel


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from models.cached_multimodal_model import CachedMultimodalClassifier


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# DATASET PATHS
# ============================================================

MANIFEST_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "manifests"
    / "adress_validation.csv"
)

TRANSCRIPT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "reference_transcripts"
)

CACHE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "ADReSS"
    / "cached_embeddings"
)


# ============================================================
# MODEL PATHS
# ============================================================

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "best_cached_multimodal_model.pth"
)


# ============================================================
# ORIGINAL ATTENTION PATHS
# ============================================================

ORIGINAL_ATTENTION_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "results"
    / "explainability"
    / "cross_attention"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "results"
    / "explainability"
    / "attention_stability_perturbation"
)

PARTICIPANT_RESULTS_PATH = (
    OUTPUT_DIR / "participant_attention_stability.csv"
)

SUMMARY_RESULTS_PATH = (
    OUTPUT_DIR / "attention_stability_summary.csv"
)


# ============================================================
# BERT CONFIGURATION
# ============================================================

MODEL_NAME = "bert-base-uncased"

MAX_TEXT_LENGTH = 512


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

PERTURBATION_TYPES = [
    "deletion",
    "insertion",
    "substitution"
]

PERTURBATION_LEVELS = [5, 10, 20]

RANDOM_SEED = 42

TOP_K = 5

random.seed(RANDOM_SEED)

np.random.seed(RANDOM_SEED)

torch.manual_seed(RANDOM_SEED)


# ============================================================
# TRANSCRIPT PERTURBATION
# ============================================================

def perturb_transcript(
    transcript,
    perturbation_type,
    percentage,
    rng
):

    if perturbation_type not in [
        "deletion",
        "insertion",
        "substitution"
    ]:

        raise ValueError(
            f"Unknown perturbation type: {perturbation_type}"
        )

    if not 0 < percentage <= 100:

        raise ValueError(
            "Perturbation percentage must be between 0 and 100."
        )

    matches = list(
        re.finditer(r"\S+", transcript)
    )

    words = [
        match.group() for match in matches
    ]

    if not words:

        raise ValueError(
            "Cannot perturb an empty transcript."
        )

    number_to_change = max(
        1,
        round(len(words) * percentage / 100)
    )

    number_to_change = min(
        number_to_change,
        len(words)
    )

    selected_indices = set(
        rng.sample(
            range(len(words)),
            number_to_change
        )
    )

    insertion_words = [
        "the",
        "and",
        "because",
        "well",
        "um"
    ]

    substitution_words = [
        "something",
        "person",
        "another",
        "there",
        "someone"
    ]

    output_parts = []

    alignment = []

    cursor = 0

    perturbed_index = 0

    for index, match in enumerate(matches):

        start, end = match.span()

        word = match.group()

        output_parts.append(
            transcript[cursor:start]
        )

        # ----------------------------------------------------
        # DELETION
        # ----------------------------------------------------

        if (
            perturbation_type == "deletion"
            and index in selected_indices
        ):

            alignment.append({
                "original_index": index,
                "perturbed_index": None,
                "operation": "deletion"
            })

        # ----------------------------------------------------
        # SUBSTITUTION
        # ----------------------------------------------------

        elif (
            perturbation_type == "substitution"
            and index in selected_indices
        ):

            match_parts = re.match(
                r"^(\W*)([\w'-]+)(\W*)$",
                word,
                flags=re.UNICODE
            )

            if match_parts:

                prefix, core_word, suffix = (
                    match_parts.groups()
                )

                candidates = [
                    candidate
                    for candidate in substitution_words
                    if candidate.lower() != core_word.lower()
                ]

                replacement = rng.choice(candidates)

                output_parts.append(
                    prefix + replacement + suffix
                )

            else:

                output_parts.append(word)

            alignment.append({
                "original_index": index,
                "perturbed_index": perturbed_index,
                "operation": "substitution"
            })

            perturbed_index += 1

        # ----------------------------------------------------
        # UNCHANGED WORD
        # ----------------------------------------------------

        else:

            output_parts.append(word)

            alignment.append({
                "original_index": index,
                "perturbed_index": perturbed_index,
                "operation": "unchanged"
            })

            perturbed_index += 1

            # ------------------------------------------------
            # INSERTION
            # ------------------------------------------------

            if (
                perturbation_type == "insertion"
                and index in selected_indices
            ):

                inserted_word = rng.choice(
                    insertion_words
                )

                output_parts.append(
                    " " + inserted_word
                )

                alignment.append({
                    "original_index": None,
                    "perturbed_index": perturbed_index,
                    "operation": "insertion"
                })

                perturbed_index += 1

        cursor = end

    output_parts.append(
        transcript[cursor:]
    )

    return "".join(output_parts), alignment


# ============================================================
# TEXT EMBEDDING EXTRACTION
# ============================================================

def extract_text_embeddings(
    transcript,
    tokenizer,
    text_encoder
):

    tokens = tokenizer(
        transcript,
        max_length=MAX_TEXT_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    with torch.inference_mode():

        text_output = text_encoder(
            input_ids=tokens["input_ids"].to(DEVICE),
            attention_mask=tokens["attention_mask"].to(DEVICE)
        )

    text_embeddings = (
        text_output.last_hidden_state.squeeze(0)
    )

    attention_mask = (
        tokens["attention_mask"].squeeze(0)
    )

    return text_embeddings, attention_mask


# ============================================================
# TOKENIZATION WITH WORD ALIGNMENT
# ============================================================

def tokenize_with_word_alignment(
    transcript,
    tokenizer
):

    words = transcript.split()

    tokens = tokenizer(
        words,
        is_split_into_words=True,
        max_length=MAX_TEXT_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    word_ids = tokens.word_ids(
        batch_index=0
    )

    return {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "word_ids": word_ids
    }


# ============================================================
# CROSS-ATTENTION EXTRACTION
# ============================================================

def extract_attention(
    audio_embeddings,
    text_embeddings,
    attention_mask,
    model
):

    with torch.inference_mode():

        logits, audio_weights, text_weights = model(
            audio_embeddings.unsqueeze(0).to(DEVICE),
            text_embeddings.unsqueeze(0).to(DEVICE),
            attention_mask.unsqueeze(0).to(DEVICE)
        )

    probability = torch.sigmoid(logits).item()

    audio_to_text = (
        audio_weights[0].cpu().numpy()
    )

    text_to_audio = (
        text_weights[0].cpu().numpy()
    )

    return (
        audio_to_text,
        text_to_audio,
        probability
    )


# ============================================================
# LOAD CACHED AUDIO EMBEDDINGS
# ============================================================

def load_audio_embeddings(participant_id):

    cache_path = (
        CACHE_DIR / f"{participant_id}.pt"
    )

    if not cache_path.exists():

        raise FileNotFoundError(
            f"Cached embeddings not found: {cache_path}"
        )

    cached_data = torch.load(
        cache_path,
        map_location=DEVICE,
        weights_only=True
    )

    return cached_data["audio_embeddings"]


# ============================================================
# ATTENTION VECTOR COMPARISON
# ============================================================

def compare_attention_vectors(
    original,
    perturbed,
    top_k=5
):

    original = np.asarray(
        original,
        dtype=float
    )

    perturbed = np.asarray(
        perturbed,
        dtype=float
    )

    if len(original) != len(perturbed):

        raise ValueError(
            "Attention vectors must have equal lengths."
        )

    if len(original) < 2:

        return np.nan, np.nan

    if (
        not np.all(np.isfinite(original))
        or not np.all(np.isfinite(perturbed))
    ):

        return np.nan, np.nan

    correlation = spearmanr(
        original,
        perturbed
    ).statistic

    k = min(
        top_k,
        len(original)
    )

    original_top = set(
        np.argsort(original)[-k:]
    )

    perturbed_top = set(
        np.argsort(perturbed)[-k:]
    )

    top_k_overlap = (
        len(original_top & perturbed_top) / k
    )

    return (
        correlation,
        top_k_overlap
    )


# ============================================================
# AGGREGATE TOKEN ATTENTION BY WORD
# ============================================================

def aggregate_attention_by_word(
    attention_matrix,
    word_ids,
    number_of_words,
    aggregation="sum"
):

    attention_matrix = np.asarray(
        attention_matrix,
        dtype=float
    )

    word_attention = np.zeros(
        (attention_matrix.shape[0], number_of_words),
        dtype=float
    )

    for word_index in range(number_of_words):

        token_positions = [
            token_index
            for token_index, mapped_word in enumerate(word_ids)
            if mapped_word == word_index
        ]

        if not token_positions:
            continue

        selected_attention = attention_matrix[
            :, token_positions
        ]

        if aggregation == "sum":

            word_attention[:, word_index] = (
                selected_attention.sum(axis=1)
            )

        elif aggregation == "mean":

            word_attention[:, word_index] = (
                selected_attention.mean(axis=1)
            )

        else:

            raise ValueError(
                f"Unknown aggregation method: {aggregation}"
            )

    return word_attention


# ============================================================
# GET UNCHANGED WORD ALIGNMENT
# ============================================================

def get_unchanged_word_alignment(alignment):

    original_indices = []

    perturbed_indices = []

    for item in alignment:

        if item["operation"] == "unchanged":

            original_indices.append(
                item["original_index"]
            )

            perturbed_indices.append(
                item["perturbed_index"]
            )

    return (
        original_indices,
        perturbed_indices
    )


# ============================================================
# FILTER WORDS WITH VALID BERT TOKENS
# ============================================================

def filter_valid_word_alignment(
    original_word_indices,
    perturbed_word_indices,
    original_word_ids,
    perturbed_word_ids
):

    valid_original = []

    valid_perturbed = []

    for original_index, perturbed_index in zip(
        original_word_indices,
        perturbed_word_indices
    ):

        original_exists = any(
            word_id == original_index
            for word_id in original_word_ids
        )

        perturbed_exists = any(
            word_id == perturbed_index
            for word_id in perturbed_word_ids
        )

        if original_exists and perturbed_exists:

            valid_original.append(
                original_index
            )

            valid_perturbed.append(
                perturbed_index
            )

    return (
        valid_original,
        valid_perturbed
    )


# ============================================================
# AUDIO-TO-TEXT ATTENTION STABILITY
# ============================================================

def calculate_word_attention_stability(
    original_attention,
    perturbed_attention,
    original_word_indices,
    perturbed_word_indices,
    top_k=5
):

    original_attention = np.asarray(
        original_attention,
        dtype=float
    )

    perturbed_attention = np.asarray(
        perturbed_attention,
        dtype=float
    )

    if not original_word_indices:

        return [], []

    original_selected = original_attention[
        :, original_word_indices
    ]

    perturbed_selected = perturbed_attention[
        :, perturbed_word_indices
    ]

    # Normalize attention over shared unchanged words.

    original_sums = original_selected.sum(
        axis=1,
        keepdims=True
    )

    perturbed_sums = perturbed_selected.sum(
        axis=1,
        keepdims=True
    )

    original_selected = np.divide(
        original_selected,
        original_sums,
        out=np.zeros_like(original_selected),
        where=original_sums != 0
    )

    perturbed_selected = np.divide(
        perturbed_selected,
        perturbed_sums,
        out=np.zeros_like(perturbed_selected),
        where=perturbed_sums != 0
    )

    correlations = []

    overlaps = []

    for row in range(original_selected.shape[0]):

        correlation, overlap = compare_attention_vectors(
            original_selected[row],
            perturbed_selected[row],
            top_k=top_k
        )

        correlations.append(correlation)

        overlaps.append(overlap)

    return correlations, overlaps


# ============================================================
# TEXT-TO-AUDIO ATTENTION STABILITY
# ============================================================

def calculate_text_to_audio_stability(
    original_attention,
    perturbed_attention,
    original_word_ids,
    perturbed_word_ids,
    original_word_indices,
    perturbed_word_indices,
    top_k=5
):

    original_attention = np.asarray(
        original_attention,
        dtype=float
    )

    perturbed_attention = np.asarray(
        perturbed_attention,
        dtype=float
    )

    correlations = []

    overlaps = []

    for original_index, perturbed_index in zip(
        original_word_indices,
        perturbed_word_indices
    ):

        original_positions = [
            i for i, word_id in enumerate(original_word_ids)
            if word_id == original_index
        ]

        perturbed_positions = [
            i for i, word_id in enumerate(perturbed_word_ids)
            if word_id == perturbed_index
        ]

        if not original_positions or not perturbed_positions:

            continue

        original_vector = original_attention[
            original_positions, :
        ].mean(axis=0)

        perturbed_vector = perturbed_attention[
            perturbed_positions, :
        ].mean(axis=0)

        correlation, overlap = compare_attention_vectors(
            original_vector,
            perturbed_vector,
            top_k=top_k
        )

        correlations.append(correlation)

        overlaps.append(overlap)

    return correlations, overlaps


# ============================================================
# SAFE METRIC SUMMARY
# ============================================================

def summarize_metrics(
    correlations,
    overlaps
):

    correlations = np.asarray(
        correlations,
        dtype=float
    )

    overlaps = np.asarray(
        overlaps,
        dtype=float
    )

    valid_correlations = correlations[
        np.isfinite(correlations)
    ]

    valid_overlaps = overlaps[
        np.isfinite(overlaps)
    ]

    mean_correlation = (
        float(valid_correlations.mean())
        if len(valid_correlations) > 0
        else np.nan
    )

    mean_overlap = (
        float(valid_overlaps.mean())
        if len(valid_overlaps) > 0
        else np.nan
    )

    return {
        "mean_spearman": mean_correlation,
        "mean_top5_overlap": mean_overlap,
        "valid_spearman_comparisons": len(valid_correlations),
        "valid_top5_comparisons": len(valid_overlaps)
    }


# ============================================================
# LOAD ORIGINAL ATTENTION ARRAYS
# ============================================================

def load_original_attention(participant_id):

    audio_path = (
        ORIGINAL_ATTENTION_DIR
        / f"{participant_id}_audio_to_text.npy"
    )

    text_path = (
        ORIGINAL_ATTENTION_DIR
        / f"{participant_id}_text_to_audio.npy"
    )

    if not audio_path.exists():

        raise FileNotFoundError(
            f"Original audio-to-text attention missing: {audio_path}"
        )

    if not text_path.exists():

        raise FileNotFoundError(
            f"Original text-to-audio attention missing: {text_path}"
        )

    audio_attention = np.load(
        audio_path,
        allow_pickle=False
    )

    text_attention = np.load(
        text_path,
        allow_pickle=False
    )

    if audio_attention.shape != (16, 512):

        raise ValueError(
            f"{participant_id}: unexpected audio attention shape "
            f"{audio_attention.shape}"
        )

    if text_attention.shape != (512, 16):

        raise ValueError(
            f"{participant_id}: unexpected text attention shape "
            f"{text_attention.shape}"
        )

    return (
        audio_attention,
        text_attention
    )


# ============================================================
# LOAD MANIFEST
# ============================================================

def load_manifest():

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    participants = []

    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "participant_id",
            "label"
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):

            raise ValueError(
                "Manifest must contain participant_id and label columns."
            )

        for row in reader:

            participants.append({
                "participant_id": row["participant_id"].strip(),
                "label": row["label"].strip()
            })

    if not participants:

        raise ValueError(
            "No participants found in manifest."
        )

    return participants


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment():

    print("\nLoading dataset manifest...")

    participants = load_manifest()

    print(
        "Participants:",
        len(participants)
    )

    print("\nLoading BERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    if not tokenizer.is_fast:

        raise RuntimeError(
            "A fast tokenizer is required for word alignment."
        )

    print("Loading BERT encoder...")

    text_encoder = AutoModel.from_pretrained(
        MODEL_NAME
    )

    text_encoder.to(DEVICE)

    text_encoder.eval()

    text_encoder.requires_grad_(False)

    print("Loading trained multimodal model...")

    model = CachedMultimodalClassifier()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.to(DEVICE)

    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Prepare output files safely.
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if PARTICIPANT_RESULTS_PATH.exists():

        raise FileExistsError(
            f"Output already exists: {PARTICIPANT_RESULTS_PATH}. "
            "Rename or back up the previous experiment output before "
            "running again."
        )

    if SUMMARY_RESULTS_PATH.exists():

        raise FileExistsError(
            f"Output already exists: {SUMMARY_RESULTS_PATH}. "
            "Rename or back up the previous experiment output before "
            "running again."
        )

    result_rows = []

    total_conditions = (
        len(participants)
        * len(PERTURBATION_TYPES)
        * len(PERTURBATION_LEVELS)
    )

    completed_conditions = 0

    # --------------------------------------------------------
    # Participant loop
    # --------------------------------------------------------

    for participant_number, participant in enumerate(
        participants,
        start=1
    ):

        participant_id = participant["participant_id"]

        label = participant["label"]

        print(
            f"\nParticipant {participant_number}/{len(participants)}: "
            f"{participant_id} ({label})"
        )

        transcript_path = (
            TRANSCRIPT_DIR / f"{participant_id}.txt"
        )

        if not transcript_path.exists():

            raise FileNotFoundError(
                f"Transcript missing: {transcript_path}"
            )

        transcript = transcript_path.read_text(
            encoding="utf-8"
        )

        original_words = transcript.split()

        # ----------------------------------------------------
        # Original tokenization and alignment
        # ----------------------------------------------------

        original_token_data = tokenize_with_word_alignment(
            transcript,
            tokenizer
        )

        original_word_ids = (
            original_token_data["word_ids"]
        )

        

        if not torch.equal(
            original_token_data["input_ids"],
            tokenizer(
                transcript,
                max_length=MAX_TEXT_LENGTH,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )["input_ids"]
        ):

            raise ValueError(
                f"{participant_id}: original tokenization mismatch."
            )

        # ----------------------------------------------------
        # Load original attention and audio embeddings
        # ----------------------------------------------------

        original_audio_attention, original_text_attention = (
            load_original_attention(participant_id)
        )

        audio_embeddings = load_audio_embeddings(
            participant_id
        )

        # Verify original attention token alignment.
        original_audio_word_attention = aggregate_attention_by_word(
            original_audio_attention,
            original_word_ids,
            len(original_words)
        )

        # ----------------------------------------------------
        # Perturbation type and percentage loops
        # ----------------------------------------------------

        for perturbation_type in PERTURBATION_TYPES:

            for percentage in PERTURBATION_LEVELS:

                completed_conditions += 1

                rng = random.Random(
                    f"{RANDOM_SEED}_{participant_id}_"
                    f"{perturbation_type}_{percentage}"
                )

                perturbed_transcript, alignment = (
                    perturb_transcript(
                        transcript,
                        perturbation_type,
                        percentage,
                        rng
                    )
                )

                perturbed_words = (
                    perturbed_transcript.split()
                )

                # --------------------------------------------
                # Perturbed tokenization
                # --------------------------------------------

                perturbed_token_data = (
                    tokenize_with_word_alignment(
                        perturbed_transcript,
                        tokenizer
                    )
                )

                perturbed_word_ids = (
                    perturbed_token_data["word_ids"]
                )

                # --------------------------------------------
                # Recompute BERT embeddings
                # --------------------------------------------

                perturbed_embeddings, perturbed_mask = (
                    extract_text_embeddings(
                        perturbed_transcript,
                        tokenizer,
                        text_encoder
                    )
                )

                # --------------------------------------------
                # Obtain perturbed model attention
                # --------------------------------------------

                (
                    perturbed_audio_attention,
                    perturbed_text_attention,
                    perturbed_probability
                ) = extract_attention(
                    audio_embeddings,
                    perturbed_embeddings,
                    perturbed_mask,
                    model
                )

                # --------------------------------------------
                # Identify unchanged words
                # --------------------------------------------

                (
                    original_indices,
                    perturbed_indices
                ) = get_unchanged_word_alignment(
                    alignment
                )

                (
                    original_indices,
                    perturbed_indices
                ) = filter_valid_word_alignment(
                    original_indices,
                    perturbed_indices,
                    original_word_ids,
                    perturbed_word_ids
                )

                matched_word_count = len(
                    original_indices
                )

                # --------------------------------------------
                # Audio-to-text attention
                # --------------------------------------------

                perturbed_audio_word_attention = (
                    aggregate_attention_by_word(
                        perturbed_audio_attention,
                        perturbed_word_ids,
                        len(perturbed_words)
                    )
                )

                audio_correlations, audio_overlaps = (
                    calculate_word_attention_stability(
                        original_audio_word_attention,
                        perturbed_audio_word_attention,
                        original_indices,
                        perturbed_indices,
                        top_k=TOP_K
                    )
                )

                audio_metrics = summarize_metrics(
                    audio_correlations,
                    audio_overlaps
                )

                # --------------------------------------------
                # Text-to-audio attention
                # --------------------------------------------

                text_correlations, text_overlaps = (
                    calculate_text_to_audio_stability(
                        original_text_attention,
                        perturbed_text_attention,
                        original_word_ids,
                        perturbed_word_ids,
                        original_indices,
                        perturbed_indices,
                        top_k=TOP_K
                    )
                )

                text_metrics = summarize_metrics(
                    text_correlations,
                    text_overlaps
                )

                # --------------------------------------------
                # Store audio-to-text results
                # --------------------------------------------

                result_rows.append({

                    "participant_id": participant_id,

                    "label": label,

                    "perturbation_type": perturbation_type,

                    "percentage": percentage,

                    "attention_direction": "audio_to_text",

                    "mean_spearman": audio_metrics[
                        "mean_spearman"
                    ],

                    "mean_top5_overlap": audio_metrics[
                        "mean_top5_overlap"
                    ],

                    "valid_spearman_comparisons": audio_metrics[
                        "valid_spearman_comparisons"
                    ],

                    "valid_top5_comparisons": audio_metrics[
                        "valid_top5_comparisons"
                    ],

                    "matched_unchanged_words": matched_word_count,

                    "perturbed_probability": perturbed_probability

                })

                # --------------------------------------------
                # Store text-to-audio results
                # --------------------------------------------

                result_rows.append({

                    "participant_id": participant_id,

                    "label": label,

                    "perturbation_type": perturbation_type,

                    "percentage": percentage,

                    "attention_direction": "text_to_audio",

                    "mean_spearman": text_metrics[
                        "mean_spearman"
                    ],

                    "mean_top5_overlap": text_metrics[
                        "mean_top5_overlap"
                    ],

                    "valid_spearman_comparisons": text_metrics[
                        "valid_spearman_comparisons"
                    ],

                    "valid_top5_comparisons": text_metrics[
                        "valid_top5_comparisons"
                    ],

                    "matched_unchanged_words": matched_word_count,

                    "perturbed_probability": perturbed_probability

                })

                print(
                    f"  {completed_conditions}/{total_conditions} | "
                    f"{perturbation_type} {percentage}% | "
                    f"Matched words: {matched_word_count} | "
                    f"Audio-to-text Spearman: "
                    f"{audio_metrics['mean_spearman']:.4f} | "
                    f"Text-to-audio Spearman: "
                    f"{text_metrics['mean_spearman']:.4f}"
                )

    # ========================================================
    # SAVE PARTICIPANT RESULTS
    # ========================================================

    print("\nSaving participant-level results...")

    fieldnames = [
        "participant_id",
        "label",
        "perturbation_type",
        "percentage",
        "attention_direction",
        "mean_spearman",
        "mean_top5_overlap",
        "valid_spearman_comparisons",
        "valid_top5_comparisons",
        "matched_unchanged_words",
        "perturbed_probability"
    ]

    with open(
        PARTICIPANT_RESULTS_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(result_rows)

    # ========================================================
    # GENERATE CONDITION SUMMARY
    # ========================================================

    print("Generating condition-level summary...")

    grouped_results = defaultdict(list)

    for row in result_rows:

        key = (
            row["perturbation_type"],
            row["percentage"],
            row["attention_direction"]
        )

        grouped_results[key].append(row)

    summary_rows = []

    for key, rows in sorted(
        grouped_results.items()
    ):

        perturbation_type, percentage, direction = key

        correlations = np.array(
            [
                row["mean_spearman"]
                for row in rows
            ],
            dtype=float
        )

        overlaps = np.array(
            [
                row["mean_top5_overlap"]
                for row in rows
            ],
            dtype=float
        )

        valid_correlations = correlations[
            np.isfinite(correlations)
        ]

        valid_overlaps = overlaps[
            np.isfinite(overlaps)
        ]

        summary_rows.append({

            "perturbation_type": perturbation_type,

            "percentage": percentage,

            "attention_direction": direction,

            "participant_count": len(rows),

            "valid_participant_spearman": len(
                valid_correlations
            ),

            "mean_spearman": (
                float(valid_correlations.mean())
                if len(valid_correlations) > 0
                else np.nan
            ),

            "mean_top5_overlap": (
                float(valid_overlaps.mean())
                if len(valid_overlaps) > 0
                else np.nan
            )

        })

    summary_fields = [
        "perturbation_type",
        "percentage",
        "attention_direction",
        "participant_count",
        "valid_participant_spearman",
        "mean_spearman",
        "mean_top5_overlap"
    ]

    with open(
        SUMMARY_RESULTS_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_fields
        )

        writer.writeheader()

        writer.writerows(summary_rows)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)

    print("ATTENTION STABILITY EXPERIMENT COMPLETED")

    print("=" * 60)

    print(
        "Participants:",
        len(participants)
    )

    print(
        "Perturbation conditions:",
        total_conditions
    )

    print(
        "Participant-level result rows:",
        len(result_rows)
    )

    print(
        "\nParticipant results:",
        PARTICIPANT_RESULTS_PATH
    )

    print(
        "Condition summary:",
        SUMMARY_RESULTS_PATH
    )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_experiment()
