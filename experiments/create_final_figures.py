
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = (
    BASE_DIR
    / "outputs"
    / "results"
    / "final_consolidated"
)

FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load consolidated results
# --------------------------------------------------
classification = pd.read_csv(
    RESULTS_DIR / "classification_comparison.csv"
)

robustness = pd.read_csv(
    RESULTS_DIR / "transcript_robustness.csv"
)

shap = pd.read_csv(
    RESULTS_DIR / "shap_stability.csv"
)

attention = pd.read_csv(
    RESULTS_DIR / "attention_stability.csv"
)


def save_figure(filename):
    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("Created:", filename)


# --------------------------------------------------
# Figure 1: Classification performance
# --------------------------------------------------
metrics = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score"
]

datasets = ["ADReSS", "English_Lu", "VAS"]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for ax, dataset in zip(axes, datasets):

    subset = classification[
        classification["dataset"] == dataset
    ].copy()

    subset = subset.set_index("model")

    subset[metrics].plot(
        kind="bar",
        ax=ax,
        width=0.8
    )

    display_name = (
        "English Lu" if dataset == "English_Lu"
        else dataset
    )

    ax.set_title(display_name)
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=30)

    # Remove individual legends
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

# One shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=5,
    bbox_to_anchor=(0.5, 0.94)
)

fig.suptitle(
    "Classification Performance Across Datasets",
    y=1.04
)

fig.tight_layout(rect=[0, 0, 1, 0.88])

save_figure("figure1_classification_performance_revised.png")


# --------------------------------------------------
# Figure 2: Transcript prediction robustness
# --------------------------------------------------
robustness_conditions = robustness[
    robustness["perturbation"] != "original"
].copy()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

baseline_accuracy = 0.9091

for ax, model in zip(axes, ["text_only", "multimodal"]):

    subset = robustness_conditions[
        robustness_conditions["model"] == model
    ]

    for perturbation in [
        "deletion",
        "insertion",
        "substitution"
    ]:

        data = subset[
            subset["perturbation"] == perturbation
        ].sort_values("percentage")

        ax.plot(
            data["percentage"],
            data["accuracy"],
            marker="o",
            label=perturbation
        )

    # Original, unperturbed baseline
    ax.axhline(
        y=baseline_accuracy,
        linestyle="--",
        label="Original baseline (90.91%)"
    )

    ax.set_title(model.replace("_", " ").title())
    ax.set_xlabel("Transcript perturbation (%)")
    ax.set_ylabel("Accuracy")
    ax.set_xticks([5, 10, 20])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

fig.suptitle(
    "Prediction Accuracy Under Transcript Perturbations"
)

fig.tight_layout()

save_figure("figure2_transcript_robustness_revised.png")


# --------------------------------------------------
# Figure 3: SHAP explanation stability
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))

shap_plot = shap.set_index("model")[
    [
        "spearman_rank_correlation",
        "top5_jaccard",
        "top10_jaccard"
    ]
]

shap_plot.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "SHAP Feature-Ranking Stability Across Datasets"
)

ax.set_ylabel("Stability score")
ax.set_xlabel("Feature group")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=0)

ax.legend(
    [
        "Spearman correlation",
        "Top-5 Jaccard",
        "Top-10 Jaccard"
    ]
)

fig.tight_layout()

save_figure("figure3_shap_stability_revised.png")


# --------------------------------------------------
# Figure 4: Attention stability
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5))

direction_labels = {
    "audio_to_text": "Audio-to-text",
    "text_to_audio": "Text-to-audio"
}

perturbation_labels = {
    "deletion": "Deletion",
    "insertion": "Insertion",
    "substitution": "Substitution"
}

for direction in ["audio_to_text", "text_to_audio"]:

    subset = attention[
        attention["attention_direction"] == direction
    ].copy()

    for perturbation in [
        "deletion",
        "insertion",
        "substitution"
    ]:

        data = subset[
            subset["perturbation_type"] == perturbation
        ].sort_values("percentage")

        label = (
            f"{direction_labels[direction]} | "
            f"{perturbation_labels[perturbation]}"
        )

        ax.plot(
            data["percentage"],
            data["mean_spearman"],
            marker="o",
            label=label
        )

ax.set_title(
    "Attention Stability Under Transcript Perturbations"
)

ax.set_xlabel("Transcript perturbation (%)")
ax.set_ylabel("Mean Spearman correlation")
ax.set_xticks([5, 10, 20])
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, ncol=2)

fig.tight_layout()

save_figure("figure4_attention_stability_revised.png")


print("\nAll revised figures created successfully.")
print("Output folder:", FIGURES_DIR)
