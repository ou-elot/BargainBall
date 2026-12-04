"""Create report-ready actual-vs-estimated salary plots for the 2025 test."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "development" / "multitask_profile" / "20261126_134225_952836"
INPUT = RUN / "temporal_salary_test_predictions_2025.csv"
OUTPUT_DIR = RUN / "visualizations"


def main() -> None:
    table = pd.read_csv(INPUT)
    verified = (
        table.model_salary_available.fillna(False)
        & ~table.model_salary_needs_review.fillna(True).astype(bool)
        & table.salary_cap_share.notna()
    )
    table = table.loc[verified].copy()
    actual = table.salary_cap_share.to_numpy(dtype=float) * 100
    predicted = table.salaryModelShare.to_numpy(dtype=float) * 100
    error = predicted - actual
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    axes[0].scatter(actual, error, s=24, alpha=0.45, color="#287c8e",
                    edgecolors="white", linewidths=0.3)
    axes[0].axhline(0, color="#8a3f4d", linestyle="--", linewidth=1.3)
    axes[0].set_xlabel("Actual salary-cap share (%)")
    axes[0].set_ylabel("Prediction error: predicted minus actual (pp)")
    axes[0].set_title("Error by actual salary", weight="bold")
    axes[0].grid(alpha=0.18)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].hist(error, bins=28, color="#287c8e", alpha=0.85,
                 edgecolor="white", linewidth=0.6)
    axes[1].axvline(0, color="#8a3f4d", linestyle="--", linewidth=1.3,
                    label="Zero error")
    axes[1].axvline(bias, color="#17324d", linestyle=":", linewidth=1.5,
                    label=f"Mean error {bias:+.2f} pp")
    axes[1].set_xlabel("Prediction error: predicted minus actual (pp)")
    axes[1].set_ylabel("Number of players")
    axes[1].set_title("Distribution of model errors", weight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        f"2025 salary test | trained through 2024 | n = {len(table)} | MAE {mae:.2f} pp",
        fontsize=14,
        weight="bold",
    )
    figure.text(
        0.5, 0.015,
        "Positive error means overprediction; negative error means underprediction. Each point is one test player.",
        ha="center", fontsize=9, color="#526579",
    )
    figure.tight_layout(rect=[0, 0.05, 1, 0.92])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "temporal_salary_test_2025_errors.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT_DIR / "temporal_salary_test_2025_errors.pdf", bbox_inches="tight")
    plt.close(figure)
    print("Test rows plotted: " + str(len(table)) + "; MAE: " + format(mae, ".2f") + " pp; mean error: " + format(bias, "+.2f") + " pp")
    print("Saved report figures under: " + str(OUTPUT_DIR))


if __name__ == "__main__":
    main()

