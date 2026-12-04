"""Build the poster's vector figures from saved model outputs."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20261126_134225_952836"
RUN_DIR = ROOT / "results" / "development" / "multitask_profile" / RUN_ID
OUTPUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
from plot_temporal_holdout_pca import main as build_presentation_pca
from plot_salary_test_2025 import main as build_salary_test_errors

NAVY = "#17324d"
TEAL = "#168d88"
ORANGE = "#e8793d"
GRAY = "#718096"
PALE = "#e9eff2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titleweight": "bold",
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "axes.edgecolor": "#ccd5d8",
    "savefig.facecolor": "white",
})


def save_profile_rmse() -> None:
    report = json.loads((RUN_DIR / "development_report.json").read_text(encoding="utf-8"))
    profile = report["profile_pca_metrics"]
    labels = ["Shared MLP", "Prior-season persistence"]
    values = [
        profile["predicted_profile_coordinate_rmse"],
        profile["persistence_profile_coordinate_rmse"],
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    bars = ax.barh(labels, values, color=[TEAL, ORANGE], height=0.56)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("PCA-coordinate RMSE (lower is better)")
    ax.set_title("Development profile forecast · n = 1,689")
    ax.grid(axis="x", color=PALE, linewidth=1.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 0.025, bar.get_y() + bar.get_height()/2, f"{value:.3f}",
                va="center", ha="left", fontweight="bold", fontsize=13)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "profile_rmse.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "profile_rmse.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_target_improvement() -> None:
    report = json.loads((RUN_DIR / "development_report.json").read_text(encoding="utf-8"))
    metrics = {row["target"]: row for row in report["development_target_metrics"]}
    targets = [("PIE", "pie"), ("WS/48", "ws_48"), ("BPM", "bpm"), ("Minutes", "minutes")]
    labels = [label for label, _ in targets]
    improvements = [
        100 * (1 - metrics[key]["model_rmse"] / metrics[key]["persistence_rmse"])
        for _, key in targets
    ]
    colors = [TEAL if value >= 0 else ORANGE for value in improvements]

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    bars = ax.barh(labels, improvements, color=colors, height=0.56)
    ax.invert_yaxis()
    ax.axvline(0, color=NAVY, linewidth=1.1)
    ax.set_xlim(0, max(improvements) * 1.22)
    ax.set_xlabel("RMSE reduction vs. persistence (%)")
    ax.set_title("Four core targets improve over persistence")
    ax.grid(axis="x", color=PALE, linewidth=1.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, improvements):
        ax.text(value + 0.35, bar.get_y() + bar.get_height()/2, f"{value:.1f}%",
                va="center", ha="left", fontweight="bold", fontsize=13)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "target_improvement.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "target_improvement.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_salary_backtest() -> None:
    table = pd.read_csv(RUN_DIR / "temporal_salary_test_metrics_2025.csv")
    wanted = [
        "HistGradientBoosting salary model (all verified test salaries)",
        "Historical-comp median (rows with eligible comps)",
    ]
    table = table.set_index("method").loc[wanted]
    labels = ["HistGradientBoosting", "Historical-comp median"]
    values = table["mae_cap_percentage_points"].to_numpy()
    count = int(table["rows"].iloc[0])

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    bars = ax.barh(labels, values, color=[TEAL, ORANGE], height=0.56)
    ax.invert_yaxis()
    ax.set_xlim(0, 5.8)
    ax.set_xlabel("Mean absolute error (salary-cap percentage points)")
    ax.set_title(f"2025 salary test · trained through 2024 · n = {count}")
    ax.grid(axis="x", color=PALE, linewidth=1.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 0.10, bar.get_y() + bar.get_height()/2, f"{value:.2f}",
                va="center", ha="left", fontweight="bold", fontsize=13)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "salary_backtest.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "salary_backtest.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_salary_test_errors() -> None:
    build_salary_test_errors()
    source_png = RUN_DIR / "visualizations" / "temporal_salary_test_2025_errors.png"
    source_pdf = RUN_DIR / "visualizations" / "temporal_salary_test_2025_errors.pdf"
    shutil.copyfile(source_png, OUTPUT_DIR / "salary_test_errors.png")
    shutil.copyfile(source_pdf, OUTPUT_DIR / "salary_test_errors.pdf")


def save_presentation_pca() -> None:
    build_presentation_pca()
    source = RUN_DIR / "visualizations" / "temporal_full_2026_pca_position_groups.png"
    if not source.exists():
        raise FileNotFoundError(f"Run the temporal notebook first; missing {source}")
    shutil.copyfile(source, OUTPUT_DIR / "presentation_salary_pca_2026.png")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_profile_rmse()
    save_target_improvement()
    save_salary_backtest()
    save_salary_test_errors()
    save_presentation_pca()
    print("Poster figures saved under " + str(OUTPUT_DIR))
