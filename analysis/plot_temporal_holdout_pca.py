"""Plot position-group PCA forecasts, colored by salary vs. nonlinear estimate."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "development" / "multitask_profile" / "20261126_134225_952836"
PROFILE_PATH = RUN / "temporal_salary_full_2026_profile_predictions.csv"
SALARY_PATH = RUN / "temporal_salary_model_full_2026_predictions.csv"
OUTPUT_PLOT = RUN / "visualizations" / "temporal_full_2026_pca_position_groups.png"
POSITION_GROUPS = {
    "PG": "Guards",
    "SG": "Guards",
    "SF": "Forwards",
    "PF": "Forwards",
    "C": "Centers",
}
GAP_THRESHOLD_PP = 5.0
GAP_GROUPS = [
    "Salary > estimate by 5+ pp",
    "Within ±5 pp of estimate",
    "Salary < estimate by 5+ pp",
    "Missing / flagged",
]
COLORS = ["#d76b45", "#9aa3ad", "#287c8e", "#c7cbd1"]
LABEL_COUNT_PER_DIRECTION = 3
LABEL_OFFSETS = {
    "Jalen Green": (20, 16),
    "Jalen Suggs": (-78, 24),
    "Immanuel Quickley": (12, -32),
    "Jalen Williams": (12, -28),
    "Cam Thomas": (18, 48),
    "Russell Westbrook": (-104, 4),
    "Paul George": (-110, -26),
    "Evan Mobley": (12, 30),
    "Lauri Markkanen": (-104, -42),
    "Miles Bridges": (14, -38),
    "Cameron Johnson": (14, 38),
    "DeMar DeRozan": (12, -38),
    "Alperen Şengün": (14, -30),
    "Deandre Ayton": (-86, 22),
    "Nic Claxton": (14, -36),
    "Walker Kessler": (14, 28),
    "Ivica Zubac": (14, 30),
    "Jakob Poeltl": (-92, -28),
}


def main():
    profile = pd.read_csv(PROFILE_PATH)
    salary = pd.read_csv(SALARY_PATH)
    keys = ["player_id", "season", "target_season"]
    table = profile.merge(
        salary[
            keys
            + [
                "salary_cap_share",
                "model_salary_available",
                "model_salary_needs_review",
                "salary_needs_source_review",
                "histgradientboosting_share",
            ]
        ],
        on=keys,
        validate="one_to_one",
    )
    table = table[table.target_season.eq(2026)].copy()
    table["position_group"] = table.pos.map(POSITION_GROUPS)
    table["salary_share_pct"] = 100 * table.salary_cap_share
    table["model_estimate_pct"] = 100 * table.histgradientboosting_share
    table["salary_verified"] = (
        table.model_salary_available.fillna(False)
        & ~table.model_salary_needs_review.fillna(True).astype(bool)
        & ~table.salary_needs_source_review.fillna(True).astype(bool)
        & table.salary_share_pct.notna()
        & np.isfinite(table.salary_share_pct)
    )
    table["salary_gap_pp"] = table.salary_share_pct - table.model_estimate_pct
    table["salary_gap_group"] = GAP_GROUPS[1]
    table.loc[table.salary_gap_pp.ge(GAP_THRESHOLD_PP), "salary_gap_group"] = GAP_GROUPS[0]
    table.loc[table.salary_gap_pp.le(-GAP_THRESHOLD_PP), "salary_gap_group"] = GAP_GROUPS[2]
    table.loc[~table.salary_verified, "salary_gap_group"] = GAP_GROUPS[3]

    labels = []
    for group in ["Guards", "Forwards", "Centers"]:
        group_rows = table[
            table.position_group.eq(group) & table.salary_verified
        ]
        above = group_rows.nlargest(LABEL_COUNT_PER_DIRECTION, "salary_gap_pp").copy()
        above["gap_direction"] = "Above estimate"
        below = group_rows.nsmallest(LABEL_COUNT_PER_DIRECTION, "salary_gap_pp").copy()
        below["gap_direction"] = "Below estimate"
        labels.extend([above, below])
    labels = pd.concat(labels, ignore_index=True)

    figure, axes = plt.subplots(1, 3, figsize=(17, 6), sharex=True, sharey=True)
    color_map = dict(zip(GAP_GROUPS, COLORS))
    role_counts = {}
    for axis, group in zip(axes, ["Guards", "Forwards", "Centers"]):
        rows = table[table.position_group.eq(group)]
        for gap_group in GAP_GROUPS:
            points = rows[rows.salary_gap_group.eq(gap_group)]
            axis.scatter(
                points.pca_pc1,
                points.pca_pc2,
                s=38,
                alpha=0.72,
                color=color_map[gap_group],
                edgecolors="white",
                linewidths=0.45,
                zorder=2,
            )
        group_labels = labels[labels.position_group.eq(group)]
        for _, row in group_labels.iterrows():
            accent = "#b45309" if row.gap_direction == "Above estimate" else "#1d4ed8"
            axis.scatter(
                [row.pca_pc1],
                [row.pca_pc2],
                s=100,
                facecolors="none",
                edgecolors=accent,
                linewidths=1.8,
                zorder=4,
            )
            axis.annotate(
                row.player,
                (row.pca_pc1, row.pca_pc2),
                xytext=LABEL_OFFSETS.get(row.player, (9, 12)),
                textcoords="offset points",
                fontsize=7,
                color=accent,
                arrowprops={"arrowstyle": "-", "color": accent, "lw": 0.7},
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "white",
                    "edgecolor": accent,
                    "alpha": 0.95,
                    "linewidth": 0.6,
                },
                zorder=5,
            )
        role_counts[group] = {
            "players": len(rows),
            "salary_verified": int(rows.salary_verified.sum()),
        }
        axis.set_title(f"{group} · {len(rows)} players", weight="bold")
        axis.set_xlabel("Holdout PCA component 1")
        axis.grid(alpha=0.16)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Holdout PCA component 2")

    legend = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color=color,
            markeredgecolor="white", markersize=8, label=label,
        )
        for label, color in zip(GAP_GROUPS, COLORS)
    ]
    legend.extend(
        [
            Line2D(
                [0], [0], marker="o", linestyle="none", markerfacecolor="none",
                markeredgecolor="#b45309", markeredgewidth=1.8,
                markersize=8, label="Largest positive gaps",
            ),
            Line2D(
                [0], [0], marker="o", linestyle="none", markerfacecolor="none",
                markeredgecolor="#1d4ed8", markeredgewidth=1.8,
                markersize=8, label="Largest negative gaps",
            ),
        ]
    )
    figure.legend(
        handles=legend,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    figure.suptitle(
        "PCA forecasts by position group · salary vs. nonlinear estimate",
        fontsize=16,
        weight="bold",
        y=0.97,
    )
    figure.tight_layout(rect=[0.01, 0.11, 0.99, 0.88])
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PLOT, dpi=180, bbox_inches="tight")

    print(f"Full 2026 target-season player rows: {len(table)}")
    print(f"Verified 2026 salaries: {int(table.salary_verified.sum())}")
    print(f"Salary comparison model: HistGradientBoosting ({GAP_THRESHOLD_PP:g} pp gap threshold)")
    print(f"Role counts: {role_counts}")
    print(f"Saved plot: {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
