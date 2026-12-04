"""Build an interactive full-cohort 2026 PCA plot with player-name hover labels."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "development" / "multitask_profile" / "20261126_134225_952836"
PROFILE_PATH = RUN / "temporal_salary_full_2026_profile_predictions.csv"
SALARY_PATH = RUN / "temporal_salary_model_full_2026_predictions.csv"
OUTPUT = RUN / "visualizations" / "temporal_full_2026_pca_position_groups_interactive.html"
GROUPS = {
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
COLORS = {
    GAP_GROUPS[0]: "#d76b45",
    GAP_GROUPS[1]: "#9aa3ad",
    GAP_GROUPS[2]: "#287c8e",
    GAP_GROUPS[3]: "#c7cbd1",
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
    table["position_group"] = table.pos.map(GROUPS)
    table["salary_share_pct"] = 100 * table.salary_cap_share
    table["salary_verified"] = (
        table.model_salary_available.fillna(False)
        & ~table.model_salary_needs_review.fillna(True).astype(bool)
        & ~table.salary_needs_source_review.fillna(True).astype(bool)
        & table.salary_share_pct.notna()
        & np.isfinite(table.salary_share_pct)
    )
    table["model_estimate_pct"] = 100 * table.histgradientboosting_share
    table["salary_gap_pp"] = table.salary_share_pct - table.model_estimate_pct
    table["salary_gap_group"] = GAP_GROUPS[1]
    table.loc[table.salary_gap_pp.ge(GAP_THRESHOLD_PP), "salary_gap_group"] = GAP_GROUPS[0]
    table.loc[table.salary_gap_pp.le(-GAP_THRESHOLD_PP), "salary_gap_group"] = GAP_GROUPS[2]
    table.loc[~table.salary_verified, "salary_gap_group"] = GAP_GROUPS[3]

    width, height = 1740, 650
    panel_width, gap = 545, 28
    top, bottom, left, right = 110, 550, 70, 16
    plot_width = panel_width - left - right
    plot_height = bottom - top
    x_min = float(table.pca_pc1.min())
    x_max = float(table.pca_pc1.max())
    y_min = float(table.pca_pc2.min())
    y_max = float(table.pca_pc2.max())
    x_pad = (x_max - x_min) * 0.04
    y_pad = (y_max - y_min) * 0.04
    x_min -= x_pad
    x_max += x_pad
    y_min -= y_pad
    y_max += y_pad

    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="2026 PCA player profiles by position group">'
    ]
    groups = ["Guards", "Forwards", "Centers"]
    for panel_index, group in enumerate(groups):
        panel_x = 20 + panel_index * (panel_width + gap)
        rows = table[table.position_group.eq(group)]
        svg_parts.append(
            f'<text class="panel-title" x="{panel_x + panel_width / 2}" y="77" text-anchor="middle">'
            f'{escape(group)} · {len(rows)} players</text>'
        )
        x0 = panel_x + left
        y0 = top
        svg_parts.append(
            f'<rect x="{x0}" y="{y0}" width="{plot_width}" height="{plot_height}" class="plot-border"/>'
        )
        for tick in np.linspace(0, 1, 6):
            xv = x0 + tick * plot_width
            x_value = x_min + tick * (x_max - x_min)
            yv = y0 + tick * plot_height
            y_value = y_max - tick * (y_max - y_min)
            svg_parts.extend(
                [
                    f'<line x1="{xv:.1f}" y1="{y0}" x2="{xv:.1f}" y2="{bottom}" class="grid"/>',
                    f'<text x="{xv:.1f}" y="{bottom + 22}" class="tick" text-anchor="middle">{x_value:.1f}</text>',
                    f'<line x1="{x0}" y1="{yv:.1f}" x2="{x0 + plot_width}" y2="{yv:.1f}" class="grid"/>',
                    f'<text x="{x0 - 9}" y="{yv + 4:.1f}" class="tick" text-anchor="end">{y_value:.1f}</text>',
                ]
            )
        for _, row in rows.iterrows():
            x = x0 + (row.pca_pc1 - x_min) / (x_max - x_min) * plot_width
            y = y0 + (y_max - row.pca_pc2) / (y_max - y_min) * plot_height
            gap_group = row.salary_gap_group
            salary_text = (
                f"{row.salary_share_pct:.1f}% of cap; HistGradientBoosting estimate "
                f"{row.model_estimate_pct:.1f}% (gap {row.salary_gap_pp:+.1f} pp)"
                if row.salary_verified
                else "salary missing or flagged"
            )
            label = (
                f"{row.player} · {row.pos} · {row.target_season} · "
                f"{salary_text} · PC1 {row.pca_pc1:.2f}, PC2 {row.pca_pc2:.2f}"
            )
            svg_parts.append(
                f'<circle class="dot" cx="{x:.2f}" cy="{y:.2f}" r="5.3" '
                f'fill="{COLORS[gap_group]}" data-label="{escape(label, quote=True)}">'
                f'<title>{escape(label)}</title></circle>'
            )
        svg_parts.extend(
            [
                f'<text x="{x0 + plot_width / 2}" y="{bottom + 48}" class="axis" text-anchor="middle">PCA component 1</text>',
            ]
        )
        if panel_index == 0:
            svg_parts.append(
                f'<text x="{panel_x + 18}" y="{top + plot_height / 2}" class="axis" '
                f'text-anchor="middle" transform="rotate(-90 {panel_x + 18} {top + plot_height / 2})">PCA component 2</text>'
            )
    svg_parts.append("</svg>")

    legend = "".join(
        f'<span class="legend-item"><i style="background:{COLORS[group]}"></i>{escape(group)}</span>'
        for group in GAP_GROUPS
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2026 PCA player profiles</title>
<style>
  :root {{ color-scheme: light; font-family: Inter, "Segoe UI", sans-serif; color: #172b3a; }}
  body {{ margin: 0; padding: 18px 20px 28px; background: #fff; }}
  h1 {{ margin: 0 0 14px; text-align: center; font-size: 22px; }}
  .legend {{ display: flex; justify-content: center; gap: 20px; flex-wrap: wrap; margin: 8px 0 14px; font-size: 13px; }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 7px; }}
  .legend-item i {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .panel-title {{ font-size: 19px; font-weight: 700; fill: #172b3a; }}
  .plot-border {{ fill: #fff; stroke: #9aa8b4; stroke-width: 1; }}
  .grid {{ stroke: #dce3e8; stroke-width: 1; }}
  .tick {{ font-size: 12px; fill: #526579; }}
  .axis {{ font-size: 13px; fill: #334e60; }}
  .dot {{ stroke: #fff; stroke-width: 0.8; opacity: .82; cursor: crosshair; }}
  .dot:hover {{ stroke: #142d3d; stroke-width: 2.5; opacity: 1; }}
  #tooltip {{ position: fixed; display: none; pointer-events: none; z-index: 10; background: #122b3a; color: white; padding: 8px 10px; border-radius: 5px; font-size: 13px; box-shadow: 0 4px 14px #0003; }}
</style>
</head>
<body>
<h1>PCA profiles by position group · salary vs. nonlinear estimate</h1>
<div class="legend">{legend}</div>
{"".join(svg_parts)}
<div id="tooltip"></div>
<script>
const tooltip = document.getElementById('tooltip');
document.querySelectorAll('.dot').forEach(dot => {{
  dot.addEventListener('pointerenter', event => {{
    tooltip.textContent = dot.dataset.label;
    tooltip.style.display = 'block';
    tooltip.style.left = (event.clientX + 12) + 'px';
    tooltip.style.top = (event.clientY + 12) + 'px';
  }});
  dot.addEventListener('pointermove', event => {{
    tooltip.style.left = (event.clientX + 12) + 'px';
    tooltip.style.top = (event.clientY + 12) + 'px';
  }});
  dot.addEventListener('pointerleave', () => tooltip.style.display = 'none');
}});
</script>
</body>
</html>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print("Saved interactive plot: " + str(OUTPUT))
    print("Players shown: " + str(len(table)) + "; salary verified: " + str(int(table.salary_verified.sum())))


if __name__ == "__main__":
    main()
