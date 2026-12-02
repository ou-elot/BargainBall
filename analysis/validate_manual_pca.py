"""Validate the NumPy PCA against scikit-learn on training-only profiles."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manual_pca import ManualPCA

TARGETS = [
    "next_season_pie", "next_season_ws_48", "next_season_bpm",
    "next_season_ts_percent", "next_season_usg_percent",
    "next_season_trb_percent", "next_season_ast_percent",
    "next_season_stl_percent", "next_season_blk_percent",
    "next_season_tov_percent", "next_season_x3p_ar",
    "next_season_f_tr", "next_season_e_fg_percent",
]


def main():
    rows = pd.read_csv(ROOT / "data" / "processed" / "train_rows_rates.csv")
    rows = rows[rows.skill_profile_valid.fillna(False)]
    values = rows[TARGETS].to_numpy(dtype=np.float64)
    standardized = StandardScaler().fit_transform(values)

    manual = ManualPCA(n_components=0.96).fit(standardized)
    reference = PCA(n_components=0.96, svd_solver="full").fit(standardized)
    manual_scores = manual.transform(standardized)
    reference_scores = reference.transform(standardized)

    signs = np.sign(
        np.sum(manual.components_ * reference.components_, axis=1)
    )
    signs[signs == 0] = 1.0
    aligned_scores = reference_scores * signs

    np.testing.assert_equal(manual.n_components_, reference.n_components_)
    np.testing.assert_allclose(
        manual.explained_variance_ratio_,
        reference.explained_variance_ratio_,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        manual_scores,
        aligned_scores,
        rtol=1e-9,
        atol=1e-10,
    )
    reconstructed = manual.inverse_transform(manual_scores)
    print("Training profiles: " + str(len(values)))
    print("Retained components: " + str(manual.n_components_))
    print(
        "Retained variance: "
        + str(round(float(manual.explained_variance_ratio_.sum()), 8))
    )
    print("Manual PCA matches scikit-learn after harmless component sign alignment.")
    print(
        "Mean absolute reconstruction residual in standardized inputs: "
        + str(round(float(np.mean(np.abs(standardized - reconstructed))), 8))
    )


if __name__ == "__main__":
    main()
