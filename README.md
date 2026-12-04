# CourtVision: forecasting NBA player performance and value

The CourtVision project uses prior-season player statistics to forecast next-season NBA
performance. This project forecasts 16 next-season NBA statistics with a shared neural network. Then PCA supports similar-player comparisons, while a separate model estimates salary-cap share to evaluate the value of player contracts. 



## Reproduce locally

Use Python 3.12 or a compatible Python version. Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

If raw source files are missing, first use the source-download section in
`analysis/07_data_audits.ipynb` (downloads are disabled by default). Then run
the main workflow in order:

1. `analysis/01_data_preparation.ipynb`
2. `analysis/02_model_training.ipynb`
3. `analysis/03_checks_comps_salary.ipynb`
4. `analysis/04_salary_model.ipynb`
5. `analysis/05_temporal_salary_holdout.ipynb`
6. `analysis/06_model_experiments.ipynb`
7. `analysis/07_data_audits.ipynb` (for optional salary-source and PCA audits)
8. `analysis/08_optional_exploratory_analyses.ipynb`

Raw data is not included in this repository and can be found at the source URLs listed in data/raw/download_manifest.json and the report references.

## Data and source attribution

The project combines NBA/Basketball-Reference statistics and listed-salary
snapshots from multiple sources. Public accessibility does not make the
underlying data public domain, and no blanket license is asserted for the
combined dataset. Source descriptions and URLs are documented in the report
references and in `data/raw/download_manifest.json`. The manifest records
source URLs and local snapshot hashes when data are downloaded.
