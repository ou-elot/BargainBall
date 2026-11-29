# Published results snapshot

This repository includes a curated, aggregate-only snapshot of the latest
development run: `development/multitask_profile/20261126_134225_952836/`.

Included:

- `development_report.json` and `development_target_metrics.csv`: model,
  profile-PCA, and per-target development metrics.
- `development_metrics_by_prior_pie_tier.csv` and `prior_pie_tier_audit.json`:
  aggregate subgroup diagnostics.
- `development_salary_model_comparison.csv` and
  `temporal_salary_holdout_metrics.csv`: aggregate salary-model comparisons.
- `training_history.csv`: epoch-level training/development history.
- `visualizations/development_pca_profiles.png` and
  `visualizations/development_pie_forecast.png`: observed-versus-forecast
  development plots.
- `salary_model_comparison.png`: development salary estimates versus observed
  salary-cap share.

Player-level predictions, salary estimates, nearest-neighbor lists, and older
run directories are intentionally not published. The 2026 salary result is a
chronological backtest whose results were previously examined; it is not a
fresh blind test.
