# Repository instructions

## Project architecture

This is a Python/notebook workflow for a California single-family home close-price model, plus a Streamlit inference app. The expected end-to-end sequence is:

1. `02_preprocessing.ipynb` reads monthly CRMLS CSVs from `6month-focus/`, filters to Residential / SingleFamilyResidence, engineers and exports `cleaned_crmls_sfr_2025.csv`.
2. `03_baseline_model.ipynb`, `04_model_comparison.ipynb`, and `05_advanced_models.ipynb` compare models and train the champion. The advanced notebook writes `model_artifacts/week7_champion_bundle.joblib`.
3. `06_evaluation.ipynb` evaluates the June 2025 out-of-time holdout and writes `metrics_summary.csv`.
4. `avm_pipeline.py` is the shared inference contract: it rebuilds the champion's 53-feature matrix, fits train-only lookup tables, joins school district attributes, and blends model predictions. Both `app.py` and `build_app_assets.py` use it.
5. `build_app_assets.py` recomputes train-based lookups and holdout-derived prediction intervals/comparable-sale data, writes `model_artifacts/app_assets.joblib`, and asserts the app inference path reproduces the saved champion's holdout R-squared.
6. `app.py` loads the model bundle, app assets, and `ca_school_districts_2024_25.zip` to serve the Streamlit home-value explorer.

See `README.md` for dataset access, environment setup, and the full rerun procedure. Use Python 3.11.

## Build, test, and lint

There is no configured build system, automated test suite, or linter, and no dependency manifest. The dependency installation command is documented in `README.md`.

From the repository root with the project environment active:

```bash
# Run a single notebook interactively
jupyter notebook

# Rebuild app assets and verify feature/prediction parity against the saved model
python build_app_assets.py

# Launch the app
streamlit run app.py
```

To reproduce training and evaluation, run notebooks in this order: `02_preprocessing.ipynb`, `03_baseline_model.ipynb`, `04_model_comparison.ipynb`, `05_advanced_models.ipynb`, `06_evaluation.ipynb`. `build_app_assets.py` is the focused inference-pipeline check; it requires the cleaned CSV, district ZIP, and trained bundle.

## Repository-specific conventions

- Preserve the chronological evaluation boundary: January-May 2025 is training data and June 2025 is the out-of-time test set. Do not replace it with a random split when comparing or reporting model performance.
- Fit geographic/comparable-sale lookup tables and target encodings on training rows only. Keep the saved bundle's feature columns, `avm_pipeline.build_features`, and the preprocessing/training feature engineering in sync; changes to one side must be reflected in the others.
- School district point-in-polygon inputs and boundaries are transformed to EPSG:4326. When multiple district types contain a point, the shared pipeline prefers Unified, then Elementary, then High.
- The app uses repository-root-relative artifact paths. After retraining or changing the prepared dataset, rebuild `model_artifacts/app_assets.joblib` with `python build_app_assets.py` before launching the app.
- The preprocessing notebook currently expects exactly six files matching `6month-focus/CRMLSSold2025*.csv`. Raw monthly data is ignored by Git; do not commit source data or access credentials.
- Model artifacts are loaded with `joblib`; only load artifacts from trusted project sources.
