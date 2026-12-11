# California Property Close Price Prediction

This project predicts the final sale price (`ClosePrice`) of California
residential single-family homes using CRMLS sold listings. It follows the
12-week project plan in `context/Data Science v.4.pdf`.

The modeling cohort is restricted to `PropertyType == "Residential"` and
`PropertySubType == "SingleFamilyResidence"`. The current model uses January
through June 2025 sales, with January-May used for training and June held out
for out-of-time evaluation.

## Repository contents

| File | Purpose |
| --- | --- |
| `01_exploration.ipynb` | Exploratory data analysis (notebook; `01_exploration.py` is the script equivalent) |
| `02_preprocessing.ipynb` | Loads monthly raw sales, filters and prepares the modeling dataset |
| `03_baseline_model.ipynb` | Linear/Ridge baseline |
| `04_model_comparison.ipynb` | Decision Tree, Random Forest and initial boosting comparisons |
| `05_advanced_models.ipynb` | Tunes advanced models and saves the Week 7 champion bundle |
| `06_evaluation.ipynb` | Produces the evaluation summary |
| `avm_pipeline.py` | Shared feature engineering and inference functions used by the app |
| `build_app_assets.py` | Rebuilds the app's lookup and comparable-sales assets |
| `app.py` | Streamlit home value and neighborhood explorer |
| `cleaned_crmls_sfr_2025.csv` | Prepared six-month dataset |
| `model_artifacts/` | Trained model bundle and app lookup assets |
| `ca_school_districts_2024_25.zip` | California school district boundaries |
| `metrics_summary.csv` | June 2025 holdout metrics and evaluation breakdowns |
| `week7_advanced_models_summary.csv` | Model comparison results |

## Environment setup

Use Python 3.11. From the repository root, create and activate a virtual
environment, then install the project dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter numpy pandas matplotlib seaborn scikit-learn statsmodels scipy xgboost lightgbm catboost geopandas shapely pyproj joblib streamlit streamlit-folium folium plotly "pydantic>=2"
```

The model files are serialized with `joblib`; load them only from this trusted
repository because serialized model files can execute code when loaded.

## Re-run the analysis and training

1. Obtain at least six consecutive months of `CRMLSSold` CSVs from the
   authorized CRMLS data source. Use credentials provided through the team's
   approved channel; do not commit credentials or raw data.
2. Put the six January-June 2025 monthly files in `6month-focus/`, named to
   match `CRMLSSold2025*.csv`. The preprocessing notebook currently expects
   exactly six files in this folder. Raw monthly data is excluded from Git.
3. From the repository root, start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Run the notebooks in order: `02_preprocessing.ipynb`,
   `03_baseline_model.ipynb`, `04_model_comparison.ipynb`,
   `05_advanced_models.ipynb`, then `06_evaluation.ipynb`.
   The preprocessing notebook writes `cleaned_crmls_sfr_2025.csv`; the
   advanced-model notebook saves
   `model_artifacts/week7_champion_bundle.joblib`; the evaluation notebook
   writes `metrics_summary.csv`. The modeling notebooks use fixed random
   seeds and a chronological May/June train/test boundary.
5. After retraining, rebuild the Streamlit app's lookups and comparable-sales
   data from the new model and cleaned dataset:

   ```bash
   python build_app_assets.py
   ```

   This writes `model_artifacts/app_assets.joblib`. The script checks that its
   inference feature path reproduces the champion model's June holdout score.

The notebooks may download the California school district boundary file when
needed. Keep `ca_school_districts_2024_25.zip` in the repository root for the
app and asset-building script.

## Launch the app

The repository includes the trained model and app assets, so running the app
does not require retraining. With the virtual environment active and the
working directory set to the repository root:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally
`http://localhost:8501`). The app uses the model bundle, app assets, and school
district ZIP in their repository-relative paths. If any of those artifacts
are missing, complete the retraining steps above first.

## Models and current results

The project compares a Ridge/linear baseline, Decision Tree, Random Forest,
LightGBM, XGBoost, CatBoost, and a multi-model super-ensemble. The champion
combines log-price and dollar-price gradient-boosting models with engineered
property and geographic features, including school-district information.

On the June 2025 out-of-time holdout of 11,538 sales, the champion
super-ensemble achieved:

| Metric | Result |
| --- | ---: |
| R-squared | 0.9028 |
| Mean absolute error | $149,334 |
| Root mean squared error | $305,080 |
| Median absolute percentage error | 7.44% |
| Predictions within 10% of sale price | 61.2% |
| Predictions within 20% of sale price | 85.4% |

These are historical holdout results, not a guarantee of current market
accuracy. Estimates depend on the supplied property details and available
training data; they are not appraisals or financial advice. See
`metrics_summary.csv` and `week7_advanced_models_summary.csv` for additional
model, price-band, and regional results.
