"""Precompute lightweight assets for the Week 9 Streamlit app (app.py).

1. Fits train-only lookup tables (comps, county fallbacks, district medians).
2. Re-scores the June 2025 holdout through avm_pipeline.build_features and ASSERTS that the
   result reproduces the Week 7 champion metrics -> proves the app's feature path matches training.
3. Derives empirical prediction-interval quantiles (actual / predicted) per price band from the
   holdout, used by the app to show an honest "80% of similar homes sold within" range.
4. Saves a slim sales table for the map (recent sales layer + nearest-neighbour location lookup).
"""
from __future__ import annotations

import time

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from avm_pipeline import attach_school_districts, build_features, fit_lookup_tables, predict_price

DATA_PATH = "cleaned_crmls_sfr_2025.csv"
SHAPE_ZIP = "ca_school_districts_2024_25.zip"
BUNDLE_PATH = "model_artifacts/week7_champion_bundle.joblib"
OUT_PATH = "model_artifacts/app_assets.joblib"
BAND_EDGES = [0, 600_000, 900_000, 1_300_000, 2_000_000, 3_500_000, np.inf]

t0 = time.time()
df = pd.read_csv(DATA_PATH)  # same parsing as Week 7 training
bundle = joblib.load(BUNDLE_PATH)
districts = gpd.read_file(SHAPE_ZIP).to_crs("EPSG:4326")

df = attach_school_districts(df, districts)
lk = fit_lookup_tables(df)
# Week 7 filled missing district attributes with full-sample medians; reuse those exact values
lk.district_fill = {c: float(df[c].median()) for c in ["EnrollTota", "SEDpct", "ELpct"]}

df["CloseMonthNum"] = pd.to_datetime(df["CloseDate"]).dt.month
test = df[df["Split"] == "test"].reset_index(drop=True)
X_test = build_features(test, bundle, lk)
pred, _ = predict_price(X_test, bundle)
y = test["ClosePrice"].to_numpy()

r2 = r2_score(y, pred)
mae = mean_absolute_error(y, pred)
mdape = float(np.median(np.abs(y - pred) / y) * 100)
print(f"Holdout reproduction: R2={r2:.4f} | MAE=${mae:,.0f} | MdAPE={mdape:.2f}%")
assert abs(r2 - bundle["metadata"]["champion_r2"]) < 0.002, "App feature path does not reproduce Week 7 R2"

# Empirical interval multipliers per *predicted* price band (what the app knows at inference time)
ratio = y / pred
band_idx = np.digitize(pred, BAND_EDGES[1:-1])
intervals = []
for b in range(len(BAND_EDGES) - 1):
    r = ratio[band_idx == b]
    intervals.append({
        "lo_edge": BAND_EDGES[b], "hi_edge": BAND_EDGES[b + 1], "n": int(len(r)),
        "q10": float(np.quantile(r, 0.10)), "q25": float(np.quantile(r, 0.25)),
        "q75": float(np.quantile(r, 0.75)), "q90": float(np.quantile(r, 0.90)),
        "mdape": float(np.median(np.abs(r - 1)) * 100),
        "ppe10": float(np.mean(np.abs(1 / r - 1) <= 0.10) * 100),
    })
print(pd.DataFrame(intervals).round(3).to_string())

df["ListingKey"] = df["ListingKey"].astype(str)
sales_cols = ["ListingKey", "Latitude", "Longitude", "ClosePrice", "CloseDate", "City", "PostalCode",
              "CountyOrParish", "LivingArea", "BedroomsTotal", "BathroomsTotalInteger",
              "LotSizeSquareFeet", "YearBuilt", "PoolPrivateYN", "ViewYN", "DistrictNa"]
assets = {
    "lookups": lk,
    "intervals": intervals,
    "sales": df[sales_cols].reset_index(drop=True),
    "holdout_metrics": {"r2": float(r2), "mae": float(mae), "mdape": mdape,
                        "ppe10": float(np.mean(np.abs(y - pred) / y <= 0.10) * 100), "n": int(len(y))},
    "lot_living_p99": float((df["LotSizeSquareFeet"] / df["LivingArea"]).quantile(0.99)),
}
joblib.dump(assets, OUT_PATH, compress=3)
print(f"Saved {OUT_PATH} in {time.time() - t0:.1f}s")
