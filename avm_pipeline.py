"""Shared inference pipeline for the Week 7 champion AVM.

Rebuilds the exact 53-feature schema used to train `week7_champion_bundle.joblib`
so that the Streamlit app (app.py), the asset builder (build_app_assets.py), and
any downstream notebook transform inputs identically to training.

All lookup tables are fit on the TRAIN split only (Jan-May 2025) to stay leakage-safe.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

VALUATION_YEAR = 2025          # PropertyAge reference year used in 02_preprocessing
VALUATION_MONTH = 6            # Model evaluated on June 2025 sales
HUBS: dict[str, tuple[float, float]] = {
    "Dist_LA_km": (34.0537, -118.2427),
    "Dist_SF_km": (37.7793, -122.4193),
    "Dist_SD_km": (32.7157, -117.1611),
    "Dist_SJ_km": (37.3382, -121.8863),
}
MODEL_KEYS = ["m_xgb_log", "m_lgb_log", "m_cb_log", "m_lgb_dollar", "m_xgb_dollar"]
MODEL_LABELS = ["XGBoost (log)", "LightGBM (log)", "CatBoost (log)", "LightGBM ($)", "XGBoost ($)"]
DISTRICT_COLS = ["DistrictNa", "DistrictTy", "EnrollTota", "SEDpct", "ELpct"]


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


@dataclass
class LookupTables:
    """Train-only lookup maps needed to rebuild locational features."""
    zip_ppsf: pd.Series
    city_ppsf: pd.Series
    county_ppsf: pd.Series
    global_ppsf: float
    zip_price: pd.Series
    city_price: pd.Series
    county_price: pd.Series
    global_price: float
    county_mean_price: pd.Series
    county_comp_ppsf: pd.Series
    county_comp_price: pd.Series
    district_fill: dict[str, float] = field(default_factory=dict)


def fit_lookup_tables(full_df: pd.DataFrame) -> LookupTables:
    """Fit comp and fallback maps on the train split (mirrors 02_preprocessing / 05_advanced_models)."""
    train = full_df[full_df["Split"] == "train"]
    ppsf = train["ClosePrice"] / train["LivingArea"]
    return LookupTables(
        # ZIP-level comps exactly as exported by preprocessing
        zip_ppsf=train.groupby("PostalCode")["comp_median_ppsf"].first(),
        city_ppsf=ppsf.groupby(train["City"]).median(),
        county_ppsf=ppsf.groupby(train["CountyOrParish"]).median(),
        global_ppsf=float(ppsf.median()),
        zip_price=train.groupby("PostalCode")["comp_median_price"].first(),
        city_price=train.groupby("City")["ClosePrice"].median(),
        county_price=train.groupby("CountyOrParish")["ClosePrice"].median(),
        global_price=float(train["ClosePrice"].median()),
        county_mean_price=train.groupby("CountyOrParish")["ClosePrice"].mean(),
        county_comp_ppsf=train.groupby("CountyOrParish")["comp_median_ppsf"].median(),
        county_comp_price=train.groupby("CountyOrParish")["comp_median_price"].median(),
    )


def attach_school_districts(points: pd.DataFrame, districts_4326: Any) -> pd.DataFrame:
    """Point-in-polygon join (Unified > Elementary > High precedence), same rule as Week 6/7."""
    import geopandas as gpd

    pts = gpd.GeoDataFrame(
        {"_row": np.arange(len(points))},
        geometry=gpd.points_from_xy(points["Longitude"], points["Latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, districts_4326[DISTRICT_COLS + ["geometry"]], how="left", predicate="within")
    rank = {"Unified": 1, "Elementary": 2, "High": 3}
    joined["_rank"] = joined["DistrictTy"].map(rank).fillna(4)
    joined = joined.sort_values(["_row", "_rank"]).drop_duplicates("_row", keep="first").set_index("_row")
    out = points.copy().reset_index(drop=True)
    for col in DISTRICT_COLS:
        out[col] = joined[col].reindex(np.arange(len(points))).values
    return out


def build_features(raw: pd.DataFrame, bundle: dict[str, Any], lk: LookupTables) -> pd.DataFrame:
    """Transform raw property rows into the champion model's 53-column matrix.

    `raw` must contain: Latitude, Longitude, PostalCode, City, CountyOrParish, LivingArea,
    BedroomsTotal, BathroomsTotalInteger, LotSizeSquareFeet, YearBuilt, Stories, GarageSpaces,
    AttachedGarageYN, PoolPrivateYN, ViewYN, FireplaceYN, NewConstructionYN, AssociationFee,
    CloseMonthNum, plus school-district columns (DistrictNa, DistrictTy, EnrollTota, SEDpct, ELpct).
    """
    d = raw.copy()
    d["DistrictNa"] = d["DistrictNa"].fillna("Unknown District")
    d["DistrictTy"] = d["DistrictTy"].fillna("Unknown")
    for col in ["EnrollTota", "SEDpct", "ELpct"]:
        d[col] = d[col].astype(float).fillna(lk.district_fill.get(col, 0.0))

    # Intrinsic structure (identical clipping to preprocessing)
    d["LotSizeSquareFeet"] = d["LotSizeSquareFeet"].astype(float).clip(500.0, 500000.0)
    d["Stories"] = d["Stories"].astype(int).clip(1, 3)
    d["GarageSpaces"] = d["GarageSpaces"].astype(int).clip(0, 6)
    d["AssociationFee"] = d["AssociationFee"].astype(float).clip(0.0, 2000.0)
    d["HasHOA"] = (d["AssociationFee"] > 0).astype(int)
    d["PropertyAge"] = VALUATION_YEAR - d["YearBuilt"]
    d["TotalRooms"] = d["BedroomsTotal"] + d["BathroomsTotalInteger"]
    d["BedBathRatio"] = np.round(d["BedroomsTotal"] / d["BathroomsTotalInteger"].clip(lower=1), 3)
    d["LivingArea_to_LotSize"] = np.round(d["LivingArea"] / d["LotSizeSquareFeet"], 4)
    for hub, (hlat, hlon) in HUBS.items():
        d[hub] = np.round(haversine_km(d["Latitude"], d["Longitude"], hlat, hlon), 2)

    # Comp anchors: ZIP -> City -> County -> Global
    d["comp_median_ppsf"] = np.round(
        d["PostalCode"].map(lk.zip_ppsf).fillna(d["City"].map(lk.city_ppsf))
        .fillna(d["CountyOrParish"].map(lk.county_ppsf)).fillna(lk.global_ppsf), 2)
    d["comp_median_price"] = np.round(
        d["PostalCode"].map(lk.zip_price).fillna(d["City"].map(lk.city_price))
        .fillna(d["CountyOrParish"].map(lk.county_price)).fillna(lk.global_price), 2)

    # Week 6/7 engineered features
    d["Living_x_PPSF"] = d["LivingArea"] * d["comp_median_ppsf"]
    d["Living_to_comp_ratio"] = np.round(d["Living_x_PPSF"] / (d["comp_median_price"] + 1.0), 4)
    d["Bath_per_Bed"] = np.round(d["BathroomsTotalInteger"] / d["BedroomsTotal"].clip(lower=1), 3)
    d["RoomSize"] = np.round(d["LivingArea"] / (d["TotalRooms"] + 1.0), 2)
    d["Age_Squared"] = np.round((d["PropertyAge"] / 10.0) ** 2, 2)
    d["Lot_Unbuilt_SqFt"] = np.maximum(0, d["LotSizeSquareFeet"] - d["LivingArea"])
    d["LotCoverageRatio"] = (d["LivingArea"] / d["LotSizeSquareFeet"].clip(lower=100)).clip(upper=1.0)
    d["BedBathProduct"] = d["BedroomsTotal"] * d["BathroomsTotalInteger"]
    d["Stories_x_Living"] = d["Stories"] * d["LivingArea"]
    d["Bath_to_TotalRooms"] = d["BathroomsTotalInteger"] / d["TotalRooms"].clip(lower=1)
    d["LuxuryScore"] = d["PoolPrivateYN"] + d["ViewYN"] + d["FireplaceYN"] + (d["GarageSpaces"] >= 3).astype(int)
    d["IsHistoric"] = (d["PropertyAge"] >= 50).astype(int)
    d["IsNew"] = (d["PropertyAge"] <= 2).astype(int)
    d["dist_to_cbd_min"] = d[list(HUBS)].min(axis=1)
    d["Geo_Lat_Lon"] = d["Latitude"] * d["Longitude"]
    d["Month_Sin"] = np.round(np.sin(2 * np.pi * d["CloseMonthNum"] / 12.0), 4)
    d["Month_Cos"] = np.round(np.cos(2 * np.pi * d["CloseMonthNum"] / 12.0), 4)
    d["Is_Unified_District"] = (d["DistrictTy"] == "Unified").astype(int)
    d["Log_District_Enrollment"] = np.round(np.log1p(d["EnrollTota"]), 3)

    # Target encodings (train-fit maps stored in the bundle)
    gm = float(bundle["global_mean_price"])
    county_mean = d["CountyOrParish"].map(lk.county_mean_price)
    d["city_encoded"] = d["City"].map(bundle["city_map"]).fillna(county_mean).fillna(gm)
    d["district_encoded"] = d["DistrictNa"].map(bundle["district_map"]).fillna(county_mean).fillna(gm)
    d["zip_encoded"] = d["PostalCode"].map(bundle["zip_map"]).fillna(d["city_encoded"]).fillna(gm)
    d["district_median_ppsf"] = d["DistrictNa"].map(bundle["dist_ppsf_map"]).fillna(
        d["CountyOrParish"].map(lk.county_comp_ppsf)).fillna(d["comp_median_ppsf"])
    d["district_median_price"] = d["DistrictNa"].map(bundle["dist_price_map"]).fillna(
        d["CountyOrParish"].map(lk.county_comp_price)).fillna(d["comp_median_price"])
    d["living_x_district_ppsf"] = d["LivingArea"] * d["district_median_ppsf"]
    d["living_to_district_price_ratio"] = np.round(d["living_x_district_ppsf"] / (d["district_median_price"] + 1.0), 4)

    X = d[bundle["feature_columns"]].astype(float)
    if list(X.columns) != list(bundle["feature_columns"]):
        raise ValueError("Feature schema mismatch with trained model bundle")
    if X.isna().any().any():
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(f"NaNs in engineered features: {bad}")
    return X


def predict_components(X: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    """Return an (n, 5) matrix of component-model dollar predictions."""
    return np.column_stack([
        np.exp(bundle["m_xgb_log"].predict(X)) * bundle["smear_xgb"],
        np.exp(bundle["m_lgb_log"].predict(X)) * bundle["smear_lgb"],
        np.exp(bundle["m_cb_log"].predict(X)) * bundle["smear_cb"],
        bundle["m_lgb_dollar"].predict(X),
        bundle["m_xgb_dollar"].predict(X),
    ])


def predict_price(X: pd.DataFrame, bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    comps = predict_components(X, bundle)
    weights = np.asarray(bundle["ensemble_weights"], dtype=float)
    # Elementwise blend (avoids spurious BLAS matmul overflow warnings on macOS Accelerate)
    return (comps * weights).sum(axis=1), comps
