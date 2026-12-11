"""Week 9 deliverable - California Home Value Explorer (Streamlit).

Run:  streamlit run app.py

A consumer-friendly California home price estimator & neighborhood explorer powered by the
Week 7 champion Super-Ensemble (model_artifacts/week7_champion_bundle.joblib) and precomputed
lookup assets (model_artifacts/app_assets.joblib).

Designed for everyday homebuyers, homeowners, and California real estate stakeholders:
  * Architectural showcase landing page with real California home photography & live CRMLS proof.
  * Quick Home Presets (Starter, Family Home, Spacious 2-Story, Luxury Estate) or custom specs.
  * Search by City or ZIP code, click anywhere on the map, or view live Esri satellite aerials.
  * "Street Scout" map: drag the orange walker across neighborhoods to see in real time what your
    exact home would sell for on different streets and in different school districts.
  * Plain-English price ranges, nearby comparable home sales (in miles), monthly payment estimator,
    and a What-If upgrade calculator, with technical model metrics tucked in an optional expander.
"""
from __future__ import annotations

import html
import json
import math
import os
from datetime import datetime, timezone
from typing import Any

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from pydantic import BaseModel, Field, ValidationError
from sklearn.neighbors import BallTree
from streamlit_folium import st_folium

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from avm_pipeline import (MODEL_LABELS, VALUATION_MONTH, attach_school_districts, build_features,
                          predict_price)

BUNDLE_PATH = "model_artifacts/week7_champion_bundle.joblib"
ASSETS_PATH = "model_artifacts/app_assets.joblib"
SHAPE_ZIP = "ca_school_districts_2024_25.zip"
EARTH_KM = 6371.0
KM_PER_MILE = 1.60934
MILES_PER_KM = 0.621371
MAX_GRID = 45            # hard cap on surface resolution (cost control)
MAX_RADIUS_KM = 12.0

NAV_ITEMS = [
    "Home Price Estimate",
    "Street Scout",
    "Home Upgrades & What-If",
    "How It Works",
]

HOUSING_PHOTOS: dict[str, dict[str, str]] = {
    "hero": {
        "url": "https://images.unsplash.com/photo-1613490493576-7fde63acd811?auto=format&fit=crop&w=1800&q=85",
        "alt": "Sunlit modern California single-family home exterior with cedar overhangs, glass sliders, and pool",
    },
    "story_interior": {
        "url": "https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=1200&q=80",
        "alt": "Open indoor-outdoor California residence living room opening to a landscaped patio",
    },
    "Starter Home (2bd / 1ba)": {
        "url": "https://images.unsplash.com/photo-1583608205776-bfd35f0d9f83?auto=format&fit=crop&w=900&q=80",
        "alt": "California Craftsman bungalow with stone chimney, wide front porch, and palm trees",
    },
    "Typical Family (3bd / 2ba)": {
        "url": "https://images.unsplash.com/photo-1570129477492-45c003edd2be?auto=format&fit=crop&w=900&q=80",
        "alt": "Bright suburban California family residence with wrap-around porch and lawn",
    },
    "Spacious 2-Story (4bd / 3ba)": {
        "url": "https://images.unsplash.com/photo-1600585154340-be6161a56a0c?auto=format&fit=crop&w=900&q=80",
        "alt": "Contemporary two-story California architectural home framed by mature eucalyptus trees",
    },
    "Luxury Estate (5bd / 5ba)": {
        "url": "https://images.unsplash.com/photo-1580587771525-78b9dba3b914?auto=format&fit=crop&w=900&q=80",
        "alt": "Modern Southern California stucco and travertine estate with infinity pool and palms",
    },
}

st.set_page_config(page_title="California Home Value Explorer", page_icon=":material/home:", layout="wide")


# ----------------------------------------------------------------------------- validation & presets
class PropertySpec(BaseModel):
    """Server-side validation of every user input before it reaches the model."""
    LivingArea: float = Field(ge=400, le=12000)
    BedroomsTotal: int = Field(ge=1, le=10)
    BathroomsTotalInteger: int = Field(ge=1, le=10)
    LotSizeSquareFeet: float = Field(ge=500, le=500000)
    YearBuilt: int = Field(ge=1880, le=2026)
    Stories: int = Field(ge=1, le=3)
    GarageSpaces: int = Field(ge=0, le=6)
    AttachedGarageYN: int = Field(ge=0, le=1)
    PoolPrivateYN: int = Field(ge=0, le=1)
    ViewYN: int = Field(ge=0, le=1)
    FireplaceYN: int = Field(ge=0, le=1)
    NewConstructionYN: int = Field(ge=0, le=1)
    AssociationFee: float = Field(ge=0, le=2000)


class LatLon(BaseModel):
    lat: float = Field(ge=32.0, le=42.1)
    lon: float = Field(ge=-124.6, le=-114.0)


HOME_PRESETS: dict[str, dict[str, Any]] = {
    "Typical Family (3bd / 2ba)": {
        "LivingArea": 1800, "BedroomsTotal": 3, "BathroomsTotalInteger": 2,
        "LotSizeSquareFeet": 6500, "YearBuilt": 1985, "Stories": 1, "GarageSpaces": 2,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": True, "NewConstructionYN": False, "AssociationFee": 0,
    },
    "Starter Home (2bd / 1ba)": {
        "LivingArea": 1150, "BedroomsTotal": 2, "BathroomsTotalInteger": 1,
        "LotSizeSquareFeet": 5000, "YearBuilt": 1965, "Stories": 1, "GarageSpaces": 1,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": False, "NewConstructionYN": False, "AssociationFee": 0,
    },
    "Spacious 2-Story (4bd / 3ba)": {
        "LivingArea": 2600, "BedroomsTotal": 4, "BathroomsTotalInteger": 3,
        "LotSizeSquareFeet": 8000, "YearBuilt": 2002, "Stories": 2, "GarageSpaces": 2,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": True, "NewConstructionYN": False, "AssociationFee": 120,
    },
    "Luxury Estate (5bd / 5ba)": {
        "LivingArea": 4200, "BedroomsTotal": 5, "BathroomsTotalInteger": 5,
        "LotSizeSquareFeet": 14000, "YearBuilt": 2015, "Stories": 2, "GarageSpaces": 3,
        "AttachedGarageYN": True, "PoolPrivateYN": True, "ViewYN": True,
        "FireplaceYN": True, "NewConstructionYN": False, "AssociationFee": 250,
    },
}


# ----------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading California home sales & neighborhood maps…")
def load_resources() -> dict[str, Any]:
    bundle = joblib.load(BUNDLE_PATH)
    assets = joblib.load(ASSETS_PATH)
    districts = gpd.read_file(SHAPE_ZIP)[["DistrictNa", "DistrictTy", "EnrollTota", "SEDpct", "ELpct",
                                          "geometry"]].to_crs("EPSG:4326")
    _ = districts.sindex  # build spatial index once without triggering Streamlit output
    sales: pd.DataFrame = assets["sales"]
    tree = BallTree(np.radians(sales[["Latitude", "Longitude"]].to_numpy()), metric="haversine")
    return {"bundle": bundle, "assets": assets, "districts": districts, "sales": sales, "tree": tree}


R = load_resources()
BUNDLE, ASSETS, SALES, TREE = R["bundle"], R["assets"], R["sales"], R["tree"]
LK = ASSETS["lookups"]


# ----------------------------------------------------------------------------- helpers
def _get_secret(key: str, default: str = "") -> str:
    """Safely read a Streamlit secret when secrets.toml is absent (e.g. cloud deploy)."""
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


def _get_env_or_secret(key: str, default: str = "") -> str:
    """Resolve server-side credentials from Streamlit secrets or environment variables."""
    val = _get_secret(key, "")
    return val if val else os.environ.get(key, default)


@st.cache_data(ttl=1800, show_spinner=False)
def _trestle_token() -> str | None:
    """Obtain an OAuth bearer token via IDX Exchange's Trestle proxy (server-side only)."""
    api_key = _get_env_or_secret("TRESTLE_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        resp = requests.get(
            "https://idxexchange.com/internal-api/trestle_token.php",
            params={"key": api_key},
            timeout=6,
        )
        resp.raise_for_status()
        tok = resp.json().get("access_token")
        return str(tok) if isinstance(tok, str) and tok else None
    except Exception:
        return None


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def fetch_trestle_media_batch(listing_keys: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """Fetch primary CRMLS property photo URLs and street addresses for up to 18 ListingKeys."""
    keys = [str(k).strip() for k in listing_keys if k and str(k).strip().isalnum()][:18]
    if not keys:
        return {}
    tok = _trestle_token()
    if not tok:
        return {}
    flt = " or ".join(f"ListingKey eq '{k}'" for k in keys)
    try:
        resp = requests.get(
            "https://api-trestle.corelogic.com/trestle/odata/Property",
            params={
                "$filter": flt,
                "$select": "ListingKey,UnparsedAddress",
                "$expand": "Media($select=MediaURL,Order;$top=2)",
            },
            headers={"Authorization": f"Bearer {tok}"},
            timeout=8,
        )
        resp.raise_for_status()
        rows = resp.json().get("value", [])
    except Exception:
        return {}

    out: dict[str, dict[str, str]] = {}
    for row in rows:
        lk = str(row.get("ListingKey") or "")
        media = sorted(row.get("Media") or [], key=lambda m: m.get("Order") or 999)
        url = str(media[0].get("MediaURL") or "") if media else ""
        if lk and url.startswith("https://"):
            out[lk] = {
                "url": url,
                "address": str(row.get("UnparsedAddress") or "").strip(),
            }
    return out


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def fetch_mapillary_street_photo(lat: float, lon: float) -> dict[str, str] | None:
    """Fetch the closest Mapillary street-level image near (lat, lon) server-side."""
    token = (
        _get_env_or_secret("MAPILLARY_ACCESS_TOKEN", "").strip()
        or _get_env_or_secret("MAPILLARY_API_KEY", "").strip()
    )
    if not token:
        return None
    pad = 0.0025  # ~250m search box around pinned spot
    bbox = f"{lon - pad:.5f},{lat - pad:.5f},{lon + pad:.5f},{lat + pad:.5f}"
    try:
        resp = requests.get(
            "https://graph.mapillary.com/images",
            params={
                "fields": "id,thumb_1024_url,captured_at,geometry",
                "bbox": bbox,
                "is_pano": "false",
                "limit": 8,
            },
            headers={"Authorization": f"OAuth {token}"},
            timeout=6,
        )
        resp.raise_for_status()
        items = resp.json().get("data") or []
    except Exception:
        return None

    best: tuple[float, dict[str, Any]] | None = None
    cos_lat = math.cos(math.radians(lat))
    for item in items:
        url = str(item.get("thumb_1024_url") or "")
        coords = (item.get("geometry") or {}).get("coordinates") or []
        if not url.startswith("https://") or len(coords) < 2:
            continue
        ilon, ilat = float(coords[0]), float(coords[1])
        d_km = math.hypot((ilat - lat) * 111.0, (ilon - lon) * 111.0 * cos_lat)
        if best is None or d_km < best[0]:
            best = (d_km, item)

    if not best:
        return None
    d_km, item = best
    cap_ms = item.get("captured_at")
    cap_str = ""
    if isinstance(cap_ms, (int, float)) and cap_ms > 0:
        cap_str = datetime.fromtimestamp(cap_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m")
    return {
        "url": str(item["thumb_1024_url"]),
        "date": cap_str,
        "dist_mi": f"{d_km * MILES_PER_KM:.2f}",
    }


_CITY_WIKI_SLUGS: dict[str, str] = {
    "Irvine": "Irvine,_California",
    "Los Angeles": "Los_Angeles",
    "San Diego": "San_Diego",
    "San Jose": "San_Jose,_California",
    "Sacramento": "Sacramento,_California",
    "Long Beach": "Long_Beach,_California",
}


@st.cache_data(ttl=86400, max_entries=32, show_spinner=False)
def fetch_city_photo(city: str) -> str | None:
    """Fetch a verified California city photo from Wikipedia REST summary API."""
    slug = _CITY_WIKI_SLUGS.get(city, f"{city.replace(' ', '_')},_California")
    try:
        resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers={"User-Agent": "CAHomeValueExplorer/1.0"},
            timeout=6,
        )
        resp.raise_for_status()
        thumb = str((resp.json().get("thumbnail") or {}).get("source") or "")
        if not thumb.startswith("https://"):
            return None
        return thumb.replace("/330px-", "/500px-") if "/330px-" in thumb else thumb
    except Exception:
        return None


def fmt_money(v: float) -> str:
    if not np.isfinite(v):
        return "—"
    return f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"${v / 1e3:,.0f}K"


def lot_description(lot_sqft: float) -> str:
    acres = lot_sqft / 43560.0
    if lot_sqft < 4000:
        tag = "compact city lot"
    elif lot_sqft <= 8500:
        tag = "typical suburban yard"
    elif lot_sqft <= 21780:
        tag = "large yard"
    else:
        tag = "estate / acreage parcel"
    return f"≈ {acres:.2f} acres ({tag})"


def resolve_locations(lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    """Assign ZIP/City/County from the nearest recorded sale and school district by polygon."""
    pts = np.radians(np.column_stack([lat, lon]))
    dist, idx = TREE.query(pts, k=1)
    near = SALES.iloc[idx[:, 0]].reset_index(drop=True)
    loc = pd.DataFrame({
        "Latitude": lat, "Longitude": lon,
        "PostalCode": near["PostalCode"].values, "City": near["City"].values,
        "CountyOrParish": near["CountyOrParish"].values,
        "nearest_sale_km": dist[:, 0] * EARTH_KM,
    })
    return attach_school_districts(loc, R["districts"])


def make_rows(spec: PropertySpec, locs: pd.DataFrame) -> pd.DataFrame:
    rows = locs.copy()
    for k, v in spec.model_dump().items():
        rows[k] = v
    rows["CloseMonthNum"] = VALUATION_MONTH
    return rows


def value(spec: PropertySpec, locs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return predict_price(build_features(make_rows(spec, locs), BUNDLE, LK), BUNDLE)


def interval_for(price: float) -> dict[str, float]:
    for band in ASSETS["intervals"]:
        if band["lo_edge"] <= price < band["hi_edge"]:
            return band
    return ASSETS["intervals"][-1]


def sales_within(lat: float, lon: float, km: float) -> pd.DataFrame:
    idx, dist = TREE.query_radius(np.radians([[lat, lon]]), r=km / EARTH_KM, return_distance=True)
    out = SALES.iloc[idx[0]].copy()
    out["dist_km"] = dist[0] * EARTH_KM
    return out.sort_values("dist_km")


def carto_tile_url() -> str:
    carto_key = _get_secret("CARTO_API_KEY", "")
    if carto_key:
        return f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={carto_key}"
    return "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png"


def style_plotly(fig: go.Figure, height: int = 340, xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    """Apply consistent Case Study House Monograph transparent styling to every Plotly chart."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=18, t=14, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, -apple-system, BlinkMacSystemFont, sans-serif", color="#183140", size=13),
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#D8DCE0",
            zerolinecolor="#B8C0C8",
            tickfont=dict(color="#4A5866"),
            title_font=dict(color="#4A5866", size=12),
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#D8DCE0",
            zerolinecolor="#B8C0C8",
            tickfont=dict(color="#183140"),
            title_font=dict(color="#4A5866", size=12),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D8DCE0", font=dict(color="#183140", size=12)),
    )
    return fig


def matched_style_photo(spec: PropertySpec) -> tuple[str, dict[str, str]]:
    """Match the current PropertySpec to a verified California residential archetype photo."""
    if (spec.PoolPrivateYN and spec.ViewYN) or spec.LivingArea >= 3500:
        key = "Luxury Estate (5bd / 5ba)"
    elif spec.Stories >= 2 and spec.LivingArea >= 2100:
        key = "Spacious 2-Story (4bd / 3ba)"
    elif spec.LivingArea <= 1350 or spec.BedroomsTotal <= 2:
        key = "Starter Home (2bd / 1ba)"
    else:
        key = "Typical Family (3bd / 2ba)"
    return key, HOUSING_PHOTOS[key]


def resolve_location_photo(lat: float, lon: float, city: str, spec: PropertySpec) -> dict[str, str]:
    """Resolve the best photo for the pinned spot: Mapillary Street View -> nearest CRMLS sale -> style match."""
    sv = fetch_mapillary_street_photo(round(lat, 5), round(lon, 5))
    if sv:
        date_note = f" · Captured {sv['date']}" if sv.get("date") else ""
        return {
            "url": sv["url"],
            "alt": f"Mapillary street-level view near {city}",
            "badge": f"Street View · {sv['dist_mi']} mi away",
            "title": f"Exact Street View · {city}",
            "sub": f"Mapillary street-level imagery near your pinned coordinates{date_note}.",
        }

    if "ListingKey" in SALES.columns:
        near = sales_within(lat, lon, 1.5 * KM_PER_MILE).head(15)
        if len(near):
            size_match = near[near["LivingArea"].between(spec.LivingArea * 0.65, spec.LivingArea * 1.45)]
            pool_df = size_match if len(size_match) else near
            top3 = pool_df.head(3)
            media_map = fetch_trestle_media_batch(tuple(top3["ListingKey"].astype(str)))
            for r in top3.itertuples():
                m = media_map.get(str(r.ListingKey))
                if m:
                    dist_mi = float(r.dist_km) * MILES_PER_KM
                    addr = m["address"] or f"{city} sale"
                    return {
                        "url": m["url"],
                        "alt": f"Sold home at {addr} in {r.City}",
                        "badge": f"Sold {fmt_money(r.ClosePrice)} · {dist_mi:.2f} mi away",
                        "title": f"Nearest Verified Sale · {addr}",
                        "sub": (
                            f"{int(r.BedroomsTotal)} bd · {int(r.BathroomsTotalInteger)} ba · "
                            f"{int(r.LivingArea):,} sq ft · Sold {r.CloseDate} (CRMLS Media API)"
                        ),
                    }

    style_key, style_photo = matched_style_photo(spec)
    return {
        "url": style_photo["url"],
        "alt": style_photo["alt"],
        "badge": "",
        "title": f"Architectural Style Match · {style_key}",
        "sub": "Illustrative CA style match (no nearby CRMLS photo or Street View key configured).",
    }


def aerial_tile_html(lat: float, lon: float, city: str, zip_code: str, zoom: int = 17) -> str:
    """Render a zero-key 3x3 Esri World Imagery satellite preview centered on (lat, lon)."""
    n = 2 ** zoom
    x_f = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y_f = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    cx, cy = int(x_f), int(y_f)
    px = (1.0 + (x_f - cx)) * 256.0
    py = (1.0 + (y_f - cy)) * 256.0

    imgs = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tx = (cx + dx) % n
            ty = max(0, min(n - 1, cy + dy))
            src = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
            imgs.append(f'<img src="{src}" width="256" height="256" alt="" loading="lazy" style="display:block;width:256px;height:256px;margin:0;padding:0;border:0;"/>')

    coord_label = html.escape(f"{city}, {zip_code} · {lat:.4f}°N, {abs(lon):.4f}°W")
    return (
        '<div class="media-card">'
        '<div class="aerial-viewport">'
        f'<div class="aerial-grid" style="left:calc(50% - {px:.1f}px);top:calc(50% - {py:.1f}px);">{"".join(imgs)}</div>'
        '<div class="aerial-pin" aria-hidden="true"></div>'
        f'<div class="aerial-badge">{coord_label}</div>'
        '</div>'
        '<div class="media-cap">'
        '<div class="media-title">Live Aerial Parcel View</div>'
        '<div class="media-sub">Esri World Imagery satellite capture centered on your pinned coordinates.</div>'
        '</div>'
        '</div>'
    )


@st.cache_data(show_spinner=False)
def landing_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute live preset estimates (Irvine) and featured California city stats once."""
    irvine = SALES[SALES["City"] == "Irvine"]
    base = irvine if len(irvine) else SALES
    ref_lat, ref_lon = float(base["Latitude"].median()), float(base["Longitude"].median())
    ref_loc = resolve_locations(np.array([ref_lat]), np.array([ref_lon]))
    ref_city = str(ref_loc.iloc[0]["City"])

    preset_cards: list[dict[str, Any]] = []
    for name, vals in HOME_PRESETS.items():
        spec = PropertySpec(**{k: int(v) if isinstance(v, bool) else v for k, v in vals.items()})
        p_arr, _ = value(spec, ref_loc)
        preset_cards.append({
            "name": name,
            "photo": HOUSING_PHOTOS[name],
            "price": float(p_arr[0]),
            "city": ref_city,
            "beds": spec.BedroomsTotal,
            "baths": spec.BathroomsTotalInteger,
            "sqft": int(spec.LivingArea),
        })

    preferred = ["Irvine", "Los Angeles", "San Diego", "San Jose", "Sacramento", "Long Beach"]
    counts = SALES["City"].value_counts()
    chosen = [c for c in preferred if counts.get(c, 0) >= 50]
    for c in counts.index:
        if len(chosen) >= 6:
            break
        if c not in chosen:
            chosen.append(str(c))

    # Pick 3 median-price candidates per city and fetch live CRMLS photos in one batch
    has_lk = "ListingKey" in SALES.columns
    city_cands: dict[str, list[Any]] = {}
    batch_keys: list[str] = []
    for city in chosen[:6]:
        sub = SALES[SALES["City"] == city].copy()
        med = float(sub["ClosePrice"].median())
        sub["_diff"] = (sub["ClosePrice"] - med).abs()
        top3 = list(sub.nsmallest(3, "_diff").itertuples())
        city_cands[city] = top3
        if has_lk:
            batch_keys.extend(str(r.ListingKey) for r in top3)
    media_map = fetch_trestle_media_batch(tuple(batch_keys)) if batch_keys else {}

    markets: list[dict[str, Any]] = []
    for city in chosen[:6]:
        sub = SALES[SALES["City"] == city]
        ppsf = float((sub["ClosePrice"] / sub["LivingArea"]).median())
        city_photo = fetch_city_photo(city) or HOUSING_PHOTOS["hero"]["url"]
        sample_url = HOUSING_PHOTOS["Typical Family (3bd / 2ba)"]["url"]
        sample_caption = ""
        sample_price = float(sub["ClosePrice"].median())
        for r in city_cands[city]:
            m = media_map.get(str(r.ListingKey)) if has_lk else None
            if m:
                sample_url = m["url"]
                sample_price = float(r.ClosePrice)
                addr = m["address"] or city
                sample_caption = f"{addr} · {int(r.BedroomsTotal)}bd/{int(r.BathroomsTotalInteger)}ba · {int(r.LivingArea):,} sq ft"
                break
        markets.append({
            "city": city,
            "county": str(sub["CountyOrParish"].mode().iloc[0]),
            "median_price": float(sub["ClosePrice"].median()),
            "median_ppsf": ppsf,
            "sales_count": int(len(sub)),
            "city_photo": city_photo,
            "home_photo": sample_url,
            "sample_price": sample_price,
            "sample_caption": sample_caption,
        })
    return preset_cards, markets


# ----------------------------------------------------------------------------- price surface
@st.cache_data(show_spinner=False, max_entries=24)
def price_surface(lat: float, lon: float, radius_km: float, n: int, spec_json: str,
                  base_price: int) -> dict[str, Any]:
    """Predict the user's home at every cell of an n x n grid (cached by inputs)."""
    spec = PropertySpec.model_validate_json(spec_json)
    n = int(min(n, MAX_GRID))
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * np.cos(np.radians(lat)))
    lats = np.linspace(lat - dlat, lat + dlat, n)
    lons = np.linspace(lon - dlon, lon + dlon, n)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    locs = resolve_locations(glat.ravel(), glon.ravel())
    coverage_km = max(1.5, radius_km / 5.0)
    valid = locs["nearest_sale_km"].to_numpy() <= coverage_km

    price = np.full(n * n, np.nan)
    if valid.any():
        p, _ = value(spec, locs[valid].reset_index(drop=True))
        price[valid] = p
    cell_meta = [
        [str(z)[:5], str(c), str(d) if isinstance(d, str) else "Local School District"]
        for z, c, d in zip(locs["PostalCode"], locs["City"], locs["DistrictNa"])
    ]
    nearby = sales_within(lat, lon, radius_km * 1.45)
    nearby = nearby[(nearby["Latitude"].between(lats[0], lats[-1])) &
                    (nearby["Longitude"].between(lons[0], lons[-1]))]
    if len(nearby) > 1500:
        nearby = nearby.sample(1500, random_state=42)
    sales_js = [[round(r.Latitude, 5), round(r.Longitude, 5), int(r.ClosePrice), int(r.LivingArea),
                 int(r.BedroomsTotal), int(r.BathroomsTotalInteger), str(r.CloseDate), str(r.City)]
                for r in nearby.itertuples()]
    return {
        "lats": lats.tolist(), "lons": lons.tolist(), "n": n,
        "price": [None if not np.isfinite(v) else round(float(v)) for v in price],
        "meta": cell_meta, "sales": sales_js,
        "center": [lat, lon], "base_price": base_price,
        "coverage_pct": float(valid.mean() * 100),
    }


SCOUT_HTML = r"""
<!DOCTYPE html><html lang="en"><head>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=Source+Sans+3:wght@400;600;700&display=swap"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{margin:0;height:100%;background:#F4F5F3;color:#183140;
  font-family:'Source Sans 3',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
 #map{height:__HEIGHT__px;border-radius:2px;outline:none}
 #map:focus-visible{box-shadow:inset 0 0 0 2px #183140}
 .panel{position:absolute;top:12px;right:12px;z-index:999;background:rgba(255,255,255,.97);
  border:1px solid #D8DCE0;padding:14px 16px;border-radius:2px;
  box-shadow:0 4px 18px rgba(24,49,64,.14);min-width:255px;max-width:305px;
  transition:border-color 180ms cubic-bezier(0.16,1,0.3,1),box-shadow 180ms cubic-bezier(0.16,1,0.3,1)}
 .panel h3{margin:0 0 4px;font-family:'Archivo',sans-serif;font-size:12.5px;color:#4A5866;font-weight:700}
 .panel .price{font-family:'Archivo',sans-serif;font-size:28px;font-weight:800;color:#183140;margin-bottom:2px;
  font-variant-numeric:tabular-nums;letter-spacing:-0.02em}
 .panel .diff{font-size:12.5px;font-weight:700;margin-bottom:6px;font-variant-numeric:tabular-nums}
 .panel .sub{font-size:12.5px;color:#183140;line-height:1.5}
 .panel .comps{margin-top:8px;padding-top:8px;border-top:1px solid #D8DCE0;
  font-size:11.5px;color:#4A5866;line-height:1.55;font-variant-numeric:tabular-nums}
 .panel .comps b{color:#183140}
 .legend{position:absolute;bottom:18px;left:12px;z-index:999;background:rgba(255,255,255,.96);
  border:1px solid #D8DCE0;padding:9px 12px;border-radius:2px;font-size:11.5px;
  color:#183140;box-shadow:0 2px 10px rgba(24,49,64,.12);font-variant-numeric:tabular-nums}
 .bar{height:10px;width:210px;border-radius:2px;margin:5px 0;
  background:linear-gradient(90deg,#2c7bb6,#abd9e9,#ffffbf,#fdae61,#d7191c)}
 .scout-icon{filter:drop-shadow(0 3px 3px rgba(24,49,64,.38));cursor:grab}
 .scout-icon svg{transition:transform 180ms cubic-bezier(0.16,1,0.3,1);transform-origin:50% 90%}
 .scout-icon:hover svg{transform:scale(1.08)}
 .hint{position:absolute;top:12px;left:56px;z-index:999;background:#183140;color:#FFFFFF;
  padding:7px 12px;border-radius:2px;font-size:12px;font-weight:600;
  box-shadow:0 2px 10px rgba(24,49,64,.24);max-width:calc(100% - 390px)}
 @media (prefers-reduced-motion:reduce){
  .panel,.scout-icon svg{transition:none}
  .scout-icon:hover svg{transform:none}
 }
 @media (max-width:720px){
  .hint{display:none}
  .panel{top:auto;bottom:10px;left:10px;right:10px;min-width:0;max-width:none;padding:11px 13px}
  .panel .price{font-size:22px}
  .panel .comps{display:none}
  .legend{top:10px;bottom:auto;left:54px;right:10px;padding:7px 10px}
  .bar{width:100%}
 }
</style></head><body>
<div id="map" tabindex="0" role="application" aria-label="Interactive California neighborhood price map. Use arrow keys or drag the orange walker to explore prices."></div>
<div class="hint"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-2px;margin-right:5px"><polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/><polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/></svg>Drag walker, click any street, or use arrow keys</div>
<div class="panel" aria-live="polite"><h3>Estimated value at walker</h3>
 <div class="price" id="pp">—</div>
 <div class="diff" id="pd"></div>
 <div class="sub" id="ps">Drag the orange walker…</div>
 <div class="comps" id="pc" style="display:none"></div></div>
<div class="legend"><b>Price shading (Blue = Lower · Red = Higher)</b><div class="bar"></div>
 <div style="display:flex;justify-content:space-between"><span id="lo"></span><span id="hi"></span></div></div>
<script>
const D = __DATA__;
const n = D.n, lats = D.lats, lons = D.lons, P = D.price, basePrice = D.base_price;
const fmt = v => v==null ? "—" : (v>=1e6 ? "$"+(v/1e6).toFixed(2)+"M" : "$"+Math.round(v/1e3)+"K");
const map = L.map('map',{zoomControl:true}).setView(D.center, 13);
L.tileLayer('__TILE_URL__',
  {maxZoom:19, attribution:'&copy; OpenStreetMap &copy; CARTO'}).addTo(map);

const vals = P.filter(v=>v!=null).sort((a,b)=>a-b);
const q = p => vals.length ? vals[Math.min(vals.length-1, Math.floor(p*(vals.length-1)))] : 0;
const lo = q(0.03), hi = q(0.97);
document.getElementById('lo').textContent = fmt(lo); document.getElementById('hi').textContent = fmt(hi);
const stops = [[44,123,182],[171,217,233],[255,255,191],[253,174,97],[215,25,28]];
function color(v){ let t=Math.max(0,Math.min(1,(v-lo)/Math.max(1,hi-lo)))*(stops.length-1);
  const i=Math.min(stops.length-2,Math.floor(t)), f=t-i, a=stops[i], b=stops[i+1];
  return `rgb(${a.map((x,k)=>Math.round(x+(b[k]-x)*f)).join(',')})`; }

const pinSvg = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#183140" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-1.5px;margin-right:4px"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>';
const schoolSvg = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#183140" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-1.5px;margin-right:4px"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>';
const dLat = (lats[1]-lats[0])/2, dLon = (lons[1]-lons[0])/2;
const heat = L.layerGroup();
for(let i=0;i<n;i++) for(let j=0;j<n;j++){ const v=P[i*n+j]; if(v==null) continue;
  const m=D.meta[i*n+j];
  L.rectangle([[lats[i]-dLat,lons[j]-dLon],[lats[i]+dLat,lons[j]+dLon]],
    {stroke:false, fillColor:color(v), fillOpacity:0.42})
   .bindTooltip(`<b>Estimated here: ${fmt(v)}</b><br>${m[1]} · ZIP ${m[0]}<br>${schoolSvg}${m[2]}`,{sticky:true})
   .addTo(heat); }
heat.addTo(map);

const salesLayer = L.layerGroup();
D.sales.forEach(s=>{ L.circleMarker([s[0],s[1]],{radius:3.5,weight:1,color:'#183140',fillColor:color(s[2]),fillOpacity:.9})
  .bindTooltip(`<b>Actual Sale: ${fmt(s[2])}</b> (${s[6]})<br>${s[3].toLocaleString()} sq ft · ${s[4]} bed / ${s[5]} bath<br>${s[7]}`)
  .addTo(salesLayer); });
salesLayer.addTo(map);
L.control.layers(null,{"Price shading":heat,"Actual sales":salesLayer},
  {collapsed:window.innerWidth<720,position:'bottomright'}).addTo(map);

function readout(lat, lon){
  const fi=(lat-lats[0])/(lats[1]-lats[0]), fj=(lon-lons[0])/(lons[1]-lons[0]);
  if(fi<0||fj<0||fi>n-1||fj>n-1) return {v:null, why:"Outside the current map view — zoom in or move the map center."};
  const i0=Math.floor(fi), j0=Math.floor(fj), i1=Math.min(n-1,i0+1), j1=Math.min(n-1,j0+1), ti=fi-i0, tj=fj-j0;
  const c=[[i0,j0,(1-ti)*(1-tj)],[i1,j0,ti*(1-tj)],[i0,j1,(1-ti)*tj],[i1,j1,ti*tj]];
  let s=0,w=0; c.forEach(([a,b,wt])=>{const v=P[a*n+b]; if(v!=null){s+=v*wt; w+=wt;}});
  const ni=Math.round(fi), nj=Math.round(fj), m=D.meta[ni*n+nj];
  if(w<0.35) return {v:null, m, why:"No recent home sales nearby (water, parkland, or open space)."};
  return {v:s/w, m};
}
function nearestSales(lat, lon, k){
  return D.sales.map(s=>[s,(s[0]-lat)**2+((s[1]-lon)*Math.cos(lat*Math.PI/180))**2])
    .sort((a,b)=>a[1]-b[1]).slice(0,k).map(x=>x[0]); }

const scoutSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="48" viewBox="0 0 32 48">
 <g fill="#D9532F">
  <circle cx="16" cy="8.5" r="5.3"/>
  <path d="M9.5 17.5 C9.5 15.2 12 14.5 16 14.5 C20 14.5 22.5 15.2 22.5 17.5 L24 27.5 C24.2 28.8 23.2 29.8 22 29.8 C21 29.8 20.3 29 20.1 28 L19.8 22.5 L19.8 42.5 C19.8 43.9 18.9 44.8 17.7 44.8 C16.6 44.8 16.5 44 16.5 42.8 L16.5 31 L15.5 31 L15.5 42.8 C15.5 44 15.4 44.8 14.3 44.8 C13.1 44.8 12.2 43.9 12.2 42.5 L12.2 22.5 L11.9 28 C11.7 29 11 29.8 10 29.8 C8.8 29.8 7.8 28.8 8 27.5 Z"/>
 </g>
</svg>`;
const icon = L.divIcon({html:scoutSvg, className:'scout-icon', iconSize:[32,48], iconAnchor:[16,45]});
const scout = L.marker(D.center,{draggable:true, icon, autoPan:true}).addTo(map);
scout.bindTooltip("",{direction:'top', offset:[0,-44], permanent:true, className:''});

function update(final){
  const ll = scout.getLatLng(), r = readout(ll.lat, ll.lng);
  document.getElementById('pp').textContent = r.v==null ? "No estimate" : "≈ "+fmt(r.v);
  const diffEl = document.getElementById('pd');
  if(r.v!=null && basePrice>0){
    const d = r.v - basePrice, pct = Math.round((d/basePrice)*100);
    if(Math.abs(pct) < 1){
      diffEl.style.color = '#4A5866';
      diffEl.textContent = "Same as your pinned location";
    } else if(d > 0){
      diffEl.style.color = '#C24124';
      diffEl.textContent = `+${fmt(Math.abs(d))} (+${pct}%) pricier than pinned`;
    } else {
      diffEl.style.color = '#0F766E';
      diffEl.textContent = `-${fmt(Math.abs(d))} (${pct}%) lower than pinned`;
    }
  } else {
    diffEl.textContent = "";
  }
  const where = r.m ? `${pinSvg}<b>${r.m[1]}</b> · ZIP ${r.m[0]}<br>${schoolSvg}${r.m[2]}` : "";
  document.getElementById('ps').innerHTML = (r.v==null ? `<i>${r.why}</i><br>` : "") + where;
  scout.setTooltipContent(`<b>${r.v==null?"No estimate":fmt(r.v)}</b>`);
  const compsEl = document.getElementById('pc');
  if(final && r.v!=null){
    const ns = nearestSales(ll.lat, ll.lng, 3).map(s=>`• <b>${fmt(s[2])}</b> — ${s[3].toLocaleString()} sq ft, ${s[4]}bd/${s[5]}ba`).join('<br>');
    compsEl.innerHTML = `<b>Closest actual sales:</b><br>${ns}`;
    compsEl.style.display = '';
  } else if(r.v==null){
    compsEl.style.display = 'none';
  }
}
scout.on('drag', ()=>update(false));
scout.on('dragend', ()=>update(true));
map.on('click', e=>{ scout.setLatLng(e.latlng); update(true); });
document.getElementById('map').addEventListener('keydown', e=>{
  const stepLat = (lats[1]-lats[0])*1.2, stepLon = (lons[1]-lons[0])*1.2;
  const ll = scout.getLatLng();
  if(e.key==='ArrowUp'){ e.preventDefault(); scout.setLatLng([ll.lat+stepLat, ll.lng]); update(true); }
  else if(e.key==='ArrowDown'){ e.preventDefault(); scout.setLatLng([ll.lat-stepLat, ll.lng]); update(true); }
  else if(e.key==='ArrowLeft'){ e.preventDefault(); scout.setLatLng([ll.lat, ll.lng-stepLon]); update(true); }
  else if(e.key==='ArrowRight'){ e.preventDefault(); scout.setLatLng([ll.lat, ll.lng+stepLon]); update(true); }
});
update(true);
</script></body></html>
"""


# ----------------------------------------------------------------------------- state & navigation
st.session_state.setdefault("view", "landing")
st.session_state.setdefault("active_tab", "Home Price Estimate")
st.session_state.setdefault("preset_choice", "Typical Family (3bd / 2ba)")

if "lat" not in st.session_state:
    irvine = SALES[SALES["City"] == "Irvine"]
    base = irvine if len(irvine) else SALES
    st.session_state.lat = float(base["Latitude"].median())
    st.session_state.lon = float(base["Longitude"].median())

for k, v in HOME_PRESETS["Typical Family (3bd / 2ba)"].items():
    st.session_state.setdefault(f"in_{k}", v)


def apply_preset(preset_name: str | None = None) -> None:
    choice = preset_name or st.session_state.get("preset_choice")
    if choice in HOME_PRESETS:
        st.session_state["preset_choice"] = choice
        for k, v in HOME_PRESETS[choice].items():
            st.session_state[f"in_{k}"] = v


def set_location(lat: float, lon: float, announce: bool = False) -> None:
    try:
        loc_pt = LatLon(lat=lat, lon=lon)
    except ValidationError:
        st.toast("That spot is outside California coverage.", icon=":material/warning:")
        return
    st.session_state.lat, st.session_state.lon = loc_pt.lat, loc_pt.lon
    if announce:
        snap = resolve_locations(np.array([loc_pt.lat]), np.array([loc_pt.lon])).iloc[0]
        st.toast(f"Moved pin to {snap['City']} ({str(snap['PostalCode'])[:5]})", icon=":material/location_on:")


def go_to_explorer(tab: str = "Home Price Estimate", preset: str | None = None, city: str | None = None) -> None:
    if preset:
        apply_preset(preset)
    if city:
        sub = SALES[SALES["City"] == city]
        if len(sub):
            set_location(float(sub["Latitude"].median()), float(sub["Longitude"].median()), announce=False)
    st.session_state.active_tab = tab
    st.session_state.view = "explorer"
    st.rerun()


# ----------------------------------------------------------------------------- design tokens & CSS
is_landing = st.session_state.view == "landing"
landing_sidebar_css = """
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
  display: none !important;
}
.block-container {
  padding-top: 1.15rem !important;
  max-width: 1280px !important;
}
""" if is_landing else """
.block-container {
  padding-top: 1.65rem !important;
  max-width: 1280px !important;
}
"""

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=Source+Sans+3:wght@400;600;700&display=swap');

:root {{
  --bg-canvas: #F4F5F3;
  --bg-subtle: #ECEEEB;
  --bg-card: #FFFFFF;
  --ink-primary: #183140;
  --ink-secondary: #4A5866;
  --accent-persimmon: #C24124;
  --accent-persimmon-hover: #A9361C;
  --accent-signal: #D9532F;
  --accent-teal: #0F766E;
  --accent-teal-soft: #E6F4F1;
  --border-hairline: #D8DCE0;
  --shadow-card: 0 2px 10px rgba(24, 49, 64, 0.06);
}}

html, body, [class*="css"], .stApp {{
  font-family: 'Source Sans 3', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink-primary);
}}

[data-testid="stMarkdownContainer"] p {{
  max-width: 68ch;
  text-wrap: pretty;
}}

::selection {{
  background: rgba(194, 65, 36, 0.16);
  color: var(--ink-primary);
}}

input, textarea {{
  caret-color: var(--accent-persimmon);
}}

*:focus-visible {{
  outline: 2px solid var(--accent-persimmon) !important;
  outline-offset: 2px !important;
}}

.block-container {{
  padding-bottom: 3rem !important;
}}

[data-testid="stDeployButton"] {{
  display: none !important;
}}

{landing_sidebar_css}

/* Accessible caption contrast (>= 6.5:1 on both #F4F5F3 and #ECEEEB) */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
  color: var(--ink-secondary) !important;
  opacity: 1 !important;
  font-size: 0.9rem !important;
  line-height: 1.5 !important;
}}

/* Typography hierarchy */
h1, h2, h3 {{
  font-family: 'Archivo', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  letter-spacing: -0.025em;
  text-wrap: balance;
  color: var(--ink-primary) !important;
}}

h1 {{
  font-weight: 800 !important;
  font-size: 2.05rem !important;
  margin-bottom: 0.35rem !important;
}}

h2 {{
  font-weight: 700 !important;
  font-size: 1.32rem !important;
  margin-top: 1.5rem !important;
  margin-bottom: 0.5rem !important;
}}

h3 {{
  font-weight: 600 !important;
  font-size: 1.05rem !important;
  margin-top: 1rem !important;
  margin-bottom: 0.35rem !important;
}}

.tabular, [data-testid="stMetricValue"], [data-testid="stDataFrame"] {{
  font-variant-numeric: tabular-nums;
}}

/* Landing top navigation bar */
.brand-lockup {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding-top: 0.15rem;
}}

.brand-mark {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 2px;
  background: var(--ink-primary);
  color: #FFFFFF;
  font-family: 'Archivo', sans-serif;
  font-weight: 800;
  font-size: 0.85rem;
  letter-spacing: 0.04em;
  flex-shrink: 0;
}}

.brand-name {{
  font-family: 'Archivo', sans-serif;
  font-weight: 700;
  font-size: 1.02rem;
  color: var(--ink-primary);
  letter-spacing: -0.01em;
}}

.nav-rule {{
  height: 1px;
  background: var(--border-hairline);
  margin: 0.65rem 0 1.15rem;
}}

/* Landing full-bleed architectural hero */
.hero-frame {{
  position: relative;
  min-height: 455px;
  border-radius: 2px;
  overflow: clip;
  border: 1px solid var(--border-hairline);
  box-shadow: 0 8px 28px rgba(24, 49, 64, 0.12);
  margin-bottom: 1rem;
  background: var(--ink-primary);
}}

.hero-frame img {{
  position: absolute;
  left: 0;
  right: 0;
  top: -12%;
  width: 100%;
  height: 124%;
  object-fit: cover;
  object-position: center;
  display: block;
  will-change: transform;
}}

.hero-scrim {{
  position: relative;
  z-index: 2;
  min-height: 455px;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  padding: 2.5rem 2.75rem;
  background: linear-gradient(95deg, rgba(24,49,64,0.91) 0%, rgba(24,49,64,0.72) 48%, rgba(24,49,64,0.18) 100%);
}}

.hero-scrim-inner {{
  will-change: transform, opacity;
}}

.hero-frame h1 {{
  color: #FFFFFF !important;
  font-size: 2.85rem !important;
  line-height: 1.06 !important;
  max-width: 18ch;
  margin: 0 0 0.75rem !important;
}}

.hero-sub {{
  color: rgba(255, 255, 255, 0.92);
  font-size: 1.1rem;
  line-height: 1.5;
  max-width: 54ch;
  margin: 0;
}}

/* Anchored 4-metric elevation proof strip */
.proof-strip {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  box-shadow: var(--shadow-card);
  overflow: hidden;
}}

.proof-cell {{
  padding: 0.9rem 1.15rem;
  border-right: 1px solid var(--border-hairline);
  transition: background-color 160ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.proof-cell:hover {{
  background: var(--bg-canvas);
}}

.proof-cell:last-child {{
  border-right: 0;
}}

.proof-val {{
  font-family: 'Archivo', sans-serif;
  font-size: 1.45rem;
  font-weight: 800;
  color: var(--ink-primary);
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
}}

.proof-lbl {{
  font-size: 0.85rem;
  color: var(--ink-secondary);
  margin-top: 0.2rem;
}}

/* Architectural photo & market cards */
.style-card {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  overflow: hidden;
  box-shadow: var(--shadow-card);
  margin-bottom: 0.55rem;
  transition: border-color 180ms cubic-bezier(0.16, 1, 0.3, 1), box-shadow 220ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.style-card:hover {{
  border-color: var(--ink-primary);
  box-shadow: 0 6px 20px rgba(24, 49, 64, 0.1);
}}

.style-card-media {{
  overflow: hidden;
  aspect-ratio: 16 / 10;
  background: var(--bg-subtle);
}}

.style-card img,
[data-testid="stMarkdownContainer"] .style-card img {{
  width: 100% !important;
  max-width: 100% !important;
  height: 100% !important;
  object-fit: cover !important;
  display: block !important;
  transition: transform 420ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.style-card:hover img {{
  transform: scale(1.035);
}}

.style-card-body {{
  padding: 0.9rem 1rem;
}}

.style-card-title {{
  font-family: 'Archivo', sans-serif;
  font-weight: 700;
  font-size: 0.98rem;
  color: var(--ink-primary);
  margin-bottom: 0.25rem;
}}

.style-card-specs {{
  font-size: 0.86rem;
  color: var(--ink-secondary);
  font-variant-numeric: tabular-nums;
  margin-bottom: 0.5rem;
}}

.style-card-est {{
  font-family: 'Archivo', sans-serif;
  font-size: 1.2rem;
  font-weight: 800;
  color: var(--accent-persimmon);
  font-variant-numeric: tabular-nums;
}}

.style-card-est span {{
  font-family: 'Source Sans 3', sans-serif;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--ink-secondary);
}}

/* Editorial spread & ledger */
.story-photo {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  overflow: hidden;
  box-shadow: var(--shadow-card);
}}

.story-photo-media {{
  position: relative;
  overflow: clip;
  height: 340px;
  background: var(--bg-subtle);
}}

.story-photo img,
[data-testid="stMarkdownContainer"] .story-photo img {{
  position: absolute !important;
  left: 0 !important;
  right: 0 !important;
  top: -12% !important;
  width: 100% !important;
  max-width: 100% !important;
  height: 124% !important;
  object-fit: cover !important;
  display: block !important;
}}

.story-photo-cap {{
  padding: 0.85rem 1.05rem;
  font-size: 0.9rem;
  color: var(--ink-secondary);
  line-height: 1.5;
}}

.ledger-list {{
  border-top: 1px solid var(--border-hairline);
  margin-bottom: 1rem;
}}

.ledger-row {{
  padding: 0.95rem 0.25rem;
  border-bottom: 1px solid var(--border-hairline);
  transition: background-color 180ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.ledger-row:hover {{
  background: rgba(255, 255, 255, 0.55);
}}

.ledger-row h3 {{
  margin: 0 0 0.25rem !important;
  font-size: 1.04rem !important;
  color: var(--ink-primary) !important;
}}

.ledger-row p {{
  margin: 0;
  font-size: 0.94rem;
  color: var(--ink-secondary);
  line-height: 1.5;
}}

/* Featured California markets cards */
.mkt-card {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  overflow: hidden;
  box-shadow: var(--shadow-card);
  margin-bottom: 0.5rem;
  transition: border-color 180ms cubic-bezier(0.16, 1, 0.3, 1), box-shadow 220ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.mkt-card:hover {{
  border-color: var(--ink-primary);
  box-shadow: 0 6px 20px rgba(24, 49, 64, 0.1);
}}

.mkt-photos {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2px;
  height: 145px;
  background: var(--border-hairline);
  border-bottom: 1px solid var(--border-hairline);
}}

.mkt-photo-pane {{
  position: relative;
  overflow: hidden;
  background: var(--bg-subtle);
}}

.mkt-photo-pane img,
[data-testid="stMarkdownContainer"] .mkt-photo-pane img {{
  width: 100% !important;
  max-width: 100% !important;
  height: 100% !important;
  object-fit: cover !important;
  display: block !important;
  transition: transform 420ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.mkt-card:hover .mkt-photo-pane img {{
  transform: scale(1.035);
}}

.mkt-photo-tag {{
  position: absolute;
  left: 6px;
  bottom: 6px;
  z-index: 2;
  background: rgba(24, 49, 64, 0.86);
  color: #FFFFFF;
  padding: 2px 7px;
  border-radius: 2px;
  font-size: 0.72rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  max-width: calc(100% - 12px);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

.mkt-body {{
  padding: 0.95rem 1.1rem;
}}

.mkt-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
  margin-bottom: 0.25rem;
}}

.mkt-sample {{
  font-size: 0.8rem;
  color: var(--ink-secondary);
  margin-bottom: 0.55rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  font-variant-numeric: tabular-nums;
}}

/* Nearby comparable home photo strip */
.comp-photo-card {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  overflow: hidden;
  box-shadow: var(--shadow-card);
  margin-bottom: 0.85rem;
  transition: border-color 180ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.comp-photo-card:hover {{
  border-color: var(--ink-primary);
}}

.comp-photo-wrap {{
  position: relative;
  height: 155px;
  overflow: hidden;
  background: var(--bg-subtle);
}}

.comp-photo-wrap img,
[data-testid="stMarkdownContainer"] .comp-photo-wrap img {{
  width: 100% !important;
  max-width: 100% !important;
  height: 100% !important;
  object-fit: cover !important;
  display: block !important;
  transition: transform 420ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.comp-photo-card:hover .comp-photo-wrap img {{
  transform: scale(1.035);
}}

.comp-photo-body {{
  padding: 0.75rem 0.9rem;
}}

.comp-photo-price {{
  font-family: 'Archivo', sans-serif;
  font-size: 1.05rem;
  font-weight: 800;
  color: var(--ink-primary);
  font-variant-numeric: tabular-nums;
}}

.comp-photo-addr {{
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink-primary);
  margin-top: 0.1rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

.comp-photo-meta {{
  font-size: 0.79rem;
  color: var(--ink-secondary);
  margin-top: 0.15rem;
  font-variant-numeric: tabular-nums;
}}

.mkt-city {{
  font-family: 'Archivo', sans-serif;
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--ink-primary);
}}

.mkt-county {{
  font-size: 0.82rem;
  color: var(--ink-secondary);
}}

.mkt-stats {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.5rem;
  padding-top: 0.65rem;
  border-top: 1px solid var(--border-hairline);
}}

.mkt-k {{
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--ink-secondary);
}}

.mkt-v {{
  font-family: 'Archivo', sans-serif;
  font-size: 1rem;
  font-weight: 700;
  color: var(--ink-primary);
  font-variant-numeric: tabular-nums;
}}

.site-footer {{
  margin-top: 2.25rem;
  padding-top: 1.1rem;
  border-top: 1px solid var(--border-hairline);
  font-size: 0.85rem;
  color: var(--ink-secondary);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem 1.5rem;
}}

/* Explorer Sidebar */
[data-testid="stSidebar"] {{
  border-right: 1px solid var(--border-hairline);
}}

[data-testid="stSidebar"] .block-container {{
  padding-top: 1.35rem !important;
}}

.sb-section-title {{
  font-family: 'Archivo', sans-serif;
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin: 0.75rem 0 0.35rem;
}}

.sb-active-loc {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  padding: 0.5rem 0.75rem;
  font-size: 0.86rem;
  color: var(--ink-primary);
  margin-bottom: 0.5rem;
  font-variant-numeric: tabular-nums;
}}

.sb-active-loc span {{
  color: var(--ink-secondary);
}}

/* Active home summary bar */
.home-summary-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 1rem;
  background: var(--bg-subtle);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  padding: 0.65rem 1rem;
  margin: 0.65rem 0 1rem;
  font-size: 0.9rem;
  color: var(--ink-primary);
  font-variant-numeric: tabular-nums;
}}

.home-summary-bar .sep {{
  color: #8A96A3;
}}

.home-summary-bar .loc-tag {{
  color: var(--accent-persimmon);
  font-weight: 700;
}}

/* Explorer Valuation & Snapshot Cards */
.val-card {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  padding: 1.25rem 1.4rem;
  box-shadow: var(--shadow-card);
  margin-bottom: 1rem;
  transition: border-color 180ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.val-hero-top {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.75rem 1.25rem;
}}

.val-price {{
  font-family: 'Archivo', sans-serif;
  font-size: 2.35rem;
  font-weight: 800;
  color: var(--ink-primary);
  line-height: 1.1;
  letter-spacing: -0.025em;
  font-variant-numeric: tabular-nums;
}}

.val-meta-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem 1rem;
  margin-top: 0.55rem;
  font-size: 0.92rem;
  color: var(--ink-secondary);
  font-variant-numeric: tabular-nums;
}}

.val-meta-row strong {{
  color: var(--ink-primary);
  font-weight: 700;
}}

.rel-pill {{
  display: inline-flex;
  align-items: center;
  padding: 0.28rem 0.7rem;
  border-radius: 2px;
  font-size: 0.8rem;
  font-weight: 700;
  white-space: nowrap;
}}

.rel-high  {{ background: #E6F4F1; color: #0F5132; border: 1px solid #B7DFD5; }}
.rel-good  {{ background: #EBF1F5; color: #183140; border: 1px solid #C2CED6; }}
.rel-mod   {{ background: #FEF4EE; color: #9A3412; border: 1px solid #F1C9B4; }}
.rel-rough {{ background: #FDF2F2; color: #991B1B; border: 1px solid #F5C2C2; }}

/* Visual selling range bar */
.range-section {{
  margin-top: 1.1rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border-hairline);
}}

.range-header {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-bottom: 0.65rem;
  font-size: 0.9rem;
}}

.range-header strong {{
  color: var(--ink-primary);
  font-variant-numeric: tabular-nums;
}}

.range-track {{
  position: relative;
  height: 12px;
  background: #E4E7EA;
  border-radius: 2px;
  margin: 0.5rem 0 0.6rem;
}}

.range-typical {{
  position: absolute;
  top: 0;
  height: 100%;
  background: rgba(24, 49, 64, 0.22);
  border: 1px solid rgba(24, 49, 64, 0.48);
  border-radius: 2px;
  transition: left 320ms cubic-bezier(0.16, 1, 0.3, 1), width 320ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.range-marker {{
  position: absolute;
  top: 50%;
  width: 14px;
  height: 14px;
  background: var(--accent-persimmon);
  border: 2.5px solid #FFFFFF;
  border-radius: 50%;
  transform: translate(-50%, -50%);
  box-shadow: 0 1px 4px rgba(24, 49, 64, 0.32);
  transition: left 320ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.range-ticks {{
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 0.82rem;
  color: var(--ink-secondary);
  font-variant-numeric: tabular-nums;
}}

.range-ticks span strong {{
  color: var(--ink-primary);
}}

.range-note {{
  margin-top: 0.65rem;
  font-size: 0.86rem;
  color: var(--ink-secondary);
  line-height: 1.5;
}}

/* Neighborhood snapshot rows */
.snap-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem 1rem;
}}

.snap-item .snap-k {{
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--ink-secondary);
  margin-bottom: 0.15rem;
}}

.snap-item .snap-v {{
  font-size: 0.95rem;
  font-weight: 700;
  color: var(--ink-primary);
  font-variant-numeric: tabular-nums;
}}

/* Visual Property & Aerial Context cards */
.media-card {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  overflow: hidden;
  box-shadow: var(--shadow-card);
  transition: border-color 180ms cubic-bezier(0.16, 1, 0.3, 1), box-shadow 220ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.media-card:hover {{
  border-color: var(--ink-primary);
  box-shadow: 0 6px 20px rgba(24, 49, 64, 0.1);
}}

.aerial-viewport {{
  position: relative;
  width: 100%;
  height: 220px;
  overflow: hidden;
  background: #DCE2E6;
}}

.aerial-grid {{
  position: absolute;
  width: 768px;
  height: 768px;
  display: grid;
  grid-template-columns: repeat(3, 256px);
  line-height: 0;
  transition: transform 420ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.media-card:hover .aerial-grid {{
  transform: scale(1.03);
}}

.aerial-pin {{
  position: absolute;
  left: 50%;
  top: 50%;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--accent-signal);
  border: 2.5px solid #FFFFFF;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.45);
  transform: translate(-50%, -50%);
  z-index: 3;
}}

.aerial-badge {{
  position: absolute;
  left: 10px;
  bottom: 10px;
  z-index: 3;
  background: rgba(24, 49, 64, 0.88);
  color: #FFFFFF;
  padding: 4px 9px;
  border-radius: 2px;
  font-size: 0.78rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}}

.style-ref-wrap {{
  position: relative;
  height: 220px;
  overflow: hidden;
  background: var(--bg-subtle);
}}

.style-ref-photo,
[data-testid="stMarkdownContainer"] img.style-ref-photo {{
  width: 100% !important;
  max-width: 100% !important;
  height: 220px !important;
  object-fit: cover !important;
  display: block !important;
  margin: 0 !important;
  transition: transform 420ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.media-card:hover img.style-ref-photo {{
  transform: scale(1.035);
}}

.media-cap {{
  padding: 0.8rem 1rem;
  border-top: 1px solid var(--border-hairline);
}}

.media-title {{
  font-family: 'Archivo', sans-serif;
  font-size: 0.94rem;
  font-weight: 700;
  color: var(--ink-primary);
}}

.media-sub {{
  font-size: 0.84rem;
  color: var(--ink-secondary);
  margin-top: 0.15rem;
}}

/* Harmonized caveat callout (full border, no side stripe) */
.caveat-box {{
  background: #FEF6F1;
  border: 1px solid #F0CFC2;
  border-radius: 2px;
  padding: 0.75rem 1rem;
  margin-bottom: 0.65rem;
  font-size: 0.9rem;
  line-height: 1.5;
  color: #6B2412;
}}

.caveat-box strong {{
  color: #4D180A;
}}

/* Map frame cohesion */
iframe[title="streamlit_folium.st_folium"],
iframe[title="st.iframe"] {{
  border-radius: 2px !important;
  border: 1px solid var(--border-hairline) !important;
  box-shadow: var(--shadow-card);
}}

/* Expanders, inputs, segmented controls & buttons */
[data-testid="stExpander"] {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline) !important;
  border-radius: 2px !important;
}}

[data-baseweb="input"],
[data-baseweb="select"] > div,
[data-testid="stSegmentedControl"] > div,
[data-testid="stSegmentedControl"] button {{
  border-radius: 2px !important;
}}

[data-testid="stSliderThumbValue"] {{
  white-space: nowrap !important;
  width: max-content !important;
}}

.stButton > button, .stDownloadButton > button {{
  border-radius: 2px !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
  transition: background-color 150ms cubic-bezier(0.16, 1, 0.3, 1),
              border-color 150ms cubic-bezier(0.16, 1, 0.3, 1),
              color 150ms cubic-bezier(0.16, 1, 0.3, 1),
              transform 90ms cubic-bezier(0.16, 1, 0.3, 1);
}}

.stButton > button:active, .stDownloadButton > button:active {{
  transform: translateY(1px);
}}

.stButton > button[kind="primary"] {{
  background-color: var(--accent-persimmon) !important;
  border-color: var(--accent-persimmon) !important;
  color: #FFFFFF !important;
}}

.stButton > button[kind="primary"]:hover {{
  background-color: var(--accent-persimmon-hover) !important;
  border-color: var(--accent-persimmon-hover) !important;
}}

/* Street Scout summary strip */
.scout-kpi-row {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.65rem 0 0.9rem;
}}

.scout-kpi {{
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 2px;
  padding: 0.8rem 1rem;
  box-shadow: var(--shadow-card);
}}

.scout-kpi .k {{
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--ink-secondary);
}}

.scout-kpi .v {{
  font-family: 'Archivo', sans-serif;
  font-size: 1.35rem;
  font-weight: 800;
  color: var(--ink-primary);
  margin-top: 0.15rem;
  font-variant-numeric: tabular-nums;
}}

/* Scroll-driven architectural parallax & subtle arrival */
@keyframes hero-bg-parallax {{
  from {{ transform: translateY(-5%); }}
  to   {{ transform: translateY(5%); }}
}}

@keyframes hero-fg-parallax {{
  from {{ transform: translateY(0); opacity: 1; }}
  to   {{ transform: translateY(-22px); opacity: 0.72; }}
}}

@keyframes story-img-parallax {{
  from {{ transform: translateY(-5%); }}
  to   {{ transform: translateY(5%); }}
}}

@keyframes card-scroll-arrive {{
  from {{ transform: translateY(14px); opacity: 0.88; }}
  to   {{ transform: translateY(0); opacity: 1; }}
}}

@media (prefers-reduced-motion: no-preference) {{
  @supports ((animation-timeline: view()) and (animation-range: entry)) {{
    .hero-frame {{
      view-timeline: --hero-view block;
    }}
    .hero-frame img {{
      animation: hero-bg-parallax linear both;
      animation-timeline: --hero-view;
      animation-range: entry 0% exit 100%;
    }}
    .hero-scrim-inner {{
      animation: hero-fg-parallax linear both;
      animation-timeline: --hero-view;
      animation-range: exit 0% exit 95%;
    }}
    .story-photo-media {{
      view-timeline: --story-view block;
    }}
    .story-photo-media img {{
      animation: story-img-parallax linear both;
      animation-timeline: --story-view;
      animation-range: entry 0% exit 100%;
    }}
    .style-card, .mkt-card, .ledger-row {{
      animation: card-scroll-arrive linear both;
      animation-timeline: view(block);
      animation-range: entry 0% entry 28%;
    }}
  }}
}}

@media (prefers-reduced-motion: reduce) {{
  .hero-frame img, .hero-scrim-inner, .story-photo-media img,
  .style-card, .mkt-card, .ledger-row {{
    animation: none !important;
    transform: none !important;
  }}
  .style-card img, .media-card .aerial-grid, .media-card img.style-ref-photo,
  .range-typical, .range-marker, .stButton > button, .stDownloadButton > button {{
    transition: background-color 150ms ease-out, border-color 150ms ease-out, color 150ms ease-out !important;
  }}
  .style-card:hover img, .media-card:hover .aerial-grid, .media-card:hover img.style-ref-photo,
  .mkt-card:hover .mkt-photo-pane img, .comp-photo-card:hover .comp-photo-wrap img,
  .stButton > button:active, .stDownloadButton > button:active {{
    transform: none !important;
  }}
}}

@media (max-width: 820px) {{
  .proof-strip {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
  .proof-cell:nth-child(2) {{
    border-right: 0;
  }}
  .proof-cell:nth-child(1), .proof-cell:nth-child(2) {{
    border-bottom: 1px solid var(--border-hairline);
  }}
}}

@media (max-width: 768px) {{
  .landing-nav-mid-marker {{ display: none; }}
  [data-testid="stHorizontalBlock"]:has(.landing-nav-mid-marker) > [data-testid="stColumn"]:nth-child(2) {{
    display: none !important;
  }}
}}

@media (max-width: 640px) {{
  .hero-frame, .hero-scrim {{
    min-height: 360px;
  }}
  .hero-scrim {{
    padding: 1.65rem 1.35rem;
    background: linear-gradient(180deg, rgba(24,49,64,0.45) 0%, rgba(24,49,64,0.92) 70%);
  }}
  .hero-frame h1 {{
    font-size: 1.95rem !important;
  }}
  h1 {{
    font-size: 1.6rem !important;
  }}
  .val-price {{
    font-size: 1.95rem;
  }}
  .snap-grid, .scout-kpi-row {{
    grid-template-columns: 1fr;
  }}
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

hm = ASSETS["holdout_metrics"]

# =============================================================================
# VIEW 1: ARCHITECTURAL SHOWCASE LANDING PAGE
# =============================================================================
if st.session_state.view == "landing":
    # Top navigation bar
    nav_left, nav_mid, nav_cta = st.columns([1.95, 2.85, 1.15], vertical_alignment="center")
    with nav_left:
        st.markdown(
            '<div class="brand-lockup">'
            '<span class="brand-mark">CH</span>'
            '<span class="brand-name">California Home Value Explorer</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    with nav_mid:
        st.markdown('<span class="landing-nav-mid-marker"></span>', unsafe_allow_html=True)
        n1, n2, n3, n4 = st.columns(4)
        if n1.button("Estimator", width="stretch", key="nav_est"):
            go_to_explorer("Home Price Estimate")
        if n2.button("Street Scout", width="stretch", key="nav_scout"):
            go_to_explorer("Street Scout")
        if n3.button("What-If", width="stretch", key="nav_whatif"):
            go_to_explorer("Home Upgrades & What-If")
        if n4.button("How It Works", width="stretch", key="nav_about"):
            go_to_explorer("How It Works")
    with nav_cta:
        if st.button("Launch Estimator", type="primary", width="stretch", icon=":material/arrow_forward:",
                        key="nav_launch"):
            go_to_explorer("Home Price Estimate")

    st.markdown('<div class="nav-rule"></div>', unsafe_allow_html=True)

    # Full-bleed California architectural showcase hero
    hero_photo = HOUSING_PHOTOS["hero"]
    st.markdown(
        f"""
<div class="hero-frame">
<img src="{hero_photo['url']}" alt="{html.escape(hero_photo['alt'])}"/>
<div class="hero-scrim">
<div class="hero-scrim-inner">
<h1>Know what any California home would sell for—down to the street.</h1>
<p class="hero-sub">Built from {len(SALES):,} verified California single-family home sales and 2024–25 school district boundaries. No active listing price required—just the home's real features and exact location.</p>
</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Action bar + 4-metric elevation proof strip immediately below hero
    act_col, proof_col = st.columns([1.15, 2.35], gap="medium", vertical_alignment="center")
    with act_col:
        b1, b2 = st.columns(2)
        if b1.button("Estimate a Home", type="primary", width="stretch", icon=":material/payments:",
                     key="hero_est"):
            go_to_explorer("Home Price Estimate")
        if b2.button("Street Scout", width="stretch", icon=":material/directions_walk:",
                     key="hero_scout"):
            go_to_explorer("Street Scout")
    with proof_col:
        st.markdown(
            f"""
<div class="proof-strip">
<div class="proof-cell">
<div class="proof-val">{len(SALES):,}</div>
<div class="proof-lbl">CRMLS home sales</div>
</div>
<div class="proof-cell">
<div class="proof-val">{hm['r2']:.3f}</div>
<div class="proof-lbl">June holdout R²</div>
</div>
<div class="proof-cell">
<div class="proof-val">{hm['mdape']:.2f}%</div>
<div class="proof-lbl">Median error (MdAPE)</div>
</div>
<div class="proof-cell">
<div class="proof-val">{hm['ppe10']:.1f}%</div>
<div class="proof-lbl">Within ±10% of sale</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    # Story Section 1: Explore by California Home Style
    st.markdown("## Explore by California Home Style")
    st.caption("Pick an architectural profile below to pre-load rooms, square footage, and typical amenities.")
    preset_cards, market_cards = landing_benchmarks()
    style_cols = st.columns(4, gap="medium")
    for idx, (col, card) in enumerate(zip(style_cols, preset_cards)):
        with col:
            st.markdown(
                f"""
<div class="style-card">
<div class="style-card-media">
<img src="{card['photo']['url']}" alt="{html.escape(card['photo']['alt'])}" loading="lazy"/>
</div>
<div class="style-card-body">
<div class="style-card-title">{html.escape(card['name'])}</div>
<div class="style-card-specs">{card['beds']} bed · {card['baths']} bath · {card['sqft']:,} sq ft</div>
<div class="style-card-est">{fmt_money(card['price'])} <span>in {html.escape(card['city'])}</span></div>
</div>
</div>
""",
                unsafe_allow_html=True,
            )
            if st.button("Estimate this style", key=f"style_btn_{idx}", width="stretch",
                         icon=":material/tune:"):
                go_to_explorer("Home Price Estimate", preset=card["name"])

    # Story Section 2: Built for Everyday Buyers & California Brokers
    st.markdown("## Built for Everyday Buyers & California Brokers")
    sp_left, sp_right = st.columns([1.02, 1], gap="large", vertical_alignment="top")
    with sp_left:
        story_img = HOUSING_PHOTOS["story_interior"]
        st.markdown(
            f"""
<div class="story-photo">
<div class="story-photo-media">
<img src="{story_img['url']}" alt="{html.escape(story_img['alt'])}" loading="lazy"/>
</div>
<div class="story-photo-cap"><strong>Why we show selling ranges instead of a single guess:</strong> Two identical houses on the same block can sell 10%–15% apart depending on kitchen remodels, finishes, and upkeep. Every estimate pairs a point value with empirical 50% Typical and 80% Wider market bands.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with sp_right:
        st.markdown(
            """
<div class="ledger-list">
<div class="ledger-row">
<h3>Home Price Estimate &amp; Aerial Parcel View</h3>
<p>Pin any spot in California to see an empirical valuation range, nearby comparable sales within 2 miles, local school district boundaries, and live overhead satellite imagery.</p>
</div>
<div class="ledger-row">
<h3>Street Scout Interactive Walker</h3>
<p>Drag a single house across neighborhood streets and school district lines to watch predicted sale prices update live with nearby actual transactions.</p>
</div>
<div class="ledger-row">
<h3>Home Upgrades &amp; What-If Calculator</h3>
<p>Test how adding a pool, a scenic view, another bathroom, or extra living area shifts buyer willingness to pay in that specific neighborhood.</p>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("Inspect Model Methodology & Holdout Results", icon=":material/science:",
                     key="story_about_btn"):
            go_to_explorer("How It Works")

    # Story Section 3: Featured California Markets
    st.markdown("## Featured California Markets")
    st.caption("City photography paired with real local median-priced homes from our Jan–Jun 2025 CRMLS cohort. Click any city to explore its map and comps.")
    for row_start in (0, 3):
        m_cols = st.columns(3, gap="medium")
        for j, m_col in enumerate(m_cols):
            m = market_cards[row_start + j]
            with m_col:
                sample_line = (
                    f'<div class="mkt-sample">{html.escape(m["sample_caption"])}</div>'
                    if m.get("sample_caption") else ""
                )
                st.markdown(
                    f"""
<div class="mkt-card">
<div class="mkt-photos">
<div class="mkt-photo-pane">
<img src="{m['city_photo']}" alt="{html.escape(m['city'])}, California" loading="lazy"/>
<span class="mkt-photo-tag">{html.escape(m['city'])}</span>
</div>
<div class="mkt-photo-pane">
<img src="{m['home_photo']}" alt="Median-priced home in {html.escape(m['city'])}" loading="lazy"/>
<span class="mkt-photo-tag">Median · {fmt_money(m['sample_price'])}</span>
</div>
</div>
<div class="mkt-body">
<div class="mkt-top">
<span class="mkt-city">{html.escape(m['city'])}</span>
<span class="mkt-county">{html.escape(m['county'])} County</span>
</div>
{sample_line}
<div class="mkt-stats">
<div>
<div class="mkt-k">Median Sale</div>
<div class="mkt-v">{fmt_money(m['median_price'])}</div>
</div>
<div>
<div class="mkt-k">Price / Sq Ft</div>
<div class="mkt-v">${m['median_ppsf']:,.0f}</div>
</div>
<div>
<div class="mkt-k">6-Mo Sales</div>
<div class="mkt-v">{m['sales_count']:,}</div>
</div>
</div>
</div>
</div>
""",
                    unsafe_allow_html=True,
                )
                if st.button(f"Explore {m['city']}", key=f"mkt_btn_{row_start + j}", width="stretch",
                             icon=":material/location_on:"):
                    go_to_explorer("Home Price Estimate", city=m["city"])

    st.markdown(
        """
<div class="site-footer">
<span>California Home Value Explorer · Powered by CRMLS Jan–Jun 2025 single-family residential sales &amp; CA 2024–25 school district boundaries.</span>
<span>Informational estimates only — not a formal appraisal or financial advice.</span>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()


# =============================================================================
# VIEW 2: INTERACTIVE EXPLORER WORKSPACE
# =============================================================================
lat, lon = st.session_state.lat, st.session_state.lon
loc_df = resolve_locations(np.array([lat]), np.array([lon]))
loc = loc_df.iloc[0]
active_city = str(loc["City"])
active_zip = str(loc["PostalCode"])[:5]
active_county = str(loc["CountyOrParish"])

# ----------------------------------------------------------------------------- sidebar inputs
st.sidebar.markdown("## Describe the Home")
st.sidebar.selectbox(
    "Quick start preset",
    options=list(HOME_PRESETS.keys()),
    key="preset_choice",
    on_change=apply_preset,
    help="Pick a common California home style to fill in typical numbers automatically, or adjust any field below.",
)

st.sidebar.markdown('<div class="sb-section-title">Basic Home Size</div>', unsafe_allow_html=True)
living = st.sidebar.number_input(
    "Indoor living area (sq ft)", 400, 12000, step=50, key="in_LivingArea",
    help="Total heated indoor living space. A typical 3-bedroom California home is 1,500–2,000 sq ft.",
)
c1, c2 = st.sidebar.columns(2)
beds = c1.number_input("Bedrooms", 1, 10, key="in_BedroomsTotal")
baths = c2.number_input("Bathrooms", 1, 10, key="in_BathroomsTotalInteger")
lot = st.sidebar.number_input(
    "Lot / yard size (sq ft)", 500, 500000, step=250, key="in_LotSizeSquareFeet",
    help="Total land parcel size including the house and yard. A standard suburban lot is 5,000–7,500 sq ft.",
)
st.sidebar.caption(f"Lot: **{lot_description(lot)}**")

with st.sidebar.expander(":material/tune: Extra Features (Pool, View, Age, Garage…)", expanded=False):
    st.caption("Optional—add these if you know them for a sharper estimate.")
    year_built = st.slider("Year built", 1900, 2026, key="in_YearBuilt")
    stories = st.select_slider("Floors / stories", options=[1, 2, 3], key="in_Stories")
    garage = st.slider("Garage parking spaces", 0, 6, key="in_GarageSpaces")
    attached = st.checkbox("Garage is attached to the house", key="in_AttachedGarageYN")
    pool = st.checkbox("Private swimming pool", key="in_PoolPrivateYN")
    view = st.checkbox("Scenic view (ocean, mountains, or city lights)", key="in_ViewYN")
    fireplace = st.checkbox("Has a fireplace", key="in_FireplaceYN")
    new_con = st.checkbox("Brand-new construction", key="in_NewConstructionYN")
    hoa = st.number_input("Monthly HOA fee ($/month)", 0, 2000, step=25, key="in_AssociationFee",
                          help="Homeowners Association fee. Leave at $0 if none.")

st.sidebar.divider()
st.sidebar.markdown('<div class="sb-section-title">California Neighborhood</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    f'<div class="sb-active-loc"><span>Pinned:</span> <strong>{html.escape(active_city)}</strong> · {html.escape(active_zip)}</div>',
    unsafe_allow_html=True,
)
city_counts = SALES["City"].value_counts()
city_opts = ["— Pick a city —"] + city_counts[city_counts >= 20].index.sort_values().tolist()
with st.sidebar.form("location_form", border=False):
    city_pick = st.selectbox("Search by City", city_opts, index=0)
    zip_pick = st.text_input("Or enter a 5-digit ZIP code", max_chars=5, placeholder="e.g. 90210 or 92618")
    move_submitted = st.form_submit_button("Move to this area", icon=":material/location_on:", width="stretch",
                                           type="primary")
if move_submitted:
    sel = pd.DataFrame()
    if zip_pick.strip().isdigit():
        sel = SALES[SALES["PostalCode"].astype(str).str[:5] == zip_pick.strip()]
    elif city_pick != "— Pick a city —":
        sel = SALES[SALES["City"] == city_pick]
    if len(sel):
        set_location(float(sel["Latitude"].median()), float(sel["Longitude"].median()), announce=True)
        st.rerun()
    else:
        st.sidebar.warning("We didn't find recent sales for that City or ZIP in our California dataset.")

try:
    SPEC = PropertySpec(
        LivingArea=living, BedroomsTotal=beds, BathroomsTotalInteger=baths, LotSizeSquareFeet=lot,
        YearBuilt=year_built, Stories=stories, GarageSpaces=garage, AttachedGarageYN=int(attached),
        PoolPrivateYN=int(pool), ViewYN=int(view), FireplaceYN=int(fireplace),
        NewConstructionYN=int(new_con), AssociationFee=hoa,
    )
except ValidationError as exc:
    st.error(f"Please check your inputs: {exc.errors()[0]['msg']}")
    st.stop()

st.sidebar.divider()
st.sidebar.caption("Based on 62,000+ real California single-family home sales (Jan–Jun 2025).")

# ----------------------------------------------------------------------------- valuation core
pred_arr, comp_arr = value(SPEC, loc_df)
price, comps = float(pred_arr[0]), comp_arr[0]
band = interval_for(price)
near_1mi = sales_within(lat, lon, 1.0 * KM_PER_MILE)
near_km = float(loc["nearest_sale_km"])
near_mi = near_km * MILES_PER_KM

if near_km > 5:
    rel_label, rel_cls = "Rough Estimate", "rel-rough"
    rel_note = "Very few recent home sales near this spot."
elif len(near_1mi) >= 20 and band["mdape"] < 7:
    rel_label, rel_cls = "High Confidence", "rel-high"
    rel_note = "Lots of similar homes recently sold right in this neighborhood."
elif len(near_1mi) >= 8 and band["mdape"] < 10:
    rel_label, rel_cls = "Good Confidence", "rel-good"
    rel_note = "Solid number of nearby home sales to compare against."
else:
    rel_label, rel_cls = "Moderate Confidence", "rel-mod"
    rel_note = "Unique or higher-end area where individual home prices vary more."

# Top header & return to landing
top_l, top_r = st.columns([4.2, 1.2], vertical_alignment="center")
with top_l:
    st.title(":material/home: California Home Value Explorer")
with top_r:
    if st.button("Back to Overview", icon=":material/arrow_back:", width="stretch", key="back_landing"):
        st.session_state.view = "landing"
        st.rerun()

st.markdown(
    "Estimate what a single-family home would sell for anywhere in California. "
    "Customize the home details in the sidebar (tap **»** at top-left on mobile), "
    "click the map to move your pin, or drag the walker in **Street Scout**."
)

extras_tags = [
    lbl for flag, lbl in [
        (SPEC.PoolPrivateYN, "Pool"),
        (SPEC.ViewYN, "View"),
        (SPEC.NewConstructionYN, "New build"),
    ] if flag
]
extras_html = f'<span class="sep">·</span><span>{", ".join(extras_tags)}</span>' if extras_tags else ""
st.markdown(
    f'<div class="home-summary-bar">'
    f'<span class="loc-tag">{html.escape(active_city)}, CA {html.escape(active_zip)}</span>'
    f'<span class="sep">·</span>'
    f'<span><strong>{SPEC.BedroomsTotal}</strong> bed / <strong>{SPEC.BathroomsTotalInteger}</strong> bath</span>'
    f'<span class="sep">·</span>'
    f'<span><strong>{int(SPEC.LivingArea):,}</strong> sq ft</span>'
    f'<span class="sep">·</span>'
    f'<span><strong>{int(SPEC.LotSizeSquareFeet):,}</strong> sq ft lot</span>'
    f'<span class="sep">·</span>'
    f'<span>Built {SPEC.YearBuilt}</span>'
    f'{extras_html}'
    f'</div>',
    unsafe_allow_html=True,
)

selected_tab = st.segmented_control(
    "Workspace view",
    options=NAV_ITEMS,
    key="active_tab",
    label_visibility="collapsed",
)
if not selected_tab:
    selected_tab = "Home Price Estimate"

# ----------------------------------------------------------------------------- Tab 1: Home Price Estimate
if selected_tab == "Home Price Estimate":
    left, right = st.columns([1.08, 1], gap="large")
    with left:
        typical_lo, typical_hi = price * band["q25"], price * band["q75"]
        wide_lo, wide_hi = price * band["q10"], price * band["q90"]
        span = max(1.0, wide_hi - wide_lo)
        typ_left_pct = max(0.0, min(100.0, ((typical_lo - wide_lo) / span) * 100.0))
        typ_width_pct = max(4.0, min(100.0 - typ_left_pct, ((typical_hi - typical_lo) / span) * 100.0))
        pt_pct = max(2.0, min(98.0, ((price - wide_lo) / span) * 100.0))

        st.markdown("## :material/payments: Estimated Market Value")
        st.caption("Model estimate and empirical selling ranges based on nearby comparable sales.")
        st.markdown(
            f"""
<div class="val-card">
<div class="val-hero-top">
<div>
<div class="val-price">{fmt_money(price)}</div>
<div class="val-meta-row">
<span><strong>${price / SPEC.LivingArea:,.0f}</strong> / sq ft</span>
<span>·</span>
<span><strong>{len(near_1mi)}</strong> recent sales within 1 mile</span>
</div>
</div>
<span class="rel-pill {rel_cls}" title="{html.escape(rel_note)}">{rel_label}</span>
</div>
<div class="range-section">
<div class="range-header">
<span>Typical Selling Range (middle 50%)</span>
<strong>{fmt_money(typical_lo)} – {fmt_money(typical_hi)}</strong>
</div>
<div class="range-track" role="img" aria-label="Selling range from {fmt_money(wide_lo)} to {fmt_money(wide_hi)}, with typical range {fmt_money(typical_lo)} to {fmt_money(typical_hi)} and estimate at {fmt_money(price)}">
<div class="range-typical" style="left:{typ_left_pct:.1f}%;width:{typ_width_pct:.1f}%;"></div>
<div class="range-marker" style="left:{pt_pct:.1f}%;"></div>
</div>
<div class="range-ticks">
<span><strong>{fmt_money(wide_lo)}</strong> fixer-upper</span>
<span><strong>{fmt_money(price)}</strong> estimate</span>
<span><strong>{fmt_money(wide_hi)}</strong> remodeled</span>
</div>
<div class="range-note">{html.escape(rel_note)} Interior condition and remodel quality typically determine where a home lands within this band.</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

        district = loc["DistrictNa"] if isinstance(loc["DistrictNa"], str) else "Local School District"
        st.markdown("## :material/location_on: Neighborhood Snapshot")
        st.markdown(
            f"""
<div class="val-card" style="margin-bottom:0">
<div class="snap-grid">
<div class="snap-item">
<div class="snap-k">Location</div>
<div class="snap-v">{html.escape(active_city)}, {html.escape(active_zip)}</div>
<div style="font-size:0.8rem;color:#4A5866">{html.escape(active_county)} County</div>
</div>
<div class="snap-item">
<div class="snap-k">School District</div>
<div class="snap-v">{html.escape(district)}</div>
</div>
<div class="snap-item">
<div class="snap-k">Nearby Market Activity</div>
<div class="snap-v">{len(near_1mi)} sales / 1 mi</div>
<div style="font-size:0.8rem;color:#4A5866">Closest {near_mi:.2f} mi away</div>
</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("## :material/map: Pin Your Home's Location")
        st.caption("Click the map to move your pin; switch to Satellite at top-right.")
        fmap = folium.Map(location=[lat, lon], zoom_start=14, tiles=None)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri",
            name="Satellite Aerial",
            max_zoom=19,
            show=False,
        ).add_to(fmap)
        folium.TileLayer(
            tiles=carto_tile_url(),
            attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
            name="Street Map",
            max_zoom=19,
            show=True,
        ).add_to(fmap)
        folium.LayerControl(position="topright", collapsed=True).add_to(fmap)
        folium.Marker([lat, lon], tooltip=f"Your pinned home · {fmt_money(price)}",
                      icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(fmap)
        for r in sales_within(lat, lon, 1.0 * KM_PER_MILE).head(250).itertuples():
            folium.CircleMarker([r.Latitude, r.Longitude], radius=3.5, color="#183140", fill=True,
                                fill_opacity=0.72, weight=1,
                                tooltip=f"Sold for {fmt_money(r.ClosePrice)} · {int(r.LivingArea):,} sq ft · "
                                        f"{int(r.BedroomsTotal)} bed / {int(r.BathroomsTotalInteger)} bath").add_to(fmap)
        out = st_folium(fmap, height=480, use_container_width=True, returned_objects=["last_clicked"],
                        key="val_map")
        click = (out or {}).get("last_clicked")
        if click and (abs(click["lat"] - lat) > 1e-6 or abs(click["lng"] - lon) > 1e-6):
            set_location(click["lat"], click["lng"], announce=True)
            st.rerun()

    # Visual Property & Aerial Context
    st.markdown("## :material/photo_camera: Visual Property & Aerial Context")
    vc1, vc2 = st.columns(2, gap="large")
    with vc1:
        st.markdown(aerial_tile_html(lat, lon, active_city, active_zip, zoom=17), unsafe_allow_html=True)
    with vc2:
        loc_photo = resolve_location_photo(lat, lon, active_city, SPEC)
        badge_html = (
            f'<div class="aerial-badge">{html.escape(loc_photo["badge"])}</div>'
            if loc_photo.get("badge") else ""
        )
        st.markdown(
            f"""
<div class="media-card">
<div class="style-ref-wrap">
<img class="style-ref-photo" src="{loc_photo['url']}" alt="{html.escape(loc_photo['alt'])}" loading="lazy"/>
{badge_html}
</div>
<div class="media-cap">
<div class="media-title">{html.escape(loc_photo['title'])}</div>
<div class="media-sub">{html.escape(loc_photo['sub'])}</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:0.65rem"></div>', unsafe_allow_html=True)

    notes: list[str] = []
    if SPEC.LotSizeSquareFeet / SPEC.LivingArea > ASSETS["lot_living_p99"]:
        notes.append("<strong>Extra-large lot for this house size:</strong> When the land parcel is much bigger than the "
                     "house, buyers often pay primarily for the land or redevelopment potential.")
    if price > 2_000_000:
        notes.append("<strong>Luxury home range ($2M+):</strong> Custom architecture, designer kitchens, and landscaping "
                     "can swing luxury sale prices more than standard neighborhood averages.")
    if SPEC.ViewYN:
        notes.append("<strong>Scenic view checked:</strong> A partial hillside view and a panoramic oceanfront view carry "
                     "very different premiums—use the upper end of the range for unobstructed views.")
    if near_km > 2:
        notes.append("<strong>Rural or low-turnover area:</strong> Because fewer homes sold right next door, this estimate "
                     "draws from the nearest surrounding community.")
    for n_txt in notes:
        st.markdown(f'<div class="caveat-box">{n_txt}</div>', unsafe_allow_html=True)

    with st.expander(":material/calculate: Monthly Payment & Budget Calculator (Optional)", expanded=False):
        p1, p2 = st.columns(2)
        down_pct = p1.slider("Down payment (%)", 0, 50, 20, step=5)
        rate_pct = p2.slider("Mortgage interest rate (%)", 3.0, 9.0, 6.5, step=0.1)
        loan = price * (1.0 - down_pct / 100.0)
        r_m = (rate_pct / 100.0) / 12.0
        pi_m = loan * (r_m * (1 + r_m) ** 360) / ((1 + r_m) ** 360 - 1) if r_m > 0 else loan / 360.0
        tax_ins_m = (price * 0.0145) / 12.0  # ~1.15% CA property tax + ~0.30% homeowners insurance
        total_m = pi_m + tax_ins_m + SPEC.AssociationFee
        st.markdown(
            f"**Estimated Monthly Total: ${total_m:,.0f} / month** (30-year fixed, ${price * down_pct / 100:,.0f} down)  \n"
            f"Principal & interest: **${pi_m:,.0f}/mo** · Property tax & insurance (~1.45%/yr): **${tax_ins_m:,.0f}/mo** "
            f"· HOA fee: **${SPEC.AssociationFee:,.0f}/mo**"
        )

    st.divider()
    st.markdown("## :material/holiday_village: Similar Homes That Recently Sold Nearby")
    comps_df = sales_within(lat, lon, 2.0 * KM_PER_MILE)
    comps_df = comps_df[(comps_df["LivingArea"].between(SPEC.LivingArea * 0.7, SPEC.LivingArea * 1.3)) &
                        ((comps_df["BedroomsTotal"] - SPEC.BedroomsTotal).abs() <= 1)].head(10)
    if len(comps_df):
        comp_med_price = float(comps_df["ClosePrice"].median())
        comp_ppsf = float((comps_df["ClosePrice"] / comps_df["LivingArea"]).median())
        st.caption(
            f"Showing the closest recent sales within 2 miles with a similar size and bedroom count. "
            f"These nearby homes sold for a median of **{fmt_money(comp_med_price)}** "
            f"(**${comp_ppsf:,.0f}/sq ft**), compared to **{fmt_money(price)}** (**${price / SPEC.LivingArea:,.0f}/sq ft**) for your home."
        )
        if "ListingKey" in comps_df.columns:
            comp_media = fetch_trestle_media_batch(tuple(comps_df["ListingKey"].astype(str).head(6)))
            photo_comps = [r for r in comps_df.itertuples() if str(r.ListingKey) in comp_media][:3]
            if photo_comps:
                cp_cols = st.columns(len(photo_comps), gap="medium")
                for cp_col, r in zip(cp_cols, photo_comps):
                    cm = comp_media[str(r.ListingKey)]
                    addr = cm["address"] or str(r.City)
                    dist_mi = float(r.dist_km) * MILES_PER_KM
                    with cp_col:
                        st.markdown(
                            f"""
<div class="comp-photo-card">
<div class="comp-photo-wrap">
<img src="{cm['url']}" alt="Sold comparable at {html.escape(addr)}" loading="lazy"/>
<span class="aerial-badge">{dist_mi:.2f} mi away</span>
</div>
<div class="comp-photo-body">
<div class="comp-photo-price">{fmt_money(r.ClosePrice)}</div>
<div class="comp-photo-addr">{html.escape(addr)}</div>
<div class="comp-photo-meta">{int(r.BedroomsTotal)} bd · {int(r.BathroomsTotalInteger)} ba · {int(r.LivingArea):,} sq ft · {r.CloseDate}</div>
</div>
</div>
""",
                            unsafe_allow_html=True,
                        )
        show = pd.DataFrame({
            "Sold Price": comps_df["ClosePrice"].map(fmt_money),
            "Price / Sq Ft": (comps_df["ClosePrice"] / comps_df["LivingArea"]).map(lambda v: f"${v:,.0f}"),
            "Home Size": comps_df["LivingArea"].map(lambda v: f"{int(v):,} sq ft"),
            "Beds": comps_df["BedroomsTotal"].astype(int),
            "Baths": comps_df["BathroomsTotalInteger"].astype(int),
            "Lot Size": comps_df["LotSizeSquareFeet"].map(lambda v: f"{int(v):,} sq ft"),
            "Year Built": comps_df["YearBuilt"].astype(int),
            "Sold Date": comps_df["CloseDate"],
            "City": comps_df["City"],
            "Distance": (comps_df["dist_km"] * MILES_PER_KM).map(lambda d: f"{d:.2f} mi"),
        })
        st.dataframe(show, hide_index=True, width="stretch")
    else:
        st.markdown(
            '<div class="caveat-box"><strong>No closely matched sales within 2 miles.</strong> '
            'Try clicking a more populated neighborhood on the map above, or adjust your square footage and bedroom count in the sidebar to see comparable homes.</div>',
            unsafe_allow_html=True,
        )

    report = pd.DataFrame([{
        **SPEC.model_dump(), "Latitude": lat, "Longitude": lon, "City": active_city,
        "ZIP": active_zip, "SchoolDistrict": district, "EstimatedValue": round(price),
        "TypicalRange_Low": round(typical_lo), "TypicalRange_High": round(typical_hi),
        "WideRange_Low": round(wide_lo), "WideRange_High": round(wide_hi),
        "Reliability": rel_label, "GeneratedAt": datetime.now().isoformat(timespec="seconds"),
    }])
    st.download_button("Save This Estimate (CSV)", report.to_csv(index=False), "home_valuation.csv", "text/csv",
                       icon=":material/download:")

# ----------------------------------------------------------------------------- Tab 2: Street Scout
elif selected_tab == "Street Scout":
    st.markdown(
        "## :material/directions_walk: Street Scout: Drag the Walker Across the Neighborhood\n"
        "See how much **your exact house** (with the rooms and features selected in the sidebar) would sell for "
        "a few blocks over, closer to the coast, or across a school district line. "
        "**Drag the orange walker**, **click any street**, or click the map and use your **arrow keys**."
    )
    s1, s2, s3 = st.columns([1.3, 1.1, 1.6])
    radius_mi = s1.slider("Map coverage radius (miles)", 1.0, 7.0, 2.5, 0.5, format="%.1f")
    radius_km = min(MAX_RADIUS_KM, radius_mi * KM_PER_MILE)
    detail_choice = s2.selectbox("Map smoothness", ["Balanced (Recommended)", "Fast", "Extra Detailed"], index=0)
    res = {"Fast": 22, "Balanced (Recommended)": 34, "Extra Detailed": 45}[detail_choice]
    s3.caption(
        f"Centered around **{active_city}** (ZIP {active_zip}). "
        f"Blue shading = more affordable streets; orange/red shading = pricier streets for your home."
    )
    with st.spinner("Mapping neighborhood prices for your home…"):
        surf = price_surface(round(lat, 4), round(lon, 4), float(radius_km), int(res),
                             SPEC.model_dump_json(), int(round(price)))
    vals = [v for v in surf["price"] if v is not None]
    if vals:
        st.markdown(
            f"""
<div class="scout-kpi-row">
<div class="scout-kpi">
<div class="k">Most Affordable Spot in View</div>
<div class="v" style="color:#0F766E">{fmt_money(min(vals))}</div>
</div>
<div class="scout-kpi">
<div class="k">Typical Spot in View</div>
<div class="v">{fmt_money(float(np.median(vals)))}</div>
</div>
<div class="scout-kpi">
<div class="k">Priciest Spot in View</div>
<div class="v" style="color:#C24124">{fmt_money(max(vals))}</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
    scout_rendered = (
        SCOUT_HTML.replace("__DATA__", json.dumps(surf))
        .replace("__HEIGHT__", "600")
        .replace("__TILE_URL__", carto_tile_url())
    )
    st.iframe(scout_rendered, height=615)
    st.caption(
        "Colored dots on the map are real homes that sold between January and June 2025—hover over any dot "
        "to see what it sold for. Unshaded areas (ocean, parks, or mountains) have no homes to price."
    )

# ----------------------------------------------------------------------------- Tab 3: What-If
elif selected_tab == "Home Upgrades & What-If":
    st.markdown(
        "## :material/build: Home Upgrades & What-If Calculator\n"
        f"See how changing features or living space for **this home in {active_city}** typically shifts its estimated sale price."
    )
    base = SPEC.model_dump()
    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("Add a swimming pool", {"PoolPrivateYN": 1}) if not SPEC.PoolPrivateYN else ("Remove swimming pool", {"PoolPrivateYN": 0}),
        ("Add a scenic view", {"ViewYN": 1}) if not SPEC.ViewYN else ("Remove scenic view", {"ViewYN": 0}),
        ("Expand living space (+300 sq ft)", {"LivingArea": min(12000.0, SPEC.LivingArea + 300)}),
    ]
    if SPEC.BathroomsTotalInteger < 10:
        scenarios.append(("Add 1 more bathroom", {"BathroomsTotalInteger": SPEC.BathroomsTotalInteger + 1}))
    else:
        scenarios.append(("1 fewer bathroom", {"BathroomsTotalInteger": 9}))
    if SPEC.BedroomsTotal < 10:
        scenarios.append(("Add 1 more bedroom", {"BedroomsTotal": SPEC.BedroomsTotal + 1}))
    else:
        scenarios.append(("1 fewer bedroom", {"BedroomsTotal": 9}))
    if SPEC.GarageSpaces < 6:
        scenarios.append(("Add 1 garage parking space", {"GarageSpaces": SPEC.GarageSpaces + 1}))
    else:
        scenarios.append(("1 fewer garage space", {"GarageSpaces": 5}))
    if SPEC.Stories == 1:
        scenarios.append(("Make it a 2-story home", {"Stories": 2}))
    elif SPEC.Stories == 2:
        scenarios.append(("Make it a 3-story home", {"Stories": 3}))
    else:
        scenarios.append(("Make it a 2-story home", {"Stories": 2}))
    if SPEC.YearBuilt < 2016:
        scenarios.append(("20 years newer construction", {"YearBuilt": min(2026, SPEC.YearBuilt + 20)}))
    else:
        scenarios.append(("20 years older home", {"YearBuilt": max(1880, SPEC.YearBuilt - 20)}))
    if SPEC.AssociationFee <= 1700:
        scenarios.append(("Add a $300/month HOA fee", {"AssociationFee": SPEC.AssociationFee + 300}))
    else:
        scenarios.append(("Remove $300/month HOA fee", {"AssociationFee": max(0.0, SPEC.AssociationFee - 300)}))

    rows = [PropertySpec(**{**base, **chg}) for _, chg in scenarios]
    batch = pd.concat([make_rows(s, loc_df) for s in rows], ignore_index=True)
    scen_prices, _ = predict_price(build_features(batch, BUNDLE, LK), BUNDLE)
    deltas = scen_prices - price
    order = np.argsort(deltas)
    fig = go.Figure(go.Bar(
        x=deltas[order], y=[scenarios[i][0] for i in order], orientation="h",
        marker_color=["#183140" if d >= 0 else "#C24124" for d in deltas[order]],
        text=[("+" if d >= 0 else "−") + fmt_money(abs(d)) for d in deltas[order]],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    style_plotly(fig, height=390, xaxis_title="Estimated change in home value ($)")
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(
        "These numbers reflect what buyers in this area typically pay for homes with each feature, "
        "not the construction cost of remodeling."
    )

    st.markdown("## :material/square_foot: How Home Size Affects Value in This Neighborhood")
    sizes = np.linspace(max(400, SPEC.LivingArea * 0.5), min(12000, SPEC.LivingArea * 2.0), 25)
    size_batch = pd.concat([make_rows(PropertySpec(**{**base, "LivingArea": float(sz)}), loc_df)
                            for sz in sizes], ignore_index=True)
    size_prices, _ = predict_price(build_features(size_batch, BUNDLE, LK), BUNDLE)
    fig2 = go.Figure(go.Scatter(
        x=sizes, y=size_prices, mode="lines+markers",
        line=dict(color="#183140", width=2.5),
        marker=dict(size=6, color="#183140", line=dict(width=1.5, color="#FFFFFF")),
        hovertemplate="%{x:,.0f} sq ft → $%{y:,.0f}<extra></extra>",
    ))
    fig2.add_vline(
        x=SPEC.LivingArea, line_dash="dash", line_color="#C24124", line_width=2,
        annotation_text="Your home's size", annotation_font_color="#C24124",
    )
    style_plotly(fig2, height=330, xaxis_title="Indoor living area (sq ft)", yaxis_title="Estimated value ($)")
    fig2.update_yaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

# ----------------------------------------------------------------------------- Tab 4: How It Works
else:
    st.markdown(f"""
## :material/info: How This Home Value Explorer Works

1. **You describe the home:** Pick a quick preset in the sidebar (like *Typical Family*) or enter the indoor square footage, bedrooms, bathrooms, and yard size. Add optional extras like a pool, view, or garage for a sharper estimate.
2. **We look at the exact neighborhood:** When you pick a city, enter a ZIP code, or click a street on the map, the app checks the local **ZIP code**, **city**, **school district**, distance to major job centers, and **real nearby homes** that sold between January and June 2025.
3. **We compare against 62,000+ real California sales:** Our valuation engine combines those home features and neighborhood patterns to estimate what buyers would pay, along with a realistic **Typical Selling Range**.

---

## :material/lightbulb: Good to Know When Pricing a Real Home
* **Interior condition matters:** Two identical houses on the same street can sell 10%–15% apart if one has a newly remodeled kitchen and the other needs major repairs. Use the lower end of the **Typical Selling Range** for homes needing work and the upper end for top-dollar finishes.
* **No listing-price shortcuts:** Unlike sites that lean on a home's active asking price, this tool estimates value purely from physical features and location—so it works on **any** home, whether or not it is currently for sale.
* **Not a formal appraisal:** Estimates reflect historical January–June 2025 California single-family sales and are for exploration, not formal appraisals or financial advice.
""")

    with st.expander(":material/science: Technical & Data Science Details (For Instructors & Analysts)", expanded=False):
        st.markdown(f"""
* **Model Architecture (Week 7 Champion Super-Ensemble):** Validation-weighted blend of 5 gradient-boosted decision tree models across 53 engineered features (Log-scale XGBoost 45.5%, Log-scale LightGBM 47.0%, Log-scale CatBoost 7.5%, plus Dollar-scale LightGBM & XGBoost), using Duan smearing correction.
* **Training & Evaluation Split:** Trained chronologically on {len(SALES[SALES['CloseDate'] < '2025-06-01']):,} CRMLS single-family residential sales (Jan–May 2025) and evaluated out-of-time on {hm['n']:,} June 2025 sales:
  * **Out-of-Time Test R²:** {hm['r2']:.4f}
  * **Median Absolute Percentage Error (MdAPE):** {hm['mdape']:.2f}%
  * **Mean Absolute Error (MAE):** {fmt_money(hm['mae'])}
  * **Within ±10% of Sale Price (PPE10):** {hm['ppe10']:.1f}%
* **Empirical Ranges:** The Typical Selling Range corresponds to the 25th–75th percentiles (50% interval) and the Wider Market Range corresponds to the 10th–90th percentiles (80% interval) of out-of-time actual-to-predicted ratios within each predicted price bracket.
""")
        st.markdown("**Individual Model Predictions for Your Current Home Input:**")
        weights = np.asarray(BUNDLE["ensemble_weights"])
        fig_tech = go.Figure(go.Bar(
            x=comps, y=[f"{lbl} (weight {w:.0%})" for lbl, w in zip(MODEL_LABELS, weights)], orientation="h",
            marker_color=["#183140" if w > 0.01 else "#CBD5E1" for w in weights],
            text=[fmt_money(c) for c in comps], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{text}<extra></extra>",
        ))
        fig_tech.add_vline(
            x=price, line_dash="dash", line_color="#C24124", line_width=2,
            annotation_text="Final Blend", annotation_font_color="#C24124",
            annotation_position="top",
            annotation=dict(yshift=10),
        )
        style_plotly(fig_tech, height=275, xaxis_title="Predicted price ($)")
        x_max = max(float(np.max(comps)), float(price)) * 1.18
        fig_tech.update_layout(margin=dict(t=36))
        fig_tech.update_xaxes(tickprefix="$", tickformat=",.0f", range=[0, x_max])
        st.plotly_chart(fig_tech, width="stretch", config={"displayModeBar": False})
