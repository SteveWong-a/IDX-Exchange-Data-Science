"""Week 9 deliverable - California Home Value Explorer (Streamlit).

Run:  streamlit run app.py

A consumer-friendly California home price estimator & neighborhood explorer powered by the
Week 7 champion Super-Ensemble (model_artifacts/week7_champion_bundle.joblib) and precomputed
lookup assets (model_artifacts/app_assets.joblib).

Designed for everyday homebuyers, homeowners, and real estate professionals—no statistics or
data-science background required:
  * Pick a quick Home Preset (Starter, Family Home, Spacious 2-Story, Luxury) or customize details.
  * Search by City or ZIP code, or click anywhere on the map to move the home.
  * "Street Scout" map: drag the orange walker across neighborhoods to see in real time what your
    exact home would sell for on different streets and in different school districts.
  * Plain-English price ranges, nearby comparable home sales (in miles), monthly payment estimator,
    and a What-If upgrade calculator, with technical model metrics tucked in an optional expander.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field, ValidationError
from sklearn.neighbors import BallTree
from streamlit_folium import st_folium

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

st.set_page_config(page_title="California Home Value Explorer", page_icon=":material/home:", layout="wide")


# ----------------------------------------------------------------------------- validation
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
    "Typical Family Home (3 bed · 2 bath · 1,800 sq ft)": {
        "LivingArea": 1800, "BedroomsTotal": 3, "BathroomsTotalInteger": 2,
        "LotSizeSquareFeet": 6500, "YearBuilt": 1985, "Stories": 1, "GarageSpaces": 2,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": True, "NewConstructionYN": False, "AssociationFee": 0,
    },
    "Starter / Cozy Home (2 bed · 1 bath · 1,150 sq ft)": {
        "LivingArea": 1150, "BedroomsTotal": 2, "BathroomsTotalInteger": 1,
        "LotSizeSquareFeet": 5000, "YearBuilt": 1965, "Stories": 1, "GarageSpaces": 1,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": False, "NewConstructionYN": False, "AssociationFee": 0,
    },
    "Spacious 2-Story (4 bed · 3 bath · 2,600 sq ft)": {
        "LivingArea": 2600, "BedroomsTotal": 4, "BathroomsTotalInteger": 3,
        "LotSizeSquareFeet": 8000, "YearBuilt": 2002, "Stories": 2, "GarageSpaces": 2,
        "AttachedGarageYN": True, "PoolPrivateYN": False, "ViewYN": False,
        "FireplaceYN": True, "NewConstructionYN": False, "AssociationFee": 120,
    },
    "Luxury Estate (5 bed · 5 bath · 4,200 sq ft + pool & view)": {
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
    districts.sindex  # build spatial index once
    sales: pd.DataFrame = assets["sales"]
    tree = BallTree(np.radians(sales[["Latitude", "Longitude"]].to_numpy()), metric="haversine")
    return {"bundle": bundle, "assets": assets, "districts": districts, "sales": sales, "tree": tree}


R = load_resources()
BUNDLE, ASSETS, SALES, TREE = R["bundle"], R["assets"], R["sales"], R["tree"]
LK = ASSETS["lookups"]


def _get_secret(key: str, default: str = "") -> str:
    """Safely read a Streamlit secret when secrets.toml is absent (e.g. cloud deploy)."""
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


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
<!DOCTYPE html><html><head>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{margin:0;height:100%;font-family:-apple-system,Segoe UI,Roboto,sans-serif}
 #map{height:__HEIGHT__px;border-radius:12px}
 .panel{position:absolute;top:12px;right:12px;z-index:999;background:rgba(255,255,255,.97);
  padding:14px 16px;border-radius:12px;box-shadow:0 4px 18px rgba(0,0,0,.18);min-width:265px;max-width:310px}
 .panel h3{margin:0 0 4px;font-size:13px;color:#555;font-weight:600}
 .panel .price{font-size:30px;font-weight:800;color:#0b5394;margin-bottom:2px}
 .panel .diff{font-size:12.5px;font-weight:600;margin-bottom:6px}
 .panel .sub{font-size:12.5px;color:#333;line-height:1.5}
 .legend{position:absolute;bottom:22px;left:12px;z-index:999;background:rgba(255,255,255,.95);
  padding:9px 12px;border-radius:10px;font-size:11.5px;box-shadow:0 2px 10px rgba(0,0,0,.15)}
 .bar{height:10px;width:210px;border-radius:5px;margin:5px 0;
  background:linear-gradient(90deg,#2c7bb6,#abd9e9,#ffffbf,#fdae61,#d7191c)}
 .scout-icon{filter:drop-shadow(0 3px 3px rgba(0,0,0,.45));cursor:grab}
 .hint{position:absolute;top:12px;left:56px;z-index:999;background:#0b5394;color:#fff;
  padding:7px 12px;border-radius:8px;font-size:12.5px;font-weight:500;box-shadow:0 2px 8px rgba(0,0,0,.2)}
</style></head><body>
<div id="map"></div>
<div class="hint"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-2px;margin-right:5px"><polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/><polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/></svg>Drag the orange person onto any street — or click anywhere on the map</div>
<div class="panel"><h3>What your home would sell for here</h3>
 <div class="price" id="pp">—</div>
 <div class="diff" id="pd"></div>
 <div class="sub" id="ps">Drag the orange person…</div></div>
<div class="legend"><b>Neighborhood price color guide (Blue = Lower · Red = Higher)</b><div class="bar"></div>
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

const pinSvg = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#0b5394" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-1.5px;margin-right:4px"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>';
const schoolSvg = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#0b5394" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-1.5px;margin-right:4px"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>';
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
D.sales.forEach(s=>{ L.circleMarker([s[0],s[1]],{radius:3.5,weight:1,color:'#222',fillColor:color(s[2]),fillOpacity:.9})
  .bindTooltip(`<b>Actual Sale: ${fmt(s[2])}</b> (${s[6]})<br>${s[3].toLocaleString()} sq ft · ${s[4]} bed / ${s[5]} bath<br>${s[7]}`)
  .addTo(salesLayer); });
salesLayer.addTo(map);
L.control.layers(null,{"Neighborhood price shading":heat,"Actual home sales (dots)":salesLayer},{collapsed:false,position:'bottomright'}).addTo(map);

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

const scoutSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="34" height="50" viewBox="0 0 34 50">
 <ellipse cx="17" cy="47" rx="9" ry="2.5" fill="rgba(0,0,0,.25)"/>
 <circle cx="17" cy="8" r="6.5" fill="#ff8a00" stroke="#7a3b00" stroke-width="1.5"/>
 <path d="M8 18 Q17 13 26 18 L24 31 L20 31 L19.5 45 L14.5 45 L14 31 L10 31 Z" fill="#ff8a00" stroke="#7a3b00" stroke-width="1.5" stroke-linejoin="round"/>
 <path d="M8 18 L4 27 M26 18 L30 27" stroke="#7a3b00" stroke-width="3" stroke-linecap="round"/></svg>`;
const icon = L.divIcon({html:scoutSvg, className:'scout-icon', iconSize:[34,50], iconAnchor:[17,47]});
const scout = L.marker(D.center,{draggable:true, icon, autoPan:true}).addTo(map);
scout.bindTooltip("",{direction:'top', offset:[0,-46], permanent:true, className:''});

function update(final){
  const ll = scout.getLatLng(), r = readout(ll.lat, ll.lng);
  document.getElementById('pp').textContent = r.v==null ? "No estimate" : "≈ "+fmt(r.v);
  const diffEl = document.getElementById('pd');
  if(r.v!=null && basePrice>0){
    const d = r.v - basePrice, pct = Math.round((d/basePrice)*100);
    if(Math.abs(pct) < 1){
      diffEl.style.color = '#555';
      diffEl.textContent = "Same as your pinned home location";
    } else if(d > 0){
      diffEl.style.color = '#b45309';
      diffEl.textContent = `+${fmt(Math.abs(d))} (+${pct}%) vs. your pinned spot`;
    } else {
      diffEl.style.color = '#15803d';
      diffEl.textContent = `-${fmt(Math.abs(d))} (${pct}%) vs. your pinned spot`;
    }
  } else {
    diffEl.textContent = "";
  }
  const where = r.m ? `${pinSvg}<b>${r.m[1]}</b> · ZIP ${r.m[0]}<br>${schoolSvg}${r.m[2]}` : "";
  document.getElementById('ps').innerHTML = (r.v==null ? `<i>${r.why}</i><br>` : "") + where;
  scout.setTooltipContent(`<b>${r.v==null?"No estimate":fmt(r.v)}</b>`);
  if(final && r.v!=null){
    const ns = nearestSales(ll.lat, ll.lng, 3).map(s=>`• <b>${fmt(s[2])}</b> — ${s[3].toLocaleString()} sq ft, ${s[4]} bed / ${s[5]} bath`).join('<br>');
    scout.bindPopup(`<b>Estimated value here: ${fmt(r.v)}</b><br>${where}<hr style="margin:5px 0"><b>Closest actual sales:</b><br>${ns}`).openPopup();
  }
}
scout.on('drag', ()=>update(false));
scout.on('dragstart', ()=>scout.closePopup());
scout.on('dragend', ()=>update(true));
map.on('click', e=>{ scout.setLatLng(e.latlng); update(true); });
update(false);
</script></body></html>
"""


# ----------------------------------------------------------------------------- state
if "lat" not in st.session_state:
    irvine = SALES[SALES["City"] == "Irvine"]
    base = irvine if len(irvine) else SALES
    st.session_state.lat = float(base["Latitude"].median())
    st.session_state.lon = float(base["Longitude"].median())

for k, v in HOME_PRESETS["Typical Family Home (3 bed · 2 bath · 1,800 sq ft)"].items():
    st.session_state.setdefault(f"in_{k}", v)


def apply_preset() -> None:
    choice = st.session_state.get("preset_choice")
    if choice in HOME_PRESETS:
        for k, v in HOME_PRESETS[choice].items():
            st.session_state[f"in_{k}"] = v


def set_location(lat: float, lon: float) -> None:
    try:
        loc = LatLon(lat=lat, lon=lon)
    except ValidationError:
        st.toast("That spot is outside California coverage.", icon=":material/warning:")
        return
    st.session_state.lat, st.session_state.lon = loc.lat, loc.lon


# ----------------------------------------------------------------------------- sidebar inputs
st.sidebar.title(":material/home: Describe the Home")
st.sidebar.selectbox(
    "Quick start preset",
    options=list(HOME_PRESETS.keys()),
    key="preset_choice",
    on_change=apply_preset,
    help="Pick a common California home style to fill in typical numbers automatically, or adjust any field below.",
)

st.sidebar.caption(":material/straighten: **1. Basic Home Size (Required)**")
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
st.sidebar.caption(f":material/lightbulb: Your lot is **{lot_description(lot)}**")

with st.sidebar.expander(":material/tune: 2. Extra Features (Pool, View, Age, Garage…)", expanded=False):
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
st.sidebar.caption(":material/location_on: **3. Choose a California Neighborhood**")
city_counts = SALES["City"].value_counts()
city_opts = ["— Pick a city —"] + city_counts[city_counts >= 20].index.sort_values().tolist()
city_pick = st.sidebar.selectbox("Search by City", city_opts, index=0)
zip_pick = st.sidebar.text_input("…or enter a 5-digit ZIP code", max_chars=5, placeholder="e.g. 90210 or 92618")
if st.sidebar.button("Move to this area", icon=":material/location_on:", width="stretch"):
    sel = pd.DataFrame()
    if zip_pick.strip().isdigit():
        sel = SALES[SALES["PostalCode"].astype(str).str[:5] == zip_pick.strip()]
    elif city_pick != "— Pick a city —":
        sel = SALES[SALES["City"] == city_pick]
    if len(sel):
        set_location(float(sel["Latitude"].median()), float(sel["Longitude"].median()))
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

hm = ASSETS["holdout_metrics"]
st.sidebar.divider()
st.sidebar.caption("Based on 62,000+ real California single-family home sales (Jan–Jun 2025).")

# ----------------------------------------------------------------------------- valuation core
lat, lon = st.session_state.lat, st.session_state.lon
loc_df = resolve_locations(np.array([lat]), np.array([lon]))
pred_arr, comp_arr = value(SPEC, loc_df)
price, comps = float(pred_arr[0]), comp_arr[0]
band = interval_for(price)
loc = loc_df.iloc[0]
near_1km = sales_within(lat, lon, 1.0)
near_km = float(loc["nearest_sale_km"])
near_mi = near_km * MILES_PER_KM

if near_km > 5:
    rel_label, rel_note = "Rough Estimate", "Very few recent home sales near this spot."
elif len(near_1km) >= 15 and band["mdape"] < 7:
    rel_label, rel_note = "High Confidence", "Lots of similar homes recently sold right in this neighborhood."
elif len(near_1km) >= 5 and band["mdape"] < 10:
    rel_label, rel_note = "Good Confidence", "Solid number of nearby home sales to compare against."
else:
    rel_label, rel_note = "Moderate Confidence", "Unique or higher-end area where individual home prices vary more."

st.title(":material/home: California Home Value Explorer")
st.markdown(
    "Find out what a home would sell for anywhere in California. **Adjust the home details on the left**, "
    "**click the map to pick a neighborhood**, or use **Street Scout** to drag a walker from street to street."
)

tab_val, tab_scout, tab_whatif, tab_about = st.tabs([
    ":material/payments: Home Price Estimate",
    ":material/directions_walk: Street Scout (Drag on Map)",
    ":material/build: Home Upgrades & What-If",
    ":material/info: How It Works",
])

with tab_val:
    left, right = st.columns([1.05, 1])
    with left:
        typical_lo, typical_hi = price * band["q25"], price * band["q75"]
        wide_lo, wide_hi = price * band["q10"], price * band["q90"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Market Value", fmt_money(price))
        m2.metric("Price per Sq Ft", f"${price / SPEC.LivingArea:,.0f} / sq ft")
        m3.metric("Estimate Reliability", rel_label, help=rel_note)

        st.info(
            f"**Typical Selling Range:** **{fmt_money(typical_lo)} – {fmt_money(typical_hi)}**  \n"
            f"Most similar homes in this price bracket sell within this middle range. "
            f"Depending on interior condition or remodel quality, prices can stretch from "
            f"**{fmt_money(wide_lo)}** (fixer-upper) to **{fmt_money(wide_hi)}** (top-dollar finishes).  \n"
            f"*{rel_note}*"
        )

        district = loc["DistrictNa"] if isinstance(loc["DistrictNa"], str) else "Local School District"
        st.markdown(
            f"#### :material/location_on: Neighborhood Snapshot\n"
            f"* **Location:** **{loc['City']}**, ZIP `{str(loc['PostalCode'])[:5]}` ({loc['CountyOrParish']} County)\n"
            f"* **School District:** {district}\n"
            f"* **Nearby Market Activity:** **{len(near_1km)} homes** sold within 0.6 miles "
            f"(closest sale is {near_mi:.2f} miles away)"
        )

        notes: list[str] = []
        if SPEC.LotSizeSquareFeet / SPEC.LivingArea > ASSETS["lot_living_p99"]:
            notes.append("**Extra-large lot for this house size:** When the land parcel is much bigger than the "
                         "house, buyers often pay primarily for the land or redevelopment potential.")
        if price > 2_000_000:
            notes.append("**Luxury home range ($2M+):** Custom architecture, designer kitchens, and landscaping "
                         "can swing luxury sale prices more than standard neighborhood averages.")
        if SPEC.ViewYN:
            notes.append("**Scenic view checked:** A partial hillside view and a panoramic oceanfront view carry "
                         "very different premiums—use the upper end of the range for unobstructed views.")
        if near_km > 2:
            notes.append("**Rural or low-turnover area:** Because fewer homes sold right next door, this estimate "
                         "draws from the nearest surrounding community.")
        for n_txt in notes:
            st.warning(n_txt, icon=":material/lightbulb:")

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
                f"• Principal & interest: `${pi_m:,.0f}/mo` · Property tax & insurance (~1.45%/yr): `${tax_ins_m:,.0f}/mo` "
                f"· HOA fee: `${SPEC.AssociationFee:,.0f}/mo`"
            )

    with right:
        st.markdown("#### :material/map: Pin Your Home's Location")
        st.caption("Click anywhere on the map to move your home there. Blue dots are real homes that sold recently.")
        carto_key = _get_secret("CARTO_API_KEY", "")
        if carto_key:
            fmap = folium.Map(location=[lat, lon], zoom_start=14, tiles=None)
            folium.TileLayer(
                tiles=f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={carto_key}",
                attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
                name="CartoDB Voyager",
                max_zoom=19,
            ).add_to(fmap)
        else:
            fmap = folium.Map(location=[lat, lon], zoom_start=14, tiles="OpenStreetMap")
        folium.Marker([lat, lon], tooltip=f"Your pinned home · {fmt_money(price)}",
                      icon=folium.Icon(color="red", icon="home", prefix="fa")).add_to(fmap)
        for r in sales_within(lat, lon, 1.5).head(250).itertuples():
            folium.CircleMarker([r.Latitude, r.Longitude], radius=3.5, color="#0b5394", fill=True,
                                fill_opacity=0.7, weight=1,
                                tooltip=f"Sold for {fmt_money(r.ClosePrice)} · {int(r.LivingArea):,} sq ft · "
                                        f"{int(r.BedroomsTotal)} bed / {int(r.BathroomsTotalInteger)} bath").add_to(fmap)
        out = st_folium(fmap, height=430, use_container_width=True, returned_objects=["last_clicked"],
                        key="val_map")
        click = (out or {}).get("last_clicked")
        if click and (abs(click["lat"] - lat) > 1e-6 or abs(click["lng"] - lon) > 1e-6):
            set_location(click["lat"], click["lng"])
            st.rerun()

    st.divider()
    st.subheader(":material/holiday_village: Similar Homes That Recently Sold Nearby")
    comps_df = sales_within(lat, lon, 3.0)
    comps_df = comps_df[(comps_df["LivingArea"].between(SPEC.LivingArea * 0.7, SPEC.LivingArea * 1.3)) &
                        ((comps_df["BedroomsTotal"] - SPEC.BedroomsTotal).abs() <= 1)].head(10)
    if len(comps_df):
        comp_med_price = float(comps_df["ClosePrice"].median())
        comp_ppsf = float((comps_df["ClosePrice"] / comps_df["LivingArea"]).median())
        st.caption(
            f"Showing the closest recent sales within ~2 miles with a similar size and bedroom count. "
            f"These nearby homes sold for a middle price of **{fmt_money(comp_med_price)}** "
            f"(**${comp_ppsf:,.0f}/sq ft**), compared to **{fmt_money(price)}** (**${price / SPEC.LivingArea:,.0f}/sq ft**) for your home."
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
        st.info("No similar-sized home sales were recorded within 2 miles of this spot.")

    report = pd.DataFrame([{
        **SPEC.model_dump(), "Latitude": lat, "Longitude": lon, "City": loc["City"],
        "ZIP": loc["PostalCode"], "SchoolDistrict": district, "EstimatedValue": round(price),
        "TypicalRange_Low": round(typical_lo), "TypicalRange_High": round(typical_hi),
        "WideRange_Low": round(wide_lo), "WideRange_High": round(wide_hi),
        "Reliability": rel_label, "GeneratedAt": datetime.now().isoformat(timespec="seconds"),
    }])
    st.download_button("Save This Estimate (CSV)", report.to_csv(index=False), "home_valuation.csv", "text/csv",
                       icon=":material/download:")

with tab_scout:
    st.markdown(
        "### :material/directions_walk: Street Scout: Drag the Walker Across the Neighborhood\n"
        "Curious how much **your exact house** (with the rooms and features you entered on the left) would cost "
        "a few blocks over, closer to the beach, or across a school district line?  \n"
        "**Drag the orange person** anywhere on the map below—or **click any street**—to see the live price estimate "
        "and how it compares to your pinned location."
    )
    s1, s2, s3 = st.columns([1.1, 1.1, 1.8])
    radius_mi = s1.slider("Map coverage radius (miles)", 1.0, 7.0, 2.5, 0.5)
    radius_km = min(MAX_RADIUS_KM, radius_mi * KM_PER_MILE)
    detail_choice = s2.selectbox("Map smoothness", ["Balanced (Recommended)", "Fast", "Extra Detailed"], index=0)
    res = {"Fast": 22, "Balanced (Recommended)": 34, "Extra Detailed": 45}[detail_choice]
    s3.caption(
        f"Centered around **{loc['City']}** (ZIP `{str(loc['PostalCode'])[:5]}`). "
        f"Blue shading = more affordable streets; orange/red shading = pricier streets for your home."
    )
    with st.spinner("Mapping neighborhood prices for your home…"):
        surf = price_surface(round(lat, 4), round(lon, 4), float(radius_km), int(res),
                             SPEC.model_dump_json(), int(round(price)))
    vals = [v for v in surf["price"] if v is not None]
    if vals:
        a, b, c = st.columns(3)
        a.metric("Most Affordable Spot in View", fmt_money(min(vals)))
        b.metric("Typical Spot in View", fmt_money(float(np.median(vals))))
        c.metric("Priciest Spot in View", fmt_money(max(vals)))
    carto_key = _get_secret("CARTO_API_KEY", "")
    tile_url = (
        f"https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png?key={carto_key}"
        if carto_key
        else "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png"
    )
    scout_rendered = (
        SCOUT_HTML.replace("__DATA__", json.dumps(surf))
        .replace("__HEIGHT__", "600")
        .replace("__TILE_URL__", tile_url)
    )
    st.iframe(scout_rendered, height=615)
    st.caption(
        "Tip: Colored dots on the map are real homes that sold between January and June 2025—hover over any dot "
        "to see what it sold for. Unshaded areas (ocean, parks, or mountains) have no homes to price."
    )

with tab_whatif:
    st.markdown(
        "### :material/build: Home Upgrades & What-If Calculator\n"
        "See how adding features or changing the size of **this home in this neighborhood** typically changes its estimated sale price."
    )
    base = SPEC.model_dump()
    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("Add a swimming pool", {"PoolPrivateYN": 1}),
        ("Add a scenic view", {"ViewYN": 1}),
        ("Add 1 more bathroom", {"BathroomsTotalInteger": min(10, SPEC.BathroomsTotalInteger + 1)}),
        ("Add 1 more bedroom", {"BedroomsTotal": min(10, SPEC.BedroomsTotal + 1)}),
        ("Expand living space (+300 sq ft)", {"LivingArea": SPEC.LivingArea + 300}),
        ("Add 1 garage parking space", {"GarageSpaces": min(6, SPEC.GarageSpaces + 1)}),
        ("Make it a 2-story home", {"Stories": min(3, SPEC.Stories + 1)}),
        ("20 years newer construction", {"YearBuilt": min(2026, SPEC.YearBuilt + 20)}),
        ("Add a $300/month HOA fee", {"AssociationFee": min(2000, SPEC.AssociationFee + 300)}),
    ]
    rows = [PropertySpec(**{**base, **chg}) for _, chg in scenarios]
    batch = pd.concat([make_rows(s, loc_df) for s in rows], ignore_index=True)
    scen_prices, _ = predict_price(build_features(batch, BUNDLE, LK), BUNDLE)
    deltas = scen_prices - price
    order = np.argsort(deltas)
    fig = go.Figure(go.Bar(
        x=deltas[order], y=[scenarios[i][0] for i in order], orientation="h",
        marker_color=["#2ca02c" if d >= 0 else "#d62728" for d in deltas[order]],
        text=[("+" if d >= 0 else "−") + fmt_money(abs(d)) for d in deltas[order]], textposition="auto"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Estimated change in home value ($)")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Note: These numbers show what buyers in this area typically pay for homes with each feature, "
        "not the construction cost of remodeling."
    )

    st.subheader(":material/square_foot: How Home Size Affects Value in This Neighborhood")
    sizes = np.linspace(max(400, SPEC.LivingArea * 0.5), min(12000, SPEC.LivingArea * 2.0), 25)
    size_batch = pd.concat([make_rows(PropertySpec(**{**base, "LivingArea": float(sz)}), loc_df)
                            for sz in sizes], ignore_index=True)
    size_prices, _ = predict_price(build_features(size_batch, BUNDLE, LK), BUNDLE)
    fig2 = go.Figure(go.Scatter(x=sizes, y=size_prices, mode="lines+markers", line=dict(color="#0b5394")))
    fig2.add_vline(x=SPEC.LivingArea, line_dash="dash", line_color="red", annotation_text="Your home's size")
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Indoor living area (sq ft)", yaxis_title="Estimated value ($)")
    st.plotly_chart(fig2, width="stretch")

with tab_about:
    st.markdown(f"""
### :material/info: How This Home Value Explorer Works (In Plain English)

1. **You describe the home:** Pick a quick preset on the left (like a *Typical Family Home*) or type in the indoor square footage, bedrooms, bathrooms, and yard size. You can also check optional extras like a pool, view, or garage.
2. **We look at the exact neighborhood:** When you pick a city, enter a ZIP code, or click a street on the map, the app checks the local **ZIP code**, **city**, **school district**, distance to major job centers, and **real nearby homes** that sold between January and June 2025.
3. **We compare against 62,000+ real California sales:** Our valuation engine combines those home features and neighborhood patterns to estimate what buyers would pay, along with a realistic **Typical Selling Range**.

---

### :material/lightbulb: Good to Know When Pricing a Real Home
* **Interior condition matters:** Two identical houses on the same street can sell for 10%–15% apart if one has a brand-new designer kitchen and the other needs a new roof. Use the lower end of the **Typical Selling Range** for homes needing work and the upper end for newly remodeled homes.
* **No listing-price shortcuts:** Unlike sites that simply copy a home's active asking price, this tool estimates value purely from the home's physical features and location—so it works on **any** home, whether or not it is currently for sale.
""")

    with st.expander(":material/science: Technical & Data Science Details (For Instructors & Analysts)", expanded=False):
        st.markdown(f"""
* **Model Architecture (Week 7 Champion Super-Ensemble):** Validation-weighted blend of 5 gradient-boosted decision tree models across 53 engineered features (Log-scale XGBoost `45.5%`, Log-scale LightGBM `47.0%`, Log-scale CatBoost `7.5%`, plus Dollar-scale LightGBM & XGBoost), using Duan smearing correction.
* **Training & Evaluation Split:** Trained chronologically on `{len(SALES[SALES['CloseDate'] < '2025-06-01']):,}` CRMLS single-family residential sales (Jan–May 2025) and evaluated out-of-time on `{hm['n']:,}` June 2025 sales:
  * **Out-of-Time Test $R^2$:** `{hm['r2']:.4f}`
  * **Median Absolute Percentage Error (MdAPE):** `{hm['mdape']:.2f}%`
  * **Mean Absolute Error (MAE):** `{fmt_money(hm['mae'])}`
  * **Within ±10% of Sale Price (PPE10):** `{hm['ppe10']:.1f}%`
* **Empirical Ranges:** The Typical Selling Range corresponds to the 25th–75th percentiles (50% interval) and the Wider Market Range corresponds to the 10th–90th percentiles (80% interval) of out-of-time actual-to-predicted ratios within each predicted price bracket.
""")
        st.markdown("**Individual Model Predictions for Your Current Home Input:**")
        weights = np.asarray(BUNDLE["ensemble_weights"])
        fig_tech = go.Figure(go.Bar(
            x=comps, y=[f"{lbl} (weight {w:.0%})" for lbl, w in zip(MODEL_LABELS, weights)], orientation="h",
            marker_color=["#0b5394" if w > 0.01 else "#b7c9dc" for w in weights],
            text=[fmt_money(c) for c in comps], textposition="auto"))
        fig_tech.add_vline(x=price, line_dash="dash", line_color="red", annotation_text="Final Blend")
        fig_tech.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted price ($)")
        st.plotly_chart(fig_tech, width="stretch")
