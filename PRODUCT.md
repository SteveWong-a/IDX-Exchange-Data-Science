# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary:** Everyday California homebuyers and homeowners who want to understand what a single-family home would sell for in a given neighborhood, compare nearby streets or school districts, and see how property features affect value—without needing a statistics or data-science background.
- **Secondary:** Course instructors and data-science analysts reviewing the underlying AVM methodology, holdout performance, and individual ensemble model predictions.

## Product Purpose

**California Home Value Explorer** makes a machine-learning home valuation model approachable and actionable for non-technical users. It lets people describe a home (from quick presets or custom specs), pinpoint a California neighborhood by city, ZIP, or map click, explore street-by-street price shifts across school districts, compare against real nearby sales, and test what-if upgrades.

Success means an everyday user can quickly get a trustworthy, plain-English valuation range and neighborhood context—understanding both the estimate and its real-world limits—while technical reviewers can inspect model rigor on demand.

## Positioning

Unlike consumer sites that lean on active asking prices or opaque single-number estimates, California Home Value Explorer estimates value purely from physical home attributes, location, school district boundaries, and historical CRMLS comparable sales—so it works for any home whether or not it is listed for sale. It pairs that with interactive street-level exploration ("Street Scout") and transparent typical/wider selling ranges in plain English.

## Operating Context

- Delivered as a Streamlit web application (`app.py`, launched via `streamlit run app.py`) backed by shared feature engineering (`avm_pipeline.py`) and precomputed local artifacts (`model_artifacts/`).
- Current primary workflows in `app.py`:
  1. **Home Price Estimate:** Preset or custom home inputs, estimated market value, price per sq ft, reliability indicator, Typical (25th–75th pct) and Wider (10th–90th pct) selling ranges, neighborhood & school district snapshot, contextual caveats, optional monthly payment calculator, interactive Folium location picker, nearby comparable sales table, and CSV export.
  2. **Street Scout:** Interactive Leaflet neighborhood price heatmap and draggable walker showing real-time value shifts and nearest actual sales as the user moves the exact same home across streets and school districts.
  3. **Home Upgrades & What-If:** Feature-addition value deltas and living-area vs. value sensitivity curve for the selected neighborhood.
  4. **How It Works:** Plain-English explanation upfront, with model architecture, holdout metrics, and per-model ensemble predictions tucked inside a collapsible technical expander.

## Capabilities and Constraints

- **Framework boundary:** Stays inside the existing Streamlit web application (`app.py`); future improvements refine and expand within Streamlit rather than migrating to a separate frontend stack.
- **Framing hierarchy:** Plain-English consumer framing always leads; statistical jargon, model weights, and evaluation metrics stay tucked in secondary/collapsible views.
- **Modeling cohort:** Restricted to California `Residential` / `SingleFamilyResidence` sales from CRMLS (current artifacts trained on Jan–May 2025 and evaluated out-of-time on June 2025).
- **Input & compute guardrails:** User inputs are validated server-side via Pydantic (`PropertySpec`, `LatLon` bounded to California); Street Scout surface grid resolution is capped (`MAX_GRID = 45`, `MAX_RADIUS_KM = 12.0`).
- **Domain disclaimers:** Outputs are historical-data estimates, not formal appraisals or financial advice; the model cannot observe interior condition, finishes, or remodel quality.
- **Undecided:** Formal brand identity/naming beyond "California Home Value Explorer", deployment hosting details beyond local/Streamlit Cloud, and specific accessibility standards beyond baseline web usability.

## Evidence on Hand

- `cleaned_crmls_sfr_2025.csv` — Prepared 6-month dataset of 62,000+ California single-family residential sales (Jan–Jun 2025).
- `model_artifacts/week7_champion_bundle.joblib` and `model_artifacts/app_assets.joblib` — Trained Week 7 champion Super-Ensemble (5 gradient-boosted models across 53 engineered features) and precomputed lookup/comparable-sales assets.
- `metrics_summary.csv` and `week7_advanced_models_summary.csv` — June 2025 out-of-time holdout results (11,538 sales: R² 0.9028, MdAPE 7.44%, MAE $149,334, RMSE $305,080, PPE10 61.2%, PPE20 85.4%).
- `ca_school_districts_2024_25.zip` — California school district boundary polygons (2024–25).
- **Absences (do not fabricate):** No live MLS listings or post-June-2025 market data (until retrained), no interior condition or photo assessments, no user testimonials or endorsements, and no appraisal certification.

## Product Principles

1. **Plain English first, rigor on demand:** Lead with clear consumer language, realistic selling ranges, and relatable neighborhood context; keep model internals accessible but out of the primary flow.
2. **Show the range, not false precision:** Always pair point estimates with empirical selling ranges and honest caveats when data is sparse, lots are unusually large, or luxury variance is high.
3. **Ground every estimate in real comps and place:** Anchor valuations to nearby actual sales, school districts, and interactive geography so users can verify why a home is priced where it is.
4. **Stay honest about scope:** Never imply appraisal authority, interior-condition awareness, or live market data beyond the trained CRMLS cohort.
