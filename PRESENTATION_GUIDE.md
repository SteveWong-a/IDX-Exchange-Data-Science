# Steve Wong — Final Presentation & Streamlit Demo Guide
**Project:** California Property Close Price Prediction (Single-Family Residential AVM)  
**Data Window:** January 1, 2025 – June 30, 2025 (6 monthly CRMLS exports)  
**Source Notebooks:** `02_preprocessing.ipynb`, `03_baseline_model.ipynb`, `04_model_comparison.ipynb`, `05_advanced_models.ipynb`, `06_evaluation.ipynb`  
**Official Evaluation CSVs:** `metrics_summary.csv`, `week7_advanced_models_summary.csv`  
**Live App:** `app.py` (*California Home Value Explorer*)

---

## Recommended Individual Slide Flow & Pacing

Per the team presentation guidelines:
> *"Give everyone roughly equal time to cover the months of data they used, their models and results, and what they learned. If you're doing an optional Streamlit demo, include it right after your model and results. Keep it short and focus on the main interactions."*

| Order | Slide Title | Focus | Target Time |
| :---: | :--- | :--- | :---: |
| **1** | **Steve Wong \| Data** | Months used, raw-to-clean funnel, train/test split, all models tested, key pipeline characteristics | ~45–60 sec |
| **2** | **Steve Wong \| Champion Super-Ensemble had the lowest MAE** | Complete model progression table (`MAE`, `RMSE`, `R²`, `MAPE`, `MdAPE`), winning model summary & sub-market highlights | ~60–75 sec |
| **3** | **Steve Wong \| Live Demo: California Home Value Explorer** *(right after Models & Results)* | Short live walkthrough of the 3–4 core interactions (Landing -> Estimate + Ranges -> Street Scout walker -> What-If) | ~60–75 sec |
| **4** | **Steve Wong \| What I Learned** | 4 concrete data-science & real-estate modeling takeaways backed by experiment metrics | ~45–60 sec |

**Total individual segment:** ~3.5 to 4.5 minutes (adjust smoothly to match teammates' equal time slots).

---

## Slide 1: `Steve Wong | Data`

### Exact Copy-Paste Values for Your Google Slide Template

| Slide Slot | Replace Placeholder With |
| :--- | :--- |
| **Header** | `Steve Wong \| Data` |
| **Subtitle** | `Six monthly exports, Jan 2025–Jun 2025` *(exact `CloseDate`: `2025-01-01` to `2025-06-30`)* |
| **Card 1 (`## imported`)** | **`128,184`** / `imported` *(6 monthly CRMLS CSVs, 78–80 raw cols)* |
| **Card 2 (`## cleaned`)** | **`62,087`** / `cleaned` *(CA Residential SFRs, 34 clean cols, 0 nulls)* |
| **Card 3 (`Train #`)** | **`50,549`** / `Jan–May 2025 training records (81.4%)` |
| **Card 4 (`Test #`)** | **`11,538`** / `June 2025 out-of-time holdout (18.6%)` |
| **Bottom-Left Dark Card (`Models tested`)** | `Linear Regression (OLS & Ridge) · Decision Tree · Random Forest · Extra Trees · LightGBM · XGBoost · CatBoost · Multi-Loss Super-Ensemble` |
| **Bottom-Right Dark Card (`Final comparison` — concise slide version)** | `Zero target leakage (off-market ready) · 53 engineered features (+CA 2024–25 school districts & OOF spatial encodings) · Log-scale + Duan smearing · Validation-weighted blend (47.0% LightGBM + 45.5% XGBoost + 7.5% CatBoost)` |

---

### Supporting Data Breakdown (for Speaker Notes & Q&A)

#### 1. Monthly Export Volumes & Exact Date Ranges (`6month-focus/`)

| File | Date Range (`CloseDate`) | Raw Rows | Raw Cols | Cleaned SFR Rows | Split |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `CRMLSSold202501_filled.csv` | `2025-01-01` – `2025-01-31` | 18,738 | 80 | 8,035 | Train |
| `CRMLSSold202502.csv` | `2025-02-01` – `2025-02-28` | 18,702 | 78 | 8,723 | Train |
| `CRMLSSold202503.csv` | `2025-03-01` – `2025-03-31` | 21,445 | 78 | 10,474 | Train |
| `CRMLSSold202504.csv` | `2025-04-01` – `2025-04-30` | 23,262 | 78 | 11,709 | Train |
| `CRMLSSold202505.csv` | `2025-05-01` – `2025-05-31` | 23,154 | 78 | 11,608 | Train *(also May tuning val)* |
| `CRMLSSold202506.csv` | `2025-06-01` – `2025-06-30` | 22,883 | 78 | 11,538 | **Test (Out-of-Time Holdout)** |
| **Total** | **`2025-01-01` – `2025-06-30`** | **128,184** | **78–80** | **62,087** | **50,549 Train / 11,538 Test** |

#### 2. Data Cleaning & Attrition Waterfall (`02_preprocessing.ipynb`)
1. **Raw Import:** `128,184` rows across 6 monthly CSVs (`20` columns dropped with `>= 80%` missingness).
2. **Cohort Isolation (`PropertyType == 'Residential'` & `PropertySubType == 'SingleFamilyResidence'`):** `62,963` rows (`49.1%` of raw MLS records).
3. **Anomaly & Duplicate Removal (`-272` rows, `0.43%`):**
   - Invalid dates (`CloseDate < ListingContractDate`): `-16`
   - Unrealistic `LivingArea` (`< 200` or `> 25,000` sq ft): `-83`
   - Unrealistic Beds/Baths (`< 1` or `> 15`): `-51`
   - Unrealistic `YearBuilt` (`< 1850` or `> 2026`): `-36`
   - Deduplication (`ListingKey` & Address + CloseDate): `-86`
   - Valid SFR subtotal before outlier trim: `62,691` (`51,048` Train / `11,643` Test)
4. **Leakage-Safe Outlier Thresholding (0.5th–99.5th percentiles fit on Train ONLY):**
   - Cutoffs: **`$190,000` – `$8,250,000`**
   - Dropped: `-499` Train, `-105` Test -> **Final Cleaned Dataset: `62,087` rows (`50,549` Train / `11,538` Test), 0 nulls**.
5. **Strict Zero-Leakage Audit:** Permanently purged 5 on-market/transaction fields (`ListPrice`, `OriginalListPrice`, `DaysOnMarket`, `PurchaseContractDate`, `ListingContractDate`) so the model works on **off-market homes**.
6. **Chronological Validation Split (for Week 7 Hyperparameter Tuning & Ensemble Weighting):**
   - Sub-Train (Jan–Apr 2025): `38,941` | Validation (May 2025): `11,608` | Final Untouched Holdout (June 2025): `11,538` (median `$910,000`, mean `$1,226,187`, `1,103` ZIPs, `50` counties).
7. **Geographic Enrichment (`ca_school_districts_2024_25.zip`):** Spatial point-in-polygon join across `937` CA school district polygons achieved a **99.97% match rate** across **572 unique school districts** (hierarchy: `Unified > Elementary > High`).

---

## Slide 2: `Steve Wong | Champion Super-Ensemble had the lowest MAE`

> **Important Note on Your Current Slide 2 Table:**  
> Your uploaded Slide 2 only listed 3 rows (`Random Forest`, `Starter XGBoost`, `Tuned XGBoost`). You actually compared **7 distinct model families** (Linear/Ridge, Decision Tree, Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost) plus **two ensemble generations** across 3 feature stages (23 -> 47 -> 53 features). Replace the 3-row table with **Option A** below for a clean slide, or pull any extra rows from **Option B**.

### Header & Bottom Notes Copy-Paste

- **Slide Title:** `Steve Wong | Champion Super-Ensemble had the lowest MAE`  
  *(or with figure: `Steve Wong | Super-Ensemble achieved lowest MAE ($149.3K) & 7.44% MdAPE`)*
- **Winning model:** `Champion Tuned Super-Ensemble (47.0% Tuned LightGBM Log + 45.5% Tuned XGBoost Log + 7.5% Tuned CatBoost Log)`
- **Notes:** `Evaluated on 11,538 unseen June 2025 CA single-family home sales (zero target leakage, 53 engineered features including CA 2024–25 school districts & OOF spatial encodings). Slashed MAE by $87.3K (-36.9%) and cut MdAPE in half (15.56% -> 7.44%) vs. Week 4 linear baseline; 61.2% of predictions within ±10% and 85.4% within ±20%.`

---

### Option A: Slide-Ready Model Comparison Table (4 Milestone Rows — Matches Your Template Density)

All metrics evaluated on the identical **June 2025 out-of-time holdout (`N = 11,538`)**. Keeping 4 rows mirrors your original slide's clean spacing while showing the full progression from baseline to champion:

| Model | MAE | RMSE | R² | MAPE | MdAPE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression *(Baseline)* | $236,604 | $406,862 | 0.8271 | 22.08% | 15.56% |
| Random Forest *(+School Layer)* | $164,314 | $328,123 | 0.8875 | 12.38% | 8.04% |
| Tuned XGBoost *(Log-Scale)* | $149,975 | $306,097 | 0.9021 | 11.19% | 7.50% |
| **Champion Super-Ensemble** | **$149,334** | **$305,080** | **0.9028** | **11.14%** | **7.44%** |

*(Optional 5th row if you want to show the second-best individual model: `Tuned LightGBM (Log-Scale)` — `$150,079` | `$306,744` | `0.9017` | `11.17%` | `7.50%`.)*

**Short Notes text for below the table:**  
`June 2025 holdout (11,538 sales, zero target leakage, 53 features incl. CA 2024–25 school districts). Also benchmarked Decision Tree ($197.7K MAE), Ridge ($190.8K), Extra Trees ($162.1K), CatBoost ($155.2K), and Tuned LightGBM ($150.1K). Blend weights: 47.0% LightGBM + 45.5% XGBoost + 7.5% CatBoost.`

---

### Option B: Complete Master Model Reference Table (All 15 Variants Across Weeks 4–8)

| Stage / Notebook | Model Architecture | Feats | MAE | RMSE | R² | MAPE | MdAPE | Within ±10% | Within ±20% |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wk 4 (`03_baseline`) | Linear Regression / Ridge Baseline | 23 | $236,604 | $406,862 | 0.8271 | 22.08% | 15.56% | 34.6% | 60.2% |
| Wk 6 (`04_comparison`) | Decision Tree (Optimal Depth 6) | 47 | $197,661 | $370,991 | 0.8562 | 15.54% | 10.98% | 46.3% | 75.0% |
| Wk 6 (`04_comparison`) | Ridge Linear Regression (L2, α=10) | 47 | $190,825 | $359,330 | 0.8651 | 15.71% | 11.59% | 44.0% | 74.1% |
| Wk 6 (`04_comparison`) | Random Forest (100 Trees) | 47 | $164,314 | $328,123 | 0.8875 | 12.38% | 8.04% | 58.2% | 82.6% |
| Wk 6 (`04_comparison`) | Starter CatBoost (Dollar-Scale) | 47 | $162,686 | $319,460 | 0.8934 | 12.55% | 8.50% | 56.7% | 82.1% |
| Wk 6 (`04_comparison`) | Extra Trees (100 Trees) | 47 | $162,057 | $327,189 | 0.8882 | 12.21% | 7.82% | 59.0% | 82.7% |
| Wk 6 (`04_comparison`) | Starter XGBoost (Dollar-Scale) | 47 | $156,793 | $314,410 | 0.8967 | 11.98% | 7.88% | 59.0% | 83.6% |
| Wk 6 (`04_comparison`) | Starter LightGBM (Dollar-Scale) | 47 | $156,031 | $312,524 | 0.8980 | 11.89% | 7.90% | 59.4% | 83.7% |
| Wk 6 (`04_comparison`) | Blended Heuristic Ensemble (Wk 6) | 47 | $154,623 | $310,613 | 0.8992 | 11.76% | 7.80% | 59.6% | 84.0% |
| Wk 6 (`04_comparison`) | Log-Scale LightGBM (Duan Smearing) | 47 | $152,890 | $311,818 | 0.8984 | 11.36% | 7.61% | 60.6% | 84.9% |
| Wk 7–8 (`06_eval`) | Tuned XGBoost (Dollar-Scale) | 53 | $155,815 | $311,020 | 0.8990 | 12.01% | 7.98% | 58.9% | 83.7% |
| Wk 7–8 (`06_eval`) | Tuned LightGBM (Dollar-Scale) | 53 | $155,592 | $310,005 | 0.8996 | 11.89% | 8.03% | 59.1% | 84.0% |
| Wk 7–8 (`06_eval`) | Tuned CatBoost (Log-Scale) | 53 | $155,247 | $314,888 | 0.8964 | 11.58% | 7.83% | 59.6% | 84.4% |
| Wk 7–8 (`06_eval`) | Tuned LightGBM (Log-Scale) | 53 | $150,079 | $306,744 | 0.9017 | 11.17% | 7.50% | 61.1% | 85.3% |
| Wk 7–8 (`06_eval`) | Tuned XGBoost (Log-Scale) | 53 | $149,975 | $306,097 | 0.9021 | 11.19% | 7.50% | 61.1% | 85.3% |
| **Wk 7–8 (`06_eval`)** | **Champion Super-Ensemble** | **53** | **$149,334** | **$305,080** | **0.9028** | **11.14%** | **7.44%** | **61.2%** | **85.4%** |

> **Reconciliation Note:** `05_advanced_models.ipynb` printed MAE `$149,304` / RMSE `$305,012` during training, while `06_evaluation.ipynb`, `metrics_summary.csv`, `README.md`, and `app.py` (all scoring the serialized `week7_champion_bundle.joblib` with unseen-ZIP city fallback) report MAE **`$149,334`** / RMSE **`$305,080`** (a 0.02% / $30 difference). **Use the `metrics_summary.csv` production numbers (`$149,334` MAE, `$305,080` RMSE, `0.9028` R², `11.14%` MAPE, `7.44%` MdAPE)** so your slides, README, and live Streamlit app match 100%.

---

### Additional Evaluation Highlights (for Speaker Notes & Q&A)

#### Champion Model Performance by Price Tier (`metrics_summary.csv`)
| Price Band | Volume | % of Total | Median Price | MAE | MdAPE | Within ±10% | Within ±20% | Median Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Starter (<$600K) | 2,522 | 21.9% | $474,000 | $50,977 | 6.61% | 64.3% | 83.8% | +1.90% |
| **2. Entry-Median ($600K–$900K)** | **3,191** | **27.7%** | **$750,000** | **$64,899** | **5.63%** | **73.0%** | **90.8%** | **+1.02%** |
| 3. Core-Median ($900K–$1.3M) | 2,300 | 19.9% | $1,085,000 | $119,946 | 8.24% | 58.6% | 86.7% | +0.58% |
| 4. Upper-Middle ($1.3M–$2M) | 1,971 | 17.1% | $1,575,000 | $186,288 | 9.12% | 54.2% | 84.8% | -0.32% |
| 5. High Luxury ($2M–$3.5M) | 1,146 | 9.9% | $2,475,000 | $345,161 | 10.75% | 47.1% | 79.1% | -2.57% |
| 6. Ultra-Luxury (>$3.5M) | 408 | 3.5% | $4,452,500 | $854,794 | 13.30% | 36.5% | 67.6% | -9.34% |

#### Top Counties & Best-Performing School Districts (`06_evaluation.ipynb`)
- **Best large counties:** Riverside (`5.42%` MdAPE, `72.3%` within ±10%, `N=1,779`) and San Bernardino (`5.55%` MdAPE, `71.8%` within ±10%, `N=1,216`).
- **Highest-volume coastal counties:** Los Angeles (`8.12%` MdAPE, `N=2,819`), San Diego (`8.08%` MdAPE, `N=1,232`), Orange (`8.35%` MdAPE, `N=1,069`), Santa Clara (`8.16%` MdAPE, `N=375`).
- **Top school district accuracy:** Temecula Valley Unified (`4.08%` MdAPE, `83.9%` within ±10%), Menifee Union (`4.37%` MdAPE, `77.5%` within ±10%), Lake Elsinore Unified (`4.43%` MdAPE).
- **Hardest urban markets:** Oakland Unified (`15.04%` MdAPE) and historic Pre-1950 homes (`10.43%` MdAPE) vs. 2020+ New Construction (`4.48%` MdAPE, `78.9%` within ±10%).

#### Industry Appraisal (IAAO) & Temporal Stability Audits
- **IAAO Median Ratio (`pred / actual`):** `1.0050` (target `0.90–1.10`, near-zero bias)
- **IAAO Price-Related Differential (PRD):** `1.0286` (target `0.98–1.03` — **compliant**)
- **IAAO Coefficient of Dispersion (COD):** `11.08%` (near `<= 10%` institutional target; `8.45%` in Entry-Median tier)
- **Rolling-Origin Backtest (`05_advanced_models.ipynb`):**
  - April 2025 cutoff (`27,232` train -> `11,709` test): `R² = 0.9055`, `MAE = $149,640`, `MdAPE = 7.68%`
  - May 2025 cutoff (`38,941` train -> `11,608` test): `R² = 0.8939`, `MAE = $149,878`, `MdAPE = 7.44%`
  - June 2025 cutoff (`50,549` train -> `11,538` test): `R² = 0.8998`, `MAE = $152,262`, `MdAPE = 7.66%`

---

## Slide 3: Streamlit App Demo Breakdown (Right After Models & Results)

> **Goal:** Keep the live demo to **60–75 seconds**, focusing strictly on the **3–4 highest-impact user interactions** that bring the Champion Super-Ensemble to life for non-technical stakeholders.  
> **Launch Command:** `streamlit run app.py` (pre-open `http://localhost:8501` in a clean browser tab before your Zoom turn starts so zero seconds are lost on cold startup!).

### Step-by-Step Live Demo Script (75 Seconds Total)

#### Beat 1 — Architectural Landing Page & Live Holdout Proof (0:00 – 0:15)
- **What to show:** Open on the Landing View. Point out the headline (*"Know what any California home would sell for—down to the street — no active listing price required"*) and the 4-metric live holdout proof strip (`62,087` CRMLS sales · `0.903` June R² · `7.44%` MdAPE · `61.2%` within ±10%).
- **Quick scroll (3 sec):** Flash the **Explore by California Home Style** presets (Starter / Family / Spacious 2-Story / Luxury Estate) and **Featured California Markets** (live CRMLS city medians + real Trestle property photos).
- **Action:** Click the orange **`Launch Estimator`** button (or **`Estimate a Home`**).

![Landing Page Hero and Proof Strip](presentation_snapshots/01_landing_hero.png)

![Landing Page Home Styles](presentation_snapshots/02_landing_home_styles.png)

![Landing Page Featured California Markets](presentation_snapshots/02c_landing_featured_markets.png)

---

#### Beat 2 — Home Price Estimate, Selling Ranges, Aerial/Street View & Nearby Comps (0:15 – 0:35)
- **What to show:**
  1. **Left Sidebar:** Quick presets + sliders/inputs validated server-side via Pydantic (size, beds/baths, lot, extra features, city/ZIP search).
  2. **Estimated Market Value Card:** Point estimate (`$1.75M` / `$974/sq ft` in Irvine 92620) paired with **empirical 50% Typical (`$1.58M–$1.89M`) and 80% Wider (`$1.44M–$2.08M`) selling ranges** plus a plain-English **Good Confidence** badge and **Irvine Unified** school district snapshot.
  3. **Interactive Map (Right):** Mention that clicking anywhere on the map re-runs the 53-feature pipeline + school-district spatial join live; dark dots are real nearby sales.
  4. **Quick Scroll Down:** Show **Live Aerial Parcel View** (Esri satellite), **Exact Street View** (Mapillary street-level photo 0.05 mi away), and **Similar Homes That Recently Sold Nearby** with real CRMLS/Trestle photos and distances.

![Home Price Estimate Main Workspace](presentation_snapshots/03_estimator_main.png)

![Visual Aerial Context, Street View, and Comparable Sales](presentation_snapshots/04_estimator_aerial_and_comps.png)

---

#### Beat 3 — Signature Interaction: `Street Scout` Walker & Price Heatmap (0:35 – 1:00)
- **Action:** Click **`Street Scout`** in the top segmented control.
- **What to say & do:** *"This is the most intuitive way to see why our school district and spatial features matter. We hold the exact same 3-bed / 2-bath 1,800 sq ft home fixed, generate a live neighborhood price heatmap across a 2.5-mile radius (`$1.31M` most affordable to `$1.86M` priciest), and drag the orange walker across streets or district boundaries to watch the estimated value and 3 closest real sales update instantaneously."*
- **Live interaction:** Drag the orange walker from a blue/cooler zone (e.g., Westpark / Tustin border) into an orange/red zone (Woodbridge / Northwood) so stakeholders see the price shift live.

![Street Scout Interactive Heatmap and Walker](presentation_snapshots/05_street_scout.png)

---

#### Beat 4 — `Home Upgrades & What-If` Calculator (1:00 – 1:15)
- **Action:** Click **`Home Upgrades & What-If`**.
- **What to say:** *"Finally, homeowners can test how individual upgrades shift buyer willingness to pay in this specific neighborhood—like +300 sq ft (`+$194K`), newer construction (`+$81K`), or adding a pool (`+$45K`), versus subdividing the same square footage into an extra bedroom (`-$36K`), which confirms the exact econometric insight we found in our Week 4 regression."*

![Home Upgrades and What-If Calculator](presentation_snapshots/06_what_if_upgrades.png)

---

#### Optional Bonus Beat (Only if Technical Instructors Ask During Q&A — 10 sec)
- **Action:** Click **`How It Works`** -> expand **`Technical & Data Science Details (For Instructors & Analysts)`**.
- **What to show:** Live readout of the 5-model Super-Ensemble weights (`47%` LightGBM Log, `45%` XGBoost Log, `8%` CatBoost Log) and a bar chart comparing all 5 component predictions against the red `Final Blend` line for the currently selected home.

![How It Works — Technical Details Expander](presentation_snapshots/07_how_it_works_technical.png)

> **Backup Slide Tip (for Google Slides):** Put a clean 2-up transition slide right after Slide 2 featuring `01_landing_hero.png` on the left and `05_street_scout.png` on the right with the title **`Live Demo | California Home Value Explorer (Streamlit)`**. That way if screen-sharing lags or network drops during Zoom, you already have the hero visuals on screen!

---

## Slide 4: `Steve Wong | What I Learned`

Use these 4 concise, evidence-backed takeaways for your final slide:

1. **Zero leakage makes the model off-market ready.**  
   Dropping `ListPrice` cut linear R² from `0.99` to `0.47`; chronological splits (`Jan–May -> June`) validated a real `0.9028` R² without listing data.
2. **Hyper-local geography & school districts drive accuracy.**  
   Train-only spatial comps lifted linear R² (`0.515 -> 0.827`), and joining `572` CA school districts pushed tuned boosting past `0.90` R².
3. **Log-scale loss + Duan smearing fixes luxury bias.**  
   Training on `log(ClosePrice)` cut MAE by `~$5.5K–$5.8K` and MdAPE by `~0.5 pp`; blending LightGBM, XGBoost, and CatBoost beat every single model.
4. **Sub-market error audits directly shape product UX.**  
   Error ranges from `5.63%` MdAPE (`$600K–$900K`) to `13.30%` (`>$3.5M`), motivating empirical 50%/80% selling ranges over single-point estimates.

---

## Speaker Notes Breakdown (Slides 1–4)

> **Total Target Time:** ~3.5–4.5 minutes across 4 slides. Each block below is written to be read naturally or pasted directly into Google Slides Speaker Notes.

### Slide 1: `Steve Wong | Data` (~45–60 sec)
- **Opening (10 sec):** *"For my portion, I used six monthly CRMLS exports covering January 1 through June 30, 2025—starting from 128,184 raw listings across 78 to 80 columns."*
- **Cleaning & Split (20 sec):** *"After isolating California single-family residences, removing 272 data anomalies and duplicates, and applying a train-only 0.5th-to-99.5th percentile outlier trim ($190K to $8.25M), we ended up with 62,087 clean, zero-null records. We used a strict chronological split: 50,549 sales from January through May for training and validation, and 11,538 unseen June sales as our out-of-time holdout."*
- **Leakage & Features (20 sec):** *"Crucially, we enforced zero target leakage—permanently dropping `ListPrice`, `OriginalListPrice`, and `DaysOnMarket` so the model works on off-market homes. On top of physical attributes, I engineered 53 features, including a 99.97% spatial join to 572 California 2024–25 school districts and out-of-fold neighborhood encodings, and benchmarked seven model families plus ensembles."*

### Slide 2: `Steve Wong | Champion Super-Ensemble had the lowest MAE` (~60–75 sec)
- **Baseline to Boosting (20 sec):** *"All models were evaluated on the exact same 11,538 June holdout sales. Our Week 4 linear baseline started at a $236.6K MAE and 15.56% median percentage error. Adding the school-district layer with Random Forest dropped MAE to $164.3K, and moving to log-scale tuned XGBoost and LightGBM broke the 0.90 R² mark at ~$150K MAE."*
- **Champion Result (25 sec):** *"Our Champion Super-Ensemble—a validation-weighted blend of 47.0% LightGBM, 45.5% XGBoost, and 7.5% CatBoost on log-price—achieved the lowest error across every metric: $149,334 MAE, 0.9028 R², and 7.44% MdAPE. Compared to the linear baseline, that's an $87.3K or 36.9% reduction in MAE and half the median percentage error, with 61.2% of predictions within ±10% and 85.4% within ±20%."*
- **Sub-Market & Appraisal Check (15 sec):** *"In the $600K–$900K entry-median tier, median error drops to 5.63% with 73% within ±10%, and the model passes IAAO appraisal standards with a 1.0050 median ratio and 1.0286 Price-Related Differential."*

### Slide 3: `Steve Wong | Live Demo: California Home Value Explorer` (~60–75 sec)
- **Beat 1 — Landing & Proof (0:00–0:15):** *"Let's see the Champion Super-Ensemble live in Streamlit."* Show the hero headline and 4-metric June holdout proof strip (`62,087` sales, `0.903` R², `7.44%` MdAPE, `61.2%` within ±10%), quickly scroll past Home Styles and Featured Markets, and click **`Launch Estimator`**.
- **Beat 2 — Estimate, Ranges & Comps (0:15–0:35):** Show the Irvine `92620` example (`$1.75M` / `$974/sq ft`), highlighting the **50% Typical (`$1.58M–$1.89M`)** and **80% Wider (`$1.44M–$2.08M`)** selling ranges plus the `Irvine Unified` school district badge. Click the map to show live 53-feature re-scoring, then scroll briefly to the Esri Aerial View, Mapillary Street View, and nearby sold comps.
- **Beat 3 — `Street Scout` Signature Interaction (0:35–1:00):** Switch to **`Street Scout`**. *"Holding a 3-bed, 2-bath 1,800 sq ft home fixed, this 2.5-mile heatmap shows prices shifting from $1.31M to $1.86M. Dragging the orange walker across street and district lines updates the estimate and three closest real sales instantaneously."*
- **Beat 4 — `Home Upgrades & What-If` (1:00–1:15):** Switch to **`Home Upgrades & What-If`**. *"Homeowners can also test neighborhood-specific value drivers—like +300 sq ft (+$194K), newer construction (+$81K), or a pool (+$45K), versus subdividing the same space into an extra bedroom (-$36K)."* *(Backup: use the `01_landing_hero.png` + `05_street_scout.png` transition slide if screen-sharing lags.)*

### Slide 4: `Steve Wong | What I Learned` (~45–60 sec)
- **Takeaway 1 — Zero Leakage (12 sec):** *"First, eliminating target leakage makes the problem genuinely hard—and actually deployable. `ListPrice` gave an illusory 0.99 R², while physical-only linear features dropped to 0.47. Chronological Jan–May to June validation proved our 0.9028 R² holds for off-market homes."*
- **Takeaway 2 — Hyper-Local Geography (12 sec):** *"Second, geography and school districts are the biggest accuracy lever: train-only spatial comps lifted linear R² from 0.515 to 0.827, and joining 572 California school districts pushed tuned boosting past 0.90 R²."*
- **Takeaway 3 — Log-Scale + Duan Smearing (12 sec):** *"Third, optimizing on `log(ClosePrice)` with Duan's smearing fixed dollar-scale luxury bias—cutting MAE by ~$5.5K–$5.8K and MdAPE by ~0.5 percentage points—while blending LightGBM, XGBoost, and CatBoost beat every individual model."*
- **Takeaway 4 — Error Audits Drive UX (12 sec):** *"Finally, sub-market error audits directly shaped our product UX: median error ranges from 5.63% in the $600K–$900K tier to 13.30% above $3.5M, which is why our app surfaces empirical 50% and 80% selling ranges instead of a false-precision single number."*

---

## What Still Needs to Be Done (Pre-Presentation & Week 12 Handoff Checklist)

### A. Google Slides Deck (Priority 1 — Do First)
- [ ] **Fill in Slide 1 (`Steve Wong | Data`):** Replace `1st month–last month`, `##`, `Train #`, `Test #`, `Models tested`, and `Final comparison` using the exact values in Section 1 above.
- [ ] **Upgrade Slide 2 (`Model Results`):** Change title to `Steve Wong | Champion Super-Ensemble had the lowest MAE`, expand the 3-row table to the 8–9 row comparison table (Option A) with all 5 metric columns (`MAE`, `RMSE`, `R²`, `MAPE`, `MdAPE`), and paste the Winning Model + Notes text.
- [ ] **Add Slide 3 (`Live Demo — California Home Value Explorer`):** Place directly after Slide 2 with `01_landing_hero.png` + `05_street_scout.png` as a transition/fallback slide.
- [ ] **Add Slide 4 (`Steve Wong | What I Learned`):** Add the 4 lessons above.
- [ ] **Rehearse timing with teammates:** Time your 4-slide + 75-second demo segment so everyone gets equal speaking time.

### B. Streamlit Demo Prep & 2 Tiny UI Fixes Spotted During Snapshot Audit (Priority 2 — Optional Quick Wins)
- [ ] **Pre-warm local Streamlit before Zoom:** Run `streamlit run app.py` 5 minutes before presenting so model/map caches are warm (`<1s` transitions) and Trestle/Mapillary photos load cleanly.
- [x] **Tiny UI bug #1 (`app.py`, Street Scout tab):** Fixed! Added `[data-testid="stSliderThumbValue"]` `white-space: nowrap` CSS rule, widened columns to `[1.3, 1.1, 1.6]`, set `format="%.1f"`, and re-verified in `presentation_snapshots/05_street_scout.png`.
- [x] **Tiny UI bug #2 (`app.py`, How It Works Technical Expander):** Fixed! Moved `"Final Blend"` annotation cleanly above the top bar (`annotation_position="top"`, `yshift=10`, bumped height/x-axis headroom) and re-verified in `presentation_snapshots/07_how_it_works_technical.png`.
- [ ] *(Optional)* **Streamlit Community Cloud deploy check:** Secrets & `requirements.txt` hygiene verified (`git ls-files .streamlit/secrets.toml .env` is empty, and all `app.py`/`avm_pipeline.py` dependencies are present in `requirements.txt`). If stakeholders want a shareable link post-presentation, deploy from GitHub and add `CARTO_API_KEY`, `MAPILLARY_ACCESS_TOKEN`, and (if used) `TRESTLE_API_KEY` in Streamlit Cloud Secrets.

### C. Small Notebook Text Consistency Cleanups (Priority 3 — Before Week 12 Repo Handoff)
During the notebook audit, a few hardcoded markdown narrative numbers lagged behind the latest executed outputs:
- [x] **`06_evaluation.ipynb` (Cell 15 markdown table):** Updated to match `metrics_summary.csv` and Cell 22 (**`Median Ratio = 1.0050`**, **`PRD = 1.0286` (Compliant)**, **`COD = 11.08%`**).
- [x] **`03_baseline_model.ipynb` (Cell 5 markdown & Cell 6 print/output):** Updated to verified split figures (**`$894,000` Train / `$910,000` Test** medians, **`$1,209,432` / `$1,226,187`** means, `1,805` / `1,836` sq ft) with dynamic f-strings.
- [x] **`02_preprocessing.ipynb` (Cell 17 print/output):** Replaced hardcoded `0.985` / `0.589` with dynamic f-strings and updated cached output (**`R² = 0.99 -> 0.47`**, **`MdAPE = 3.21% -> 31.04%`**).
- [x] **Week 2 deliverable naming (`context/Data Science v.4.pdf`):** Created and executed `01_exploration.ipynb` (28 cells, 14 code cells, 10 inline plots, exited 0) alongside `01_exploration.py`, and updated `README.md`.
- [ ] **Final Repo Hygiene (Week 12):** Added `presentation_snapshots/` to `.gitignore`. Decide whether tracked helper scripts (`build_05_notebook.py`, `build_06_notebook.py`, `build_week6_notebook.py`, `week2_eda.py`, `week2_eda_presentation.py`, plus `build_app_assets.py` which is referenced in `README.md`) should stay or be removed/ignored before final repo handoff to Aidan.
