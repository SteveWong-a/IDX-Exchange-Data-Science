---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

# Surface Brief — California Home Value Explorer (`app.py`)

- **Scope:** `/Users/stevew/IDX Data/app.py`
- **Visitor Mode:** `persuade` on the landing view (`view == "landing"`), transitioning into `operate` in the interactive valuation workspace (`view == "explorer"`).
- **Audience:** Everyday California homebuyers/homeowners seeking plain-English price clarity, alongside IDX Exchange stakeholders and California real-estate brokers evaluating market presentation.
- **Constraints:** Stays in Streamlit (`app.py`), preserves all model inference (`avm_pipeline.py`), Pydantic validation, historical Jan–Jun 2025 CRMLS cohort disclosure, and non-appraisal disclaimers.

## Direction contract

- **THESIS:** Sunlit California architectural monograph showcase landing directly into an empirical, street-level home valuation workspace—refusing both warm-cream serif AI templates and dark-mode SaaS emoji grids.
- **OWN-WORLD:** Cool limestone (`#F4F5F3`), muted limestone (`#ECEEEB`), flat white cards with `1px solid #D8DCE0` structural hairlines, deep Pacific slate (`#183140`), burnt persimmon (`#C24124` / `#D9532F`) action/pin accent, Archivo + Source Sans 3 tabular typography.
- **STORY:** Visitors see real California architecture paired with 62K+ CRMLS proof (`0.903 R²`, `7.44% MdAPE`), understand why physical features + location beat asking prices, and launch directly into estimating a home, inspecting live aerial parcel imagery, or dragging Street Scout.
- **FIRST VIEWPORT:** Edge-to-edge top navigation bar (no sidebar on landing), full-bleed sunlit California home hero photograph with bottom-left Pacific-slate readability scrim, clear `<h1>` headline, plain-English subtitle, working primary `"Launch Home Value Estimator"` + secondary `"Open Street Scout"` buttons, and anchored 4-metric elevation proof strip immediately below.
- **FORM:** Case Study House Monograph (position 1 / Impeccable's Pick on grounded list; `seed:115e146254a1dd65`).
- **FINISH:** unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
