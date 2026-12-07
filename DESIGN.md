---
name: California Home Value Explorer
description: Sunlit California architectural monograph showcase and street-level residential valuation workspace.
colors:
  pacific-slate: "#183140"
  burnt-persimmon: "#C24124"
  burnt-persimmon-hover: "#A9361C"
  signal-persimmon: "#D9532F"
  coastal-teal: "#0F766E"
  coastal-teal-soft: "#E6F4F1"
  cool-limestone: "#F4F5F3"
  muted-limestone: "#ECEEEB"
  gallery-white: "#FFFFFF"
  slate-muted: "#4A5866"
  hairline-slate: "#D8DCE0"
  caveat-blush: "#FEF6F1"
  caveat-border: "#F0CFC2"
  caveat-ink: "#6B2412"
typography:
  display:
    fontFamily: "Archivo, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "2.85rem"
    fontWeight: 800
    lineHeight: 1.06
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Archivo, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "2.05rem"
    fontWeight: 800
    lineHeight: 1.15
    letterSpacing: "-0.025em"
  title:
    fontFamily: "Archivo, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1.32rem"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.025em"
  body:
    fontFamily: "Source Sans 3, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: "0em"
  label:
    fontFamily: "Source Sans 3, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: "0.85rem"
    fontWeight: 600
    lineHeight: 1.4
    letterSpacing: "0em"
rounded:
  xs: "2px"
  sm: "2px"
  md: "2px"
  lg: "2px"
  dot: "50%"
spacing:
  xs: "0.35rem"
  sm: "0.65rem"
  md: "1rem"
  lg: "1.35rem"
  xl: "2.25rem"
components:
  button-primary:
    backgroundColor: "{colors.burnt-persimmon}"
    textColor: "{colors.gallery-white}"
    rounded: "{rounded.md}"
    padding: "0.5rem 1rem"
  button-primary-hover:
    backgroundColor: "{colors.burnt-persimmon-hover}"
  card:
    backgroundColor: "{colors.gallery-white}"
    textColor: "{colors.pacific-slate}"
    rounded: "{rounded.lg}"
    padding: "1.25rem 1.4rem"
  summary-bar:
    backgroundColor: "{colors.muted-limestone}"
    textColor: "{colors.pacific-slate}"
    rounded: "{rounded.lg}"
    padding: "0.65rem 1rem"
---

# Design System: California Home Value Explorer

## Overview

**Creative North Star: "Case Study House Monograph"**

Inspired by mid-century California residential architecture publications (*Arts & Architecture*), the system pairs daylight-lit architectural photography with disciplined tabular market data. The landing experience opens as a bright, edge-to-edge architectural showcase with live CRMLS holdout proof before handing off into an analytical valuation workspace where every price, range, and comparable sale sits inside crisp, hairline-bordered white surfaces over cool limestone.

It deliberately avoids dark-mode SaaS gradients, warm-cream serif templates, stock emoji chrome, and nested cards.

**Key Characteristics:**
- Daylight limestone ground (`#F4F5F3`) with muted sidebar/strip surfaces (`#ECEEEB`) and flat `#FFFFFF` data cards.
- Deep Pacific Slate (`#183140`) for authoritative typography and charts, paired with Burnt Persimmon (`#C24124`) for primary actions and Signal Persimmon (`#D9532F`) for map pins and the Street Scout walker.
- Strictly enforced WCAG AA+ contrast (`#4A5866` muted text yields ~6.5:1 on limestone) and `tabular-nums` on every price, square footage, coordinate, and table column.

## Colors

A restrained architectural palette anchored in limestone neutrals and deep Pacific slate, with persimmon reserved for primary actions and live map markers.

### Primary
- **Deep Pacific Slate** (`#183140`): Primary headings, hero scrims, structural brand monogram (`CH`), positive What-If bars, and Leaflet sale dot strokes.
- **Burnt Persimmon** (`#C24124`, hover `#A9361C`): Primary CTA buttons (`Launch Estimator`, `Estimate a Home`, `Move to this area`), active summary location tag, and price-reduction / benchmark reference markers.
- **Signal Persimmon** (`#D9532F`): Interactive map pins, Aerial Parcel crosshair, valuation range indicator dot, and the single-color Street Scout walker SVG.

### Secondary
- **Coastal Teal** (`#0F766E`, soft tint `#E6F4F1`): High-confidence reliability pill and lower-price/affordable neighborhood delta indicators in Street Scout.

### Neutral
- **Cool Limestone** (`#F4F5F3`): Main application canvas background.
- **Muted Limestone** (`#ECEEEB`): Explorer sidebar surface and Active Home Summary strip.
- **Gallery White** (`#FFFFFF`): Elevated flat cards, market ledgers, proof strip cells, and map overlay panels.
- **Slate Muted** (`#4A5866`): Captions, metadata labels, axis ticks, and supporting prose (achieves >= 6.5:1 contrast on both `#F4F5F3` and `#ECEEEB`).
- **Hairline Slate** (`#D8DCE0`): 1px structural borders, chart gridlines, and ledger dividers.

### Named Rules
**The Restrained Persimmon Rule.** Use Burnt Persimmon (`#C24124`) strictly for primary actions, active selections, and map focal markers—never as decorative background fills.

## Typography

**Display Font:** `Archivo` (weights 600–800, fallback `-apple-system, BlinkMacSystemFont, sans-serif`)
**Body Font:** `Source Sans 3` (weights 400–700, fallback `-apple-system, BlinkMacSystemFont, sans-serif`)

**Character:** Geometric, architectural display grotesk headings paired with an open, highly legible humanist sans-serif for dense real-estate tables, captions, and tooltips.

### Hierarchy
- **Display** (`800`, `2.85rem` desktop / `1.95rem` mobile, `line-height: 1.06`, `letter-spacing: -0.025em`): Landing hero `<h1>` headline only.
- **Headline** (`800`, `2.05rem` desktop / `1.6rem` mobile, `letter-spacing: -0.025em`): Explorer page `<h1>` title.
- **Title** (`700`, `1.32rem`, `letter-spacing: -0.025em`): Section `<h2>` headings (`Explore by California Home Style`, `Estimated Market Value`, `Visual Property & Aerial Context`).
- **Body** (`400`, `1rem`, `line-height: 1.5`, `max-width: 68ch`, `text-wrap: pretty`): Consumer explanations, ledger descriptions, and range notes.
- **Label / Data** (`600–700`, `0.85rem–0.9rem`, `font-variant-numeric: tabular-nums`): Metrics, map coordinates, market stats, and captions.

### Named Rules
**The Strict Outline Rule.** Maintain a sequential heading hierarchy (`<h1>` → `<h2>` → `<h3>`) with zero skipped levels, zero uppercase eyebrow kickers above headings, and zero numeric section prefixes (`01 / 02 / 03`).

## Layout

- **Landing View (`view == "landing"`):** Sidebar hidden; `.block-container` max-width `1280px` with `1.15rem` top padding. Top navigation bar collapses middle route buttons cleanly below `768px` so the full-bleed architectural hero stays above the fold on mobile (`390px`).
- **Explorer View (`view == "explorer"`):** Persistent left sidebar (`Describe the Home` + `California Neighborhood` form) paired with a `1280px` main canvas, top `Back to Overview` action, Active Home Summary Bar, and `st.segmented_control` view switcher.
- **Symmetry & Alignment:** On `Home Price Estimate`, `left` (`1.08fr`: Valuation card + 3-column single-row Neighborhood Snapshot) and `right` (`1fr`: `480px` Folium Street/Satellite map) share matching `<h2>` + 1-line captions so top and bottom edges align cleanly.

## Elevation & Depth

Surfaces rely primarily on `1px solid #D8DCE0` structural hairlines over the `#F4F5F3` canvas, reinforced by a subtle ambient offset shadow on standalone cards and floating map controls.

### Shadow Vocabulary
- **Card Elevation** (`box-shadow: 0 2px 10px rgba(24, 49, 64, 0.06)`): Applied to `.val-card`, `.proof-strip`, `.style-card`, `.mkt-card`, `.media-card`, and embedded map frames.
- **Hero Frame** (`box-shadow: 0 8px 28px rgba(24, 49, 64, 0.12)`): Applied to the full-bleed `.hero-frame` showcase container.
- **Map Overlay Panel** (`box-shadow: 0 4px 18px rgba(24, 49, 64, 0.14)`): Applied to Street Scout's floating `.panel` readout card.

### Named Rules
**The Flat-Grid Rule.** Never nest cards inside cards, and never place a thick colored accent stripe along one edge of a rounded container; use full `1px` borders or subtle background tints instead.

## Shapes

- **Crisp Architectural Corners:** `2px` radius across the hero showcase frame, data/style/market cards, proof strip, buttons, inputs, expanders, confidence badges, selling-range tracks, map frames, and Street Scout overlays.
- **Pinpoint Markers:** `50%` circular geometry is reserved strictly for coordinate/estimate pinpoint dots (`.aerial-pin` and `.range-marker`).

## Components

Clean, familiar Operate-mode controls harmonized with crisp architectural card surfaces and GPU compositor-only motion.

### Buttons
- **Shape:** `2px` border radius, `font-weight: 600`, `white-space: nowrap`.
- **Primary:** `#C24124` background with `#FFFFFF` label; transitions (`150ms cubic-bezier(0.16, 1, 0.3, 1)`) to `#A9361C` on hover, with a `90ms` `translateY(1px)` tactile press on `:active`.
- **Secondary:** Clean white/limestone surface with `1px solid #D8DCE0` hairline border.

### Cards / Containers
- **Corner Style:** `2px` radius.
- **Background:** `#FFFFFF` over `#F4F5F3` canvas.
- **Border:** `1px solid #D8DCE0` (sharpens to `#183140` on interactive card hover in `180ms cubic-bezier(0.16, 1, 0.3, 1)` while the outer container remains stationary and child photography scales to `1.035` over `420ms`).
- **Internal Padding:** `1rem` to `1.4rem`.

### Scroll-Driven Parallax & Reduced Motion
- **Hero & Story Parallax:** Native CSS Scroll-Driven Animations (`view-timeline` / `animation-timeline: view()`) gated by `@media (prefers-reduced-motion: no-preference)` and `@supports ((animation-timeline: view()) and (animation-range: entry))`, drifting `.hero-frame img` (`-5%` to `+5%`), `.hero-scrim-inner` (`0` to `-22px`), and `.story-photo-media img` (`-5%` to `+5%`), with subtle card entry (`translateY(14px)` → `0`, `opacity: 0.88` → `1`).
- **Reduced Motion:** `@media (prefers-reduced-motion: reduce)` disables all scroll-driven animations and spatial hover/press transforms while keeping border and color state changes legible.

### Navigation
- **Landing Top Bar:** Brand monogram (`CH`) + title on left, 4 single-line section buttons in the center (hidden on `<768px`), and primary `Launch Estimator` button on right.
- **Explorer Switcher:** `st.segmented_control` synchronized with `st.session_state.active_tab` (`Home Price Estimate`, `Street Scout`, `Home Upgrades & What-If`, `How It Works`).

### Signature Component: Visual Property & Aerial Context + Street Scout
- **Live Aerial Parcel View:** Zero-key 3×3 Web Mercator grid of Esri World Imagery (`z=17`) centered on the user's pinned coordinates with a `#D9532F` crosshair pin.
- **Street Scout Walker:** Single-color `#D9532F` rounded Pegman SVG over a responsive CartoDB Voyager Leaflet map with keyboard arrow support (`aria-live="polite"`) and non-obstructive top-right `.panel` readout (including 3 closest actual sales without auto-opening popups).

## Do's and Don'ts

### Do:
- **Do** pair every point estimate with empirical 50% Typical and 80% Wider selling ranges and plain-English caveats.
- **Do** apply `font-variant-numeric: tabular-nums` to all dollar estimates, price-per-sq-ft metrics, coordinates, and comparison tables.
- **Do** preserve clear attribution when showing illustrative California architecture photos (`CRMLS omits listing photos`).
- **Do** keep Plotly charts transparent (`rgba(0,0,0,0)`) with `#D8DCE0` gridlines and `#183140` / `#C24124` semantic encoding.

### Don't:
- **Don't** add eyebrow kickers above headings, numbered `01 / 02 / 03` section labels, or emojis as UI icons.
- **Don't** auto-open Leaflet popups directly over the Street Scout walker or cursor.
- **Don't** expose developer chrome (`Deploy` button, `magicEnabled`, or green markdown backtick pills) in consumer prose.
- **Don't** extrapolate `CloseMonthNum` beyond the trained Jan–Jun 2025 CRMLS cohort.
