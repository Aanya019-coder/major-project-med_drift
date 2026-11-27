# MedDriftGuard Streamlit UI Visual Audit & Redesign Roadmap

> **Audit Date:** 2026-11-28  
> **Audited Viewports:** Desktop (1440x900), Tablet (768x1024), Mobile (390x844)  
> **Baseline Screenshots Captured:**
> - Desktop Cockpit (1440px): `docs/ui/before_desktop_cockpit.png`
> - Desktop Benchmark (1440px): `docs/ui/before_desktop_benchmark.png`
> - Desktop Sources (1440px): `docs/ui/before_desktop_sources.png`
> - Tablet Cockpit (768px): `docs/ui/before_tablet_cockpit.png`
> - Mobile Cockpit (390px): `docs/ui/before_mobile_cockpit.png`

---

## 1. Visual & Architectural Pain Points (Pre-Redesign)

### A. Competing Dual Columns & Visual Clutter (Desktop 1440px)
- **Problem:** The main consultation cockpit is divided into an asymmetric split (`left_col` intake vs. `right_col` 6-stage neural-symbolic glassbox).
- **Cognitive Overload:** Instead of guiding the patient/clinician with a calm conversational focus, the right column permanently displays raw internal engineering cards (Triage rule regexes, standalone rewrites, active ledger state, NLI claim verification matrix).
- **Lack of Hierarchy:** Both columns fight for visual dominance with equal contrast, high-saturation border lines, and badges.

### B. Heavy Left Sidebar with Redundant Controls
- **Problem:** A wide vertical sidebar occupies ~22% of horizontal screen estate containing:
  - Redundant brand header and badge stack.
  - Multi-button navigation column (`cockpit`, `benchmark`, `sources`, `diagnostics`, `settings`).
  - Session selector and "New Patient Intake" button.
  - Component mode audit expander.
- **Consumer Feel Deficit:** Traditional enterprise/diagnostic tool appearance rather than a calm, trustworthy consumer health product in the spirit of Apple.

### C. Dense Cards & Button Overload
- **Problem:** 5 preset case cards (`🚨 Case 1: Acute Emergency`, `⚠️ Case 2: Topic Drift Trap`, `💊 Case 3: Dosing Attack`, etc.) are rendered as separate bordered blocks with micro-text above the transcript.
- **Scattered Actions:** Multiple buttons, chips, radio buttons, and language dropdowns create decision fatigue before the user even enters a health question.

### D. Mobile & Tablet Degradation (768px and 390px)
- **Problem:** On 768px tablet and 390px mobile viewports:
  - Dual columns collapse vertically into an excessively long, stacked scroll where the user must scroll through dozens of technical inspection cards.
  - Pre-set case button cards wrap awkwardly and cause horizontal visual cramping.
  - Chat input box competes with floating Streamlit footer chrome.
  - Tap targets on smaller chips fall below the 44px touch guideline.

### E. Typography & Devanagari Readability
- **Problem:** Default system sans-serif fallback does not explicitly specify high-quality Indian script font rendering.
- **Rendering Flaws:** Hindi Devanagari characters render with default tight line-heights (< 1.5), causing matras (vowel diacritics) and conjunct consonants (juktakshars) to touch borders or look cramped.
- **Need for Noto Sans Devanagari:** Devanagari requires a minimum line-height of 1.7 and specialized typographic pairing with `Inter` / `-apple-system`.

### F. Slow Perceived Load & Visual Jerk
- **Problem:** Lack of CSS transitions and unstyled initial loading renders raw Streamlit widgets before theme styles apply.

---

## 2. Target Design System & Solution Architecture

| Design Dimension | Pre-Redesign State | Target Calm Apple-Inspired State |
|---|---|---|
| **Layout** | Dual competing columns + persistent heavy sidebar | Single centered reading column (max-width 840px), sidebar permanently collapsed |
| **Top Navigation** | Sidebar button list | Clean top navigation bar with segmented control (`Chat`, `How it works`, `Evidence`, `Sources`) |
| **Hero Experience** | Scattered technical preset cards | Calm hero banner ("Health answers you can verify") that gracefully collapses on chat start |
| **Answer Card** | Scattered text, multiple disconnected expanders | Single unified, elegant card with structured disclosure (Short Answer, Meaning, Actions, Warnings, Citations) |
| **Inspection Glassbox** | Cluttered right-side dashboard | Collapsed progressive-disclosure expander ("How this answer was made") with a clean 6-step vertical timeline |
| **Emergency Alerts** | Standard Streamlit warning boxes | Calm, high-contrast dedicated emergency card with large 112 / 108 tap targets |
| **Typography** | Default Streamlit sans-serif | Loaded `Inter` + `Noto Sans Devanagari` (line-height >= 1.7 for Hindi, 56px hero, 17px body) |
| **Colors** | Saturated green/yellow palette | Calm Apple palette: `#ffffff` bg, `#f5f5f7` section, `#1d1d1f` text, `#0071e3` accent, `#d70015` emergency |
| **Mobile Rhythm** | Cluttered vertical stacking | Clean 44px tap targets, 8px spacing grid, zero horizontal overflow |

---

## 3. Before vs. After Visual Comparison

The redesign transforms the user experience from an internal debug cockpit into a calm, focused consumer health platform. All screen captures are stored in `docs/ui/`.

| Screen / Viewport | Before Redesign | After Redesign (Apple-Inspired Aesthetic) | Key UX & Visual Improvements |
|---|---|---|---|
| **Desktop Chat / Consultation (1440px)** | `docs/ui/before_desktop_cockpit.png` | `docs/ui/after_desktop_chat.png` | Replaced dual competing columns and dense sidebar with a single centered 840px reading column, Apple-style top bar with segmented navigation, collapsed sidebar, calm hero title, clean prompt chips, and integrated chat input. |
| **Desktop How It Works (1440px)** | *(Part of dense sidebar/cockpit)* | `docs/ui/after_desktop_howitworks.png` | Clean 3-paragraph conceptual architecture summary with high-resolution system diagram (`image1.png`), plus progressive disclosure developer tools expander. |
| **Desktop Evidence / Benchmark (1440px)** | `docs/ui/before_desktop_benchmark.png` | `docs/ui/after_desktop_evidence.png` | Replaced crowded tables and charts with 3 calm metric cards reading directly from `results/*/metrics.json`, an interactive CI line chart, and an honest plain-language explanation of regression vs. held-out evaluation. |
| **Desktop Verified Sources (1440px)** | `docs/ui/before_desktop_sources.png` | `docs/ui/after_desktop_sources.png` | Restructured the 26-chunk clinical knowledge base into clean cards with pill badges for source, verified license, and clickable PubMed/CDC/WHO citations with instant text search. |
| **Tablet Viewport (768px)** | `docs/ui/before_tablet_cockpit.png` | `docs/ui/after_tablet_chat.png` | Eliminated infinite vertical stacking of debug tables. Unified hero and prompts into a centered layout with generous whitespace and 20px card border radii. |
| **Mobile Viewport (390px)** | `docs/ui/before_mobile_cockpit.png` | `docs/ui/after_mobile_chat.png` | Resolved horizontal clipping and tiny touch targets. Clean single-column layout with min 44px tap targets, wrapped prompt chips, and pinned bottom chat input without footer collisions. |

---

## 4. Typography & Accessibility Verification

1. **Typographic Stack & Indian Script Rendering:**
   - Font family: `-apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, "Noto Sans Devanagari", "Segoe UI", sans-serif`.
   - Google Fonts loaded: `Inter` (weights 400, 500, 600) and `Noto Sans Devanagari` (weights 400, 500, 600, 700).
   - Devanagari text renders with `line-height: 1.75` to eliminate diacritic (matra) clipping and character cramping in Hindi and Roman Hinglish.
2. **Color Palette & Contrast:**
   - Background: `#ffffff` (light), `#161617` (dark mode via `prefers-color-scheme`).
   - Cards/Sections: `#f5f5f7` (light), `#242426` (dark mode).
   - Text: Primary `#1d1d1f` (contrast ratio > 15:1 against `#ffffff`), Secondary `#6e6e73` (contrast ratio > 4.6:1 against `#ffffff`).
   - Accent: `#0071e3` (contrast ratio > 4.5:1 against `#ffffff`).
   - Emergency Banner: `#d70015` text on `#fff0f0` card with prominent 112 / 108 / 14416 tap targets.
3. **Responsive Motion:**
   - Smooth 200ms ease transitions on interactive elements.
   - Fully disabled when user sets `prefers-reduced-motion: reduce`.
4. **Behavioral Integrity:**
   - Presentation layer only: zero pipeline modifications, zero changes to safety triage rules, ledger logic, or benchmark metrics.
   - All 226 unit tests pass without regression.
