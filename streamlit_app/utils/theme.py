"""
FinPlan Corporate Design System — Enterprise Banking Edition
=============================================================
Bloomberg-terminal modernised · CFO management cockpit quality
Tagetik / Workday Adaptive / Pigment visual language

Full light + dark theme support via CSS custom properties.
All pages import from here — changes propagate automatically.
"""
import streamlit as st


C_NAVY        = "#0F172A"
C_NAVY_MID    = "#1D4ED8"
C_GOLD        = "#C8A96B"
C_POS         = "#15803D"
C_POS_BG      = "#F0FDF4"
C_NEG         = "#DC2626"
C_NEG_BG      = "#FEF2F2"
C_WARN        = "#D97706"
C_WARN_BG     = "#FFFBEB"
C_NEUTRAL     = "#64748B"
C_BORDER      = "#E2E8F0"
C_CARD_BG     = "#FFFFFF"
C_WHITE       = "#FFFFFF"
C_GRAY_LIGHT  = "#F1F5F9"
C_GRAY_MID    = "#94A3B8"

CHART_COLORS  = [
    "#1D4ED8",
    "#C8A96B",
    "#15803D",
    "#DC2626",
    "#64748B",
    "#7C3AED",
    "#0891B2",
    "#059669",
    "#EA580C",
    "#334155",
]
CHART_POS     = "#15803D"
CHART_NEG     = "#DC2626"
CHART_NEUTRAL = "#1D4ED8"
CHART_REF     = "#64748B"

TERM = {
    "actual":       "Realizat",
    "budget":       "Plan",
    "forecast":     "Prognoză",
    "variance":     "Abatere",
    "variance_pct": "Abatere %",
    "ytd":          "Cumulat la zi (YTD)",
    "mtd":          "Luna curentă (MTD)",
    "ebitda":       "EBITDA",
    "revenue":      "Venituri",
    "costs":        "Cheltuieli",
    "margin":       "Marjă",
    "scenario":     "Scenariu",
    "period":       "Perioadă",
    "entity":       "Entitate",
    "department":   "Centru de cost",
    "account":      "Linie bugetară",
    "coverage":     "Acoperire",
}


def _is_dark() -> bool:
    """True when the active Streamlit theme is dark.

    Checks theme.base first (config.toml), then luminance of theme.backgroundColor
    which Streamlit updates dynamically when the user clicks the UI theme toggle.
    """
    try:
        if (st.get_option("theme.base") or "light") == "dark":
            return True
        bg = (st.get_option("theme.backgroundColor") or "").strip().lstrip("#")
        if len(bg) == 6:
            r = int(bg[0:2], 16)
            g = int(bg[2:4], 16)
            b = int(bg[4:6], 16)
            return (0.299 * r + 0.587 * g + 0.114 * b) / 255 < 0.5
    except Exception:
        pass
    return False


def _t() -> dict:
    """Theme token dict for use in inline f-string HTML.

    Usage: tok = _t(); f'background:{tok["card"]};color:{tok["text"]}'
    """
    if _is_dark():
        return {
            "card":       "#0F172A",
            "card_alt":   "#111827",
            "page":       "#020617",
            "border":     "#334155",
            "text":       "#F8FAFC",
            "text_sec":   "#CBD5E1",
            "text_muted": "#64748B",
            "accent":     "#C8A96B",
            "accent_blue":"#60A5FA",
            "shadow":     "0 1px 6px rgba(0,0,0,0.4)",
        }
    return {
        "card":       "#FFFFFF",
        "card_alt":   "#F8FAFC",
        "page":       "#F8FAFC",
        "border":     "#E2E8F0",
        "text":       "#0F172A",
        "text_sec":   "#475569",
        "text_muted": "#94A3B8",
        "accent":     "#C8A96B",
        "accent_blue":"#1D4ED8",
        "shadow":     "0 1px 4px rgba(15,23,42,0.05)",
    }


_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ══════════════════════════════════════════════════════════════════════
   DESIGN TOKENS — Light theme (default)

   Card surfaces use var(--secondary-background-color) from Streamlit so they
   automatically follow the live UI theme toggle without a Python rerun.
   The Python-injected _CSS_DARK_OVERRIDE (when _is_dark() returns True) then
   fine-tunes to our exact enterprise dark palette.
   ══════════════════════════════════════════════════════════════════════ */
:root {
    /* ── Surfaces — use Streamlit's own runtime vars so UI-toggle auto-updates ── */
    --fp-bg-page:         var(--background-color, #F8FAFC);
    --fp-bg-card:         var(--secondary-background-color, #FFFFFF);
    --fp-bg-card-alt:     var(--secondary-background-color, #F8FAFC);
    --fp-bg-elevated:     var(--secondary-background-color, #FFFFFF);
    --fp-bg-hover:        rgba(100,116,139,0.10);
    --fp-bg-header:       #0F172A;
    /* ── Semantic surfaces ── */
    --fp-bg-info:         #EFF6FF;
    --fp-bg-success:      #F0FDF4;
    --fp-bg-warn:         #FFFBEB;
    --fp-bg-danger:       #FEF2F2;
    --fp-bg-purple:       #FAF5FF;
    --fp-bg-neutral:      var(--secondary-background-color, #F8FAFC);

    /* ── Text — chain to Streamlit's own text-color var ── */
    --fp-text-primary:    var(--text-color, #0F172A);
    --fp-text-secondary:  #475569;
    --fp-text-muted:      #94A3B8;
    --fp-text-inverse:    #F8FAFC;
    --fp-text-on-header:  #F8FAFC;

    /* ── Brand ── */
    --fp-accent:          #C8A96B;
    --fp-accent-blue:     #1D4ED8;
    /* ── Semantic colors ── */
    --fp-pos-text:        #15803D;
    --fp-pos-bg:          #F0FDF4;
    --fp-pos-border:      #15803D;
    --fp-neg-text:        #DC2626;
    --fp-neg-bg:          #FEF2F2;
    --fp-neg-border:      #DC2626;
    --fp-warn-text:       #D97706;
    --fp-warn-bg:         #FFFBEB;
    --fp-warn-border:     #D97706;
    --fp-info-text:       #2563EB;
    --fp-info-bg:         #EFF6FF;
    --fp-info-border:     #2563EB;
    --fp-purple-text:     #7C3AED;
    --fp-purple-bg:       #FAF5FF;
    --fp-purple-border:   #7C3AED;

    /* ── Borders ── */
    --fp-border:          rgba(100,116,139,0.25);
    --fp-border-muted:    rgba(100,116,139,0.15);
    --fp-border-strong:   #1D4ED8;

    /* ── Charts ── */
    --fp-chart-bg:        var(--secondary-background-color, #FFFFFF);
    --fp-chart-grid:      rgba(100,116,139,0.20);
    --fp-chart-font:      var(--text-color, #0F172A);
    --fp-chart-tick:      #475569;

    /* ── Shadows ── */
    --fp-shadow-sm:   0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
    --fp-shadow-md:   0 4px 6px -1px rgba(15,23,42,0.08), 0 2px 4px -2px rgba(15,23,42,0.05);
    --fp-shadow-card: 0 1px 4px rgba(15,23,42,0.05);

    /* ── Radii ── */
    --fp-radius-xs:   3px;
    --fp-radius-sm:   5px;
    --fp-radius:      7px;
    --fp-radius-lg:   10px;
    --fp-radius-xl:   14px;
}

/* ══════════════════════════════════════════════════════════════════════
   DESIGN TOKENS — OS-level dark mode fallback
   Fires when the operating system is set to dark mode.
   The Python-injected _CSS_DARK_OVERRIDE also covers Streamlit UI-toggle.
   ══════════════════════════════════════════════════════════════════════ */
@media (prefers-color-scheme: dark) {
    :root {
        --fp-bg-info:         #0C1A3A;
        --fp-bg-success:      #052E16;
        --fp-bg-warn:         #451A03;
        --fp-bg-danger:       #450A0A;
        --fp-bg-purple:       #1E0A3C;
        --fp-bg-header:       #020617;

        --fp-text-secondary:  #CBD5E1;
        --fp-text-muted:      #64748B;
        --fp-text-inverse:    #020617;
        --fp-text-on-header:  #F8FAFC;

        --fp-accent-blue:     #60A5FA;

        --fp-pos-text:        #4ADE80;
        --fp-pos-bg:          #052E16;
        --fp-neg-text:        #F87171;
        --fp-neg-bg:          #450A0A;
        --fp-warn-text:       #FBBF24;
        --fp-warn-bg:         #451A03;
        --fp-info-text:       #60A5FA;
        --fp-info-bg:         #0C1A3A;
        --fp-purple-text:     #A78BFA;
        --fp-purple-bg:       #1E0A3C;

        --fp-border-strong:   #60A5FA;

        --fp-shadow-sm:   0 1px 3px rgba(0,0,0,0.5);
        --fp-shadow-md:   0 4px 12px rgba(0,0,0,0.5);
        --fp-shadow-card: 0 1px 6px rgba(0,0,0,0.4);
    }
}


/* ══════════════════════════════════════════════════════════════════════
   BASE
   ══════════════════════════════════════════════════════════════════════ */
html, body, [class*="css"],
.stApp, .main, .block-container {
    font-family: 'Inter', 'IBM Plex Sans', system-ui, -apple-system, sans-serif !important;
}

/* Page margins */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 4rem !important;
    padding-right: 4rem !important;
    max-width: none !important;
}


/* ══════════════════════════════════════════════════════════════════════
   ══════════════════════════════════════════════════════════════════════ */
/* ══════════════════════════════════════════════════════════════════════
   PAGE HEADER
   ══════════════════════════════════════════════════════════════════════ */
.fp-page-header {
    padding-bottom: 12px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--fp-border);
    display: flex;
    align-items: flex-start;
    gap: 0;
    flex-direction: column;
}

.fp-page-title {
    color: var(--fp-text-primary);
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0;
}

.fp-page-subtitle {
    color: var(--fp-text-secondary);
    font-size: 0.92rem;
    font-weight: 400;
    margin-top: 3px;
    letter-spacing: 0;
}

.fp-header-meta {
    color: var(--fp-accent);
    font-size: 0.80rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.fp-header-meta::before {
    content: '';
    display: inline-block;
    width: 3px;
    height: 14px;
    background: var(--fp-accent);
    border-radius: 2px;
    vertical-align: middle;
}


/* ══════════════════════════════════════════════════════════════════════
   SECTION HEADER
   ══════════════════════════════════════════════════════════════════════ */
.fp-section {
    color: var(--fp-text-primary);
    font-size: 0.86rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    border-bottom: 1px solid var(--fp-border);
    padding-bottom: 7px;
    margin-top: 24px;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 6px;
}


/* ══════════════════════════════════════════════════════════════════════
   KPI CARDS — Corporate Bloomberg / Workday style with icon + gradient
   ══════════════════════════════════════════════════════════════════════ */
.fp-kpi-card {
    background: linear-gradient(135deg, var(--fp-bg-card) 0%, #F8FAFC 100%);
    border: 1px solid var(--fp-border);
    border-left: 4px solid var(--fp-accent-blue);
    border-top: none;
    border-radius: var(--fp-radius);
    padding: 18px 20px 16px;
    min-height: 110px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    box-shadow: var(--fp-shadow-card);
    box-sizing: border-box;
    height: 100%;
    transition: all 0.2s ease;
    position: relative;
    overflow: hidden;
}

.fp-kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    right: 0;
    width: 60px;
    height: 60px;
    border-radius: 0 0 0 60px;
    opacity: 0.04;
    background: var(--fp-accent-blue);
    transition: opacity 0.2s ease;
}

.fp-kpi-card:hover {
    box-shadow: 0 4px 16px rgba(15,23,42,0.10);
    transform: translateY(-1px);
}

.fp-kpi-card:hover::before {
    opacity: 0.08;
}

.fp-kpi-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.fp-kpi-icon {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    flex-shrink: 0;
    background: var(--fp-info-bg, #EFF6FF);
    color: var(--fp-accent-blue);
    border: 1px solid var(--fp-info-border, #BFDBFE);
}

.fp-kpi-label {
    color: var(--fp-text-muted);
    font-size: 0.80rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    flex: 1;
}

/* When no icon header wrapper, keep old spacing */
.fp-kpi-card > .fp-kpi-label {
    margin-bottom: 8px;
}

.fp-kpi-value {
    color: var(--fp-text-primary);
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
}

.fp-kpi-delta-pos {
    color: var(--fp-pos-text);
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--fp-pos-bg, #F0FDF4);
    padding: 3px 8px;
    border-radius: 4px;
    width: fit-content;
}

.fp-kpi-delta-neg {
    color: var(--fp-neg-text);
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--fp-neg-bg, #FEF2F2);
    padding: 3px 8px;
    border-radius: 4px;
    width: fit-content;
}

.fp-kpi-delta-neutral {
    color: var(--fp-text-muted);
    font-size: 0.82rem;
    margin-top: 8px;
    font-weight: 500;
}

/* Variație în interiorul toleranței („în țintă") — culoare reprezentativă albastră */
.fp-kpi-delta-ontarget {
    color: var(--fp-info-text, #1565C0);
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--fp-bg-info, #E3F2FD);
    padding: 3px 8px;
    border-radius: 4px;
    width: fit-content;
}

/* Card accent variants — left border + corner glow */
.fp-kpi-card-accent  { border-left-color: var(--fp-accent); }
.fp-kpi-card-accent::before  { background: var(--fp-accent); }
.fp-kpi-card-accent .fp-kpi-icon { background: #FEF9EF; color: var(--fp-accent); border-color: #E8D5A8; }

.fp-kpi-card-pos     { border-left-color: var(--fp-pos-border); }
.fp-kpi-card-pos::before     { background: var(--fp-pos-border); }
.fp-kpi-card-pos .fp-kpi-icon { background: var(--fp-pos-bg); color: var(--fp-pos-text); border-color: var(--fp-pos-border); }

.fp-kpi-card-neg     { border-left-color: var(--fp-neg-border); }
.fp-kpi-card-neg::before     { background: var(--fp-neg-border); }
.fp-kpi-card-neg .fp-kpi-icon { background: var(--fp-neg-bg); color: var(--fp-neg-text); border-color: var(--fp-neg-border); }

.fp-kpi-card-warn    { border-left-color: var(--fp-warn-border); }
.fp-kpi-card-warn::before    { background: var(--fp-warn-border); }
.fp-kpi-card-warn .fp-kpi-icon { background: var(--fp-warn-bg); color: var(--fp-warn-text); border-color: var(--fp-warn-border); }

.fp-kpi-card-info    { border-left-color: var(--fp-info-border); }
.fp-kpi-card-info::before    { background: var(--fp-info-border); }

.fp-kpi-card-purple  { border-left-color: var(--fp-purple-border); }
.fp-kpi-card-purple::before  { background: var(--fp-purple-border); }
.fp-kpi-card-purple .fp-kpi-icon { background: var(--fp-purple-bg, #F5F3FF); color: var(--fp-purple-text, #7C3AED); border-color: var(--fp-purple-border, #C4B5FD); }


/* ══════════════════════════════════════════════════════════════════════
   STREAMLIT NATIVE METRIC — override to match KPI card style
   ══════════════════════════════════════════════════════════════════════ */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, var(--fp-bg-card) 0%, #F8FAFC 100%) !important;
    border: 1px solid var(--fp-border) !important;
    border-left: 4px solid var(--fp-accent-blue) !important;
    border-top: none !important;
    border-radius: var(--fp-radius) !important;
    padding: 16px 18px 14px !important;
    box-shadow: var(--fp-shadow-card) !important;
    transition: all 0.2s ease !important;
}

[data-testid="metric-container"]:hover {
    box-shadow: 0 4px 16px rgba(15,23,42,0.10) !important;
    transform: translateY(-1px);
}

[data-testid="metric-container"] label {
    color: var(--fp-text-muted) !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--fp-text-primary) !important;
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    font-variant-numeric: tabular-nums !important;
}

[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}


/* ══════════════════════════════════════════════════════════════════════
   STATUS PILLS — Workflow statuses
   ══════════════════════════════════════════════════════════════════════ */
.fp-status-draft {
    background: var(--fp-bg-neutral);
    color: var(--fp-text-secondary);
    border: 1px solid var(--fp-border);
    font-size: 0.80rem;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    letter-spacing: 0.03em;
}

.fp-status-submitted {
    background: var(--fp-info-bg);
    color: var(--fp-info-text);
    border: 1px solid var(--fp-info-border);
    font-size: 0.80rem;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    letter-spacing: 0.03em;
}

.fp-status-review {
    background: var(--fp-warn-bg);
    color: var(--fp-warn-text);
    border: 1px solid var(--fp-warn-border);
    font-size: 0.80rem;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    letter-spacing: 0.03em;
}

.fp-status-approved {
    background: var(--fp-pos-bg);
    color: var(--fp-pos-text);
    border: 1px solid var(--fp-pos-border);
    font-size: 0.80rem;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    letter-spacing: 0.03em;
}

.fp-status-rejected {
    background: var(--fp-neg-bg);
    color: var(--fp-neg-text);
    border: 1px solid var(--fp-neg-border);
    font-size: 0.80rem;
    font-weight: 600;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    white-space: nowrap;
    letter-spacing: 0.03em;
}


/* ══════════════════════════════════════════════════════════════════════
   VARIANCE BADGES
   ══════════════════════════════════════════════════════════════════════ */
.fp-badge-pos {
    background: var(--fp-pos-bg);
    color: var(--fp-pos-text);
    border: 1px solid var(--fp-pos-border);
    font-weight: 700;
    font-size: 0.83rem;
    padding: 2px 9px;
    border-radius: var(--fp-radius-xs);
    display: inline-block;
    font-variant-numeric: tabular-nums;
}

.fp-badge-neg {
    background: var(--fp-neg-bg);
    color: var(--fp-neg-text);
    border: 1px solid var(--fp-neg-border);
    font-weight: 700;
    font-size: 0.83rem;
    padding: 2px 9px;
    border-radius: var(--fp-radius-xs);
    display: inline-block;
    font-variant-numeric: tabular-nums;
}

.fp-badge-warn {
    background: var(--fp-warn-bg);
    color: var(--fp-warn-text);
    border: 1px solid var(--fp-warn-border);
    font-weight: 700;
    font-size: 0.83rem;
    padding: 2px 9px;
    border-radius: var(--fp-radius-xs);
    display: inline-block;
    font-variant-numeric: tabular-nums;
}

.fp-badge-neutral {
    background: var(--fp-bg-neutral);
    color: var(--fp-text-secondary);
    border: 1px solid var(--fp-border);
    font-size: 0.83rem;
    padding: 2px 9px;
    border-radius: var(--fp-radius-xs);
    display: inline-block;
}

.fp-badge-info {
    background: var(--fp-info-bg);
    color: var(--fp-info-text);
    border: 1px solid var(--fp-info-border);
    font-weight: 600;
    font-size: 0.83rem;
    padding: 2px 9px;
    border-radius: var(--fp-radius-xs);
    display: inline-block;
}


/* ══════════════════════════════════════════════════════════════════════
   FINANCIAL TABLE HEADER
   ══════════════════════════════════════════════════════════════════════ */
.fp-table-header {
    background: var(--fp-bg-header);
    color: var(--fp-text-on-header);
    font-size: 0.80rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 9px 12px;
    white-space: nowrap;
}

.fp-neg { color: var(--fp-neg-text); font-weight: 700; font-variant-numeric: tabular-nums; }
.fp-pos { color: var(--fp-pos-text); font-weight: 700; font-variant-numeric: tabular-nums; }


/* ══════════════════════════════════════════════════════════════════════
   STREAMLIT DATAFRAME — enterprise table look
   ══════════════════════════════════════════════════════════════════════ */
[data-testid="stDataFrame"] {
    border-radius: var(--fp-radius) !important;
    overflow: hidden !important;
    border: 1px solid var(--fp-border) !important;
}

/* ══════════════════════════════════════════════════════════════════════
   BUTTONS — corporate style
   ══════════════════════════════════════════════════════════════════════ */
.stButton > button {
    border-radius: var(--fp-radius-sm) !important;
    font-size: 0.90rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    border: 1px solid var(--fp-border) !important;
    background: var(--fp-bg-card) !important;
    color: var(--fp-text-primary) !important;
    transition: all 0.12s ease !important;
    padding: 6px 16px !important;
    height: auto !important;
    min-height: 36px !important;
}

.stButton > button:hover {
    background: var(--fp-bg-hover) !important;
    border-color: var(--fp-border-strong) !important;
    color: var(--fp-accent-blue) !important;
}

/* Primary button — Secondary Blue */
.stButton > button[kind="primary"],
.stButton > button[data-testid*="primary"] {
    background: var(--fp-accent-blue) !important;
    color: #FFFFFF !important;
    border-color: var(--fp-accent-blue) !important;
}

.stButton > button[kind="primary"]:hover {
    background: #1E40AF !important;
    border-color: #1E40AF !important;
    color: #FFFFFF !important;
}


/* ══════════════════════════════════════════════════════════════════════
   TABS — enterprise navigation tabs
   ══════════════════════════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 2px solid var(--fp-border) !important;
    gap: 0 !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    color: var(--fp-text-secondary) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    padding: 10px 20px !important;
    margin-bottom: -2px !important;
    border-radius: 0 !important;
    transition: all 0.12s ease !important;
    letter-spacing: 0.01em !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--fp-text-primary) !important;
    background: var(--fp-bg-hover) !important;
}

.stTabs [aria-selected="true"] {
    color: var(--fp-accent-blue) !important;
    border-bottom-color: var(--fp-accent-blue) !important;
    font-weight: 600 !important;
}


/* ══════════════════════════════════════════════════════════════════════
   EXPANDERS
   ══════════════════════════════════════════════════════════════════════ */
.streamlit-expanderHeader {
    color: var(--fp-text-primary) !important;
    font-weight: 600 !important;
    font-size: 0.93rem !important;
    background: var(--fp-bg-card) !important;
    border-radius: var(--fp-radius-sm) !important;
}

.streamlit-expanderContent {
    border-top: 1px solid var(--fp-border) !important;
}

[data-testid="stExpander"] {
    border: 1px solid var(--fp-border) !important;
    border-radius: var(--fp-radius) !important;
    background: var(--fp-bg-card) !important;
    box-shadow: var(--fp-shadow-card) !important;
    margin-bottom: 8px !important;
}


/* ══════════════════════════════════════════════════════════════════════
   FORM INPUTS — corporate inputs
   ══════════════════════════════════════════════════════════════════════ */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: var(--fp-radius-sm) !important;
    border: 1px solid var(--fp-border) !important;
    background: var(--fp-bg-card) !important;
    color: var(--fp-text-primary) !important;
    font-size: 0.93rem !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    transition: border-color 0.12s ease !important;
}

.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--fp-accent-blue) !important;
    box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.12) !important;
}

.stTextInput label, .stNumberInput label,
.stTextArea label, .stSelectbox label,
.stMultiSelect label, .stSlider label,
.stCheckbox label, .stRadio label {
    color: var(--fp-text-secondary) !important;
    font-size: 0.87rem !important;
    font-weight: 600 !important;
}

/* Selectbox dropdown */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    border-radius: var(--fp-radius-sm) !important;
    border-color: var(--fp-border) !important;
}


/* ══════════════════════════════════════════════════════════════════════
   GENERIC CONTENT CARDS — fp-card and semantic variants
   Use these classes on any <div> that should look like a card surface.
   ══════════════════════════════════════════════════════════════════════ */
.fp-card {
    background: var(--fp-bg-card);
    border: 1px solid var(--fp-border);
    border-radius: var(--fp-radius-lg);
    padding: 16px 20px;
    box-shadow: var(--fp-shadow-card);
    color: var(--fp-text-primary);
    margin-bottom: 12px;
}
.fp-card:hover { box-shadow: var(--fp-shadow-md); }

/* Accent-top variants */
.fp-card-accent  { border-top: 3px solid var(--fp-accent); }
.fp-card-blue    { border-top: 3px solid var(--fp-accent-blue); }
.fp-card-green   { border-top: 3px solid var(--fp-pos-border); }
.fp-card-red     { border-top: 3px solid var(--fp-neg-border); }
.fp-card-warn    { border-top: 3px solid var(--fp-warn-border); }
.fp-card-purple  { border-top: 3px solid var(--fp-purple-border); }

/* Semantic tinted cards */
.fp-card-info-tinted {
    background: var(--fp-bg-info);
    border: 1px solid var(--fp-info-border);
    color: var(--fp-info-text);
    border-radius: var(--fp-radius-lg);
    padding: 14px 18px;
}
.fp-card-success-tinted {
    background: var(--fp-bg-success);
    border: 1px solid var(--fp-pos-border);
    color: var(--fp-pos-text);
    border-radius: var(--fp-radius-lg);
    padding: 14px 18px;
}
.fp-card-warn-tinted {
    background: var(--fp-bg-warn);
    border: 1px solid var(--fp-warn-border);
    color: var(--fp-warn-text);
    border-radius: var(--fp-radius-lg);
    padding: 14px 18px;
}
.fp-card-danger-tinted {
    background: var(--fp-bg-danger);
    border: 1px solid var(--fp-neg-border);
    color: var(--fp-neg-text);
    border-radius: var(--fp-radius-lg);
    padding: 14px 18px;
}
.fp-card-navy {
    background: var(--fp-bg-header);
    border: 1px solid var(--fp-border);
    color: var(--fp-text-on-header);
    border-radius: var(--fp-radius-lg);
    padding: 14px 18px;
}

/* Card inner elements */
.fp-card-label {
    color: var(--fp-text-muted);
    font-size: 0.80rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}
.fp-card-title {
    color: var(--fp-text-primary);
    font-size: 1.03rem;
    font-weight: 700;
    margin-bottom: 4px;
}
.fp-card-divider {
    height: 1px;
    background: var(--fp-border);
    margin: 10px 0;
}

/* Table header row that works in both themes */
.fp-th {
    background: var(--fp-bg-header);
    color: var(--fp-text-on-header);
}
.fp-tr-total {
    background: var(--fp-bg-header);
    color: var(--fp-text-on-header);
    font-weight: 700;
}
.fp-tr-body {
    border-bottom: 1px solid var(--fp-border);
    color: var(--fp-text-primary);
}
.fp-tr-body:hover { background: var(--fp-bg-hover); }


/* ══════════════════════════════════════════════════════════════════════
   ALERT BOXES — Streamlit native st.info / st.success etc.
   ══════════════════════════════════════════════════════════════════════ */
[data-testid="stAlert"] {
    border-radius: var(--fp-radius) !important;
    font-size: 0.92rem !important;
}


/* ══════════════════════════════════════════════════════════════════════
   CUSTOM INFORMATION PANELS
   ══════════════════════════════════════════════════════════════════════ */
.fp-info-box {
    background: var(--fp-bg-info);
    border: 1px solid var(--fp-info-border);
    border-left: 4px solid var(--fp-info-border);
    border-radius: var(--fp-radius);
    padding: 12px 16px;
    color: var(--fp-info-text);
    font-size: 0.92rem;
    margin-bottom: 10px;
    line-height: 1.5;
}

.fp-success-box {
    background: var(--fp-pos-bg);
    border: 1px solid var(--fp-pos-border);
    border-left: 4px solid var(--fp-pos-border);
    border-radius: var(--fp-radius);
    padding: 12px 16px;
    color: var(--fp-pos-text);
    font-size: 0.92rem;
    margin-bottom: 10px;
    line-height: 1.5;
}

.fp-warn-box {
    background: var(--fp-warn-bg);
    border: 1px solid var(--fp-warn-border);
    border-left: 4px solid var(--fp-warn-border);
    border-radius: var(--fp-radius);
    padding: 12px 16px;
    color: var(--fp-warn-text);
    font-size: 0.92rem;
    margin-bottom: 10px;
    line-height: 1.5;
}

.fp-danger-box {
    background: var(--fp-neg-bg);
    border: 1px solid var(--fp-neg-border);
    border-left: 4px solid var(--fp-neg-border);
    border-radius: var(--fp-radius);
    padding: 12px 16px;
    color: var(--fp-neg-text);
    font-size: 0.92rem;
    margin-bottom: 10px;
    line-height: 1.5;
}

.fp-neutral-box {
    background: var(--fp-bg-neutral);
    border: 1px solid var(--fp-border);
    border-left: 4px solid var(--fp-border-muted);
    border-radius: var(--fp-radius);
    padding: 12px 16px;
    color: var(--fp-text-secondary);
    font-size: 0.92rem;
    margin-bottom: 10px;
    line-height: 1.5;
}


/* ══════════════════════════════════════════════════════════════════════
   SCENARIO TOPBAR (the RF/BDG selector bar in filters.py)
   ══════════════════════════════════════════════════════════════════════ */
.fp-topbar {
    background: var(--fp-bg-card);
    border: 1px solid var(--fp-border);
    border-radius: var(--fp-radius);
    padding: 10px 16px;
    margin-bottom: 16px;
    box-shadow: var(--fp-shadow-card);
}


/* ══════════════════════════════════════════════════════════════════════
   WORKFLOW TIMELINE STEPPER
   ══════════════════════════════════════════════════════════════════════ */
.fp-workflow-step {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
}

.fp-workflow-step-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}

.fp-workflow-step-dot.active  { background: var(--fp-accent-blue); }
.fp-workflow-step-dot.done    { background: var(--fp-pos-border); }
.fp-workflow-step-dot.pending { background: var(--fp-border); }


/* ══════════════════════════════════════════════════════════════════════
   DIVIDERS
   ══════════════════════════════════════════════════════════════════════ */
.fp-divider {
    height: 1px;
    background: var(--fp-border);
    margin: 14px 0;
    border: none;
}

.fp-divider-strong {
    height: 2px;
    background: linear-gradient(to right, var(--fp-accent-blue), transparent);
    margin: 16px 0;
    border: none;
}


/* ══════════════════════════════════════════════════════════════════════
   EMPTY STATES
   ══════════════════════════════════════════════════════════════════════ */
.fp-empty-state {
    text-align: center;
    padding: 40px 20px;
    color: var(--fp-text-muted);
}

.fp-empty-state-icon {
    font-size: 2rem;
    margin-bottom: 10px;
    opacity: 0.5;
}

.fp-empty-state-title {
    font-size: 1.0rem;
    font-weight: 600;
    color: var(--fp-text-secondary);
    margin-bottom: 4px;
}

.fp-empty-state-desc {
    font-size: 0.88rem;
    color: var(--fp-text-muted);
}


/* ══════════════════════════════════════════════════════════════════════
   SIDEBAR — navigație lizibilă, fără fundal colorat
   ══════════════════════════════════════════════════════════════════════ */

/* Container sidebar */
[data-testid="stSidebar"] {
    border-right: 1px solid var(--fp-border) !important;
}

/* Text generic în sidebar */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--fp-text-primary) !important;
    font-size: 1.0rem !important;
}

/* ── Link-uri de navigație ── */
[data-testid="stSidebarNavLink"] {
    border-radius: var(--fp-radius-sm) !important;
    padding: 8px 14px !important;
    margin: 2px 6px !important;
    background: transparent !important;
    transition: color 0.12s ease !important;
    opacity: 1 !important;
}

/* Text link — mare, clar lizibil */
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavLink"] p {
    font-size: 1.05rem !important;
    font-weight: 500 !important;
    color: var(--fp-text-secondary) !important;
    opacity: 1 !important;
    letter-spacing: 0 !important;
}

/* Hover — doar schimbare culoare, fără fundal */
[data-testid="stSidebarNavLink"]:hover {
    background: transparent !important;
}
[data-testid="stSidebarNavLink"]:hover span,
[data-testid="stSidebarNavLink"]:hover p {
    color: var(--fp-text-primary) !important;
    font-weight: 600 !important;
}

/* Pagina activă — doar text bold + culoare accent, fără fundal */
[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"][aria-selected="true"] {
    background: transparent !important;
}
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] p,
[data-testid="stSidebarNavLink"][aria-selected="true"] span,
[data-testid="stSidebarNavLink"][aria-selected="true"] p {
    color: var(--fp-accent-blue) !important;
    font-weight: 700 !important;
}

/* Label-uri de secțiune în sidebar */
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: var(--fp-text-muted) !important;
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

/* Labels input din sidebar */
[data-testid="stSidebar"] label {
    color: var(--fp-text-secondary) !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] .stSelectbox > div > div,
[data-testid="stSidebar"] .stMultiSelect > div > div {
    font-size: 0.98rem !important;
}


/* ══════════════════════════════════════════════════════════════════════
   SCROLLBARS — subtle enterprise style
   ══════════════════════════════════════════════════════════════════════ */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: var(--fp-border-muted);
    border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--fp-text-muted);
}


/* ══════════════════════════════════════════════════════════════════════
   PROGRESS / LOADING
   ══════════════════════════════════════════════════════════════════════ */
.stProgress > div > div > div > div {
    background: var(--fp-accent-blue) !important;
    border-radius: 2px !important;
}

.stProgress > div > div > div {
    background: var(--fp-border) !important;
    border-radius: 2px !important;
}


/* ══════════════════════════════════════════════════════════════════════
   MISCELLANEOUS STREAMLIT OVERRIDES
   ══════════════════════════════════════════════════════════════════════ */

/* Remove red asterisk on required — cleaner look */
.stTextInput [data-testid="InputInstructions"],
.stTextArea [data-testid="InputInstructions"] {
    font-size: 0.78rem;
    color: var(--fp-text-muted);
}

/* Checkbox */
.stCheckbox [data-testid="stCheckbox"] label {
    font-size: 0.90rem !important;
    color: var(--fp-text-secondary) !important;
}

/* Radio buttons */
.stRadio [data-testid="stRadio"] label {
    font-size: 0.90rem !important;
    color: var(--fp-text-secondary) !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--fp-accent-blue) !important;
}

/* Code blocks */
code, pre, .stCode {
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace !important;
    font-size: 0.87rem !important;
}

/* Horizontal rule */
hr {
    border: none !important;
    border-top: 1px solid var(--fp-border) !important;
    margin: 16px 0 !important;
}

/* Caption text */
.stCaption, [data-testid="stCaptionContainer"] {
    color: var(--fp-text-muted) !important;
    font-size: 0.83rem !important;
}

</style>
"""


_CSS_DARK_OVERRIDE = """<style>
:root {
    /* Surface overrides with exact enterprise-dark palette */
    --fp-bg-page:         #020617 !important;
    --fp-bg-card:         #0F172A !important;
    --fp-bg-card-alt:     #111827 !important;
    --fp-bg-elevated:     #111827 !important;
    --fp-bg-hover:        #1E293B !important;
    --fp-bg-header:       #020617 !important;
    --fp-bg-neutral:      #111827 !important;

    --fp-bg-info:         #0C1A3A !important;
    --fp-bg-success:      #052E16 !important;
    --fp-bg-warn:         #451A03 !important;
    --fp-bg-danger:       #450A0A !important;
    --fp-bg-purple:       #1E0A3C !important;

    --fp-text-primary:    #F8FAFC !important;
    --fp-text-secondary:  #CBD5E1 !important;
    --fp-text-muted:      #64748B !important;
    --fp-text-inverse:    #020617 !important;

    --fp-accent-blue:     #60A5FA !important;

    --fp-pos-text:        #4ADE80 !important;
    --fp-pos-bg:          #052E16 !important;
    --fp-neg-text:        #F87171 !important;
    --fp-neg-bg:          #450A0A !important;
    --fp-warn-text:       #FBBF24 !important;
    --fp-warn-bg:         #451A03 !important;
    --fp-info-text:       #60A5FA !important;
    --fp-info-bg:         #0C1A3A !important;
    --fp-purple-text:     #A78BFA !important;
    --fp-purple-bg:       #1E0A3C !important;

    --fp-border:          #334155 !important;
    --fp-border-muted:    #1E293B !important;
    --fp-border-strong:   #60A5FA !important;

    --fp-chart-bg:        #0F172A !important;
    --fp-chart-grid:      #334155 !important;
    --fp-chart-font:      #F8FAFC !important;
    --fp-chart-tick:      #CBD5E1 !important;

    --fp-shadow-sm:   0 1px 3px rgba(0,0,0,0.5) !important;
    --fp-shadow-md:   0 4px 12px rgba(0,0,0,0.5) !important;
    --fp-shadow-card: 0 1px 6px rgba(0,0,0,0.4) !important;
}

/* Direct class overrides — belt-and-suspenders in case var() resolution
   still picks up stale light values from Streamlit's initial paint. */
.fp-kpi-card,
[data-testid="metric-container"] {
    background: #0F172A !important;
    border-color: #334155 !important;
    color: #F8FAFC !important;
}
.fp-kpi-label,
[data-testid="metric-container"] label {
    color: #64748B !important;
}
.fp-kpi-value,
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}
.fp-card {
    background: #0F172A !important;
    border-color: #334155 !important;
    color: #F8FAFC !important;
}
.fp-card-info-tinted  { background: #0C1A3A !important; }
.fp-card-success-tinted { background: #052E16 !important; }
.fp-card-warn-tinted  { background: #451A03 !important; }
.fp-card-danger-tinted { background: #450A0A !important; }
[data-testid="stExpander"] { background: #0F172A !important; border-color: #334155 !important; }
.streamlit-expanderHeader { background: #0F172A !important; color: #F8FAFC !important; }
.stButton > button { background: #0F172A !important; color: #F8FAFC !important; border-color: #334155 !important; }
/* Sidebar dark mode */
[data-testid="stSidebar"] { border-right-color: #334155 !important; }
[data-testid="stSidebarNavLink"] { background: transparent !important; }
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavLink"] p { color: #94A3B8 !important; }
[data-testid="stSidebarNavLink"]:hover { background: transparent !important; }
[data-testid="stSidebarNavLink"]:hover span,
[data-testid="stSidebarNavLink"]:hover p { color: #F8FAFC !important; font-weight: 600 !important; }
[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"][aria-selected="true"] { background: transparent !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] p,
[data-testid="stSidebarNavLink"][aria-selected="true"] span,
[data-testid="stSidebarNavLink"][aria-selected="true"] p { color: #60A5FA !important; font-weight: 700 !important; }
[data-testid="stSidebar"] label { color: #CBD5E1 !important; }
</style>"""


def apply_theme() -> None:
    """Injectează CSS-ul global. Apelează la începutul fiecărei pagini."""
    st.markdown(_CSS, unsafe_allow_html=True)
    if _is_dark():
        st.markdown(_CSS_DARK_OVERRIDE, unsafe_allow_html=True)



def page_header(
    title: str,
    subtitle: str = "",
    scenario: str = "",
    period: str = "",
    right_info: str = "",
    icon: str = "",
) -> None:
    """Header standardizat pentru toate paginile — enterprise grade."""
    meta_parts = []
    if scenario:   meta_parts.append(f"Scenariu: <b>{scenario}</b>")
    if period:     meta_parts.append(f"Perioadă: <b>{period}</b>")
    if right_info: meta_parts.append(right_info)
    meta_html = "  ·  ".join(meta_parts)
    meta_div  = f'<div class="fp-header-meta">{meta_html}</div>' if meta_html else ""
    sub_div   = f'<p class="fp-page-subtitle">{subtitle}</p>' if subtitle else ""
    icon_span = (
        f'<span style="margin-right:10px;font-size:1.3rem;vertical-align:middle;'
        f'opacity:0.75">{icon}</span>'
    ) if icon else ""
    st.markdown(
        f'<div class="fp-page-header">'
        f'{meta_div}'
        f'<h1 class="fp-page-title">{icon_span}{title}</h1>'
        f'{sub_div}'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, icon: str = "") -> None:
    """Header secțiune standardizat."""
    prefix = f'<span style="opacity:0.7">{icon}</span>&nbsp;' if icon else ""
    st.markdown(f'<div class="fp-section">{prefix}{title}</div>', unsafe_allow_html=True)


def kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_positive: bool | None = None,
    accent: str = "default",
    help_text: str = "",
    source_tag: str = "",
    icon: str = "",
) -> None:
    """Card KPI corporate — Bloomberg / Workday Adaptive style cu icon opțional."""
    card_cls = "fp-kpi-card"
    if accent == "gold":    card_cls += " fp-kpi-card-accent"
    elif accent == "pos":   card_cls += " fp-kpi-card-pos"
    elif accent == "neg":   card_cls += " fp-kpi-card-neg"
    elif accent == "warn":  card_cls += " fp-kpi-card-warn"
    elif accent == "info":  card_cls += " fp-kpi-card-info"
    elif accent == "purple":card_cls += " fp-kpi-card-purple"

    if delta:
        if delta_positive == "ontarget":
            delta_html = f'<div class="fp-kpi-delta-ontarget">◆ {delta}</div>'
        elif delta_positive is True:
            delta_html = f'<div class="fp-kpi-delta-pos">▲ {delta}</div>'
        elif delta_positive is False:
            delta_html = f'<div class="fp-kpi-delta-neg">▼ {delta}</div>'
        else:
            delta_html = f'<div class="fp-kpi-delta-neutral">{delta}</div>'
    else:
        delta_html = '<div class="fp-kpi-delta-neutral" style="min-height:16px"></div>'

    tag_html = ""
    if source_tag:
        tag_html = (
            f'<div style="margin-top:6px">'
            f'<span style="background:var(--fp-bg-neutral);color:var(--fp-text-muted);'
            f'font-size:0.65rem;font-weight:600;padding:1px 7px;border-radius:3px;'
            f'text-transform:uppercase;letter-spacing:0.06em">{source_tag}</span>'
            f'</div>'
        )

    title_attr = f' title="{help_text}"' if help_text else ""

    if icon:
        header_html = (
            f'<div class="fp-kpi-header">'
            f'<div class="fp-kpi-icon">{icon}</div>'
            f'<div class="fp-kpi-label">{label}</div>'
            f'</div>'
        )
    else:
        header_html = f'<div class="fp-kpi-label">{label}</div>'

    st.markdown(
        f'<div class="{card_cls}"{title_attr}>'
        f'{header_html}'
        f'<div class="fp-kpi-value">{value}</div>'
        f'{delta_html}'
        f'{tag_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def kpi_card_empty(label: str, accent: str = "default") -> None:
    """Card KPI gol — afișat când nu există date."""
    card_cls = "fp-kpi-card"
    if accent == "gold": card_cls += " fp-kpi-card-accent"
    st.markdown(
        f'<div class="{card_cls}" style="opacity:0.45">'
        f'<div class="fp-kpi-label">{label}</div>'
        f'<div class="fp-kpi-value" style="color:var(--fp-text-muted)">—</div>'
        f'<div class="fp-kpi-delta-neutral" style="min-height:16px;font-size:0.70rem">Fără date</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def variance_badge(
    value: float,
    pct: float | None = None,
    threshold_warn: float = 5.0,
    threshold_bad: float = 15.0,
) -> str:
    """HTML badge varianță cu culoare semantică."""
    arrow = "▲" if value >= 0 else "▼"
    pct_str = f" ({pct:+.1f}%)" if pct is not None else ""
    val_str = fmt_fin(abs(value))
    text = f"{arrow} {val_str}{pct_str}"

    abs_pct = abs(pct) if pct is not None else 0
    if abs_pct < threshold_warn:
        cls = "fp-badge-pos" if value >= 0 else "fp-badge-neg"
    elif abs_pct < threshold_bad:
        cls = "fp-badge-warn"
    else:
        cls = "fp-badge-neg" if value < 0 else "fp-badge-pos"

    return f'<span class="{cls}">{text}</span>'


def status_badge(status: str) -> str:
    """HTML pentru status workflow — pill style."""
    icons = {
        "Draft":     "○",
        "Submis":    "◎",
        "În analiză":"◉",
        "Aprobat":   "●",
        "Respins":   "✕",
    }
    cls_map = {
        "Draft":     "fp-status-draft",
        "Submis":    "fp-status-submitted",
        "În analiză":"fp-status-review",
        "Aprobat":   "fp-status-approved",
        "Respins":   "fp-status-rejected",
    }
    icon = icons.get(status, "○")
    cls  = cls_map.get(status, "fp-status-draft")
    return f'<span class="{cls}">{icon} {status}</span>'


def status_pill(status: str, scenario_code: str = "") -> str:
    """HTML pill compact pentru status scenariu în topbar / header."""
    VAR_MAP = {
        "Draft":     ("var(--fp-text-secondary)", "var(--fp-bg-neutral)",  "var(--fp-border)"),
        "Submitted": ("var(--fp-info-text)",       "var(--fp-info-bg)",    "var(--fp-info-border)"),
        "In Review": ("var(--fp-warn-text)",       "var(--fp-warn-bg)",    "var(--fp-warn-border)"),
        "Review":    ("var(--fp-warn-text)",       "var(--fp-warn-bg)",    "var(--fp-warn-border)"),
        "Approved":  ("var(--fp-pos-text)",        "var(--fp-pos-bg)",     "var(--fp-pos-border)"),
        "Rejected":  ("var(--fp-neg-text)",        "var(--fp-neg-bg)",     "var(--fp-neg-border)"),
        "Activ":     ("var(--fp-info-text)",       "var(--fp-info-bg)",    "var(--fp-info-border)"),
    }
    txt_c, bg_c, bdr_c = VAR_MAP.get(status, ("var(--fp-text-secondary)", "var(--fp-bg-neutral)", "var(--fp-border)"))
    label = f"{scenario_code}&nbsp;&nbsp;" if scenario_code else ""
    return (
        f'<span style="background:{bg_c};color:{txt_c};border:1px solid {bdr_c};'
        f'font-size:0.70rem;font-weight:600;padding:2px 10px;border-radius:20px;'
        f'display:inline-block;letter-spacing:0.04em;white-space:nowrap">'
        f'{label}{status}</span>'
    )



def card_row_html(*items: tuple) -> str:
    """Redă N coloane (label, valoare) ca un grid HTML compact.

    Label: 0.78rem uppercase muted.
    Valoare: 1.5rem bold — același look ca st.metric dar fără padding-ul lui.

    Utilizare::

        st.markdown(card_row_html(
            ("Entitate", "FAB"), ("Tip", "growth_pct"), ("Valoare", "+3.0%"),
        ), unsafe_allow_html=True)
    """
    cols = "".join(
        f'<div style="min-width:0">'
        f'<div style="font-size:0.78rem;color:var(--fp-text-muted);text-transform:uppercase;'
        f'letter-spacing:0.04em;margin-bottom:3px">{lbl}</div>'
        f'<div style="font-size:1.5rem;font-weight:600;overflow:hidden;'
        f'text-overflow:ellipsis;white-space:nowrap" title="{val}">{val}</div>'
        f'</div>'
        for lbl, val in items
    )
    n = len(items)
    return (
        f'<div style="display:grid;grid-template-columns:repeat({n},1fr);'
        f'gap:10px;padding:4px 0 6px">{cols}</div>'
    )



def fmt_fin(value: float | None, unit: str = "M", decimals: int = 1, currency: str = "AED") -> str:
    """Formatare număr financiar. unit: '' = brut, 'K' = mii, 'M' = milioane."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"

    divisor = {"K": 1_000, "M": 1_000_000, "": 1}.get(unit, 1_000)
    scaled = v / divisor

    if decimals == 0:
        formatted = f"{abs(scaled):,.0f}".replace(",", ".")
    else:
        formatted = f"{abs(scaled):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    suffix = f" {unit}" if unit else ""
    result = f"{currency} {formatted}{suffix}" if currency else f"{formatted}{suffix}"
    return f"({result})" if v < 0 else result


def fmt_pct(value: float | None, decimals: int = 1) -> str:
    """Formatare procent. Ex: +8,3% sau (3,2%)"""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    formatted = f"{abs(v):.{decimals}f}".replace(".", ",")
    sign = "+" if v >= 0 else ""
    return f"{sign}{formatted}%" if v >= 0 else f"({formatted}%)"


def fmt_var(value: float | None, pct: float | None = None) -> str:
    """Varianță cu săgeată și opțional procent."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    arrow = "▲" if v >= 0 else "▼"
    val_str = fmt_fin(v)
    pct_str = f"  {fmt_pct(pct)}" if pct is not None else ""
    return f"{arrow} {val_str}{pct_str}"


def fmt_plain(value: float | None, decimals: int = 0) -> str:
    """Număr simplu fără monedă, cu separator mii punct."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if decimals == 0:
        return f"{v:,.0f}".replace(",", ".")
    return f"{v:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def color_value(value: float | None, html: bool = True) -> str:
    """Valoarea colorată semantic (pozitiv/negativ) în HTML sau text simplu."""
    if value is None:
        return "—"
    v = float(value)
    formatted = fmt_fin(v)
    if not html:
        return formatted
    color = "var(--fp-pos-text)" if v >= 0 else "var(--fp-neg-text)"
    return f'<span style="color:{color};font-weight:700;font-variant-numeric:tabular-nums">{formatted}</span>'


CHART_LAYOUT = dict(
    plot_bgcolor=C_WHITE,
    paper_bgcolor=C_WHITE,
    font=dict(family="Inter, IBM Plex Sans, system-ui", size=11, color=C_NAVY),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(
        orientation="h",
        y=-0.18,
        x=0,
        font=dict(size=10),
        bgcolor="rgba(0,0,0,0)",
    ),
    xaxis=dict(
        gridcolor=C_BORDER,
        linecolor=C_BORDER,
        tickfont=dict(size=10, color=C_NEUTRAL),
        title_font=dict(size=10, color=C_NEUTRAL),
    ),
    yaxis=dict(
        gridcolor=C_BORDER,
        linecolor=C_BORDER,
        tickfont=dict(size=10, color=C_NEUTRAL),
        title_font=dict(size=10, color=C_NEUTRAL),
    ),
)


def apply_chart_layout(fig, title: str = "", height: int = 380) -> None:
    """Aplică layout-ul standard pe orice figură Plotly, adaptat la tema curentă."""
    dark = _is_dark()
    if dark:
        bg         = "#020617"
        grid_color = "#334155"
        font_color = "#F8FAFC"
        tick_color = "#CBD5E1"
    else:
        bg         = "#FFFFFF"
        grid_color = "#E2E8F0"
        font_color = "#0F172A"
        tick_color = "#475569"

    axis_style = dict(
        gridcolor=grid_color,
        linecolor=grid_color,
        tickfont=dict(size=10, color=tick_color),
        title_font=dict(size=10, color=tick_color),
    )
    layout = dict(
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(family="Inter, IBM Plex Sans, system-ui", size=11, color=font_color),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(
            orientation="h",
            y=-0.18,
            x=0,
            font=dict(size=10, color=tick_color),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=axis_style,
        yaxis=axis_style,
        height=height,
    )
    if title:
        layout["title"] = dict(
            text=title,
            font=dict(size=12, color=font_color, family="Inter, IBM Plex Sans, system-ui"),
            x=0,
            xanchor="left",
        )
    fig.update_layout(**layout)



def skeleton_chart(
    title: str = "",
    height: int = 320,
    message: str = "Nu există date pentru filtrele selectate",
) -> None:
    """Grafic placeholder cu mesaj informativ — nu lasă pagina goală."""
    import plotly.graph_objects as go
    dark  = _is_dark()
    muted = "#64748B" if dark else "#94A3B8"
    bg    = "#111827" if dark else "#F1F5F9"
    fig = go.Figure()
    fig.add_annotation(
        text=f'<span style="color:{muted};font-size:13px">{message}</span>',
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13, color=muted),
    )
    apply_chart_layout(fig, title=title, height=height)
    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor=bg,
    )
    st.plotly_chart(fig, use_container_width=True)


def skeleton_table(columns: list[str], message: str = "Nu există date") -> None:
    """Tabel placeholder cu header vizibil și mesaj."""
    import pandas as pd
    dummy = pd.DataFrame({c: ["—"] for c in columns})
    st.caption(message)
    st.dataframe(dummy, use_container_width=True, hide_index=True)
