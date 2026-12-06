"""Scaling Law Verification Dashboard (2019–2024).

Interactive 8-tab Streamlit + Plotly dashboard evaluating whether AI scaling
laws hold across real-world models in Epoch AI's
`benchmarks_with_model_accessibility.csv` dataset (131 models, 24 raw columns),
including a 13-variable Free Explorer tab and a dedicated Core Conclusions tab.
"""
from __future__ import annotations

import html
import importlib
import math
import sys
from pathlib import Path
from typing import Any, Callable

_APP_DIR = str(Path(__file__).parent.resolve())
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)


def _import_fresh(module_name: str, *, force_reload: bool = False):
    """Import a local sibling module and reload it only when its file mtime changed.

    Prevents stale `sys.modules` ImportError on Streamlit Community Cloud hot-pulls
    while incurring zero reload overhead on normal reruns.
    """
    mod_path = Path(_APP_DIR) / f"{module_name}.py"
    mtime_ns = mod_path.stat().st_mtime_ns if mod_path.exists() else None
    mod = sys.modules.get(module_name)
    if mod is None:
        mod = importlib.import_module(module_name)
        mod.__loaded_mtime_ns__ = mtime_ns
        return mod
    if force_reload or (
        mtime_ns is not None and getattr(mod, "__loaded_mtime_ns__", None) != mtime_ns
    ):
        importlib.invalidate_caches()
        mod = importlib.reload(mod)
        mod.__loaded_mtime_ns__ = mtime_ns
    return mod


_prev_mod_mtimes = {
    name: getattr(sys.modules.get(name), "__loaded_mtime_ns__", None)
    for name in ("astryx_tokens", "scaling_stats", "charts")
}
_tokens_mod = _import_fresh("astryx_tokens")
_tokens_reloaded = (
    _prev_mod_mtimes["astryx_tokens"] is not None
    and getattr(_tokens_mod, "__loaded_mtime_ns__", None) != _prev_mod_mtimes["astryx_tokens"]
)
_stats_mod = _import_fresh("scaling_stats")
_stats_reloaded = (
    _prev_mod_mtimes["scaling_stats"] is not None
    and getattr(_stats_mod, "__loaded_mtime_ns__", None) != _prev_mod_mtimes["scaling_stats"]
)
_import_fresh("charts", force_reload=(_tokens_reloaded or _stats_reloaded))

import numpy as np
import pandas as pd
import streamlit as st

import astryx_tokens as T
from charts import (
    RAW_COLUMN_GROUPS,
    RAW_COLUMN_META,
    SUNBURST_MISSING_COLOR,
    _fmt_explorer_value,
    _fmt_scale_value,
    build_custom_explorer_chart,
    build_dataset_column_sunburst,
    build_dataset_coverage_bar,
    build_direct_scaling_chart,
    build_multi_actual_vs_predicted_chart,
    build_open_closed_bar_chart,
    build_open_closed_coverage_bar,
    build_open_closed_pie_chart,
    build_qq_plot,
    build_residual_plot,
    build_time_performance_chart,
    build_time_residual_plot,
    build_time_scale_chart,
    compute_shared_perf_y_range,
    compute_shared_time_range,
    get_sunburst_focus_details,
    resolve_sunburst_parent_map,
)
from scaling_stats import (
    ACCESS_OPTIONS,
    BENCHMARK_OPTIONS,
    EXPLORER_VAR_META,
    EXPLORER_VAR_OPTIONS,
    SCALE_META,
    SOURCE_REPO_URL,
    _fmt_custom_rse_num,
    _fmt_custom_slope_num,
    evaluate_line_table,
    fit_custom_ols,
    fit_multi_ols,
    fit_simple_ols,
    format_custom_ols_stat_line,
    format_ols_stat_line,
    format_p,
    format_p_short,
    load_scaling_data,
)

st.set_page_config(
    page_title="스케일링 법칙은 실제 AI 모델에서도 성립했는가?",
    layout="wide",
    initial_sidebar_state="auto",
)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

st.html(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Montserrat:wght@600;700;800&display=swap');
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

    /* Unified Flagship Astryx Design Tokens */
    :root {{
        --font-family-heading: {T.FONT_FAMILY_HEADING};
        --font-family-body: {T.FONT_FAMILY_BODY};
        --font-family-code: {T.FONT_FAMILY_CODE};

        --spacing-1: 0.25rem;
        --spacing-2: 0.5rem;
        --spacing-3: 0.75rem;
        --spacing-4: 1rem;
        --spacing-5: 1.25rem;
        --spacing-6: 1.5rem;

        --radius-inner: {T.RADIUS_INNER};
        --radius-element: {T.RADIUS_ELEMENT};
        --radius-container: {T.RADIUS_CONTAINER};
        --radius-page: {T.RADIUS_PAGE};
        --radius-full: {T.RADIUS_FULL};

        --color-bg-body: {T.COLOR_BG_BODY};
        --color-bg-sidebar: {T.COLOR_BG_SIDEBAR};
        --color-bg-card: {T.COLOR_BG_CARD};
        --color-bg-muted: {T.COLOR_BG_MUTED};
        --color-hero-start: {T.COLOR_BG_HERO_START};
        --color-hero-end: {T.COLOR_BG_HERO_END};
        --color-hero-tile: {T.COLOR_BG_HERO_TILE};

        --color-text-primary: {T.COLOR_TEXT_PRIMARY};
        --color-text-secondary: {T.COLOR_TEXT_SECONDARY};
        --color-text-muted: {T.COLOR_TEXT_MUTED};
        --color-on-dark: {T.COLOR_ON_DARK};
        --color-on-dark-muted: {T.COLOR_ON_DARK_MUTED};

        --color-accent: {T.COLOR_ACCENT};
        --color-hero-blue: {T.COLOR_HERO_BLUE};
        --color-hero-orange: {T.COLOR_HERO_ORANGE};
        --color-hero-green: {T.COLOR_HERO_GREEN};
        --color-border: {T.COLOR_BORDER};
        --color-border-emphasized: {T.COLOR_BORDER_EMPHASIZED};
        --color-border-hero: {T.COLOR_BORDER_HERO};

        --data-open: {T.DATA_OPEN};
        --data-closed: {T.DATA_CLOSED};

        --shadow-low: {T.SHADOW_LOW};
        --shadow-hero: {T.SHADOW_HERO};
        --duration-fast: {T.DURATION_FAST};
        --ease-standard: {T.EASE_STANDARD};
    }}

    .stApp,
    [data-testid="stSidebar"],
    .flagship-hero,
    .summary-side-card,
    .compare-strip,
    .y-axis-note,
    .panel-title,
    .sidebar-group-label,
    .footer-links {{
        font-family: var(--font-family-body);
    }}

    /* Cool-Slate Research Sidebar Rail */
    [data-testid="stSidebar"] {{
        border-right: 1px solid var(--color-border-emphasized);
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.25rem;
    }}
    .sidebar-group-label {{
        font-family: var(--font-family-heading);
        font-size: 0.70rem;
        font-weight: 700;
        color: var(--color-text-secondary);
        letter-spacing: 0.08em;
        margin: var(--spacing-2) 0 var(--spacing-1) 0;
        text-transform: uppercase;
    }}

    .block-container {{
        padding-top: 3.6rem;
        padding-bottom: 2.2rem;
        max-width: 1320px;
    }}

    /* ── Deep Midnight-Slate Executive Hero Banner (Title + Integrated 4 KPIs) ─ */
    .flagship-hero {{
        background: linear-gradient(135deg, var(--color-hero-start) 0%, var(--color-hero-end) 100%);
        color: var(--color-on-dark);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: var(--radius-page);
        padding: 1.12rem 1.45rem 1.15rem 1.45rem;
        box-shadow: var(--shadow-hero);
        margin: 0 0 0.90rem 0;
    }}
    .hero-top-bar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem 1rem;
        margin-bottom: 0.50rem;
    }}
    .hero-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-family: var(--font-family-code);
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        color: var(--color-hero-blue);
    }}
    .hero-eyebrow-dot {{
        width: 7px;
        height: 7px;
        border-radius: var(--radius-full);
        background: var(--color-hero-blue);
        display: inline-block;
        flex-shrink: 0;
    }}
    .hero-pills {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.38rem;
    }}
    .hero-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.18rem 0.62rem;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid var(--color-border-hero);
        border-radius: var(--radius-full);
        font-family: var(--font-family-code);
        font-size: 0.72rem;
        color: var(--color-on-dark-muted);
        font-variant-numeric: tabular-nums;
    }}
    .hero-pill strong {{
        color: var(--color-on-dark);
        font-weight: 600;
    }}
    .hero-dot-open {{
        width: 7px;
        height: 7px;
        border-radius: var(--radius-full);
        background: var(--color-hero-blue);
        display: inline-block;
    }}
    .hero-dot-closed {{
        width: 7px;
        height: 7px;
        border-radius: 2px;
        background: var(--color-hero-orange);
        display: inline-block;
    }}
    .flagship-hero h1.hero-title {{
        font-family: var(--font-family-heading) !important;
        font-size: clamp(1.26rem, 1.85vw, 1.66rem) !important;
        font-weight: 800 !important;
        line-height: 1.30 !important;
        letter-spacing: -0.024em;
        word-break: keep-all;
        color: var(--color-on-dark) !important;
        padding: 0 !important;
        margin: 0 0 0.90rem 0 !important;
    }}
    .hero-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.72rem;
    }}
    @media (max-width: 960px) {{
        .hero-kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    .hero-kpi-tile {{
        background: var(--color-hero-tile);
        border: 1px solid var(--color-border-hero);
        border-top: 2px solid var(--tile-accent, var(--color-hero-blue));
        border-radius: var(--radius-container);
        padding: 0.62rem 0.90rem 0.60rem 0.90rem;
        min-width: 0;
        transition: background-color var(--duration-fast) var(--ease-standard);
    }}
    .hero-kpi-tile:hover {{
        background: rgba(255, 255, 255, 0.095);
    }}
    .hero-kpi-label {{
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--color-on-dark-muted);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 0.22rem;
    }}
    .hero-kpi-value {{
        font-family: var(--font-family-heading);
        font-size: 1.62rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: var(--color-on-dark);
        line-height: 1.18;
        font-variant-numeric: tabular-nums;
        margin: 0;
    }}
    .hero-verdict-strip {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem 0.65rem;
        margin-top: 0.78rem;
        padding: 0.50rem 0.78rem;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid var(--color-border-hero);
        border-radius: var(--radius-element);
        font-size: 0.78rem;
        line-height: 1.48;
        color: var(--color-on-dark-muted);
    }}
    .hero-verdict-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.30rem;
        padding: 0.14rem 0.56rem;
        border-radius: var(--radius-full);
        font-family: var(--font-family-heading);
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        color: var(--color-hero-start);
        background: var(--verdict-accent, var(--color-hero-blue));
        white-space: nowrap;
        flex-shrink: 0;
    }}
    .hero-verdict-text {{
        flex: 1 1 260px;
        min-width: 0;
        color: var(--color-on-dark);
        word-break: keep-all;
    }}

    /* ── 8-Tab Presentation Navigation Rail (`st.tabs`) ─────────────────────── */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
        background: var(--color-bg-muted);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-container);
        padding: 4px;
        gap: 3px;
        margin-bottom: 0.85rem;
    }}
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
        display: none;
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"] {{
        flex: 1 1 auto;
        min-width: 0;
        justify-content: center;
        border-radius: var(--radius-element);
        padding: 0.42rem 0.22rem;
        background: transparent;
        color: var(--color-text-secondary);
        font-family: var(--font-family-heading);
        font-weight: 600;
        font-size: 0.73rem;
        transition: background-color var(--duration-fast) var(--ease-standard),
                    color var(--duration-fast) var(--ease-standard),
                    box-shadow var(--duration-fast) var(--ease-standard);
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"] p {{
        font-size: 0.73rem;
        font-weight: 600;
        margin: 0;
        white-space: nowrap;
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
        color: var(--color-text-primary);
        background: rgba(5, 54, 89, 0.055);
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
        background: var(--color-hero-end);
        color: var(--color-on-dark);
        box-shadow: 0 2px 6px rgba(11, 21, 36, 0.20);
    }}
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p {{
        color: var(--color-on-dark);
        font-weight: 700;
    }}
    @media (max-width: 1220px) {{
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 4px;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            width: 100%;
            min-width: 0;
            padding: 0.42rem 0.36rem;
        }}
    }}
    @media (max-width: 720px) {{
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 4px;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            width: 100%;
            min-width: 0;
            padding: 0.44rem 0.40rem;
        }}
    }}

    /* ── Tab 8 (Core Conclusions) Executive Synthesis Cards ─────────────────── */
    .conclusion-verdict-head {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.42rem 0.75rem;
        margin-bottom: 0.50rem;
    }}
    .conclusion-kicker {{
        font-family: var(--font-family-code);
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: var(--color-text-muted);
    }}
    .conclusion-status-pill {{
        display: inline-flex;
        align-items: center;
        padding: 0.16rem 0.62rem;
        border-radius: var(--radius-full);
        font-family: var(--font-family-heading);
        font-size: 0.73rem;
        font-weight: 700;
        white-space: nowrap;
    }}
    .conclusion-question {{
        font-family: var(--font-family-heading);
        font-size: 1.02rem;
        font-weight: 800;
        color: var(--color-text-primary);
        line-height: 1.38;
        margin: 0 0 0.42rem 0;
        word-break: keep-all;
    }}
    .conclusion-verdict-body {{
        font-size: 0.85rem;
        line-height: 1.60;
        color: var(--color-text-primary);
        background: var(--color-bg-body);
        border: 1px solid var(--color-border);
        border-left: 4px solid var(--verdict-stripe, var(--data-open));
        border-radius: var(--radius-element);
        padding: 0.68rem 0.86rem;
        margin: 0 0 0.78rem 0;
        word-break: keep-all;
    }}
    .conclusion-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.62rem;
    }}
    @media (max-width: 960px) {{
        .conclusion-kpi-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    @media (max-width: 480px) {{
        .conclusion-kpi-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .conclusion-kpi-chip {{
        background: var(--color-bg-body);
        border: 1px solid var(--color-border);
        border-top: 3px solid var(--chip-accent, var(--data-open));
        border-radius: var(--radius-element);
        padding: 0.56rem 0.72rem;
        min-width: 0;
    }}
    .conclusion-kpi-label {{
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--color-text-secondary);
        margin-bottom: 0.20rem;
        word-break: keep-all;
    }}
    .conclusion-kpi-val {{
        font-family: var(--font-family-heading);
        font-size: clamp(0.95rem, 1.12vw, 1.10rem);
        font-weight: 800;
        color: var(--color-text-primary);
        font-variant-numeric: tabular-nums;
        line-height: 1.25;
        white-space: nowrap;
        margin-bottom: 0.16rem;
    }}
    .conclusion-kpi-sub {{
        font-family: var(--font-family-code);
        font-size: 0.70rem;
        color: var(--color-text-secondary);
        line-height: 1.38;
        word-break: keep-all;
    }}
    .conclusion-findings-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.72rem;
    }}
    @media (max-width: 760px) {{
        .conclusion-findings-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .conclusion-finding-card {{
        background: var(--color-bg-body);
        border: 1px solid var(--color-border);
        border-left: 3px solid var(--finding-accent, var(--data-open));
        border-radius: var(--radius-element);
        padding: 0.72rem 0.84rem;
        min-width: 0;
        display: flex;
        flex-direction: column;
        gap: 0.30rem;
    }}
    .conclusion-finding-top {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.28rem 0.50rem;
    }}
    .conclusion-finding-title {{
        font-family: var(--font-family-heading);
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--color-text-primary);
        word-break: keep-all;
    }}
    .conclusion-finding-tab {{
        font-family: var(--font-family-code);
        font-size: 0.68rem;
        font-weight: 600;
        color: var(--color-text-secondary);
        background: var(--color-bg-card);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-full);
        padding: 0.08rem 0.48rem;
        white-space: nowrap;
    }}
    .conclusion-finding-lead {{
        font-size: 0.80rem;
        font-weight: 700;
        color: var(--color-text-primary);
        line-height: 1.44;
        word-break: keep-all;
    }}
    .conclusion-finding-body {{
        font-size: 0.77rem;
        color: var(--color-text-secondary);
        line-height: 1.54;
        word-break: keep-all;
    }}

    /* ── Tab 7 (Free Explorer) Preset Bar & Axis Controls ───────────────────── */
    .explorer-bar-kicker {{
        font-family: var(--font-family-heading);
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: var(--color-text-secondary);
        margin: 0 0 0.35rem 0;
    }}
    div.st-key-card_sec7_controls button[data-testid^="stBaseButton-"] {{
        min-height: 2.08rem;
        padding: 0.28rem 0.55rem;
        border-radius: var(--radius-element);
        font-family: var(--font-family-heading);
        font-size: 0.76rem;
        font-weight: 600;
        white-space: nowrap;
        transition: background-color var(--duration-fast) var(--ease-standard),
                    border-color var(--duration-fast) var(--ease-standard),
                    color var(--duration-fast) var(--ease-standard);
    }}
    div.st-key-card_sec7_controls button[data-testid="stBaseButton-secondary"] {{
        background: var(--color-bg-body);
        border: 1px solid var(--color-border-emphasized);
        color: var(--color-text-primary);
    }}
    div.st-key-card_sec7_controls button[data-testid="stBaseButton-secondary"]:hover {{
        background: var(--color-bg-muted);
        border-color: var(--color-hero-end);
    }}
    div.st-key-card_sec7_controls div[data-testid="stRadio"] > div[role="radiogroup"] {{
        flex-wrap: nowrap;
        margin: 0.08rem 0 0 0;
    }}
    div.st-key-card_sec7_controls div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"] {{
        padding: 0.25rem 0.52rem;
    }}

    /* ── Elevated White Astryx Analytical Cards on #F1F4F7 Canvas ──────────── */
    div[data-testid="stColumn"],
    div[class*="st-key-card_"],
    div[data-testid="stPlotlyChart"] {{
        min-width: 0 !important;
        max-width: 100% !important;
    }}
    div[class*="st-key-card_"] {{
        background: var(--color-bg-card);
        border: 1px solid var(--color-border) !important;
        border-radius: var(--radius-container) !important;
        box-shadow: var(--shadow-low);
        padding: var(--spacing-4) var(--spacing-5) !important;
        overflow: hidden;
    }}
    div[data-testid="stPlotlyChart"] .js-plotly-plot,
    div[data-testid="stPlotlyChart"] .plot-container,
    div[data-testid="stPlotlyChart"] .svg-container {{
        width: 100% !important;
        max-width: 100% !important;
    }}
    div[data-testid="stPlotlyChart"] .js-plotly-plot {{
        display: block !important;
    }}
    div[class*="st-key-card_"] div[data-testid="stElementContainer"] {{
        min-width: 0 !important;
        max-width: 100% !important;
    }}
    div.st-key-sunburst_wheel_chart,
    div.st-key-sunburst_wheel_chart > div,
    div.st-key-sunburst_wheel_chart div[data-testid="stPlotlyChart"] {{
        height: 485px;
    }}
    @media (max-width: 1180px) {{
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        div[data-testid="stTabs"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }}
    }}
    div[data-testid="stExpander"] > details {{
        background: var(--color-bg-card);
        border: 1px solid var(--color-border) !important;
        border-radius: var(--radius-container) !important;
        box-shadow: var(--shadow-low);
        overflow: hidden;
    }}
    div[data-testid="stExpander"] > details > summary {{
        background: var(--color-bg-card);
        color: var(--color-text-primary);
        font-weight: 600;
        word-break: keep-all;
    }}
    div[data-testid="stExpander"] > details > summary p {{
        word-break: keep-all !important;
    }}
    div[data-testid="stTabs"] div[data-baseweb="select"] > div {{
        background-color: var(--color-bg-body);
        border-color: var(--color-border-emphasized);
    }}

    .y-axis-note {{
        display: inline-block;
        font-size: 0.78rem;
        color: var(--color-text-secondary);
        background: var(--color-bg-muted);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-element);
        padding: 0.30rem 0.72rem;
        margin: 0 0 0.75rem 0;
        line-height: 1.45;
        word-break: keep-all;
    }}
    .panel-title {{
        font-family: var(--font-family-heading);
        font-size: 0.99rem;
        font-weight: 700;
        letter-spacing: -0.014em;
        color: var(--color-text-primary);
        margin: 0 0 0.22rem 0;
        line-height: 1.38;
    }}
    .panel-stat {{
        font-size: 0.79rem;
        font-family: var(--font-family-code);
        font-variant-numeric: tabular-nums;
        color: var(--color-text-secondary);
        border-bottom: 1px solid var(--color-border);
        padding: 0.14rem 0 0.48rem 0;
        margin: 0 0 var(--spacing-2) 0;
        line-height: 1.42;
    }}
    .sunburst-legend {{
        display: flex;
        flex-direction: column;
        gap: 0.30rem;
        padding: 0.50rem 0.70rem;
        margin: 0.25rem 0 0.30rem 0;
        background: var(--color-bg-body);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-element);
        font-size: 0.75rem;
        color: var(--color-text-secondary);
    }}
    .sunburst-legend-row {{
        display: flex;
        align-items: flex-start;
        gap: 0.48rem;
    }}
    .sunburst-legend-tag {{
        font-family: var(--font-family-code);
        font-size: 0.68rem;
        font-weight: 700;
        color: var(--color-text-muted);
        width: 86px;
        flex-shrink: 0;
        line-height: 1.55;
    }}
    .sunburst-legend-items {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.24rem 0.72rem;
        flex: 1 1 0;
        min-width: 0;
        line-height: 1.45;
    }}
    .sunburst-legend-item {{
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        color: var(--color-text-primary);
        font-weight: 500;
        white-space: nowrap;
    }}
    .sunburst-swatch {{
        width: 10px;
        height: 10px;
        border-radius: 3px;
        display: inline-block;
        flex-shrink: 0;
    }}
    .sunburst-ramp-wrap {{
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        font-family: var(--font-family-code);
        font-size: 0.70rem;
        color: var(--color-text-primary);
        white-space: nowrap;
    }}
    .sunburst-ramp-bar {{
        width: 68px;
        height: 9px;
        border-radius: var(--radius-full);
        border: 1px solid var(--color-border-emphasized);
        background: linear-gradient(90deg, #F2F3FF 0%, #BBC1FA 45%, #8792F5 100%);
        display: inline-block;
        flex-shrink: 0;
    }}
    .sunburst-hint {{
        font-size: 0.71rem;
        color: var(--color-text-secondary);
        white-space: nowrap;
    }}
    @media (max-width: 480px) {{
        .sunburst-legend-row {{
            flex-direction: column;
            gap: 0.16rem;
        }}
        .sunburst-legend-tag {{
            width: auto;
            line-height: 1.3;
        }}
        .sunburst-hint {{
            white-space: normal;
        }}
    }}
    div[class*="st-key-card_"] div[data-testid="stExpander"] > details {{
        background: var(--color-bg-body);
        box-shadow: none;
        border-radius: var(--radius-element) !important;
        margin-top: 0.35rem;
    }}
    div[class*="st-key-card_"] div[data-testid="stExpander"] > details > summary {{
        background: var(--color-bg-body);
        font-size: 0.80rem;
        padding: 0.42rem 0.72rem;
    }}
    .col-guide-intro {{
        font-size: 0.77rem;
        color: var(--color-text-secondary);
        margin: 0 0 0.50rem 0;
        line-height: 1.48;
        word-break: keep-all;
    }}
    .col-guide-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.76rem;
        line-height: 1.45;
    }}
    .col-guide-table th {{
        text-align: left;
        font-family: var(--font-family-heading);
        font-weight: 700;
        font-size: 0.72rem;
        color: var(--color-text-secondary);
        border-bottom: 1px solid var(--color-border-emphasized);
        padding: 0.36rem 0.48rem;
        white-space: nowrap;
    }}
    .col-guide-table td {{
        padding: 0.40rem 0.48rem;
        border-bottom: 1px solid var(--color-border);
        color: var(--color-text-primary);
        vertical-align: top;
        word-break: keep-all;
    }}
    .col-guide-table tr:last-child td {{
        border-bottom: none;
    }}
    .col-guide-role {{
        display: inline-flex;
        align-items: center;
        gap: 0.34rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .col-guide-cnt {{
        font-family: var(--font-family-code);
        font-weight: 600;
        text-align: center;
        white-space: nowrap;
        color: var(--color-text-secondary);
    }}
    .col-guide-cols {{
        font-family: var(--font-family-code);
        font-size: 0.71rem;
        color: var(--color-text-secondary);
        word-break: break-word;
    }}
    @media (max-width: 640px) {{
        .col-guide-table-4col thead {{
            display: none;
        }}
        .col-guide-table-4col,
        .col-guide-table-4col tbody {{
            display: block;
            width: 100%;
        }}
        .col-guide-table-4col tr {{
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.24rem 0.50rem;
            background: var(--color-bg-card);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-inner);
            padding: 0.48rem 0.58rem;
            margin-bottom: 0.40rem;
        }}
        .col-guide-table-4col tr:last-child {{
            margin-bottom: 0;
        }}
        .col-guide-table-4col td {{
            display: block;
            padding: 0 !important;
            border: none !important;
        }}
        .col-guide-table-4col td.col-guide-cnt {{
            text-align: right;
            font-size: 0.72rem;
        }}
        .col-guide-table-4col td.col-guide-cnt::after {{
            content: "개 컬럼";
            font-weight: 500;
            margin-left: 1px;
        }}
        .col-guide-table-4col td.col-guide-criteria {{
            flex: 1 0 100%;
            font-size: 0.74rem;
            padding-top: 0.28rem !important;
            border-top: 1px solid var(--color-border) !important;
            word-break: keep-all;
        }}
        .col-guide-table-4col td.col-guide-cols {{
            flex: 1 0 100%;
            font-size: 0.70rem;
            line-height: 1.45;
            word-break: break-word;
        }}
    }}
    @media (max-width: 520px) {{
        .col-guide-table:not(.col-guide-table-4col) thead {{
            display: none;
        }}
        .col-guide-table:not(.col-guide-table-4col),
        .col-guide-table:not(.col-guide-table-4col) tbody {{
            display: block;
            width: 100%;
        }}
        .col-guide-table:not(.col-guide-table-4col) tr {{
            display: block;
            padding: 0.46rem 0;
            border-bottom: 1px solid var(--color-border);
        }}
        .col-guide-table:not(.col-guide-table-4col) tr:last-child {{
            border-bottom: none;
            padding-bottom: 0.12rem;
        }}
        .col-guide-table:not(.col-guide-table-4col) td {{
            display: block;
            padding: 0 !important;
            border: none !important;
        }}
        .col-guide-table:not(.col-guide-table-4col) td:first-child {{
            margin-bottom: 0.18rem;
        }}
        .col-guide-table:not(.col-guide-table-4col) td:last-child {{
            font-size: 0.75rem;
            line-height: 1.5;
            word-break: keep-all;
        }}
    }}
    .sunburst-detail-card {{
        background: var(--color-bg-body);
        border: 1px solid var(--color-border-emphasized);
        border-radius: var(--radius-element);
        padding: 0.68rem 0.82rem;
        margin: 0.35rem 0 0.45rem 0;
    }}
    .sunburst-crumb-bar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.35rem 0.65rem;
        margin-bottom: 0.38rem;
    }}
    .sunburst-crumb {{
        display: inline-flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.32rem;
        font-family: var(--font-family-heading);
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--color-text-primary);
    }}
    .sunburst-crumb-sep {{
        color: var(--color-text-muted);
        font-weight: 400;
    }}
    .sunburst-detail-sub {{
        font-size: 0.76rem;
        color: var(--color-text-secondary);
        line-height: 1.48;
        margin: 0 0 0.48rem 0;
        word-break: keep-all;
    }}
    .sunburst-chip-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.45rem;
        margin-top: 0.38rem;
    }}
    @media (max-width: 640px) {{
        .sunburst-chip-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .sunburst-chip {{
        background: var(--color-bg-card);
        border: 1px solid var(--color-border);
        border-left: 4px solid var(--chip-accent, var(--data-open));
        border-radius: var(--radius-inner);
        padding: 0.44rem 0.62rem;
        min-width: 0;
    }}
    .sunburst-chip-k {{
        font-size: 0.71rem;
        font-weight: 700;
        color: var(--color-text-secondary);
        margin-bottom: 0.12rem;
    }}
    .sunburst-chip-v {{
        font-family: var(--font-family-code);
        font-size: 0.86rem;
        font-weight: 700;
        color: var(--color-text-primary);
        font-variant-numeric: tabular-nums;
    }}
    .sunburst-chip-sub {{
        font-family: var(--font-family-code);
        font-size: 0.69rem;
        color: var(--color-text-muted);
        margin-top: 0.08rem;
    }}
    .sunburst-detail-table-wrap {{
        overflow-x: auto;
    }}
    .sunburst-group-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.75rem;
        line-height: 1.45;
    }}
    .sunburst-group-table th {{
        text-align: left;
        font-family: var(--font-family-heading);
        font-weight: 700;
        font-size: 0.71rem;
        color: var(--color-text-secondary);
        border-bottom: 1px solid var(--color-border-emphasized);
        padding: 0.34rem 0.44rem;
        white-space: nowrap;
    }}
    .sunburst-group-table td {{
        padding: 0.44rem 0.44rem;
        border-bottom: 1px solid var(--color-border);
        color: var(--color-text-primary);
        vertical-align: top;
    }}
    .sunburst-group-table tr:last-child td {{
        border-bottom: none;
    }}
    .sunburst-col-info {{
        word-break: keep-all;
        min-width: 0;
    }}
    .sunburst-col-desc {{
        font-size: 0.74rem;
        color: var(--color-text-primary);
        margin-top: 0.08rem;
    }}
    .sunburst-col-meta {{
        font-size: 0.69rem;
        color: var(--color-text-muted);
        margin-top: 0.06rem;
    }}
    .sunburst-num-cell {{
        font-family: var(--font-family-code);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        font-size: 0.72rem;
        line-height: 1.5;
    }}
    .sunburst-num-sub {{
        color: var(--color-text-muted);
        font-size: 0.69rem;
    }}
    @media (max-width: 520px) {{
        .sunburst-group-table thead {{
            display: none;
        }}
        .sunburst-group-table,
        .sunburst-group-table tbody {{
            display: block;
            width: 100%;
        }}
        .sunburst-group-table tr {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.28rem 0.50rem;
            background: var(--color-bg-card);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-inner);
            padding: 0.48rem 0.56rem;
            margin-bottom: 0.40rem;
        }}
        .sunburst-group-table tr:last-child {{
            margin-bottom: 0;
        }}
        .sunburst-group-table td {{
            display: block;
            padding: 0 !important;
            border: none !important;
        }}
        .sunburst-group-table td.sunburst-col-info {{
            grid-column: 1 / -1;
            padding-bottom: 0.30rem !important;
            border-bottom: 1px solid var(--color-border) !important;
        }}
        .sunburst-num-cell {{
            white-space: normal;
            font-size: 0.70rem;
        }}
    }}

    /* ── Asymmetric Plot Summary Side Card (Pure Data Metrics) ─────────────── */
    .summary-side-card {{
        background: var(--color-bg-card);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-container);
        box-shadow: var(--shadow-low);
        padding: 0.95rem 1.0rem;
    }}
    .side-kicker {{
        font-family: var(--font-family-code);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--color-text-muted);
        white-space: nowrap;
        margin-bottom: 0.60rem;
    }}
    .ratio-track {{
        display: flex;
        width: 100%;
        height: 10px;
        border-radius: var(--radius-full);
        overflow: hidden;
        background: var(--color-bg-muted);
        margin-bottom: 0.32rem;
    }}
    .ratio-caption {{
        display: flex;
        justify-content: space-between;
        font-family: var(--font-family-code);
        font-size: 0.71rem;
        color: var(--color-text-secondary);
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.50rem;
    }}
    .ratio-open {{
        background: var(--data-open);
        height: 100%;
    }}
    .ratio-closed {{
        background: var(--data-closed);
        height: 100%;
    }}
    .side-stat-row {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 0.42rem 0;
        border-top: 1px solid var(--color-border);
        font-size: 0.79rem;
        gap: 0.35rem;
    }}
    .side-stat-k {{
        color: var(--color-text-secondary);
        font-weight: 500;
        word-break: keep-all;
        white-space: nowrap;
    }}
    .side-stat-v {{
        font-family: var(--font-family-code);
        font-weight: 700;
        color: var(--color-text-primary);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        text-align: right;
    }}

    /* ── Tab 3 Side-by-Side Model A vs Model B Metric Comparison Strip ─────── */
    .compare-strip {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.25rem 0 0.75rem 0;
    }}
    @media (max-width: 720px) {{
        .compare-strip {{
            grid-template-columns: 1fr;
        }}
    }}
    .compare-box {{
        background: var(--color-bg-card);
        border: 1px solid var(--color-border);
        border-left: 4px solid var(--box-accent, var(--data-open));
        border-radius: var(--radius-container);
        padding: 0.75rem 1.0rem;
        box-shadow: var(--shadow-low);
    }}
    .compare-head {{
        font-family: var(--font-family-heading);
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--color-text-primary);
        margin-bottom: 0.35rem;
    }}
    .compare-metrics {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem 1.15rem;
        font-family: var(--font-family-code);
        font-size: 0.80rem;
        color: var(--color-text-secondary);
        font-variant-numeric: tabular-nums;
    }}
    .compare-metrics strong {{
        color: var(--color-text-primary);
    }}
    .vif-warn-inline {{
        background: {T.COLOR_WARN_BG};
        color: {T.COLOR_WARN_TEXT};
        padding: 0.08rem 0.42rem;
        border-radius: var(--radius-inner);
        font-weight: 700;
    }}
    .vif-ok-inline {{
        background: {T.COLOR_OK_BG};
        color: {T.COLOR_OK_TEXT};
        padding: 0.08rem 0.42rem;
        border-radius: var(--radius-inner);
        font-weight: 700;
    }}

    /* ── Astryx Neutral Concentric Segmented Radio Control (10px outer / 6px inner) ─ */
    div[data-testid="stRadio"] > div[role="radiogroup"] {{
        display: inline-flex;
        flex-wrap: wrap;
        width: fit-content;
        max-width: 100%;
        min-height: auto;
        background: var(--color-bg-muted);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-element);
        padding: var(--spacing-1);
        gap: 3px;
        margin: var(--spacing-1) 0 var(--spacing-2) 0;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"] {{
        display: inline-flex;
        align-items: center;
        background: transparent;
        border: none;
        border-radius: var(--radius-inner);
        padding: 0.26rem 0.60rem;
        margin: 0;
        cursor: pointer;
        transition: background-color var(--duration-fast) var(--ease-standard),
                    box-shadow var(--duration-fast) var(--ease-standard),
                    color var(--duration-fast) var(--ease-standard);
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child:has(+ input[type="radio"]) {{
        display: none;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"] > div:last-child,
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"] div[data-testid="stMarkdownContainer"] p {{
        color: var(--color-text-secondary);
        font-weight: 500;
        margin: 0;
        font-size: 0.80rem;
        line-height: 1.35;
        white-space: nowrap;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"]:hover:not(:has(input:checked)) {{
        background: rgba(5, 54, 89, 0.045);
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {{
        background: var(--color-bg-card);
        box-shadow: 0 1px 2px rgba(5, 54, 89, 0.11);
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:last-child,
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) div[data-testid="stMarkdownContainer"] p {{
        color: var(--color-text-primary);
        font-weight: 700;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-baseweb="radio"]:has(input:focus-visible) {{
        outline: 2px solid var(--color-accent);
        outline-offset: 2px;
    }}
    @media (max-width: 640px) {{
        .block-container {{
            padding-left: 0.45rem;
            padding-right: 0.45rem;
        }}
        .flagship-hero {{
            padding: 1.05rem 1.05rem;
        }}
        div[data-testid="stRadio"] > div[role="radiogroup"] {{
            flex-wrap: wrap;
            width: 100%;
        }}
        div[class*="st-key-card_"] {{
            padding: var(--spacing-3) var(--spacing-3) !important;
        }}
        div.st-key-card_sec0_raw {{
            padding: 0.72rem 0.25rem !important;
        }}
        div.st-key-sunburst_wheel_chart,
        div.st-key-sunburst_wheel_chart > div,
        div.st-key-sunburst_wheel_chart div[data-testid="stPlotlyChart"] {{
            height: clamp(344px, calc(100vw - 14px), 420px) !important;
            min-height: 0 !important;
            max-height: clamp(344px, calc(100vw - 14px), 420px) !important;
        }}
    }}

    .footer-links {{
        font-size: 0.82rem;
        color: var(--color-text-secondary);
        text-align: left;
        padding-top: var(--spacing-1);
    }}
    .footer-links a {{
        color: var(--color-text-primary);
        text-decoration: underline dotted var(--color-text-muted);
        text-underline-offset: 3px;
    }}
    .footer-links a:hover {{
        color: var(--color-accent);
    }}
    </style>
    """
)


def _fmt_vif(v: Any) -> str:
    if pd.isna(v):
        return "-"
    val = float(v)
    if val >= 1e4:
        return f"{val:.2e} (!)"
    if val >= 5.0:
        return f"{val:.2f} (!)"
    return f"{val:.2f}"


SIMPLE_FMT: dict[str, Any] = {
    "b1 (10x)": "{:+.4f}",
    "SE": "{:.4f}",
    "t": "{:.2f}",
    "z": "{:.2f}",
    "R²": "{:.3f}",
    "RSE": "{:.3f}",
}

MULTI_FMT: dict[str, Any] = {
    "coef": "{:.4f}",
    "SE": "{:.4f}",
    "t": "{:.2f}",
    "z": "{:.2f}",
    "VIF": _fmt_vif,
}

HC3_FMT: dict[str, Any] = {
    "coef": "{:.4f}",
    "SE": "{:.4f}",
    "t / z": "{:.2f}",
}


def _style_derived_table(
    df: pd.DataFrame,
    *,
    fmt_map: dict[str, Any] | None = None,
    warn_col: str | None = None,
    warn_predicate: Callable[[Any], bool] | None = None,
    ok_predicate: Callable[[Any], bool] | None = None,
):
    styler = df.style
    if warn_col and warn_col in df.columns and (warn_predicate or ok_predicate):
        def _cell_style(v: Any) -> str:
            if warn_predicate and warn_predicate(v):
                return f"background-color: {T.COLOR_WARN_BG}; color: {T.COLOR_WARN_TEXT}; font-weight: 700;"
            if ok_predicate and ok_predicate(v):
                return f"background-color: {T.COLOR_OK_BG}; color: {T.COLOR_OK_TEXT}; font-weight: 700;"
            return ""

        styler = styler.map(_cell_style, subset=[warn_col])
    if fmt_map:
        active_fmt = {col: fn for col, fn in fmt_map.items() if col in df.columns}
        if active_fmt:
            styler = styler.format(active_fmt, na_rep="-")
    return styler


def _render_hero_banner(
    yr_span_txt: str,
    bench_choice: str,
    open_n: int,
    closed_n: int,
    kpi_items: list[dict[str, str]],
    verdict_badge: str = "",
    verdict_text: str = "",
    verdict_accent: str = T.COLOR_HERO_BLUE,
) -> None:
    yr_esc = html.escape(yr_span_txt, quote=True)
    b_esc = html.escape(bench_choice, quote=True)
    tiles = []
    for item in kpi_items:
        lbl = html.escape(str(item["label"]), quote=True)
        val = html.escape(str(item["value"]), quote=True)
        acc = html.escape(str(item.get("accent", T.COLOR_HERO_BLUE)), quote=True)
        tiles.append(
            f"<div class='hero-kpi-tile' style='--tile-accent:{acc};'>"
            f"<div class='hero-kpi-label'>{lbl}</div>"
            f"<div class='hero-kpi-value'>{val}</div>"
            f"</div>"
        )
    verdict_html = ""
    if verdict_badge and verdict_text:
        vb_esc = html.escape(verdict_badge, quote=True)
        vt_esc = html.escape(verdict_text, quote=True)
        va_esc = html.escape(verdict_accent, quote=True)
        verdict_html = (
            f"<div class='hero-verdict-strip'>"
            f"<span class='hero-verdict-badge' style='--verdict-accent:{va_esc};'>{vb_esc}</span>"
            f"<span class='hero-verdict-text'>{vt_esc}</span>"
            f"</div>"
        )
    st.markdown(
        f"<section class='flagship-hero'>"
        f"<div class='hero-top-bar'>"
        f"<div class='hero-eyebrow'><span class='hero-eyebrow-dot'></span>"
        f"<span>EPOCH AI · benchmarks_with_model_accessibility.csv</span></div>"
        f"<div class='hero-pills'>"
        f"<span class='hero-pill'>기간 <strong>{yr_esc}</strong></span>"
        f"<span class='hero-pill'><strong>{b_esc}</strong> 0~1</span>"
        f"<span class='hero-pill'><span class='hero-dot-open'></span><strong>{open_n}</strong>"
        f"&nbsp;/&nbsp;<span class='hero-dot-closed'></span><strong>{closed_n}</strong></span>"
        f"</div>"
        f"</div>"
        f"<h1 class='hero-title'>스케일링 법칙은 실제 AI 모델에서도 성립했는가? "
        f"<span style='white-space:nowrap;'>({yr_esc})</span></h1>"
        f"<div class='hero-kpi-grid'>{''.join(tiles)}</div>"
        f"{verdict_html}"
        f"</section>",
        unsafe_allow_html=True,
    )


def _build_core_conclusions(
    view: pd.DataFrame,
    bench_choice: str,
    random_line: float,
    reg_dir_flop: dict[str, Any],
    reg_multi_2: dict[str, Any],
    reg_multi_3: dict[str, Any],
    show_reg: bool,
) -> dict[str, Any]:
    """Compute unified data-grounded research conclusions & limitations for Hero, top drawer, and Tab 06."""
    open_sub = view[view["_access"] == "Open"]
    closed_sub = view[view["_access"] == "Closed"]
    o_ap_txt = (
        f"{100.0 * open_sub['Active Parameters'].notna().mean():.1f}%"
        if len(open_sub) > 0
        else "-"
    )
    c_ap_txt = (
        f"{100.0 * closed_sub['Active Parameters'].notna().mean():.1f}%"
        if len(closed_sub) > 0
        else "-"
    )
    flop_line = reg_dir_flop.get("line") or {}
    reset_p_txt = format_p(flop_line.get("reset_p"))
    bp_p = flop_line.get("bp_p")
    if bp_p is None or not math.isfinite(bp_p):
        bp_summary = "검정 불가"
    elif bp_p < 0.05:
        bp_summary = f"이분산 근거 있음 ({format_p(bp_p)})"
    else:
        bp_summary = f"이분산 근거 부족 ({format_p(bp_p)})"

    if reg_dir_flop.get("ok"):
        hc3_z_txt = (
            f"{reg_dir_flop['t_hc3']:.2f}"
            if pd.notna(reg_dir_flop.get("t_hc3"))
            else "-"
        )
        hc3_p_txt = format_p(reg_dir_flop.get("p_hc3"))
        flop_summary = (
            f"Training compute (FLOP) → {bench_choice}: "
            f"R²={reg_dir_flop['r2']:.3f}, 10배당 {reg_dir_flop['b1']:+.3f} "
            f"(n={reg_dir_flop['n']}, HC3 z={hc3_z_txt}, {hc3_p_txt})"
        )
    else:
        flop_summary = f"Training compute (FLOP) → {bench_choice}: 현재 필터 표본 부족"

    if reg_multi_2.get("ok"):
        ma_vif_val = max(reg_multi_2["vifs"].values()) if reg_multi_2.get("vifs") else float("nan")
        ma_summary = (
            f"Model A (2변수, n={reg_multi_2['n']}): "
            f"Adj. R²={reg_multi_2['adj_r2']:.3f}, Max VIF={_fmt_vif(ma_vif_val)}"
        )
    else:
        ma_summary = "Model A (2변수): 현재 필터 표본 부족"

    mb_ok = bool(reg_multi_3.get("ok"))
    mb_vif_val = (
        max(reg_multi_3["vifs"].values())
        if (mb_ok and reg_multi_3.get("vifs"))
        else float("nan")
    )
    if mb_ok and math.isfinite(mb_vif_val):
        mb_vif_txt = _fmt_vif(mb_vif_val)
        if mb_vif_val >= 5.0:
            mb_hero_clause = f"다중공선성(Model B Max VIF={mb_vif_txt})"
            mb_table_desc = (
                f"C ≈ 6ND 구조 때문에 Model B(3변수)에 FLOP을 동시 투입하면 Max VIF={mb_vif_txt}까지 "
                "상승해 개별 계수가 불안정해지므로, 2변수 Model A와 단일 FLOP 모형을 분리해 해석합니다."
            )
        else:
            mb_hero_clause = f"Model B Max VIF={mb_vif_txt}"
            mb_table_desc = (
                f"현재 필터 구간에서는 Model B(3변수) Max VIF={mb_vif_txt}이지만, 이론적으로 C ≈ 6ND "
                "구조의 공선성 위험이 있으므로 2변수 Model A와 단일 FLOP 모형을 함께 비교해 해석합니다."
            )
    else:
        mb_reason = str(reg_multi_3.get("reason", "표본 부족"))
        mb_hero_clause = f"Model B 3변수 추정 불가({mb_reason})"
        mb_table_desc = (
            f"현재 필터 조건에서는 3변수 교집합 표본이 부족해({mb_reason}) Model B VIF를 산출할 수 없습니다. "
            "이론적으로 C ≈ 6ND 구조의 공선성 위험이 있으므로 2변수 Model A와 단일 FLOP 모형을 분리해 해석합니다."
        )

    if len(open_sub) > 0 and len(closed_sub) > 0:
        bias_hero_clause = f"Closed 결측 편향(Active Params {o_ap_txt} vs {c_ap_txt})"
        bias_table_desc = (
            f"최신 Closed 모델의 규모 정보 비공개로 결측이 집중됩니다 "
            f"(Active Parameters 공개율 Open {o_ap_txt} vs Closed {c_ap_txt}, 결측 임의 대체 없음)."
        )
    elif len(open_sub) > 0:
        bias_hero_clause = f"Open 전용 필터(Active Params {o_ap_txt} · Closed 제외)"
        bias_table_desc = (
            f"현재 Open 모델만 선택되었습니다 "
            f"(Active Parameters 공개율 Open {o_ap_txt}, Closed 제외 · 결측 임의 대체 없음)."
        )
    else:
        bias_hero_clause = f"Closed 전용 필터(Active Params {c_ap_txt} · 결측 집중)"
        bias_table_desc = (
            f"현재 Closed 모델만 선택되었습니다 "
            f"(Active Parameters 공개율 Closed {c_ap_txt}, 결측 임의 대체 없음)."
        )

    if not show_reg:
        verdict_badge = "결론 안내"
        verdict_accent = T.COLOR_HERO_BLUE
        verdict_text = (
            "차트 회귀선 표시가 꺼져 있습니다. '08 · 핵심 결론' 탭에서 전체 실증 요약과 해석의 한계를 "
            "확인하거나, 사이드바에서 회귀선을 켤 수 있습니다."
        )
    elif reg_dir_flop.get("ok"):
        p_act = float(reg_dir_flop["p"])
        b1_act = float(reg_dir_flop["b1"])
        p_std = float(reg_dir_flop.get("p_std", p_act))
        p_hc3 = float(reg_dir_flop.get("p_hc3", p_act))
        use_hc3_act = bool(reg_dir_flop.get("use_hc3"))
        ols_sig = math.isfinite(p_std) and p_std < 0.05
        hc3_sig = math.isfinite(p_hc3) and p_hc3 < 0.05
        act_sig = math.isfinite(p_act) and p_act < 0.05
        if act_sig and b1_act > 0:
            if ols_sig and hc3_sig:
                verdict_badge = "핵심 결론 · 부분 성립"
                verdict_accent = T.COLOR_HERO_GREEN
                verdict_text = (
                    f"연산량(FLOP) 10배당 {bench_choice} {b1_act:+.3f} (R²={reg_dir_flop['r2']:.3f}, "
                    f"n={reg_dir_flop['n']}, HC3 {format_p(p_hc3)})로 유의한 양(+)의 경향이 관측됩니다. "
                    f"단, {bias_hero_clause}·{mb_hero_clause}·관측 자료 한계로 인과·외삽 해석은 제한됩니다."
                )
            else:
                verdict_badge = "핵심 결론 · 조건부 성립"
                verdict_accent = T.COLOR_HERO_ORANGE
                alt_note = (
                    f"단, OLS {format_p(p_std)}로 이분산 보정 전후 판정이 달라 해석에 주의가 필요합니다"
                    if use_hc3_act
                    else f"단, HC3 보정 시 {format_p(p_hc3)}로 유의성이 약화되어 해석에 주의가 필요합니다"
                )
                act_label = "HC3" if use_hc3_act else "OLS"
                verdict_text = (
                    f"연산량(FLOP) 10배당 {bench_choice} {b1_act:+.3f} (R²={reg_dir_flop['r2']:.3f}, "
                    f"n={reg_dir_flop['n']}, {act_label} {format_p(p_act)})입니다. "
                    f"{alt_note} ({bias_hero_clause})."
                )
        elif act_sig and b1_act < 0:
            verdict_badge = "핵심 결론 · 음(-)의 경향"
            verdict_accent = T.COLOR_HERO_ORANGE
            act_label = "HC3" if use_hc3_act else "OLS"
            verdict_text = (
                f"현재 필터 조건에서는 FLOP 10배당 {bench_choice} {b1_act:+.3f} "
                f"(R²={reg_dir_flop['r2']:.3f}, {act_label} {format_p(p_act)}, n={reg_dir_flop['n']})로 "
                f"양(+)의 스케일링 경향이 아닌 음(-)의 기울기가 관측됩니다 ({bias_hero_clause})."
            )
        else:
            verdict_badge = "핵심 결론 · 경향 미확인"
            verdict_accent = T.COLOR_HERO_ORANGE
            act_label = "HC3" if use_hc3_act else "OLS"
            div_note = ""
            if (not use_hc3_act) and hc3_sig and b1_act > 0:
                div_note = f" (단, HC3 보정 시 {format_p(p_hc3)})"
            elif use_hc3_act and ols_sig and b1_act > 0:
                div_note = f" (OLS 보정 전 {format_p(p_std)})"
            verdict_text = (
                f"현재 필터 조건에서 FLOP → {bench_choice}는 5% 기준 통계적으로 유의한 양(+)의 선형 경향이 확인되지 않습니다 "
                f"(R²={reg_dir_flop['r2']:.3f}, {act_label} {format_p(p_act)}, n={reg_dir_flop['n']}){div_note}."
            )
    else:
        verdict_badge = "핵심 결론 · 표본 부족"
        verdict_accent = T.COLOR_HERO_ORANGE
        flop_reason = str(reg_dir_flop.get("reason", "n < 4"))
        verdict_text = (
            f"현재 필터 조건에서 Training compute (FLOP) ↔ {bench_choice} 회귀를 적합할 수 없습니다"
            f"({flop_reason}). 사이드바 기간·접근성 필터를 넓혀 주세요."
        )

    rows = [
        (
            "실증 결론",
            T.DATA_OPEN,
            f"{flop_summary} · {ma_summary}",
        ),
        (
            "관측 자료 한계",
            T.DATA_REG_LINE,
            "Kaplan(2020)의 통제 실험(cross-entropy loss)과 달리 기업·아키텍처·사후학습이 혼재된 관측 자료의 "
            "다운스트림 정답률(0~1) 실증이며, 회귀선은 관측 범위 내부만 표시합니다(미래 외삽 금지).",
        ),
        (
            "비공개 결측 편향",
            T.DATA_CLOSED,
            bias_table_desc,
        ),
        (
            "다중공선성",
            "#B84D00",
            mb_table_desc,
        ),
        (
            "벤치마크 점수",
            "#475569",
            f"{bench_choice} 정답률의 범위는 0~1이며, {random_line:.2f}는 무작위 응답 기준선입니다.",
        ),
        (
            "FLOP 회귀 진단",
            "#475569",
            f"유의수준 5% 기준 · 선형성(RESET): {reset_p_txt} · 등분산(Breusch–Pagan): {bp_summary}.",
        ),
    ]
    return {
        "verdict_badge": verdict_badge,
        "verdict_accent": verdict_accent,
        "verdict_text": verdict_text,
        "rows": rows,
    }


def _render_conclusion_table(
    rows: list[tuple[str, str, str]],
    header_desc: str = "데이터 근거 및 해석 주의사항",
) -> None:
    rows_html = "".join(
        f"<tr>"
        f"<td><span class='col-guide-role'>"
        f"<span class='sunburst-swatch' style='background:{clr};'></span>"
        f"{html.escape(tag)}</span></td>"
        f"<td>{html.escape(desc)}</td>"
        f"</tr>"
        for tag, clr, desc in rows
    )
    st.markdown(
        "<table class='col-guide-table'>"
        f"<thead><tr><th>구분</th><th>{html.escape(header_desc)}</th></tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table>",
        unsafe_allow_html=True,
    )


def _line_pass_summary(reg: dict[str, Any]) -> str:
    if not reg.get("ok") or not reg.get("line"):
        return "-"
    lrows = evaluate_line_table(reg["line"])
    ok_n = sum(1 for r in lrows if r.get("Status") == "OK")
    return f"{ok_n} / 4"


def _build_tab8_synthesis(
    *,
    view: pd.DataFrame,
    bench_choice: str,
    yr_span_txt: str,
    open_n: int,
    closed_n: int,
    show_reg: bool,
    core_conclusions: dict[str, Any],
    reg_time_perf: dict[str, Any],
    reg_time_flop: dict[str, Any],
    reg_dir_flop: dict[str, Any],
    reg_dir_param: dict[str, Any],
    reg_dir_total: dict[str, Any],
    reg_dir_data: dict[str, Any],
    reg_multi_2: dict[str, Any],
    reg_multi_3: dict[str, Any],
) -> dict[str, Any]:
    """Assemble structured Tab 08 conclusions, KPI chips, 4 findings, and evidence matrix."""
    open_sub = view[view["_access"] == "Open"]
    closed_sub = view[view["_access"] == "Closed"]

    def _rate_txt(df_sub: pd.DataFrame, col: str) -> str:
        return f"{100.0 * df_sub[col].notna().mean():.1f}%" if len(df_sub) > 0 else "-"

    o_ap = _rate_txt(open_sub, "Active Parameters")
    c_ap = _rate_txt(closed_sub, "Active Parameters")
    o_fl = _rate_txt(open_sub, "Training compute (FLOP)")
    c_fl = _rate_txt(closed_sub, "Training compute (FLOP)")
    tot_n = len(view)
    bench_valid_n = int(pd.to_numeric(view[bench_choice], errors="coerce").notna().sum())

    # Light-surface WCAG AA+ badge & stripe colors matched to verdict status
    v_badge = str(core_conclusions["verdict_badge"])
    if "부분 성립" in v_badge:
        pill_bg, pill_fg, stripe_clr = T.COLOR_OK_BG, T.COLOR_OK_TEXT, "#0F766E"
    elif "결론 안내" in v_badge:
        pill_bg, pill_fg, stripe_clr = "#E8F2FD", T.DATA_REG_LINE, T.DATA_OPEN
    else:
        pill_bg, pill_fg, stripe_clr = T.COLOR_WARN_BG, T.COLOR_WARN_TEXT, T.DATA_CLOSED

    # ── 4 Summary Evidence KPI Chips ─────────────────────────────────────────
    if not show_reg:
        chip_flop = {
            "label": f"연산량 설명력 (FLOP → {bench_choice})",
            "value": "회귀선 꺼짐",
            "sub": "사이드바에서 회귀선 표시를 켜면 산출됩니다",
            "accent": T.DATA_NEUTRAL,
        }
        chip_multi = {
            "label": "다중 회귀 (Model A · 2변수)",
            "value": "회귀선 꺼짐",
            "sub": "Active Parameters + Dataset size",
            "accent": T.DATA_NEUTRAL,
        }
        chip_time = {
            "label": f"연간 성능 변화 ({bench_choice})",
            "value": "회귀선 꺼짐",
            "sub": f"기간 {yr_span_txt} · 유효 n={bench_valid_n}",
            "accent": T.DATA_NEUTRAL,
        }
    else:
        if reg_dir_flop.get("ok"):
            p_hc3_s = format_p(reg_dir_flop.get("p_hc3")).replace(" ", "\u00a0")
            chip_flop = {
                "label": f"연산량 설명력 (FLOP → {bench_choice})",
                "value": f"R² = {reg_dir_flop['r2']:.3f}",
                "sub": f"10배당 {reg_dir_flop['b1']:+.3f} · n={reg_dir_flop['n']} · HC3\u00a0{p_hc3_s}",
                "accent": T.DATA_OPEN,
            }
        else:
            chip_flop = {
                "label": f"연산량 설명력 (FLOP → {bench_choice})",
                "value": "표본 부족",
                "sub": str(reg_dir_flop.get("reason", "n < 4")),
                "accent": T.DATA_CLOSED,
            }

        if reg_multi_2.get("ok"):
            ma_vif = max(reg_multi_2["vifs"].values()) if reg_multi_2.get("vifs") else float("nan")
            chip_multi = {
                "label": "다중 회귀 (Model A · 2변수)",
                "value": f"Adj. R² = {reg_multi_2['adj_r2']:.3f}",
                "sub": f"n={reg_multi_2['n']} · Max\u00a0VIF={_fmt_vif(ma_vif)}",
                "accent": "#0F766E",
            }
        else:
            chip_multi = {
                "label": "다중 회귀 (Model A · 2변수)",
                "value": "표본 부족",
                "sub": str(reg_multi_2.get("reason", "n < 5")),
                "accent": T.DATA_CLOSED,
            }

        if reg_time_perf.get("ok"):
            p_time_s = format_p(reg_time_perf["p"]).replace(" ", "\u00a0")
            chip_time = {
                "label": f"연간 성능 변화 ({bench_choice})",
                "value": f"{reg_time_perf['b1']:+.3f} / 년",
                "sub": f"R²={reg_time_perf['r2']:.3f} · n={reg_time_perf['n']} · {p_time_s}",
                "accent": T.DATA_REG_LINE,
            }
        else:
            chip_time = {
                "label": f"연간 성능 변화 ({bench_choice})",
                "value": "표본 부족",
                "sub": str(reg_time_perf.get("reason", "n < 4")),
                "accent": T.DATA_CLOSED,
            }

    if open_n > 0 and closed_n > 0:
        acc_label = "표본 구성 (Open / Closed)"
        acc_val = f"{open_n}종 / {closed_n}종"
        acc_sub = f"Active Params 공개율 {o_ap} vs {c_ap}"
    elif open_n > 0:
        acc_label = "표본 구성 (Open 단독)"
        acc_val = f"Open {open_n}종"
        acc_sub = f"Active Params 공개율 {o_ap} · Closed 제외"
    else:
        acc_label = "표본 구성 (Closed 단독)"
        acc_val = f"Closed {closed_n}종"
        acc_sub = f"Active Params 공개율 {c_ap} · Open 제외"

    chip_access = {
        "label": acc_label,
        "value": acc_val,
        "sub": acc_sub,
        "accent": T.DATA_CLOSED,
    }
    kpi_chips = [chip_flop, chip_multi, chip_time, chip_access]

    # ── 4 Structured Empirical Findings (2x2 Grid) ───────────────────────────
    if open_n > 0 and closed_n > 0:
        f1_head = (
            f"실제 AI 모델 {tot_n}종(Open {open_n} · Closed {closed_n}) 중 "
            f"Active Parameters 공개율은 Open {o_ap} vs Closed {c_ap}로 큰 격차가 존재합니다."
        )
        f1_body = (
            f"Training compute (FLOP) 공개율도 Open {o_fl} vs Closed {c_fl}로 차이가 있으며, "
            f"{bench_choice} 유효 모델은 {bench_valid_n}종({100.0 * bench_valid_n / max(tot_n, 1):.1f}%)입니다. "
            "최신 비공개 모델의 규모 결측을 임의 대체하지 않고 유효 표본 n을 투명하게 유지하므로, "
            "추정 결과를 전체 AI 산업의 무편향 대표치로 일반화할 수 없습니다."
        )
    elif open_n > 0:
        f1_head = f"현재 필터는 Open 모델 {open_n}종만 포함하며, Active Parameters 공개율은 {o_ap}입니다."
        f1_body = (
            f"Training compute (FLOP) 공개율은 {o_fl}, {bench_choice} 유효 모델은 {bench_valid_n}종입니다. "
            "Closed 모델이 제외되어 있으므로 공개·비공개 간 격차를 확인하려면 사이드바에서 Closed를 함께 선택해 주세요."
        )
    else:
        f1_head = f"현재 필터는 Closed 모델 {closed_n}종만 포함하며, Active Parameters 공개율은 {c_ap}입니다."
        f1_body = (
            f"Training compute (FLOP) 공개율은 {c_fl}, {bench_choice} 유효 모델은 {bench_valid_n}종입니다. "
            "비공개 모델은 규모 변수 결측이 집중되어 유효 회귀 표본이 크게 줄어듭니다."
        )

    if not show_reg:
        f2_head = f"기간 {yr_span_txt}의 {tot_n}종 모델 분포는 확인 가능하며, 회귀선을 켜면 연간 추세가 산출됩니다."
        f2_body = (
            "사이드바에서 'OLS 회귀선 + 95% 신뢰구간'을 활성화하면 출시 시점 대비 벤치마크 상승 속도와 "
            "연산량(FLOP)의 연간 로그 증가 배수를 정량적으로 비교할 수 있습니다."
        )
    else:
        t_perf_part = (
            f"{bench_choice}는 연평균 {reg_time_perf['b1']:+.3f} 변화(R²={reg_time_perf['r2']:.3f}, "
            f"{format_p(reg_time_perf['p'])}, n={reg_time_perf['n']})"
            if reg_time_perf.get("ok")
            else f"{bench_choice} 시간 추세는 표본 부족({reg_time_perf.get('reason', 'n < 4')})"
        )
        if reg_time_flop.get("ok"):
            b1_fl = float(reg_time_flop["b1"])
            if math.isfinite(b1_fl) and abs(b1_fl) <= 6.0:
                yr_mult = 10.0 ** b1_fl
                mult_txt = f"연 ×{yr_mult:.1f}배" if yr_mult < 1000.0 else f"연 ×{yr_mult:.1e}배"
                t_flop_part = (
                    f"Training compute (FLOP)는 연평균 log10 {b1_fl:+.2f}({mult_txt}, "
                    f"R²={reg_time_flop['r2']:.3f}, n={reg_time_flop['n']}) 추세를 보입니다."
                )
            else:
                t_flop_part = (
                    f"Training compute (FLOP)는 연평균 log10 {b1_fl:+.2f}/년 "
                    f"(R²={reg_time_flop['r2']:.3f}, n={reg_time_flop['n']}) 추세를 보입니다."
                )
        else:
            t_flop_part = f"Training compute (FLOP) 시간 추세는 표본 부족({reg_time_flop.get('reason', 'n < 4')})입니다."
        f2_head = f"{yr_span_txt} 구간에서 {t_perf_part}로 관측됩니다."
        f2_body = (
            f"같은 기간 {t_flop_part} 다만 출시 시점과 투입 규모가 함께 증가하므로, "
            "시간 축의 상승만으로는 규모 효과와 알고리즘·사후학습 개선을 분리할 수 없습니다."
        )

    scale_pairs = [
        ("Training compute (FLOP)", reg_dir_flop),
        ("Active Parameters", reg_dir_param),
        ("Model size (parameters)", reg_dir_total),
        ("Dataset size", reg_dir_data),
    ]
    if not show_reg:
        f3_head = "회귀선 표시가 꺼져 있어 4대 규모 변수별 단일 OLS 비교가 비활성화 상태입니다."
        f3_body = (
            "사이드바에서 'OLS 회귀선 + 95% 신뢰구간'을 켜면 FLOP · Active Parameters · Model size · "
            "Dataset size의 10배당 성능 변화량과 설명력(R²)을 한눈에 비교할 수 있습니다."
        )
    else:
        ok_scales = [(lbl, r) for lbl, r in scale_pairs if r.get("ok")]
        if ok_scales:
            best_lbl, best_r = max(ok_scales, key=lambda kv: float(kv[1]["r2"]))
            f3_head = (
                f"4대 규모 축 중 {best_lbl}의 설명력이 가장 높습니다 "
                f"(R²={best_r['r2']:.3f}, 10배당 {best_r['b1']:+.3f}, {format_p(best_r['p'])}, n={best_r['n']})."
            )
            scale_bits = [
                f"{lbl.split(' (')[0]} R²={r['r2']:.3f}(n={r['n']})"
                for lbl, r in ok_scales
            ]
            f3_body = (
                f"유효 모형별 설명력은 {', '.join(scale_bits)} 순입니다. "
                "규모 변수마다 비공개 결측 패턴이 달라 유효 표본 n이 다르므로, "
                "단일 회귀 R² 비교 시 표본 크기 차이를 함께 고려해야 합니다."
            )
        else:
            f3_head = f"현재 필터 조건에서 {bench_choice}에 대해 적합 가능한 단일 규모 회귀 모형이 없습니다."
            f3_body = "사이드바의 기간 또는 Open/Closed 필터를 넓혀 유효 쌍 표본(n ≥ 4)을 확보해 주세요."

    if not show_reg:
        f4_head = "다중 회귀 분리 해석 및 LINE · HC3 가정 진단은 회귀선 활성화 시 산출됩니다."
        f4_body = (
            "이론적으로 C ≈ 6ND 관계가 있어 파라미터·데이터셋·FLOP을 동시에 투입하면 다중공선성이 커집니다. "
            "회귀선을 켜면 Model A(2변수)와 Model B(3변수)의 VIF 및 HC3 강건 표준오차 결과를 확인할 수 있습니다."
        )
    else:
        ma_ok = bool(reg_multi_2.get("ok"))
        mb_ok = bool(reg_multi_3.get("ok"))
        if ma_ok and mb_ok:
            ma_vif = max(reg_multi_2["vifs"].values()) if reg_multi_2.get("vifs") else float("nan")
            mb_vif = max(reg_multi_3["vifs"].values()) if reg_multi_3.get("vifs") else float("nan")
            f4_head = (
                f"Model A(2변수, Adj. R²={reg_multi_2['adj_r2']:.3f}, Max VIF={_fmt_vif(ma_vif)}) 대비 "
                f"Model B(3변수)는 Max VIF={_fmt_vif(mb_vif)}입니다."
            )
        elif ma_ok:
            ma_vif = max(reg_multi_2["vifs"].values()) if reg_multi_2.get("vifs") else float("nan")
            f4_head = (
                f"Model A(2변수)는 Adj. R²={reg_multi_2['adj_r2']:.3f}, Max VIF={_fmt_vif(ma_vif)}이며, "
                f"Model B(3변수)는 교집합 표본 부족({reg_multi_3.get('reason', '표본 부족')})입니다."
            )
        else:
            f4_head = (
                f"현재 필터 조건에서는 다중 회귀 교집합 표본이 부족합니다 "
                f"(Model A: {reg_multi_2.get('reason', '표본 부족')})."
            )
        if reg_dir_flop.get("ok"):
            fl_line_s = _line_pass_summary(reg_dir_flop)
            p_std = float(reg_dir_flop["p_std"])
            p_hc3 = float(reg_dir_flop["p_hc3"])
            ols_s = math.isfinite(p_std) and p_std < 0.05
            hc3_s = math.isfinite(p_hc3) and p_hc3 < 0.05
            if ols_s and hc3_s:
                hc3_note = (
                    f"FLOP 모형은 LINE 4대 가정 중 {fl_line_s} 통과로 가정 위반이 일부 있으나, "
                    f"OLS({format_p(p_std)})·HC3({format_p(p_hc3)}) 모두 5% 유의성이 유지됩니다."
                    if fl_line_s != "4 / 4"
                    else f"FLOP 모형은 LINE 4대 가정 {fl_line_s} 통과이며 OLS({format_p(p_std)})·HC3({format_p(p_hc3)}) 모두 5% 유의성이 유지됩니다."
                )
            elif ols_s != hc3_s:
                hc3_note = f"FLOP 모형은 LINE {fl_line_s}이며 OLS({format_p(p_std)})와 HC3({format_p(p_hc3)}) 판정이 달라 이분산 보정 확인이 필수입니다."
            else:
                hc3_note = f"FLOP 모형은 LINE {fl_line_s}이며 OLS({format_p(p_std)})·HC3({format_p(p_hc3)}) 모두 5% 기준 비유의입니다."
        else:
            hc3_note = "FLOP 단일 회귀 표본이 부족해 LINE · HC3 진단을 산출할 수 없습니다."
        f4_body = (
            f"{hc3_note} C ≈ 6ND 구조로 세 규모 변수를 동시 투입하면 계수 분산이 팽창하므로, "
            "2변수 Model A와 단일 FLOP 모형을 분리해 해석하는 것이 안전합니다."
        )

    findings = [
        {
            "num": "01",
            "title": "데이터 구조 · 비공개 결측 편향",
            "tabs": "01 · 원자료 · 03 · Open/Closed",
            "accent": T.DATA_CLOSED,
            "headline": f1_head,
            "body": f1_body,
        },
        {
            "num": "02",
            "title": "시간 축의 성능 · 연산량 동반 확장",
            "tabs": "02 · 시간 추이",
            "accent": T.DATA_OPEN,
            "headline": f2_head,
            "body": f2_body,
        },
        {
            "num": "03",
            "title": "4대 규모 축의 단일 스케일링 검증",
            "tabs": "04 · 스케일링 법칙",
            "accent": T.DATA_REG_LINE,
            "headline": f3_head,
            "body": f3_body,
        },
        {
            "num": "04",
            "title": "다중 회귀 분리 해석 · LINE/HC3 강건성",
            "tabs": "05 · 다중 회귀 · 06 · 회귀 진단",
            "accent": "#0F766E",
            "headline": f4_head,
            "body": f4_body,
        },
    ]

    # ── 7-Model Quantitative Evidence Matrix ─────────────────────────────────
    ev_rows: list[dict[str, Any]] = []
    simple_specs = [
        (f"Date → {bench_choice}", "02 · 시간 추이", reg_time_perf, "/ 년"),
        (f"FLOP → {bench_choice}", "04 · 스케일링", reg_dir_flop, "/ 10x"),
        (f"Active Params → {bench_choice}", "04 · 스케일링", reg_dir_param, "/ 10x"),
        (f"Model size → {bench_choice}", "04 · 스케일링", reg_dir_total, "/ 10x"),
        (f"Dataset size → {bench_choice}", "04 · 스케일링", reg_dir_data, "/ 10x"),
    ]
    for m_name, m_tab, r, unit in simple_specs:
        if r.get("ok"):
            ev_rows.append(
                {
                    "분석 모형": m_name,
                    "근거 탭": m_tab,
                    "n": int(r["n"]),
                    "설명력": f"R² {r['r2']:.3f}",
                    "핵심 효과": f"{r['b1']:+.3f} {unit}",
                    "HC3 p / VIF": format_p_short(r.get("p_hc3")),
                    "LINE": _line_pass_summary(r),
                }
            )
        else:
            ev_rows.append(
                {
                    "분석 모형": m_name,
                    "근거 탭": m_tab,
                    "n": int(r.get("n", 0)),
                    "설명력": "-",
                    "핵심 효과": str(r.get("reason", "표본 부족")),
                    "HC3 p / VIF": "-",
                    "LINE": "-",
                }
            )

    multi_specs = [
        (f"Model A (2변수) → {bench_choice}", "05 · 다중 회귀", reg_multi_2),
        (f"Model B (3변수) → {bench_choice}", "05 · 다중 회귀", reg_multi_3),
    ]
    for m_name, m_tab, r in multi_specs:
        if r.get("ok"):
            mv = max(r["vifs"].values()) if r.get("vifs") else float("nan")
            ev_rows.append(
                {
                    "분석 모형": m_name,
                    "근거 탭": m_tab,
                    "n": int(r["n"]),
                    "설명력": f"Adj. {r['adj_r2']:.3f}",
                    "핵심 효과": f"F={r['f_stat']:.2f}, {format_p_short(r['f_pval'])}",
                    "HC3 p / VIF": f"VIF {_fmt_vif(mv)}",
                    "LINE": _line_pass_summary(r),
                }
            )
        else:
            ev_rows.append(
                {
                    "분석 모형": m_name,
                    "근거 탭": m_tab,
                    "n": int(r.get("n", 0)),
                    "설명력": "-",
                    "핵심 효과": str(r.get("reason", "표본 부족")),
                    "HC3 p / VIF": "-",
                    "LINE": "-",
                }
            )

    limit_rows = list(core_conclusions["rows"]) + [
        (
            "자유 탐색 확장",
            "#0F766E",
            "07 · 자유 탐색 탭에서 주 분석 외 13개 수치·날짜 변수(LMSys Elo · GPQA · MATH 등)의 "
            "임의 X/Y · log10/선형 조합과 조합별 자동 결론 · LINE/HC3 강건성을 추가로 확인할 수 있습니다.",
        ),
    ]

    return {
        "pill_bg": pill_bg,
        "pill_fg": pill_fg,
        "stripe_clr": stripe_clr,
        "kpi_chips": kpi_chips,
        "findings": findings,
        "evidence_df": pd.DataFrame(ev_rows),
        "limit_rows": limit_rows,
    }


SB_COL_ALL_LABEL = "전체 보기"


def _reset_sunburst_col_focus() -> None:
    st.session_state["sec0_sb_col"] = SB_COL_ALL_LABEL


def _set_sunburst_focus(grp_label: str, col_label: str = SB_COL_ALL_LABEL) -> None:
    st.session_state["sec0_sb_group"] = grp_label
    st.session_state["sec0_sb_col"] = col_label


def _render_summary_card(
    kicker: str,
    left_pct: float,
    right_pct: float,
    left_cap: str,
    right_cap: str,
    rows: list[tuple[str, str]],
    badge_html: str | None = None,
) -> None:
    """Render a consistent Astryx right-side Distribution Summary card next to a plot."""
    k_esc = html.escape(kicker, quote=True)
    lc_esc = html.escape(left_cap, quote=True)
    rc_esc = html.escape(right_cap, quote=True)
    row_html = []
    for k_txt, v_txt in rows:
        row_html.append(
            f"<div class='side-stat-row'>"
            f"<span class='side-stat-k'>{html.escape(k_txt, quote=True)}</span>"
            f"<span class='side-stat-v'>{html.escape(v_txt, quote=True)}</span>"
            f"</div>"
        )
    if badge_html:
        row_html.append(badge_html)
    st.markdown(
        f"<div class='summary-side-card'>"
        f"<div class='side-kicker'>{k_esc}</div>"
        f"<div class='ratio-track'>"
        f"<div class='ratio-open' style='width:{left_pct:.1f}%;'></div>"
        f"<div class='ratio-closed' style='width:{right_pct:.1f}%;'></div>"
        f"</div>"
        f"<div class='ratio-caption'><span>{lc_esc}</span><span>{rc_esc}</span></div>"
        f"{''.join(row_html)}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _format_simple_table(items: list[tuple[str, dict]], use_hc3: bool = False) -> pd.DataFrame:
    stat_col = "z" if use_hc3 else "t"
    rows = []
    for label, reg in items:
        if reg.get("ok"):
            rows.append(
                {
                    "규모 변수 (개별 OLS)": label,
                    "n": int(reg["n"]),
                    "b1 (10x)": round(reg["b1"], 4),
                    "SE": round(reg["se"], 4),
                    stat_col: round(reg["t"], 2) if pd.notna(reg["t"]) else None,
                    "p": format_p_short(reg["p"]),
                    "95% CI": f"{reg['ci_low']:+.3f} ~ {reg['ci_high']:+.3f}",
                    "R²": round(reg["r2"], 3),
                    "RSE": round(reg["rse"], 3),
                }
            )
        else:
            rows.append(
                {
                    "규모 변수 (개별 OLS)": label,
                    "n": int(reg.get("n", 0)),
                    "b1 (10x)": None,
                    "SE": None,
                    stat_col: None,
                    "p": "-",
                    "95% CI": str(reg.get("reason", "-")),
                    "R²": None,
                    "RSE": None,
                }
            )
    return pd.DataFrame(rows)


def _format_multi_table(res: dict) -> pd.DataFrame:
    stat_col = "z" if res.get("use_hc3") else "t"
    rows = []
    for t in res["terms"]:
        vif_val = t["vif"]
        rows.append(
            {
                "Variable": t["label"],
                "coef": round(t["coef"], 4),
                "SE": round(t["se"], 4),
                stat_col: round(t["t"], 2) if pd.notna(t["t"]) else None,
                "p": format_p_short(t["p"]),
                "95% CI": f"{t['ci_low']:+.3f} ~ {t['ci_high']:+.3f}",
                "VIF": round(vif_val, 2) if pd.notna(vif_val) else None,
            }
        )
    return pd.DataFrame(rows)


def _format_hc3_table(reg: dict) -> pd.DataFrame:
    rows = []
    if "se_std" in reg:
        var_name = reg.get("var_name", reg.get("x_col", "x"))
        rows.append(
            {
                "Variable": var_name,
                "Method": "OLS",
                "coef": round(reg["b1"], 4),
                "SE": round(reg["se_std"], 4),
                "t / z": round(reg["t_std"], 2) if pd.notna(reg["t_std"]) else None,
                "p": format_p_short(reg["p_std"]),
                "95% CI": f"{reg['ci_std'][0]:+.3f} ~ {reg['ci_std'][1]:+.3f}",
            }
        )
        rows.append(
            {
                "Variable": var_name,
                "Method": "HC3",
                "coef": round(reg["b1"], 4),
                "SE": round(reg["se_hc3"], 4),
                "t / z": round(reg["t_hc3"], 2) if pd.notna(reg["t_hc3"]) else None,
                "p": format_p_short(reg["p_hc3"]),
                "95% CI": f"{reg['ci_hc3'][0]:+.3f} ~ {reg['ci_hc3'][1]:+.3f}",
            }
        )
    elif "terms" in reg:
        for t in reg["terms"]:
            rows.append(
                {
                    "Variable": t["label"],
                    "Method": "OLS",
                    "coef": round(t["coef"], 4),
                    "SE": round(t["se_std"], 4),
                    "t / z": round(t["t_std"], 2) if pd.notna(t["t_std"]) else None,
                    "p": format_p_short(t["p_std"]),
                    "95% CI": f"{t['ci_std'][0]:+.3f} ~ {t['ci_std'][1]:+.3f}",
                }
            )
            rows.append(
                {
                    "Variable": t["label"],
                    "Method": "HC3",
                    "coef": round(t["coef"], 4),
                    "SE": round(t["se_hc3"], 4),
                    "t / z": round(t["t_hc3"], 2) if pd.notna(t["t_hc3"]) else None,
                    "p": format_p_short(t["p_hc3"]),
                    "95% CI": f"{t['ci_hc3'][0]:+.3f} ~ {t['ci_hc3'][1]:+.3f}",
                }
            )
    return pd.DataFrame(rows)


def _format_multi_header(res: dict) -> str:
    se_tag = " · HC3" if res.get("use_hc3") else ""
    return (
        f"F={res['f_stat']:.2f} · {format_p(res['f_pval'])} · "
        f"R²={res['r2']:.3f} · Adj. R²={res['adj_r2']:.3f} · "
        f"RSE={res['rse']:.3f} · n={res['n']}{se_tag}"
    )


EXPLORER_PRESETS: list[tuple[str, str, str, str, str]] = [
    ("FLOP → LMSys Elo", "Training compute (FLOP)", "log10", "LMSys Elo", "선형"),
    ("FLOP → GPQA", "Training compute (FLOP)", "log10", "GPQA", "선형"),
    ("MMLU → BBH", "MMLU", "선형", "BBH", "선형"),
    ("Active Params → FLOP", "Active Parameters", "log10", "Training compute (FLOP)", "log10"),
]


def _apply_explorer_preset(xv: str, xs: str, yv: str, ys: str) -> None:
    st.session_state["sec7_x_var"] = xv
    st.session_state["sec7_x_scale"] = xs
    st.session_state["sec7_y_var"] = yv
    st.session_state["sec7_y_scale"] = ys


def _sync_x_scale_default() -> None:
    xv = st.session_state.get("sec7_x_var", "Training compute (FLOP)")
    meta = EXPLORER_VAR_META.get(xv, {})
    st.session_state["sec7_x_scale"] = "log10" if meta.get("default_log", False) else "선형"


def _sync_y_scale_default() -> None:
    yv = st.session_state.get("sec7_y_var", "LMSys Elo")
    meta = EXPLORER_VAR_META.get(yv, {})
    st.session_state["sec7_y_scale"] = "log10" if meta.get("default_log", False) else "선형"


def _fmt_pow10_mult(exp_val: float) -> str:
    if not math.isfinite(exp_val):
        return "-"
    if -6.0 <= exp_val <= 6.0:
        return f"{10.0 ** exp_val:.2f}배"
    return f"10^({exp_val:+.2f})배"


def _format_explorer_slope_short(reg: dict[str, Any]) -> tuple[str, str]:
    """Return concise (label, value) pair for the right-side PLOT SUMMARY · CUSTOM slope row."""
    x_meta = EXPLORER_VAR_META[reg["x_key"]]
    y_meta = EXPLORER_VAR_META[reg["y_key"]]
    x_log = bool(reg.get("x_log"))
    y_log = bool(reg.get("y_log"))
    b1 = float(reg["b1"])

    if x_log and y_log:
        return ("기울기 (탄력성)", f"{b1:+.3f} ({_fmt_pow10_mult(b1)}/10x)")
    if x_log and not y_log:
        return ("기울기 (10x)", _fmt_custom_slope_num(b1, y_meta["kind"], False))
    if (not x_log) and y_log and x_meta["kind"] == "date":
        return ("연간 성장", f"{_fmt_pow10_mult(b1)} / yr")
    if (not x_log) and (not y_log) and x_meta["kind"] == "date":
        return ("연간 기울기", f"{_fmt_custom_slope_num(b1, y_meta['kind'], False)} / yr")
    return ("기울기 (b1)", _fmt_custom_slope_num(b1, y_meta["kind"], y_log))


def _build_explorer_conclusion_rows(
    view: pd.DataFrame,
    x_key: str,
    y_key: str,
    x_log: bool,
    y_log: bool,
    reg: dict[str, Any],
    show_reg: bool,
) -> list[tuple[str, str, str]]:
    """Generate 4 data-grounded plain-Korean conclusion & caution rows for Tab 07."""
    x_meta = EXPLORER_VAR_META[x_key]
    y_meta = EXPLORER_VAR_META[y_key]
    n_view = max(len(view), 1)
    n_x = int(reg.get("n_x_valid", 0))
    n_y = int(reg.get("n_y_valid", 0))
    cov_x = 100.0 * n_x / n_view
    cov_y = 100.0 * n_y / n_view

    if reg.get("same_var"):
        return [
            (
                "실증 결론",
                T.DATA_OPEN,
                f"X축과 Y축에 동일한 변수({x_key})가 선택되어 회귀분석을 수행하지 않습니다. "
                "서로 다른 두 변수를 선택하면 기울기·설명력(R²)·유의성 결론이 자동으로 계산됩니다.",
            ),
            (
                "표본 · 결측 진단",
                T.DATA_REG_LINE,
                f"현재 필터({len(view)}종)에서 {x_key} 유효 표본은 n={n_x} ({cov_x:.1f}%)입니다.",
            ),
            (
                "가정 · 강건성",
                "#475569",
                "서로 다른 두 변수를 선택하면 BP(등분산)·RESET(선형성) 검정과 OLS vs HC3 강건 표준오차 비교 결과가 표시됩니다.",
            ),
            (
                "축 · 해석 유의",
                "#475569",
                "상단 프리셋(FLOP → LMSys Elo, FLOP → GPQA, MMLU → BBH, Active Params → FLOP)으로 대표 조합을 바로 확인할 수 있습니다.",
            ),
        ]

    n_pair = int(reg.get("n", 0))
    n_open = int(reg.get("n_open", 0))
    n_closed = int(reg.get("n_closed", 0))
    pair_pct = 100.0 * n_pair / n_view
    o_pct = (100.0 * n_open / n_pair) if n_pair > 0 else 0.0
    c_pct = (100.0 * n_closed / n_pair) if n_pair > 0 else 0.0

    low_cov_notes: list[str] = []
    if cov_x < 50.0:
        low_cov_notes.append(f"{x_key}({cov_x:.1f}%)")
    if cov_y < 50.0:
        low_cov_notes.append(f"{y_key}({cov_y:.1f}%)")

    sample_base = (
        f"현재 필터({len(view)}종) 중 유효 쌍 표본은 n={n_pair} ({pair_pct:.1f}%)이며, "
        f"Open {n_open}종({o_pct:.0f}%) · Closed {n_closed}종({c_pct:.0f}%)로 구성됩니다."
    )
    if n_pair < 4:
        sample_warn = " 유효 쌍이 4개 미만이라 회귀 추정이 불가능합니다."
        sample_clr = T.DATA_CLOSED
    elif n_pair < 15:
        extra = f" · {', '.join(low_cov_notes)} 관측률 50% 미만" if low_cov_notes else ""
        sample_warn = f" 소표본(n < 15{extra}) 구간이므로 추정 계수가 일부 극단 모델에 민감하고 불확실성이 큽니다."
        sample_clr = T.DATA_CLOSED
    elif low_cov_notes:
        sample_warn = (
            f" {', '.join(low_cov_notes)}의 유효 관측률이 50% 미만으로 선택·결측 편향에 유의해야 합니다(결측 임의 대체 없음)."
        )
        sample_clr = T.DATA_CLOSED
    else:
        sample_warn = " 두 변수 모두 유효 관측률 50% 이상이며, 결측은 임의 대체 없이 교집합 쌍만 사용했습니다."
        sample_clr = T.DATA_REG_LINE
    sample_desc = sample_base + sample_warn

    # Axis / interpretation caution text
    scale_notes: list[str] = []
    linear_scales = [
        k for k, is_lg in ((x_key, x_log), (y_key, y_log))
        if EXPLORER_VAR_META[k]["default_log"] and not is_lg
    ]
    log_benches = [
        k for k, is_lg in ((x_key, x_log), (y_key, y_log))
        if (not EXPLORER_VAR_META[k]["default_log"]) and is_lg
    ]
    if linear_scales:
        scale_notes.append(
            f"{', '.join(linear_scales)}에 선형 축이 적용되어 자릿수 격차(우측 치우침)로 상위 소수 모델의 레버리지가 커질 수 있으므로 자릿수 비교에는 log10 축을 권장합니다."
        )
    if log_benches:
        scale_notes.append(
            f"{', '.join(log_benches)}에 log10 축이 적용되어 절대 점수 차 대신 상대 비율 변화로 해석됩니다."
        )
    if not scale_notes:
        axis_desc_head = (
            f"X축({'log10' if x_log else '선형'}) · Y축({'log10' if y_log else '선형'}) 기준 분석입니다. "
        )
    else:
        axis_desc_head = " ".join(scale_notes) + " "
    axis_desc = (
        f"{axis_desc_head}모든 결과는 통제 실험이 아닌 관측 자료의 상관관계이며(인과 해석 금지), "
        "회귀선과 95% 신뢰·예측구간은 관측 범위 내부만 표시합니다(미래 외삽 금지)."
    )

    if not show_reg:
        x_med_txt = _fmt_explorer_value(reg.get("x_raw_med", float("nan")), x_meta["kind"])
        y_med_txt = _fmt_explorer_value(reg.get("y_raw_med", float("nan")), y_meta["kind"])
        return [
            (
                "실증 결론",
                T.DATA_OPEN,
                f"사이드바에서 'OLS 회귀선 + 95% 신뢰구간'이 꺼져 있어 분포만 표시합니다. "
                f"유효 쌍 n={n_pair}({pair_pct:.1f}%), {x_key} 중앙값 {x_med_txt}, {y_key} 중앙값 {y_med_txt}입니다.",
            ),
            ("표본 · 결측 진단", sample_clr, sample_desc),
            (
                "가정 · 강건성",
                "#475569",
                "사이드바에서 OLS 회귀선을 켜면 BP(등분산)·RESET(선형성) 검정과 OLS vs HC3 강건성 비교가 자동으로 표시됩니다.",
            ),
            ("축 · 해석 유의", "#475569", axis_desc),
        ]

    if not reg.get("ok"):
        return [
            (
                "실증 결론",
                T.DATA_CLOSED,
                f"{x_key} → {y_key} 조합은 현재 필터 조건에서 유효 쌍이 부족하거나 분산이 0이라({reg.get('reason', 'n < 4')}) "
                "단일 OLS 회귀를 적합할 수 없습니다. 사이드바 필터를 넓히거나 다른 변수를 선택해 주세요.",
            ),
            ("표본 · 결측 진단", sample_clr, sample_desc),
            (
                "가정 · 강건성",
                "#475569",
                "유효 쌍 표본 n ≥ 4 및 양 축의 분산이 확보되어야 LINE 가정 검정과 HC3 강건 표준오차를 산출할 수 있습니다.",
            ),
            ("축 · 해석 유의", "#475569", axis_desc),
        ]

    b1 = float(reg["b1"])
    r2 = float(reg["r2"])
    t_act = float(reg["t"])
    p_act = float(reg["p"])
    stat_sym = "z" if reg.get("use_hc3") else "t"
    p_txt = format_p(p_act)
    sig_act = math.isfinite(p_act) and p_act < 0.05
    dir_txt = "양(+)의" if b1 > 0 else ("음(-)의" if b1 < 0 else "수평")
    sig_clause = (
        f"통계적으로 유의한 {dir_txt} 선형 경향이 관측됩니다"
        if sig_act
        else "유의수준 5%에서 통계적으로 유의한 선형 경향은 확인되지 않습니다"
    )
    stat_parenthetical = f"(R²={r2:.3f}, {stat_sym}={t_act:.2f}, {p_txt}, n={n_pair})"

    if x_log and y_log:
        eff_txt = (
            f"로그-로그 탄력성 b1={b1:+.3f}로, {x_key} 값이 10배 커질 때 {y_key} 값은 평균 "
            f"{_fmt_pow10_mult(b1)} 변화하며{stat_parenthetical}, {sig_clause}."
        )
    elif x_log and not y_log:
        b1_s = _fmt_custom_slope_num(b1, y_meta["kind"], False)
        unit_tail = "년" if y_meta["kind"] == "date" else ""
        eff_txt = (
            f"{x_key} 값이 10배 커질수록 {y_key} 값은 평균 {b1_s}{unit_tail} 변화하며"
            f"{stat_parenthetical}, {sig_clause}."
        )
    elif (not x_log) and y_log:
        if x_meta["kind"] == "date":
            eff_txt = (
                f"출시 시점이 1년 지날수록 {y_key} 값은 평균 {_fmt_pow10_mult(b1)}(log10 {b1:+.2f}/년) 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "score01":
            step_lg = b1 * 0.1
            eff_txt = (
                f"{x_key} 값이 0.10 높아질수록 {y_key} 값은 평균 {_fmt_pow10_mult(step_lg)}(log10 {step_lg:+.3f}) 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "rating":
            step_lg = b1 * 100.0
            eff_txt = (
                f"{x_key} 값이 100점 높아질수록 {y_key} 값은 평균 {_fmt_pow10_mult(step_lg)}(log10 {step_lg:+.3f}) 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        else:
            eff_txt = (
                f"{x_key} 선형 원척도 1단위당 log10({y_key}) 기울기는 {b1:+.2e}이며"
                f"{stat_parenthetical}, {sig_clause}."
            )
    else:
        if x_meta["kind"] == "date":
            b1_s = _fmt_custom_slope_num(b1, y_meta["kind"], False)
            eff_txt = (
                f"출시 시점이 1년 지날수록 {y_key} 값은 평균 {b1_s} 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "score01" and y_meta["kind"] == "score01":
            eff_txt = (
                f"{x_key} 값이 0.10 높아질수록 {y_key} 값은 평균 {b1 * 0.1:+.3f}(기울기 {b1:+.3f}) 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "score01" and y_meta["kind"] == "rating":
            eff_txt = (
                f"{x_key} 값이 0.10 높아질수록 {y_key} 값은 평균 {b1 * 0.1:+.1f} 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "rating" and y_meta["kind"] == "score01":
            eff_txt = (
                f"{x_key} 값이 100점 높아질수록 {y_key} 값은 평균 {b1 * 100.0:+.3f} 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        elif x_meta["kind"] == "rating" and y_meta["kind"] == "rating":
            eff_txt = (
                f"{x_key} 값이 100점 높아질수록 {y_key} 값은 평균 {b1 * 100.0:+.1f}(기울기 {b1:+.3f}) 변화하며"
                f"{stat_parenthetical}, {sig_clause}."
            )
        else:
            b1_s = _fmt_custom_slope_num(b1, y_meta["kind"], False)
            eff_txt = (
                f"{x_key} 선형 원척도 기준 기울기는 {b1_s}{stat_parenthetical}이며, {sig_clause}."
            )

    # LINE (BP + RESET) & OLS vs HC3 robustness summary
    line = reg.get("line") or {}
    bp_p = line.get("bp_p")
    reset_p = line.get("reset_p")
    if bp_p is None or not math.isfinite(bp_p):
        bp_txt = "BP 검정 불가"
    elif bp_p < 0.05:
        bp_txt = f"BP {format_p(bp_p)} (이분산 경고)"
    else:
        bp_txt = f"BP {format_p(bp_p)} (등분산 양호)"

    if reset_p is None or not math.isfinite(reset_p):
        reset_txt = "RESET 검정 불가"
    elif reset_p < 0.05:
        reset_txt = f"RESET {format_p(reset_p)} (비선형·포화 가능)"
    else:
        reset_txt = f"RESET {format_p(reset_p)} (선형성 양호)"

    t_std = float(reg["t_std"])
    p_std = float(reg["p_std"])
    t_hc3 = float(reg["t_hc3"])
    p_hc3 = float(reg["p_hc3"])
    ols_sig = math.isfinite(p_std) and p_std < 0.05
    hc3_sig = math.isfinite(p_hc3) and p_hc3 < 0.05

    if ols_sig and hc3_sig:
        robust_note = "OLS와 HC3 모두 유의(p < 0.05)해 이분산 보정 후에도 결론이 유지됩니다."
        robust_clr = "#0F766E"
    elif ols_sig != hc3_sig:
        robust_note = "OLS와 HC3의 5% 유의성 판정이 달라져 이분산 영향에 각별히 주의해야 합니다."
        robust_clr = "#B84D00"
    else:
        robust_note = "OLS와 HC3 모두 5% 기준 비유의로 일관됩니다."
        robust_clr = "#475569"

    diag_desc = (
        f"{bp_txt} · {reset_txt} | "
        f"OLS t={t_std:.2f} ({format_p(p_std)}) vs HC3 z={t_hc3:.2f} ({format_p(p_hc3)}) — {robust_note}"
    )

    return [
        ("실증 결론", T.DATA_OPEN if sig_act else "#475569", eff_txt),
        ("표본 · 결측 진단", sample_clr, sample_desc),
        ("가정 · 강건성 (LINE · HC3)", robust_clr, diag_desc),
        ("축 · 해석 유의", "#475569", axis_desc),
    ]


def main() -> None:
    try:
        data, baselines, raw_cols = load_scaling_data()
    except (FileNotFoundError, pd.errors.EmptyDataError, ValueError) as exc:
        st.error(f"Data load error: {exc}")
        st.stop()

    # ── Sidebar Controls (Cool-Slate Research Rail, 2 Visual Groups) ─────────
    st.sidebar.header("필터 및 회귀 설정")
    st.sidebar.markdown("<div class='sidebar-group-label'>데이터 필터</div>", unsafe_allow_html=True)
    bench_choice = st.sidebar.selectbox(
        "Benchmark",
        options=BENCHMARK_OPTIONS,
    )
    random_line = baselines.get(bench_choice, 0.25)

    min_yr = int(data["_year"].min())
    max_yr = int(data["_year"].max())
    yr_range = st.sidebar.slider(
        "Date",
        min_value=min_yr,
        max_value=max_yr,
        value=(min_yr, max_yr),
    )

    selected_access = st.sidebar.multiselect(
        "Open/Closed",
        options=ACCESS_OPTIONS,
        default=ACCESS_OPTIONS,
    )

    st.sidebar.divider()
    st.sidebar.markdown("<div class='sidebar-group-label'>표시 및 회귀 설정</div>", unsafe_allow_html=True)
    show_summary = st.sidebar.checkbox("Plot Summary 표시", value=True)
    show_reg = st.sidebar.checkbox("OLS 회귀선 + 95% 신뢰구간", value=True)
    show_pi = st.sidebar.checkbox("95% 예측구간", value=False, disabled=not show_reg)
    use_hc3 = st.sidebar.checkbox("HC3 강건 표준오차", value=False, disabled=not show_reg)

    # Single filtered dataframe `view` used by EVERY KPI, chart, regression, table & CSV
    view = data.loc[
        data["_year"].between(yr_range[0], yr_range[1])
        & data["_access"].isin(selected_access)
    ].copy()

    if view.empty:
        st.warning("선택한 조건에 해당하는 모델이 없습니다.")
        st.stop()

    yr_span_txt = f"{yr_range[0]}" if yr_range[0] == yr_range[1] else f"{yr_range[0]}–{yr_range[1]}"
    open_n = int((view["_access"] == "Open").sum())
    closed_n = int((view["_access"] == "Closed").sum())

    # ── Fit Weeks 6-7 OLS / Multiple Regression Models on `view` ─────────────
    reg_time_perf = fit_simple_ols(view, "year_frac", bench_choice, use_hc3=use_hc3)
    reg_time_flop = fit_simple_ols(view, "year_frac", "log10_flop", use_hc3=use_hc3)
    reg_time_param = fit_simple_ols(view, "year_frac", "log10_params", use_hc3=use_hc3)
    reg_time_total = fit_simple_ols(view, "year_frac", "log10_total_params", use_hc3=use_hc3)
    reg_time_data = fit_simple_ols(view, "year_frac", "log10_dataset", use_hc3=use_hc3)

    reg_dir_flop = fit_simple_ols(view, "log10_flop", bench_choice, use_hc3=use_hc3)
    reg_dir_param = fit_simple_ols(view, "log10_params", bench_choice, use_hc3=use_hc3)
    reg_dir_total = fit_simple_ols(view, "log10_total_params", bench_choice, use_hc3=use_hc3)
    reg_dir_data = fit_simple_ols(view, "log10_dataset", bench_choice, use_hc3=use_hc3)

    reg_multi_2 = fit_multi_ols(view, ["log10_params", "log10_dataset"], bench_choice, use_hc3=use_hc3)
    reg_multi_3 = fit_multi_ols(
        view, ["log10_flop", "log10_params", "log10_dataset"], bench_choice, use_hc3=use_hc3
    )

    # ── Build Minimalist Executive Hero Banner + 4 Clean KPI Tiles ───────────
    perf_valid = pd.to_numeric(view[bench_choice], errors="coerce").dropna()
    best_val = f"{perf_valid.max():.3f}" if not perf_valid.empty else "-"
    med_val = f"{perf_valid.median():.3f}" if not perf_valid.empty else "-"
    r2_val = (
        f"{reg_dir_flop['r2']:.3f}"
        if (show_reg and reg_dir_flop.get("ok"))
        else "-"
    )
    kpi_items: list[dict[str, str]] = [
        {
            "label": "모델 수",
            "value": f"{len(view)}개",
            "accent": T.COLOR_ON_DARK_MUTED,
        },
        {
            "label": f"{bench_choice} 최고",
            "value": best_val,
            "accent": T.COLOR_HERO_BLUE,
        },
        {
            "label": f"{bench_choice} 중앙값",
            "value": med_val,
            "accent": T.COLOR_HERO_GREEN,
        },
        {
            "label": "연산량 설명력 (R²)",
            "value": r2_val,
            "accent": T.COLOR_HERO_ORANGE if r2_val != "-" else T.DATA_NEUTRAL,
        },
    ]

    core_conclusions = _build_core_conclusions(
        view=view,
        bench_choice=bench_choice,
        random_line=random_line,
        reg_dir_flop=reg_dir_flop,
        reg_multi_2=reg_multi_2,
        reg_multi_3=reg_multi_3,
        show_reg=show_reg,
    )

    _render_hero_banner(
        yr_span_txt=yr_span_txt,
        bench_choice=bench_choice,
        open_n=open_n,
        closed_n=closed_n,
        kpi_items=kpi_items,
        verdict_badge=core_conclusions["verdict_badge"],
        verdict_text=core_conclusions["verdict_text"],
        verdict_accent=core_conclusions["verdict_accent"],
    )

    scale_label_to_key = {
        SCALE_META[k]["raw_col"]: k
        for k in ["log10_flop", "log10_params", "log10_total_params", "log10_dataset"]
    }
    scale_options = list(scale_label_to_key.keys())

    # ── 8-Tab Presentation Structure (Frozen Tabs 01–06 + Tab 07 Explorer + Tab 08 Conclusions) ─
    tab_raw, tab1, tab2, tab3, tab4, tab5, tab_explore, tab_conclusion = st.tabs(
        [
            "01 · 원자료",
            "02 · 시간 추이",
            "03 · Open / Closed",
            "04 · 스케일링 법칙",
            "05 · 다중 회귀",
            "06 · 회귀 진단",
            "07 · 자유 탐색",
            "08 · 핵심 결론",
        ]
    )

    # ── TAB 1 (NEW): Raw Dataset Column Sunburst, Coverage & Raw CSV Table ───
    with tab_raw:
        raw_note = (
            "※ 24개 원자료 컬럼을 5개 역할로 분류하고 바깥 링 색 농도로 유효 관측률(0~100%)을 표시했습니다. "
            "아래 '휠 영역 확대'·'세부 컬럼 확대'로 선택하거나 휠 조각을 직접 클릭하면 상세 설명과 Open / Closed / 결측 비중을 확인할 수 있습니다."
        )
        st.markdown(
            f"<div class='y-axis-note'>{html.escape(raw_note, quote=True)}</div>",
            unsafe_allow_html=True,
        )
        raw_view_opts = [
            "컬럼 계층 휠 (Sunburst)",
            "유효 관측률 (Bar)",
            "Open / Closed 공개율 (Bar)",
        ]
        if st.session_state.get("sec0_raw_toggle") not in raw_view_opts:
            st.session_state["sec0_raw_toggle"] = raw_view_opts[0]

        if show_summary:
            col_t0_chart, col_t0_side = st.columns([2.7, 1.3], gap="medium")
        else:
            col_t0_chart, col_t0_side = st.container(), None

        with col_t0_chart:
            with st.container(border=True, key="card_sec0_raw"):
                cur_t0 = st.session_state.get("sec0_raw_toggle", raw_view_opts[0])
                if cur_t0 == raw_view_opts[0]:
                    t0_title = f"원자료 컬럼 구조 · {len(raw_cols)}개 컬럼 (n={len(view)})"
                elif cur_t0 == raw_view_opts[1]:
                    t0_title = f"컬럼별 유효 관측률 · {len(raw_cols)}개 컬럼 (n={len(view)})"
                else:
                    t0_title = f"Open / Closed 주요 컬럼 공개율 (n={len(view)})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(t0_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )
                raw_view_choice = st.radio(
                    "Raw Data View Toggle",
                    options=raw_view_opts,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="sec0_raw_toggle",
                )
                if raw_view_choice == raw_view_opts[0]:
                    role_items_html = "".join(
                        f"<span class='sunburst-legend-item'>"
                        f"<span class='sunburst-swatch' style='background:{g['color']};'></span>"
                        f"{html.escape(g['label'])}</span>"
                        for g in RAW_COLUMN_GROUPS
                    )
                    drill_items = [
                        ("Open 유효", T.DATA_OPEN),
                        ("Closed 유효", T.DATA_CLOSED),
                        ("결측 (NaN)", SUNBURST_MISSING_COLOR),
                    ]
                    drill_items_html = "".join(
                        f"<span class='sunburst-legend-item'>"
                        f"<span class='sunburst-swatch' style='background:{clr};'></span>"
                        f"{html.escape(lbl)}</span>"
                        for lbl, clr in drill_items
                    )
                    st.markdown(
                        f"<div class='sunburst-legend'>"
                        f"<div class='sunburst-legend-row'>"
                        f"<span class='sunburst-legend-tag'>역할 · 안쪽 링</span>"
                        f"<div class='sunburst-legend-items'>{role_items_html}</div>"
                        f"</div>"
                        f"<div class='sunburst-legend-row'>"
                        f"<span class='sunburst-legend-tag'>농도 · 바깥 링</span>"
                        f"<div class='sunburst-legend-items'>"
                        f"<span class='sunburst-ramp-wrap'><span>0%</span>"
                        f"<span class='sunburst-ramp-bar'></span><span>100%</span></span>"
                        f"<span class='sunburst-hint'>색이 진할수록 유효 관측률 높음</span>"
                        f"</div>"
                        f"</div>"
                        f"<div class='sunburst-legend-row'>"
                        f"<span class='sunburst-legend-tag'>확대 · 하위 링</span>"
                        f"<div class='sunburst-legend-items'>{drill_items_html}"
                        f"<span class='sunburst-hint'>· 조각 클릭 시 확대·하단 상세표 연동 (중앙 원 클릭: 상위 복귀)</span>"
                        f"</div>"
                        f"</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    # Step-by-step zoom controls with full 2-way Sunburst click sync
                    group_col_counts = {
                        g["key"]: sum(
                            1
                            for c in raw_cols
                            if RAW_COLUMN_META.get(c, {}).get("group", "notes") == g["key"]
                        )
                        for g in RAW_COLUMN_GROUPS
                    }
                    sb_group_all_lbl = f"전체 {len(raw_cols)}컬럼"
                    sb_group_label_to_key: dict[str, str] = {sb_group_all_lbl: "root"}
                    sb_group_key_to_label: dict[str, str] = {"root": sb_group_all_lbl}
                    for g in RAW_COLUMN_GROUPS:
                        glbl = f"{g['label']} ({group_col_counts.get(g['key'], 0)})"
                        sb_group_label_to_key[glbl] = g["key"]
                        sb_group_key_to_label[g["key"]] = glbl
                    group_opt_labels = list(sb_group_label_to_key.keys())

                    all_col_name_to_label: dict[str, str] = {}
                    all_col_label_to_name: dict[str, str] = {}
                    for ck in raw_cols:
                        meta_c = RAW_COLUMN_META.get(ck, {})
                        ko_c = meta_c.get("ko_short", meta_c.get("desc", ck))
                        col_lbl = f"{ck} · {ko_c}"
                        all_col_name_to_label[ck] = col_lbl
                        all_col_label_to_name[col_lbl] = ck

                    def _sync_sunburst_group_from_col() -> None:
                        chosen_lbl = st.session_state.get("sec0_sb_col", SB_COL_ALL_LABEL)
                        if chosen_lbl == SB_COL_ALL_LABEL:
                            return
                        cname = all_col_label_to_name.get(chosen_lbl)
                        if not cname:
                            return
                        gk = RAW_COLUMN_META.get(cname, {}).get("group", "notes")
                        st.session_state["sec0_sb_group"] = sb_group_key_to_label.get(gk, sb_group_all_lbl)

                    if st.session_state.get("sec0_sb_group") not in sb_group_label_to_key:
                        st.session_state["sec0_sb_group"] = sb_group_all_lbl

                    sb_ctrl_grp, sb_ctrl_col = st.columns([1.05, 1.35], gap="small")
                    with sb_ctrl_grp:
                        sb_group_lbl = st.selectbox(
                            "휠 영역 확대 (역할 그룹)",
                            options=group_opt_labels,
                            key="sec0_sb_group",
                            on_change=_reset_sunburst_col_focus,
                        )
                    sb_group_sel = sb_group_label_to_key[sb_group_lbl]

                    if sb_group_sel == "root":
                        scope_cols = list(raw_cols)
                    else:
                        scope_cols = [
                            c
                            for c in raw_cols
                            if RAW_COLUMN_META.get(c, {}).get("group", "notes") == sb_group_sel
                        ]
                    scope_cols_sorted = sorted(
                        scope_cols,
                        key=lambda c: (
                            -int((view[c].notna() & view[c].astype(str).str.strip().ne("")).sum())
                            if c in view.columns
                            else 0,
                            c,
                        ),
                    )
                    sb_col_label_to_name: dict[str, str] = {SB_COL_ALL_LABEL: "__all__"}
                    for ck in scope_cols_sorted:
                        sb_col_label_to_name[all_col_name_to_label[ck]] = ck
                    col_opt_labels = list(sb_col_label_to_name.keys())
                    if st.session_state.get("sec0_sb_col") not in sb_col_label_to_name:
                        st.session_state["sec0_sb_col"] = SB_COL_ALL_LABEL

                    with sb_ctrl_col:
                        sb_col_lbl = st.selectbox(
                            "세부 컬럼 확대 (상세 의미·비중)",
                            options=col_opt_labels,
                            key="sec0_sb_col",
                            on_change=_sync_sunburst_group_from_col,
                        )
                    sb_col_sel = sb_col_label_to_name[sb_col_lbl]

                    if sb_col_sel != "__all__":
                        sb_focus_id = f"col::{sb_col_sel}"
                    elif sb_group_sel != "root":
                        sb_focus_id = f"grp::{sb_group_sel}"
                    else:
                        sb_focus_id = "root"
                    st.session_state["sec0_sb_focus"] = sb_focus_id

                    sb_parent_map = resolve_sunburst_parent_map(raw_cols)

                    def _on_sunburst_select() -> None:
                        ev = st.session_state.get("sunburst_wheel_chart")
                        sel = ev.get("selection") if isinstance(ev, dict) else getattr(ev, "selection", None)
                        pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
                        if not pts:
                            return
                        pt0 = pts[0]
                        pt_id = pt0.get("id", "") if isinstance(pt0, dict) else getattr(pt0, "id", "")
                        if not pt_id or pt_id not in sb_parent_map:
                            return
                        cur_focus = st.session_state.get("sec0_sb_focus", "root")
                        if pt_id == cur_focus:
                            nxt = sb_parent_map.get(cur_focus) or "root"
                        elif pt_id.startswith("leaf::"):
                            nxt = sb_parent_map.get(pt_id, "root")
                        else:
                            nxt = pt_id
                        st.session_state["sec0_sb_focus"] = nxt
                        if nxt == "root":
                            st.session_state["sec0_sb_group"] = sb_group_all_lbl
                            st.session_state["sec0_sb_col"] = SB_COL_ALL_LABEL
                        elif nxt.startswith("grp::"):
                            gk = nxt[len("grp::") :]
                            st.session_state["sec0_sb_group"] = sb_group_key_to_label.get(gk, sb_group_all_lbl)
                            st.session_state["sec0_sb_col"] = SB_COL_ALL_LABEL
                        elif nxt.startswith("col::"):
                            cname = nxt[len("col::") :]
                            parent_g = sb_parent_map.get(nxt, "")
                            gk = parent_g[len("grp::") :] if parent_g.startswith("grp::") else "root"
                            st.session_state["sec0_sb_group"] = sb_group_key_to_label.get(gk, sb_group_all_lbl)
                            st.session_state["sec0_sb_col"] = all_col_name_to_label.get(cname, SB_COL_ALL_LABEL)

                    fig_raw = build_dataset_column_sunburst(view, raw_cols, focus_id=sb_focus_id)
                    st.plotly_chart(
                        fig_raw,
                        width="stretch",
                        theme=None,
                        config=PLOTLY_CONFIG,
                        on_select=_on_sunburst_select,
                        selection_mode=("points",),
                        key="sunburst_wheel_chart",
                    )

                    # Synchronized readable detail card when zoomed into a Role Group or Column
                    sb_detail = get_sunburst_focus_details(view, raw_cols, sb_focus_id)
                    if sb_detail["kind"] == "group":
                        g_det = sb_detail["group"]
                        g_rows = sb_detail["rows"]
                        crumb_html = (
                            f"<span class='sunburst-swatch' style='background:{g_det['color']};'></span>"
                            f"<span>원자료 전체</span><span class='sunburst-crumb-sep'>›</span>"
                            f"<span>{html.escape(g_det['label'])} ({len(g_rows)}개 · 평균 유효 {sb_detail['avg_cov']:.1f}%)</span>"
                        )
                        detail_tr = []
                        for r in g_rows:
                            o_rate_s = (
                                f"O {r['open_rate']:.1f}% ({r['n_open_v']}/{r['n_open_all']})"
                                if r["open_rate"] is not None
                                else "O -"
                            )
                            c_rate_s = (
                                f"C {r['closed_rate']:.1f}% ({r['n_closed_v']}/{r['n_closed_all']})"
                                if r["closed_rate"] is not None
                                else "C -"
                            )
                            detail_tr.append(
                                f"<tr>"
                                f"<td class='sunburst-col-info'>"
                                f"<strong>{html.escape(r['col'])}</strong>"
                                f"<div class='sunburst-col-desc'>{html.escape(r['desc'])}</div>"
                                f"<div class='sunburst-col-meta'>{html.escape(r['dtype'])} · {html.escape(r['usage'])}</div>"
                                f"</td>"
                                f"<td class='sunburst-num-cell'>"
                                f"<div><strong>{r['pct_valid']:.1f}%</strong> ({r['n_valid']}/{r['total_n']})</div>"
                                f"<div class='sunburst-num-sub'>결측 {r['n_missing']}종 ({r['pct_missing']:.0f}%)</div>"
                                f"</td>"
                                f"<td class='sunburst-num-cell'>"
                                f"<div style='color:{T.DATA_OPEN};'>{html.escape(o_rate_s)}</div>"
                                f"<div style='color:{T.DATA_CLOSED_DARK};'>{html.escape(c_rate_s)}</div>"
                                f"</td>"
                                f"</tr>"
                            )
                        st.markdown(
                            f"<div class='sunburst-detail-card'>"
                            f"<div class='sunburst-crumb-bar'><div class='sunburst-crumb'>{crumb_html}</div></div>"
                            f"<div class='sunburst-detail-sub'><strong>분류 기준:</strong> {html.escape(g_det['criteria'])}</div>"
                            f"<div class='sunburst-detail-table-wrap'>"
                            f"<table class='sunburst-group-table'>"
                            f"<thead><tr><th>컬럼명 · 의미</th><th>전체 유효 · 결측</th><th>Open / Closed 공개율</th></tr></thead>"
                            f"<tbody>{''.join(detail_tr)}</tbody>"
                            f"</table></div></div>",
                            unsafe_allow_html=True,
                        )
                        st.button(
                            "← 전체 24컬럼 휠로 복귀",
                            key="sec0_sb_reset_grp",
                            on_click=_set_sunburst_focus,
                            args=(sb_group_all_lbl, SB_COL_ALL_LABEL),
                        )
                    elif sb_detail["kind"] == "col":
                        cs = sb_detail["col_stat"]
                        o_rate_txt = (
                            f"Open 내 공개율 {cs['open_rate']:.1f}% ({cs['n_open_v']}/{cs['n_open_all']})"
                            if cs["open_rate"] is not None
                            else "Open 필터 없음"
                        )
                        c_rate_txt = (
                            f"Closed 내 공개율 {cs['closed_rate']:.1f}% ({cs['n_closed_v']}/{cs['n_closed_all']})"
                            if cs["closed_rate"] is not None
                            else "Closed 필터 없음"
                        )
                        crumb_html = (
                            f"<span class='sunburst-swatch' style='background:{cs['group_color']};'></span>"
                            f"<span>원자료 전체</span><span class='sunburst-crumb-sep'>›</span>"
                            f"<span>{html.escape(cs['group_label'])}</span><span class='sunburst-crumb-sep'>›</span>"
                            f"<span>{html.escape(cs['col'])}</span>"
                        )
                        st.markdown(
                            f"<div class='sunburst-detail-card'>"
                            f"<div class='sunburst-crumb-bar'><div class='sunburst-crumb'>{crumb_html}</div></div>"
                            f"<div class='sunburst-detail-sub'>"
                            f"<strong>설명:</strong> {html.escape(cs['desc'])} · "
                            f"<strong>자료형:</strong> {html.escape(cs['dtype'])} · "
                            f"<strong>분석 역할:</strong> {html.escape(cs['usage'])} · "
                            f"<strong>전체 유효:</strong> {cs['n_valid']}/{cs['total_n']}종 ({cs['pct_valid']:.1f}%)"
                            f"</div>"
                            f"<div class='sunburst-chip-grid'>"
                            f"<div class='sunburst-chip' style='--chip-accent:{T.DATA_OPEN};'>"
                            f"<div class='sunburst-chip-k'>Open 유효</div>"
                            f"<div class='sunburst-chip-v'>{cs['n_open_v']}종 ({cs['pct_open_total']:.1f}%)</div>"
                            f"<div class='sunburst-chip-sub'>{html.escape(o_rate_txt)}</div>"
                            f"</div>"
                            f"<div class='sunburst-chip' style='--chip-accent:{T.DATA_CLOSED};'>"
                            f"<div class='sunburst-chip-k'>Closed 유효</div>"
                            f"<div class='sunburst-chip-v'>{cs['n_closed_v']}종 ({cs['pct_closed_total']:.1f}%)</div>"
                            f"<div class='sunburst-chip-sub'>{html.escape(c_rate_txt)}</div>"
                            f"</div>"
                            f"<div class='sunburst-chip' style='--chip-accent:{T.DATA_GRAY_4};'>"
                            f"<div class='sunburst-chip-k'>결측 (NaN)</div>"
                            f"<div class='sunburst-chip-v'>{cs['n_missing']}종 ({cs['pct_missing']:.1f}%)</div>"
                            f"<div class='sunburst-chip-sub'>결측 임의 대체 없음</div>"
                            f"</div>"
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )
                        parent_grp_lbl = sb_group_key_to_label.get(cs["group_key"], sb_group_all_lbl)
                        btn_back_grp, btn_back_root = st.columns([1, 1], gap="small")
                        with btn_back_grp:
                            st.button(
                                f"← {cs['group_label']} 그룹으로",
                                key="sec0_sb_back_grp",
                                width="stretch",
                                on_click=_set_sunburst_focus,
                                args=(parent_grp_lbl, SB_COL_ALL_LABEL),
                            )
                        with btn_back_root:
                            st.button(
                                "← 전체 24컬럼 휠로 복귀",
                                key="sec0_sb_reset_col",
                                width="stretch",
                                on_click=_set_sunburst_focus,
                                args=(sb_group_all_lbl, SB_COL_ALL_LABEL),
                            )
                elif raw_view_choice == raw_view_opts[1]:
                    fig_raw = build_dataset_coverage_bar(view, raw_cols)
                    st.plotly_chart(fig_raw, width="stretch", theme=None, config=PLOTLY_CONFIG)
                else:
                    fig_raw = build_open_closed_coverage_bar(view)
                    st.plotly_chart(fig_raw, width="stretch", theme=None, config=PLOTLY_CONFIG)
                if raw_view_choice == raw_view_opts[0]:
                    with st.expander("컬럼 유형 분류 기준 보기 (5개 역할 · 24개 컬럼)", expanded=False):
                        total_v = max(len(view), 1)
                        guide_rows_html = []
                        for g in RAW_COLUMN_GROUPS:
                            gcols = [
                                c
                                for c in raw_cols
                                if RAW_COLUMN_META.get(c, {}).get("group", "notes") == g["key"]
                            ]
                            gcols_sorted = sorted(
                                gcols,
                                key=lambda c: (
                                    -int(
                                        (
                                            view[c].notna()
                                            & view[c].astype(str).str.strip().ne("")
                                        ).sum()
                                    )
                                    if c in view.columns
                                    else 0,
                                    c,
                                ),
                            )
                            col_tags = []
                            for c in gcols_sorted:
                                if c in view.columns:
                                    nv = int((view[c].notna() & view[c].astype(str).str.strip().ne("")).sum())
                                    pct_c = 100.0 * nv / total_v
                                    col_tags.append(f"{c} ({pct_c:.0f}%)")
                                else:
                                    col_tags.append(c)
                            guide_rows_html.append(
                                f"<tr>"
                                f"<td><span class='col-guide-role'>"
                                f"<span class='sunburst-swatch' style='background:{g['color']};'></span>"
                                f"{html.escape(g['label'])}</span></td>"
                                f"<td class='col-guide-cnt'>{len(gcols_sorted)}</td>"
                                f"<td class='col-guide-criteria'>{html.escape(g['criteria'])}</td>"
                                f"<td class='col-guide-cols'>{html.escape(', '.join(col_tags))}</td>"
                                f"</tr>"
                            )
                        st.markdown(
                            "<div class='col-guide-intro'>"
                            "원본 24개 컬럼을 <strong>① 회귀분석에서의 통계적 역할</strong>(메타 · 규모 X · 벤치마크 Y · 텍스트 주석)으로 분류하고, "
                            "벤치마크 8종은 <strong>② 전체 모델 기준 유효 관측률 50%</strong>로 채택(MMLU·BBH)과 미채택(GPQA·Elo·SEAL·HELM)으로 구분했습니다."
                            "</div>"
                            "<div class='sunburst-detail-table-wrap'>"
                            "<table class='col-guide-table col-guide-table-4col'>"
                            "<thead><tr><th>컬럼 유형</th><th>개수</th><th>분류 기준</th><th>포함 컬럼 (현재 유효율)</th></tr></thead>"
                            f"<tbody>{''.join(guide_rows_html)}</tbody>"
                            "</table></div>",
                            unsafe_allow_html=True,
                        )

        if col_t0_side is not None:
            with col_t0_side:
                denom_v = max(len(view), 1)
                if raw_view_choice == raw_view_opts[2]:
                    open_df = view[view["_access"] == "Open"]
                    closed_df = view[view["_access"] == "Closed"]
                    open_pct0 = 100.0 * len(open_df) / denom_v
                    closed_pct0 = 100.0 * len(closed_df) / denom_v

                    def _pair_rate(col_name: str) -> str:
                        o_r = (
                            f"{100.0 * open_df[col_name].notna().mean():.0f}%"
                            if len(open_df) > 0 and col_name in open_df.columns
                            else "-"
                        )
                        c_r = (
                            f"{100.0 * closed_df[col_name].notna().mean():.0f}%"
                            if len(closed_df) > 0 and col_name in closed_df.columns
                            else "-"
                        )
                        return f"{o_r} / {c_r}"

                    _render_summary_card(
                        kicker="PLOT SUMMARY · 공개율 (O / C)",
                        left_pct=open_pct0,
                        right_pct=closed_pct0,
                        left_cap=f"Open {len(open_df)} ({open_pct0:.0f}%)",
                        right_cap=f"Closed {len(closed_df)} ({closed_pct0:.0f}%)",
                        rows=[
                            ("Training compute", _pair_rate("Training compute (FLOP)")),
                            ("Active Parameters", _pair_rate("Active Parameters")),
                            ("Model size", _pair_rate("Model size (parameters)")),
                            ("Dataset size", _pair_rate("Dataset size")),
                            ("MMLU", _pair_rate("MMLU")),
                            ("BBH", _pair_rate("BBH")),
                        ],
                    )
                else:
                    scale_covs = [
                        100.0 * view[c].notna().mean()
                        for c in [
                            "Training compute (FLOP)",
                            "Active Parameters",
                            "Model size (parameters)",
                            "Dataset size",
                        ]
                        if c in view.columns
                    ]
                    min_s = min(scale_covs) if scale_covs else 0.0
                    max_s = max(scale_covs) if scale_covs else 0.0
                    mmlu_pct0 = 100.0 * view["MMLU"].notna().mean() if "MMLU" in view.columns else 0.0
                    bbh_pct0 = 100.0 * view["BBH"].notna().mean() if "BBH" in view.columns else 0.0
                    n_m_multi = int(
                        view[["log10_flop", "log10_params", "log10_dataset", "MMLU"]].dropna().shape[0]
                    )
                    n_b_multi = int(
                        view[["log10_flop", "log10_params", "log10_dataset", "BBH"]].dropna().shape[0]
                    )
                    unused_benchmarks = [
                        c
                        for c in raw_cols
                        if RAW_COLUMN_META.get(c, {}).get("group") == "bench_unused"
                    ]
                    below_half_n = int(view[unused_benchmarks].notna().mean().lt(0.5).sum())
                    used_cols_n = 9
                    other_cols_n = max(len(raw_cols) - used_cols_n, 0)
                    used_pct0 = 100.0 * used_cols_n / max(len(raw_cols), 1)
                    other_pct0 = 100.0 - used_pct0
                    _render_summary_card(
                        kicker="PLOT SUMMARY · 원자료",
                        left_pct=used_pct0,
                        right_pct=other_pct0,
                        left_cap=f"분석 활용 {used_cols_n}개 ({used_pct0:.0f}%)",
                        right_cap=f"기타·주석 {other_cols_n}개 ({other_pct0:.0f}%)",
                        rows=[
                            ("원본 / 현재 모델", f"132행 → {len(view)}종"),
                            ("분리 기준선", "Random chance (1행)"),
                            ("전체 컬럼 수", f"{len(raw_cols)}개 (5개 역할)"),
                            ("규모 변수 (X)", f"4개 ({min_s:.0f}~{max_s:.0f}%)"),
                            ("MMLU / BBH 유효", f"{mmlu_pct0:.0f}% / {bbh_pct0:.0f}%"),
                            ("미채택 벤치마크", f"{below_half_n}/{len(unused_benchmarks)}개 (50% 미만)"),
                            ("다중회귀 교집합", f"MMLU {n_m_multi} · BBH {n_b_multi}"),
                        ],
                    )

        with st.container(border=True, key="card_sec0_table"):
            st.markdown(
                f"<div class='panel-title'>원자료 테이블 · benchmarks_with_model_accessibility.csv "
                f"({len(view)} rows × {len(raw_cols)} cols)</div>",
                unsafe_allow_html=True,
            )
            raw_export = view[raw_cols].copy()
            st.dataframe(raw_export, width="stretch", height=320, hide_index=True)
            st.download_button(
                label="Download CSV (UTF-8)",
                data=raw_export.to_csv(index=False).encode("utf-8-sig"),
                file_name="benchmarks_with_model_accessibility_filtered.csv",
                mime="text/csv",
                key="raw_csv_download",
            )

    # ── TAB 2: Unified Time-Trend Toggle (Benchmark + 4 Scales) ──────────────
    with tab1:
        y_note = (
            "※ 버튼으로 벤치마크(0~1)와 규모 지표(log10)를 전환합니다. "
            "지표별 Y축 단위와 범위가 다르므로 기울기를 직접 비교하지 않습니다."
        )
        st.markdown(
            f"<div class='y-axis-note'>{html.escape(y_note, quote=True)}</div>",
            unsafe_allow_html=True,
        )
        shared_x = compute_shared_time_range(view)
        scale_reg_time_map = {
            "log10_flop": reg_time_flop,
            "log10_params": reg_time_param,
            "log10_total_params": reg_time_total,
            "log10_dataset": reg_time_data,
        }
        t1_options = [bench_choice] + scale_options
        if st.session_state.get("sec1_time_toggle") not in t1_options:
            st.session_state["sec1_time_toggle"] = bench_choice

        if show_summary:
            col_t1_chart, col_t1_side = st.columns([2.7, 1.3], gap="medium")
        else:
            col_t1_chart, col_t1_side = st.container(), None

        with col_t1_chart:
            with st.container(border=True, key="card_sec1_time"):
                cur_t1 = st.session_state.get("sec1_time_toggle", bench_choice)
                if cur_t1 == bench_choice:
                    t1_title = f"출시 시점별 {bench_choice} 추이 (n={len(perf_valid)})"
                else:
                    cur_t1_meta = SCALE_META[scale_label_to_key[cur_t1]]
                    cur_t1_n = int((view[cur_t1_meta["num_col"]] > 0).sum())
                    t1_title = f"출시 시점별 {cur_t1_meta['raw_col']} 추이 (n={cur_t1_n})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(t1_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )
                sec1_choice = st.radio(
                    "Section 1 Time Metric Toggle",
                    options=t1_options,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="sec1_time_toggle",
                )

                if sec1_choice == bench_choice:
                    if show_reg:
                        stat_line = format_ols_stat_line(reg_time_perf, mode="time_perf")
                        st.markdown(
                            f"<div class='panel-stat'>{html.escape(stat_line, quote=True)}</div>",
                            unsafe_allow_html=True,
                        )
                    if not perf_valid.empty:
                        fig_t1 = build_time_performance_chart(
                            df=view,
                            bench_col=bench_choice,
                            reg=reg_time_perf,
                            show_reg=show_reg,
                            show_pi=show_pi,
                            x_range=shared_x,
                            random_baseline=random_line,
                        )
                        st.plotly_chart(fig_t1, width="stretch", theme=None, config=PLOTLY_CONFIG)
                    else:
                        st.info(f"{bench_choice}: n=0")
                else:
                    s_col = scale_label_to_key[sec1_choice]
                    s_meta = SCALE_META[s_col]
                    reg_obj = scale_reg_time_map[s_col]
                    valid_n = int((view[s_meta["num_col"]] > 0).sum())
                    if show_reg:
                        s_line = format_ols_stat_line(reg_obj, mode="time_log10")
                        st.markdown(
                            f"<div class='panel-stat'>{html.escape(s_line, quote=True)}</div>",
                            unsafe_allow_html=True,
                        )
                    if valid_n > 0:
                        fig_t1 = build_time_scale_chart(
                            df=view,
                            scale_col=s_col,
                            reg=reg_obj,
                            show_reg=show_reg,
                            show_pi=show_pi,
                            x_range=shared_x,
                        )
                        st.plotly_chart(fig_t1, width="stretch", theme=None, config=PLOTLY_CONFIG)
                    else:
                        st.info(f"{s_meta['raw_col']}: n=0")

        if col_t1_side is not None:
            with col_t1_side:
                if sec1_choice == bench_choice:
                    sub_t1p = view.dropna(subset=["year_frac", bench_choice]).copy()
                    n_t1p = len(sub_t1p)
                    o_t1p = sub_t1p.loc[sub_t1p["_access"] == "Open", bench_choice].dropna()
                    c_t1p = sub_t1p.loc[sub_t1p["_access"] == "Closed", bench_choice].dropna()
                    o_pct_t1p = (100.0 * len(o_t1p) / n_t1p) if n_t1p else 0.0
                    c_pct_t1p = (100.0 * len(c_t1p) / n_t1p) if n_t1p else 0.0
                    vals_t1p = pd.to_numeric(sub_t1p[bench_choice], errors="coerce").dropna()
                    if not vals_t1p.empty:
                        q1_v, med_v, q3_v = np.quantile(vals_t1p, [0.25, 0.50, 0.75])
                        above_n = int((vals_t1p > random_line).sum())
                        rows_t1p = [
                            ("유효 표본", f"n={n_t1p}"),
                            ("최고 / 최저", f"{vals_t1p.max():.3f} / {vals_t1p.min():.3f}"),
                            ("중앙값", f"{med_v:.3f}"),
                            ("사분위 (IQR)", f"{q1_v:.2f} ~ {q3_v:.2f}"),
                            ("Open 중앙값", f"{o_t1p.median():.3f} (n={len(o_t1p)})" if not o_t1p.empty else "-"),
                            ("Closed 중앙값", f"{c_t1p.median():.3f} (n={len(c_t1p)})" if not c_t1p.empty else "-"),
                            (f">{random_line:.2f} 초과", f"{above_n}/{n_t1p} ({100.0 * above_n / n_t1p:.0f}%)"),
                        ]
                    else:
                        rows_t1p = [("유효 표본", "n=0")]
                    if show_reg and reg_time_perf.get("ok"):
                        rows_t1p.append(("연간 기울기", f"{reg_time_perf['b1']:+.3f} / yr"))
                        rows_t1p.append(("설명력 (R²)", f"{reg_time_perf['r2']:.3f}"))
                    _render_summary_card(
                        kicker=f"PLOT SUMMARY · {bench_choice}",
                        left_pct=o_pct_t1p,
                        right_pct=c_pct_t1p,
                        left_cap=f"Open {len(o_t1p)} ({o_pct_t1p:.0f}%)",
                        right_cap=f"Closed {len(c_t1p)} ({c_pct_t1p:.0f}%)",
                        rows=rows_t1p,
                    )
                else:
                    s_col = scale_label_to_key[sec1_choice]
                    s_meta = SCALE_META[s_col]
                    reg_obj = scale_reg_time_map[s_col]
                    num_s1 = s_meta["num_col"]
                    sub_t1s = view.dropna(subset=["year_frac", num_s1]).copy()
                    sub_t1s = sub_t1s[sub_t1s[num_s1] > 0]
                    n_t1s = len(sub_t1s)
                    o_t1s = sub_t1s.loc[sub_t1s["_access"] == "Open", num_s1]
                    c_t1s = sub_t1s.loc[sub_t1s["_access"] == "Closed", num_s1]
                    o_pct_t1s = (100.0 * len(o_t1s) / n_t1s) if n_t1s else 0.0
                    c_pct_t1s = (100.0 * len(c_t1s) / n_t1s) if n_t1s else 0.0
                    if n_t1s > 0:
                        s_vals = sub_t1s[num_s1]
                        log_span = math.log10(float(s_vals.max())) - math.log10(float(s_vals.min()))
                        rows_t1s = [
                            ("유효 표본", f"n={n_t1s}"),
                            ("최대값", _fmt_scale_value(float(s_vals.max()), s_col)),
                            ("중앙값", _fmt_scale_value(float(s_vals.median()), s_col)),
                            ("최소값", _fmt_scale_value(float(s_vals.min()), s_col)),
                            ("범위 (log10)", f"{log_span:.1f} 자릿수"),
                            ("Open 중앙값", _fmt_scale_value(float(o_t1s.median()), s_col) if not o_t1s.empty else "-"),
                            ("Closed 중앙값", _fmt_scale_value(float(c_t1s.median()), s_col) if not c_t1s.empty else "-"),
                        ]
                    else:
                        rows_t1s = [("유효 표본", "n=0")]
                    if show_reg and reg_obj.get("ok"):
                        rows_t1s.append(("연간 성장", f"{10.0 ** reg_obj['b1']:.2f}x / yr"))
                        rows_t1s.append(("설명력 (R²)", f"{reg_obj['r2']:.3f}"))
                    _render_summary_card(
                        kicker="PLOT SUMMARY · SCALE",
                        left_pct=o_pct_t1s,
                        right_pct=c_pct_t1s,
                        left_cap=f"Open {len(o_t1s)} ({o_pct_t1s:.0f}%)",
                        right_cap=f"Closed {len(c_t1s)} ({c_pct_t1s:.0f}%)",
                        rows=rows_t1s,
                    )

    # ── TAB 2: Open / Closed Distribution (Asymmetric Editorial Split) ───────
    with tab2:
        if show_summary:
            col_chart, col_side = st.columns([2.7, 1.3], gap="medium")
        else:
            col_chart, col_side = st.container(), None
        with col_chart:
            with st.container(border=True, key="card_sec2_oc"):
                oc_title = f"연도별 Open / Closed 분포 ({yr_span_txt} · 총 n={len(view)})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(oc_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )
                oc_mode = st.radio(
                    "Open/Closed View Toggle",
                    options=["연도별 모델 수 (Bar)", "전체 비율 (Pie)"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="open_closed_toggle",
                )
                if oc_mode == "연도별 모델 수 (Bar)":
                    fig_oc = build_open_closed_bar_chart(view, yr_range[0], yr_range[1])
                else:
                    fig_oc = build_open_closed_pie_chart(view)
                st.plotly_chart(fig_oc, width="stretch", theme=None, config=PLOTLY_CONFIG)

        if col_side is not None:
            with col_side:
                total_n = max(len(view), 1)
                open_pct = 100.0 * open_n / total_n
                closed_pct = 100.0 * closed_n / total_n
                yr_counts = view.groupby("_year").size()
                peak_yr = int(yr_counts.idxmax()) if not yr_counts.empty else yr_range[0]
                peak_cnt = int(yr_counts.max()) if not yr_counts.empty else 0

                open_yr = view.loc[view["_access"] == "Open"].groupby("_year").size()
                closed_yr = view.loc[view["_access"] == "Closed"].groupby("_year").size()
                open_peak_txt = f"{int(open_yr.idxmax())} ({int(open_yr.max())}개)" if not open_yr.empty else "-"
                closed_peak_txt = f"{int(closed_yr.idxmax())} ({int(closed_yr.max())}개)" if not closed_yr.empty else "-"

                _render_summary_card(
                    kicker="PLOT SUMMARY · OPEN / CLOSED",
                    left_pct=open_pct,
                    right_pct=closed_pct,
                    left_cap=f"Open {open_n} ({open_pct:.0f}%)",
                    right_cap=f"Closed {closed_n} ({closed_pct:.0f}%)",
                    rows=[
                        ("전체 모델 수", f"n={len(view)}"),
                        ("분석 기간", yr_span_txt),
                        ("최다 출시 연도", f"{peak_yr} ({peak_cnt}개)"),
                        ("Open 최다 연도", open_peak_txt),
                        ("Closed 최다 연도", closed_peak_txt),
                    ],
                )

    # ── TAB 4: Simple OLS (Single-Variable Scaling Regressions ONLY) ─────────
    with tab3:
        shared_direct_y = compute_shared_perf_y_range(
            view,
            bench_choice,
            [reg_dir_flop, reg_dir_param, reg_dir_total, reg_dir_data],
            show_reg=show_reg,
            show_pi=show_pi,
        )
        scaling_label_to_key = {
            SCALE_META[k]["raw_col"]: k
            for k in ["log10_flop", "log10_params", "log10_total_params", "log10_dataset"]
        }
        scaling_options = list(scaling_label_to_key.keys())
        scale_reg_dir_map = {
            "log10_flop": reg_dir_flop,
            "log10_params": reg_dir_param,
            "log10_total_params": reg_dir_total,
            "log10_dataset": reg_dir_data,
        }

        if show_summary:
            col_t3_chart, col_t3_side = st.columns([2.7, 1.3], gap="medium")
        else:
            col_t3_chart, col_t3_side = st.container(), None
        with col_t3_chart:
            with st.container(border=True, key="card_sec3_direct"):
                cur_s3 = st.session_state.get("sec2_scale_toggle", scaling_options[0])
                if cur_s3 not in scaling_options:
                    cur_s3 = scaling_options[0]
                cur_s3_meta = SCALE_META[scaling_label_to_key[cur_s3]]
                cur_s3_num = cur_s3_meta["num_col"]
                cur_s3_n = int(view[[cur_s3_num, bench_choice]].dropna().loc[lambda d: d[cur_s3_num] > 0].shape[0])
                s3_title = f"{cur_s3_meta['raw_col']} vs {bench_choice} (n={cur_s3_n})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(s3_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )
                sec2_scale_label = st.radio(
                    "Section 2 Scale Toggle",
                    options=scaling_options,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="sec2_scale_toggle",
                )
                d_col = scaling_label_to_key[sec2_scale_label]
                d_meta = SCALE_META[d_col]
                d_reg = scale_reg_dir_map[d_col]
                num_col = d_meta["num_col"]
                pair_n = int(view[[num_col, bench_choice]].dropna().loc[lambda d: d[num_col] > 0].shape[0])

                if show_reg:
                    d_line = format_ols_stat_line(d_reg, mode="direct_scale")
                    st.markdown(
                        f"<div class='panel-stat'>{html.escape(d_line, quote=True)}</div>",
                        unsafe_allow_html=True,
                    )

                if pair_n > 0:
                    fig_d = build_direct_scaling_chart(
                        df=view,
                        scale_col=d_col,
                        bench_col=bench_choice,
                        reg=d_reg,
                        show_reg=show_reg,
                        show_pi=show_pi,
                        y_range=shared_direct_y,
                        random_baseline=random_line,
                        show_y_title=True,
                    )
                    st.plotly_chart(fig_d, width="stretch", theme=None, config=PLOTLY_CONFIG)
                else:
                    st.info(f"{d_meta['raw_col']} vs {bench_choice}: n=0")

        if col_t3_side is not None:
            with col_t3_side:
                sub_t3 = view.dropna(subset=[num_col, bench_choice]).copy()
                sub_t3 = sub_t3[sub_t3[num_col] > 0]
                n_t3 = len(sub_t3)
                o_t3 = sub_t3.loc[sub_t3["_access"] == "Open", bench_choice]
                c_t3 = sub_t3.loc[sub_t3["_access"] == "Closed", bench_choice]
                o_pct_t3 = (100.0 * len(o_t3) / n_t3) if n_t3 else 0.0
                c_pct_t3 = (100.0 * len(c_t3) / n_t3) if n_t3 else 0.0
                if n_t3 > 0:
                    rows_t3 = [
                        ("유효 쌍 표본", f"n={n_t3}"),
                        ("규모 중앙값", _fmt_scale_value(float(sub_t3[num_col].median()), d_col)),
                        (f"{bench_choice} 중앙값", f"{sub_t3[bench_choice].median():.3f}"),
                        ("Open 중앙값", f"{o_t3.median():.3f} (n={len(o_t3)})" if not o_t3.empty else "-"),
                        ("Closed 중앙값", f"{c_t3.median():.3f} (n={len(c_t3)})" if not c_t3.empty else "-"),
                    ]
                else:
                    rows_t3 = [("유효 쌍 표본", "n=0")]
                if show_reg and d_reg.get("ok"):
                    rows_t3.append(("기울기 (10x)", f"{d_reg['b1']:+.3f}"))
                    rows_t3.append(("p-value", format_p_short(d_reg["p"])))
                    rows_t3.append(("R² / RSE", f"{d_reg['r2']:.3f} / {d_reg['rse']:.3f}"))
                _render_summary_card(
                    kicker="PLOT SUMMARY · SCALING",
                    left_pct=o_pct_t3,
                    right_pct=c_pct_t3,
                    left_cap=f"Open {len(o_t3)} ({o_pct_t3:.0f}%)",
                    right_cap=f"Closed {len(c_t3)} ({c_pct_t3:.0f}%)",
                    rows=rows_t3,
                )

        if show_reg:
            with st.container(border=True, key="card_sec3_simple"):
                se_tag = " · HC3" if use_hc3 else ""
                sp_title = f"규모 축별 스케일링 회귀 비교 (개별 OLS · Y = {bench_choice}{se_tag})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(sp_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )
                simple_df = _format_simple_table(
                    [
                        ("log10(Training compute (FLOP))", reg_dir_flop),
                        ("log10(Active Parameters)", reg_dir_param),
                        ("log10(Model size (parameters))", reg_dir_total),
                        ("log10(Dataset size)", reg_dir_data),
                    ],
                    use_hc3=use_hc3,
                )
                simple_styled = _style_derived_table(simple_df, fmt_map=SIMPLE_FMT)
                st.dataframe(simple_styled, width="stretch", height="content", hide_index=True)

    # ── TAB 4: Dedicated Multiple OLS & VIF Comparison ───────────────────────
    with tab4:
        if show_reg:
            multi_opts = ["Model A (2변수)", "Model B (3변수)"]
            multi_map = {
                "Model A (2변수)": (
                    reg_multi_2,
                    f"Model A (2변수): {bench_choice} ~ log10(Active Parameters) + log10(Dataset size)",
                    2,
                ),
                "Model B (3변수)": (
                    reg_multi_3,
                    f"Model B (3변수): {bench_choice} ~ log10(Training compute (FLOP)) + log10(Active Parameters) + log10(Dataset size)",
                    3,
                ),
            }

            if show_summary:
                col_t4m_chart, col_t4m_side = st.columns([2.7, 1.3], gap="medium")
            else:
                col_t4m_chart, col_t4m_side = st.container(), None

            with col_t4m_chart:
                with st.container(border=True, key="card_sec4_multi"):
                    cur_m = st.session_state.get("sec4_multi_toggle", multi_opts[0])
                    if cur_m not in multi_opts:
                        cur_m = multi_opts[0]
                    cur_m_title = multi_map[cur_m][1]
                    st.markdown(
                        f"<div class='panel-title'>{html.escape(cur_m_title, quote=True)}</div>",
                        unsafe_allow_html=True,
                    )
                    m_choice = st.radio(
                        "Multiple Regression Model Toggle",
                        options=multi_opts,
                        horizontal=True,
                        label_visibility="collapsed",
                        key="sec4_multi_toggle",
                    )
                    m_reg, m_title, m_k = multi_map[m_choice]
                    if m_reg.get("ok"):
                        m_hdr = _format_multi_header(m_reg)
                        st.markdown(
                            f"<div class='panel-stat'>{html.escape(m_hdr, quote=True)}</div>",
                            unsafe_allow_html=True,
                        )
                        fig_m = build_multi_actual_vs_predicted_chart(m_reg, bench_choice)
                        st.plotly_chart(fig_m, width="stretch", theme=None, config=PLOTLY_CONFIG)
                    else:
                        st.info(m_reg.get("reason", "표본 부족"))

            if col_t4m_side is not None:
                with col_t4m_side:
                    if m_reg.get("ok"):
                        acc_arr = np.asarray(m_reg["access_ordered"], dtype=object)
                        n_m = len(acc_arr)
                        o_m = int(np.sum(acc_arr == "Open"))
                        c_m = int(np.sum(acc_arr == "Closed"))
                        o_pct_m = (100.0 * o_m / n_m) if n_m else 0.0
                        c_pct_m = (100.0 * c_m / n_m) if n_m else 0.0
                        mv_m = max(m_reg["vifs"].values()) if m_reg["vifs"] else float("nan")
                        vif_txt_m = _fmt_vif(mv_m)
                        vif_cls_m = "vif-warn-inline" if (pd.notna(mv_m) and mv_m >= 5.0) else "vif-ok-inline"
                        vif_badge_m = (
                            f"<div class='side-stat-row'>"
                            f"<span class='side-stat-k'>최대 VIF</span>"
                            f"<span class='side-stat-v'><span class='{vif_cls_m}'>{html.escape(vif_txt_m)}</span></span>"
                            f"</div>"
                        )
                        _render_summary_card(
                            kicker="PLOT SUMMARY · MULTI OLS",
                            left_pct=o_pct_m,
                            right_pct=c_pct_m,
                            left_cap=f"Open {o_m} ({o_pct_m:.0f}%)",
                            right_cap=f"Closed {c_m} ({c_pct_m:.0f}%)",
                            rows=[
                                ("분석 표본", f"n={n_m}"),
                                ("설명변수 수", f"{m_k}개"),
                                ("설명력 (R²)", f"{m_reg['r2']:.3f}"),
                                ("수정 R²", f"{m_reg['adj_r2']:.3f}"),
                                ("잔차 오차 (RSE)", f"{m_reg['rse']:.3f}"),
                                ("F-통계량", f"{m_reg['f_stat']:.2f}"),
                                ("F p-value", format_p_short(m_reg["f_pval"])),
                            ],
                            badge_html=vif_badge_m,
                        )
                    else:
                        _render_summary_card(
                            kicker="PLOT SUMMARY · MULTI OLS",
                            left_pct=0.0,
                            right_pct=0.0,
                            left_cap="Open 0",
                            right_cap="Closed 0",
                            rows=[("상태", str(m_reg.get("reason", "표본 부족")))],
                        )

            def _max_vif_html(res: dict) -> str:
                if not res.get("ok") or not res.get("vifs"):
                    return "-"
                mv = max(res["vifs"].values())
                if pd.isna(mv):
                    return "-"
                txt = _fmt_vif(mv)
                cls = "vif-warn-inline" if mv >= 5.0 else "vif-ok-inline"
                return f"<span class='{cls}'>{html.escape(txt)}</span>"

            ma_adj = f"{reg_multi_2['adj_r2']:.3f}" if reg_multi_2.get("ok") else "-"
            ma_rse = f"{reg_multi_2['rse']:.3f}" if reg_multi_2.get("ok") else "-"
            mb_adj = f"{reg_multi_3['adj_r2']:.3f}" if reg_multi_3.get("ok") else "-"
            mb_rse = f"{reg_multi_3['rse']:.3f}" if reg_multi_3.get("ok") else "-"
            st.markdown(
                f"<div class='compare-strip'>"
                f"<div class='compare-box' style='--box-accent:{T.DATA_OPEN};'>"
                f"<div class='compare-head'>Model A (2변수) · Active Parameters + Dataset size</div>"
                f"<div class='compare-metrics'>"
                f"<span>Adj. R² <strong>{ma_adj}</strong></span>"
                f"<span>RSE <strong>{ma_rse}</strong></span>"
                f"<span>Max VIF {_max_vif_html(reg_multi_2)}</span>"
                f"</div></div>"
                f"<div class='compare-box' style='--box-accent:{T.DATA_CLOSED};'>"
                f"<div class='compare-head'>Model B (3변수) · + Training compute (FLOP)</div>"
                f"<div class='compare-metrics'>"
                f"<span>Adj. R² <strong>{mb_adj}</strong></span>"
                f"<span>RSE <strong>{mb_rse}</strong></span>"
                f"<span>Max VIF {_max_vif_html(reg_multi_3)}</span>"
                f"</div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            with st.container(border=True, key="card_sec4_multi_table"):
                st.markdown(
                    f"<div class='panel-title'>{html.escape(m_choice, quote=True)} 회귀 계수 및 VIF</div>",
                    unsafe_allow_html=True,
                )
                if m_reg.get("ok"):
                    m_styled = _style_derived_table(
                        _format_multi_table(m_reg),
                        fmt_map=MULTI_FMT,
                        warn_col="VIF",
                        warn_predicate=lambda v: pd.notna(v) and float(v) >= 5.0,
                        ok_predicate=lambda v: pd.notna(v) and float(v) < 5.0,
                    )
                    st.dataframe(m_styled, width="stretch", height="content", hide_index=True)
                else:
                    st.info(m_reg.get("reason", "표본 부족"))
        else:
            st.info("사이드바에서 'OLS 회귀선 + 95% 신뢰구간'을 켜면 다중 회귀 분석(Model A · Model B)이 표시됩니다.")

    # ── TAB 5: LINE Diagnostics & Untouched Raw CSV ──────────────────────────
    with tab5:
        if show_reg:
            diag_models = {
                f"log10(Training compute (FLOP)) vs {bench_choice}": (reg_dir_flop, bench_choice),
                f"log10(Active Parameters) vs {bench_choice}": (reg_dir_param, bench_choice),
                f"log10(Model size (parameters)) vs {bench_choice}": (reg_dir_total, bench_choice),
                f"log10(Dataset size) vs {bench_choice}": (reg_dir_data, bench_choice),
                f"Date vs {bench_choice}": (reg_time_perf, bench_choice),
                f"Model A: log10(Active Parameters) + log10(Dataset size) vs {bench_choice}": (
                    reg_multi_2,
                    bench_choice,
                ),
                f"Model B: log10(Training compute (FLOP)) + log10(Active Parameters) + log10(Dataset size) vs {bench_choice}": (
                    reg_multi_3,
                    bench_choice,
                ),
            }
            if show_summary:
                col_t5_chart, col_t5_side = st.columns([2.7, 1.3], gap="medium")
            else:
                col_t5_chart, col_t5_side = st.container(), None
            with col_t5_chart:
                with st.container(border=True, key="card_sec5_diag"):
                    diag_key = st.selectbox("Model", options=list(diag_models.keys()))
                    d_reg, d_ylabel = diag_models[diag_key]
                    if not d_reg.get("ok"):
                        st.info(d_reg.get("reason", "n < 4"))
                    else:
                        d_line = d_reg["line"]
                        line_rows = evaluate_line_table(d_line)
                        st.markdown("<div class='panel-title'>진단 플롯</div>", unsafe_allow_html=True)
                        diag_plot_choice = st.radio(
                            "LINE Plot Toggle",
                            options=["Residual vs Fitted", "Normal Q-Q", "Residuals over Date"],
                            horizontal=True,
                            label_visibility="collapsed",
                            key="sec3_diag_toggle",
                        )
                        if diag_plot_choice == "Residual vs Fitted":
                            fig_diag = build_residual_plot(d_line, d_ylabel)
                        elif diag_plot_choice == "Normal Q-Q":
                            fig_diag = build_qq_plot(d_line)
                        else:
                            fig_diag = build_time_residual_plot(d_line, d_ylabel)
                        st.plotly_chart(fig_diag, width="stretch", theme=None, config=PLOTLY_CONFIG)

            if col_t5_side is not None:
                with col_t5_side:
                    if d_reg.get("ok"):
                        resid_arr = np.asarray(d_line["resid"], dtype=float)
                        n_res = len(resid_arr)
                        pos_n = int(np.sum(resid_arr >= 0)) if n_res else 0
                        neg_n = int(np.sum(resid_arr < 0)) if n_res else 0
                        pos_pct = (100.0 * pos_n / n_res) if n_res else 0.0
                        neg_pct = (100.0 * neg_n / n_res) if n_res else 0.0
                        sd_res = float(np.std(resid_arr, ddof=1)) if n_res > 1 else 0.0
                        max_abs = float(np.max(np.abs(resid_arr))) if n_res else 0.0
                        out2_n = int(np.sum(np.abs(resid_arr) > 2.0 * sd_res)) if sd_res > 0 else 0
                        ok_cnt = sum(1 for r in line_rows if r.get("Status") == "OK")
                        ok_cls = "vif-ok-inline" if ok_cnt == 4 else "vif-warn-inline"
                        line_badge = (
                            f"<div class='side-stat-row'>"
                            f"<span class='side-stat-k'>LINE 가정 통과</span>"
                            f"<span class='side-stat-v'><span class='{ok_cls}'>{ok_cnt} / 4</span></span>"
                            f"</div>"
                        )
                        diag_rows = [
                            ("분석 표본", f"n={n_res}"),
                            ("잔차 표준편차", f"{sd_res:.3f}"),
                            ("최대 절대 잔차", f"{max_abs:.3f}"),
                            ("|e| > 2SD", f"{out2_n}개"),
                        ]
                        if diag_plot_choice == "Residual vs Fitted":
                            diag_rows.append(("선형성 (RESET p)", format_p_short(d_line.get("reset_p"))))
                            diag_rows.append(("등분산 (BP p)", format_p_short(d_line.get("bp_p"))))
                        elif diag_plot_choice == "Normal Q-Q":
                            diag_rows.append(("정규성 (Shapiro p)", format_p_short(d_line.get("shapiro_p"))))
                        else:
                            dw_val = d_line.get("dw", float("nan"))
                            diag_rows.append(("독립성 (DW)", f"{dw_val:.2f}" if pd.notna(dw_val) else "-"))

                        _render_summary_card(
                            kicker="PLOT SUMMARY · RESIDUAL",
                            left_pct=pos_pct,
                            right_pct=neg_pct,
                            left_cap=f"양(+) {pos_n} ({pos_pct:.0f}%)",
                            right_cap=f"음(-) {neg_n} ({neg_pct:.0f}%)",
                            rows=diag_rows,
                            badge_html=line_badge,
                        )
                    else:
                        _render_summary_card(
                            kicker="PLOT SUMMARY · RESIDUAL",
                            left_pct=0.0,
                            right_pct=0.0,
                            left_cap="양(+) 0",
                            right_cap="음(-) 0",
                            rows=[("상태", str(d_reg.get("reason", "표본 부족")))],
                        )

            if d_reg.get("ok"):
                with st.container(border=True, key="card_sec5_tables"):
                    st.markdown("<div class='panel-title'>LINE 4대 가정 검정</div>", unsafe_allow_html=True)
                    line_styled = _style_derived_table(
                        pd.DataFrame(line_rows),
                        fmt_map=None,
                        warn_col="Status",
                        warn_predicate=lambda v: v == "Check",
                        ok_predicate=lambda v: v == "OK",
                    )
                    st.dataframe(line_styled, width="stretch", height="content", hide_index=True)

                    st.markdown("<div class='panel-title'>OLS vs HC3</div>", unsafe_allow_html=True)
                    hc3_styled = _style_derived_table(
                        _format_hc3_table(d_reg),
                        fmt_map=HC3_FMT,
                    )
                    st.dataframe(hc3_styled, width="stretch", height="content", hide_index=True)
        else:
            st.info("사이드바에서 'OLS 회귀선 + 95% 신뢰구간'을 켜면 회귀 가정 진단(LINE · OLS vs HC3)이 표시됩니다.")

        with st.container(border=True, key="card_sec5_limits"):
            st.markdown("<div class='panel-title'>핵심 결론 및 해석의 한계</div>", unsafe_allow_html=True)
            _render_conclusion_table(core_conclusions["rows"])

    # ── TAB 7: Free Explorer (13 Numeric/Date Variables + Auto Conclusions) ──
    with tab_explore:
        explore_note = (
            "※ 원자료의 13개 수치·날짜 변수를 자유롭게 조합해 산점도·단일 OLS·LINE/HC3 진단과 "
            "자동 해석 결론을 즉시 확인합니다. (유효 관측률 50% 미만 보조·소표본 벤치마크는 결측 편향 유의)"
        )
        st.markdown(
            f"<div class='y-axis-note'>{html.escape(explore_note, quote=True)}</div>",
            unsafe_allow_html=True,
        )

        # Initialize Tab 7 session state cleanly before instantiating any widgets
        if st.session_state.get("sec7_x_var") not in EXPLORER_VAR_OPTIONS:
            st.session_state["sec7_x_var"] = "Training compute (FLOP)"
        if st.session_state.get("sec7_y_var") not in EXPLORER_VAR_OPTIONS:
            st.session_state["sec7_y_var"] = "LMSys Elo"
        if st.session_state.get("sec7_x_scale") not in ("log10", "선형"):
            st.session_state["sec7_x_scale"] = (
                "log10" if EXPLORER_VAR_META[st.session_state["sec7_x_var"]]["default_log"] else "선형"
            )
        if st.session_state.get("sec7_y_scale") not in ("선형", "log10"):
            st.session_state["sec7_y_scale"] = (
                "log10" if EXPLORER_VAR_META[st.session_state["sec7_y_var"]]["default_log"] else "선형"
            )
        if not EXPLORER_VAR_META[st.session_state["sec7_x_var"]]["allow_log"]:
            st.session_state["sec7_x_scale"] = "선형"
        if not EXPLORER_VAR_META[st.session_state["sec7_y_var"]]["allow_log"]:
            st.session_state["sec7_y_scale"] = "선형"

        with st.container(border=True, key="card_sec7_controls"):
            st.markdown("<div class='explorer-bar-kicker'>빠른 프리셋</div>", unsafe_allow_html=True)
            preset_cols = st.columns(len(EXPLORER_PRESETS), gap="small")
            cur_combo = (
                st.session_state["sec7_x_var"],
                st.session_state["sec7_x_scale"],
                st.session_state["sec7_y_var"],
                st.session_state["sec7_y_scale"],
            )
            for idx, (p_label, p_xv, p_xs, p_yv, p_ys) in enumerate(EXPLORER_PRESETS):
                is_active_preset = cur_combo == (p_xv, p_xs, p_yv, p_ys)
                with preset_cols[idx]:
                    st.button(
                        p_label,
                        key=f"sec7_preset_{idx}",
                        type="primary" if is_active_preset else "secondary",
                        width="stretch",
                        on_click=_apply_explorer_preset,
                        args=(p_xv, p_xs, p_yv, p_ys),
                    )

            ctrl_x_var, ctrl_x_sc, ctrl_y_var, ctrl_y_sc = st.columns([1.65, 0.85, 1.65, 0.85], gap="small")
            with ctrl_x_var:
                x_var = st.selectbox(
                    "X축 변수",
                    options=EXPLORER_VAR_OPTIONS,
                    key="sec7_x_var",
                    on_change=_sync_x_scale_default,
                )
            x_allow_log = bool(EXPLORER_VAR_META[x_var]["allow_log"])
            with ctrl_x_sc:
                x_scale_choice = st.radio(
                    "X축 스케일",
                    options=["log10", "선형"],
                    horizontal=True,
                    disabled=not x_allow_log,
                    key="sec7_x_scale",
                )
            with ctrl_y_var:
                y_var = st.selectbox(
                    "Y축 변수",
                    options=EXPLORER_VAR_OPTIONS,
                    key="sec7_y_var",
                    on_change=_sync_y_scale_default,
                )
            y_allow_log = bool(EXPLORER_VAR_META[y_var]["allow_log"])
            with ctrl_y_sc:
                y_scale_choice = st.radio(
                    "Y축 스케일",
                    options=["선형", "log10"],
                    horizontal=True,
                    disabled=not y_allow_log,
                    key="sec7_y_scale",
                )

        x_is_log = bool(x_allow_log and x_scale_choice == "log10")
        y_is_log = bool(y_allow_log and y_scale_choice == "log10")
        reg_custom = fit_custom_ols(
            view,
            x_key=x_var,
            y_key=y_var,
            x_log=x_is_log,
            y_log=y_is_log,
            use_hc3=use_hc3,
        )

        if show_summary:
            col_t7_chart, col_t7_side = st.columns([2.7, 1.3], gap="medium")
        else:
            col_t7_chart, col_t7_side = st.container(), None

        x_title_tag = f"{x_var} (log10)" if x_is_log else x_var
        y_title_tag = f"{y_var} (log10)" if y_is_log else y_var
        pair_n7 = int(reg_custom.get("n", 0))

        with col_t7_chart:
            with st.container(border=True, key="card_sec7_chart"):
                if reg_custom.get("same_var"):
                    t7_title = f"{x_var} vs {y_var} (동일 변수)"
                else:
                    t7_title = f"{x_title_tag} vs {y_title_tag} (n={pair_n7})"
                st.markdown(
                    f"<div class='panel-title'>{html.escape(t7_title, quote=True)}</div>",
                    unsafe_allow_html=True,
                )

                if reg_custom.get("same_var"):
                    st.info(
                        f"X축과 Y축에 동일한 변수('{x_var}')가 선택되었습니다. "
                        "서로 다른 두 변수를 선택하거나 상단 프리셋을 클릭해 주세요."
                    )
                else:
                    if show_reg:
                        c_stat_line = format_custom_ols_stat_line(reg_custom)
                        st.markdown(
                            f"<div class='panel-stat'>{html.escape(c_stat_line, quote=True)}</div>",
                            unsafe_allow_html=True,
                        )
                    if pair_n7 > 0:
                        fig_custom = build_custom_explorer_chart(
                            df=view,
                            x_key=x_var,
                            y_key=y_var,
                            x_log=x_is_log,
                            y_log=y_is_log,
                            reg=reg_custom,
                            show_reg=show_reg,
                            show_pi=show_pi,
                        )
                        st.plotly_chart(fig_custom, width="stretch", theme=None, config=PLOTLY_CONFIG)
                    else:
                        st.info(f"{x_var} vs {y_var}: 현재 필터 조건에서 유효 쌍 표본이 없습니다 (n=0).")

        if col_t7_side is not None:
            with col_t7_side:
                n_o7 = int(reg_custom.get("n_open", 0))
                n_c7 = int(reg_custom.get("n_closed", 0))
                o_pct7 = (100.0 * n_o7 / pair_n7) if pair_n7 > 0 else 0.0
                c_pct7 = (100.0 * n_c7 / pair_n7) if pair_n7 > 0 else 0.0
                if reg_custom.get("same_var"):
                    rows_t7 = [
                        ("상태", "동일 변수 (X = Y)"),
                        ("유효 표본", f"n={pair_n7} / {len(view)}"),
                    ]
                elif pair_n7 > 0:
                    x_kind7 = EXPLORER_VAR_META[x_var]["kind"]
                    y_kind7 = EXPLORER_VAR_META[y_var]["kind"]
                    o_med7 = reg_custom.get("open_y_med", float("nan"))
                    c_med7 = reg_custom.get("closed_y_med", float("nan"))
                    o_med_s = f"{_fmt_explorer_value(o_med7, y_kind7)} (n={n_o7})" if n_o7 > 0 else "-"
                    c_med_s = f"{_fmt_explorer_value(c_med7, y_kind7)} (n={n_c7})" if n_c7 > 0 else "-"
                    rows_t7 = [
                        ("유효 쌍 표본", f"n={pair_n7} ({100.0 * pair_n7 / max(len(view), 1):.0f}%)"),
                        ("X 중앙값", _fmt_explorer_value(reg_custom.get("x_raw_med", float("nan")), x_kind7)),
                        ("Y 중앙값", _fmt_explorer_value(reg_custom.get("y_raw_med", float("nan")), y_kind7)),
                        ("Open Y 중앙값", o_med_s),
                        ("Closed Y 중앙값", c_med_s),
                    ]
                    if show_reg and reg_custom.get("ok"):
                        slope_k, slope_v = _format_explorer_slope_short(reg_custom)
                        rse_s7 = _fmt_custom_rse_num(float(reg_custom["rse"]), y_kind7, y_is_log)
                        rows_t7.append((slope_k, slope_v))
                        rows_t7.append(("p-value", format_p_short(reg_custom["p"])))
                        rows_t7.append(("R² / RSE", f"{reg_custom['r2']:.3f} / {rse_s7}"))
                        hc3_z7 = reg_custom.get("t_hc3")
                        hc3_z_s = f"{hc3_z7:.2f}" if pd.notna(hc3_z7) else "-"
                        rows_t7.append(("HC3 z (p)", f"{hc3_z_s} ({format_p_short(reg_custom.get('p_hc3'))})"))
                else:
                    rows_t7 = [("유효 쌍 표본", "n=0")]

                _render_summary_card(
                    kicker="PLOT SUMMARY · CUSTOM",
                    left_pct=o_pct7,
                    right_pct=c_pct7,
                    left_cap=f"Open {n_o7} ({o_pct7:.0f}%)",
                    right_cap=f"Closed {n_c7} ({c_pct7:.0f}%)",
                    rows=rows_t7,
                )

        with st.container(border=True, key="card_sec7_conclusion"):
            st.markdown("<div class='panel-title'>자동 해석 · 결론</div>", unsafe_allow_html=True)
            c7_rows = _build_explorer_conclusion_rows(
                view=view,
                x_key=x_var,
                y_key=y_var,
                x_log=x_is_log,
                y_log=y_is_log,
                reg=reg_custom,
                show_reg=show_reg,
            )
            c7_html = "".join(
                f"<tr>"
                f"<td><span class='col-guide-role'>"
                f"<span class='sunburst-swatch' style='background:{clr};'></span>"
                f"{html.escape(tag)}</span></td>"
                f"<td>{html.escape(desc)}</td>"
                f"</tr>"
                for tag, clr, desc in c7_rows
            )
            st.markdown(
                "<table class='col-guide-table'>"
                "<thead><tr><th>구분</th><th>데이터 기반 자동 해석 및 주의사항</th></tr></thead>"
                f"<tbody>{c7_html}</tbody>"
                "</table>",
                unsafe_allow_html=True,
            )

    # ── TAB 8: Dedicated Executive Conclusions & Evidence Synthesis ──────────
    with tab_conclusion:
        tab8 = _build_tab8_synthesis(
            view=view,
            bench_choice=bench_choice,
            yr_span_txt=yr_span_txt,
            open_n=open_n,
            closed_n=closed_n,
            show_reg=show_reg,
            core_conclusions=core_conclusions,
            reg_time_perf=reg_time_perf,
            reg_time_flop=reg_time_flop,
            reg_dir_flop=reg_dir_flop,
            reg_dir_param=reg_dir_param,
            reg_dir_total=reg_dir_total,
            reg_dir_data=reg_dir_data,
            reg_multi_2=reg_multi_2,
            reg_multi_3=reg_multi_3,
        )

        concl_note = (
            f"※ 현재 사이드바 필터(기간 {yr_span_txt} · 벤치마크 {bench_choice} · "
            f"Open {open_n}종 / Closed {closed_n}종 · "
            f"{'HC3 강건 표준오차' if (show_reg and use_hc3) else '기본 OLS' if show_reg else '회귀선 꺼짐'}) 기준으로 "
            "01~06번 탭의 실증 결과와 해석의 한계를 종합했습니다."
        )
        st.markdown(
            f"<div class='y-axis-note'>{html.escape(concl_note, quote=True)}</div>",
            unsafe_allow_html=True,
        )

        # 1) Final Research Question Verdict Card + 4 KPI Chips
        with st.container(border=True, key="card_sec8_verdict"):
            chips_html = "".join(
                f"<div class='conclusion-kpi-chip' style='--chip-accent:{html.escape(ch['accent'], quote=True)};'>"
                f"<div class='conclusion-kpi-label'>{html.escape(ch['label'])}</div>"
                f"<div class='conclusion-kpi-val'>{html.escape(ch['value'])}</div>"
                f"<div class='conclusion-kpi-sub'>{html.escape(ch['sub'])}</div>"
                f"</div>"
                for ch in tab8["kpi_chips"]
            )
            st.markdown(
                f"<div class='conclusion-verdict-head'>"
                f"<span class='conclusion-kicker'>EXECUTIVE CONCLUSION · {html.escape(yr_span_txt)} · {html.escape(bench_choice)}</span>"
                f"<span class='conclusion-status-pill' style='background:{tab8['pill_bg']};color:{tab8['pill_fg']};'>"
                f"{html.escape(core_conclusions['verdict_badge'])}</span>"
                f"</div>"
                f"<div class='conclusion-question'>Q. 스케일링 법칙은 실제 AI 모델({html.escape(yr_span_txt)})에서도 성립했는가?</div>"
                f"<div class='conclusion-verdict-body' style='--verdict-stripe:{tab8['stripe_clr']};'>"
                f"{html.escape(core_conclusions['verdict_text'])}</div>"
                f"<div class='conclusion-kpi-grid'>{chips_html}</div>",
                unsafe_allow_html=True,
            )

        # 2) 4 Core Empirical Findings (2x2 Grid linked to Tabs 01-06)
        with st.container(border=True, key="card_sec8_findings"):
            st.markdown("<div class='panel-title'>4대 핵심 실증 발견</div>", unsafe_allow_html=True)
            findings_html = "".join(
                f"<div class='conclusion-finding-card' style='--finding-accent:{html.escape(item['accent'], quote=True)};'>"
                f"<div class='conclusion-finding-top'>"
                f"<span class='conclusion-finding-title'>{html.escape(item['num'])} · {html.escape(item['title'])}</span>"
                f"<span class='conclusion-finding-tab'>{html.escape(item['tabs'])}</span>"
                f"</div>"
                f"<div class='conclusion-finding-lead'>{html.escape(item['headline'])}</div>"
                f"<div class='conclusion-finding-body'>{html.escape(item['body'])}</div>"
                f"</div>"
                for item in tab8["findings"]
            )
            st.markdown(
                f"<div class='conclusion-findings-grid'>{findings_html}</div>",
                unsafe_allow_html=True,
            )

        # 3) 7-Model Quantitative Evidence Comparison Table
        with st.container(border=True, key="card_sec8_evidence"):
            st.markdown("<div class='panel-title'>핵심 모형 정량 근거 일람</div>", unsafe_allow_html=True)
            if show_reg:
                ev_styled = _style_derived_table(
                    tab8["evidence_df"],
                    fmt_map=None,
                    warn_col="HC3 p / VIF",
                    warn_predicate=lambda v: "(!)" in str(v),
                    ok_predicate=lambda v: isinstance(v, str) and v.startswith("VIF ") and "(!)" not in v,
                )
                st.dataframe(ev_styled, width="stretch", height="content", hide_index=True)
            else:
                st.info("사이드바에서 'OLS 회귀선 + 95% 신뢰구간'을 켜면 7개 핵심 회귀 모형의 정량 비교표가 표시됩니다.")

        # 4) Research Limitations & Tab Cross-Reference
        with st.container(border=True, key="card_sec8_limits"):
            st.markdown("<div class='panel-title'>해석의 한계 및 근거 탭 안내</div>", unsafe_allow_html=True)
            _render_conclusion_table(
                tab8["limit_rows"],
                header_desc="데이터 근거 및 해석의 한계",
            )

    # ── Bottom-Only Data Source Link & Aggregation Standard ──────────────────
    st.divider()
    repo_url = html.escape(SOURCE_REPO_URL, quote=True)
    st.markdown(
        f"<div class='footer-links'>"
        f"<div>Source: "
        f"<a href='{repo_url}' target='_blank'>Epoch AI · open-model-trends / benchmarks_with_model_accessibility.csv (GitHub)</a></div>"
        f"<div style='margin-top:0.2rem;font-size:0.77rem;color:var(--color-text-muted);'>"
        f"집계 기준: 1행 = 1 AI 모델 (원본 132행 중 'Random chance' 기준선 1행 분리 · 실제 모델 131종 · 결측 미대체 · 이상값 미삭제)</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
