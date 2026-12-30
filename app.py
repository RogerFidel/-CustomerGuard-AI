"""CustomerGuard AI — Luxury Obsidian Black & Champagne Gold SaaS Analytics Dashboard.

Frontend presentation layer only. All ML models, preprocessing pipelines,
evaluation artifacts, prediction logic, and SHAP calculations are unchanged.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    ASSETS_DIR,
    BEST_MODEL_META_PATH,
    CLEANED_DATASET_CSV,
    EDA_SUMMARY_PATH,
    FEATURE_IMPORTANCES_CSV,
    FIGURES_DIR,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_JSON,
    REQUIRED_FEATURE_COLS,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    SHAP_ARTIFACTS_PATH,
    TARGET_COLUMN,
)
from predict import classify_risk, load_model_pipeline, predict_batch, predict_single
from src.preprocessing import clean_dataset_for_eda, validate_schema

# ---------------------------------------------------------------------------
# Luxury Obsidian Black + Champagne Gold Design System (UI-only tokens)
# ---------------------------------------------------------------------------
LUX = {
    "bg_main": "#090909",
    "bg_sidebar": "#111111",
    "bg_card": "#191919",
    "bg_surface": "#141414",
    "bg_elevated": "#202020",
    "border": "#2A2A2A",
    "border_gold": "rgba(212, 175, 55, 0.32)",
    "border_gold_subtle": "rgba(212, 175, 55, 0.16)",
    "gold": "#D4AF37",
    "gold_light": "#F1D27A",
    "gold_muted": "#9E822B",
    "platinum": "#8E939B",
    "text_primary": "#F5F5F5",
    "text_secondary": "#A3A3A3",
    "text_muted": "#737373",
    "success": "#27AE60",
    "warning": "#E6A23C",
    "danger": "#E05252",
}

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CustomerGuard AI | Executive Churn Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Luxury Obsidian Black & Champagne Gold SaaS Aesthetic
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
    --bg-main: {LUX['bg_main']};
    --bg-sidebar: {LUX['bg_sidebar']};
    --bg-card: {LUX['bg_card']};
    --gold: {LUX['gold']};
    --gold-light: {LUX['gold_light']};
    --text-main: {LUX['text_primary']};
    --text-sec: {LUX['text_secondary']};
    --success: {LUX['success']};
    --warning: {LUX['warning']};
    --danger: {LUX['danger']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: {LUX['text_primary']};
    -webkit-font-smoothing: antialiased;
}}

.stApp {{
    background:
        radial-gradient(ellipse 60% 42% at 88% 0%, rgba(212, 175, 55, 0.065), transparent 60%),
        radial-gradient(ellipse 45% 35% at 10% 100%, rgba(212, 175, 55, 0.03), transparent 65%),
        {LUX['bg_main']};
    color: {LUX['text_primary']};
}}

/* Header cleanup */
header[data-testid="stHeader"] {{
    background: rgba(9, 9, 9, 0.72);
    backdrop-filter: blur(8px);
}}
[data-testid="stToolbar"] {{
    opacity: 0.7;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #111111 0%, #0D0D0D 100%);
    border-right: 1px solid rgba(212, 175, 55, 0.14);
    box-shadow: 4px 0 24px rgba(0, 0, 0, 0.45);
}}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 1.25rem;
}}
[data-testid="stSidebar"] * {{
    color: {LUX['text_primary']};
}}
[data-testid="stSidebar"] hr {{
    border-color: rgba(212, 175, 55, 0.14) !important;
    margin: 1rem 0 !important;
}}

/* Brand header */
.brand-box {{
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 13px 14px;
    border-radius: 14px;
    background: linear-gradient(145deg, #1B1A16 0%, #141414 100%);
    border: 1px solid rgba(212, 175, 55, 0.28);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(241, 210, 122, 0.12);
    margin-bottom: 18px;
}}
.brand-title {{
    font-family: 'Poppins', sans-serif;
    font-size: 1.04rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    background: linear-gradient(90deg, {LUX['text_primary']} 0%, {LUX['gold_light']} 60%, {LUX['gold']} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
}}
.brand-sub {{
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {LUX['text_secondary']};
    margin-top: 3px;
}}

/* Sidebar navigation radio styled as luxury nav items */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    color: {LUX['gold']} !important;
    margin-bottom: 8px !important;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{
    gap: 6px;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {{
    background: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 10px;
    padding: 10px 12px;
    transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
    cursor: pointer;
    margin: 0 !important;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {{
    background: rgba(212, 175, 55, 0.06);
    border-color: rgba(212, 175, 55, 0.14);
    border-left-color: rgba(212, 175, 55, 0.45);
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {{
    background: linear-gradient(90deg, rgba(212, 175, 55, 0.14) 0%, rgba(212, 175, 55, 0.03) 100%);
    border-color: rgba(212, 175, 55, 0.22);
    border-left: 3px solid {LUX['gold']};
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {{
    color: {LUX['gold_light']} !important;
    font-weight: 600 !important;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {{
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: {LUX['text_primary']} !important;
    letter-spacing: 0.01em;
}}
/* Hide native radio circle indicator inside sidebar nav for clean SaaS look */
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child,
[data-testid="stSidebar"] [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {{
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:last-child {{
    padding-left: 2px !important;
}}

/* Hero welcome banner */
.hero-banner {{
    background: linear-gradient(135deg, #1A1A1A 0%, #141414 60%, #17150F 100%);
    border: 1px solid rgba(212, 175, 55, 0.22);
    border-radius: 16px;
    padding: 26px 32px;
    margin-bottom: 22px;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(241, 210, 122, 0.1);
    position: relative;
    overflow: hidden;
}}
.hero-banner::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent 0%, {LUX['gold']} 30%, {LUX['gold_light']} 50%, {LUX['gold']} 70%, transparent 100%);
}}
.hero-eyebrow {{
    display: inline-block;
    font-family: 'Inter', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: {LUX['gold_light']};
    background: rgba(212, 175, 55, 0.09);
    border: 1px solid rgba(212, 175, 55, 0.32);
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 12px;
}}
.hero-title {{
    font-family: 'Poppins', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0 0 8px 0;
    color: {LUX['text_primary']};
    line-height: 1.2;
}}
.hero-title span {{
    background: linear-gradient(90deg, {LUX['gold_light']}, {LUX['gold']});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.hero-desc {{
    font-size: 0.93rem;
    color: {LUX['text_secondary']};
    margin: 0;
    max-width: 820px;
    line-height: 1.6;
}}
.hero-desc b {{
    color: {LUX['text_primary']};
    font-weight: 600;
}}

/* KPI Grids */
.kpi-grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 22px;
}}
.kpi-grid-5 {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 22px;
}}
@media (max-width: 1180px) {{
    .kpi-grid-4, .kpi-grid-5 {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}
.kpi-card {{
    background: linear-gradient(160deg, #1D1D1D 0%, {LUX['bg_card']} 60%, #151515 100%);
    border: 1px solid rgba(212, 175, 55, 0.16);
    border-top: 2px solid var(--accent, {LUX['gold']});
    border-radius: 14px;
    padding: 19px 20px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.kpi-card:hover {{
    transform: translateY(-2px);
    border-color: rgba(212, 175, 55, 0.48);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.52), 0 0 18px rgba(212, 175, 55, 0.08);
}}
.kpi-label {{
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.11em;
    color: {LUX['text_secondary']};
    margin-bottom: 9px;
}}
.kpi-value {{
    font-family: 'Poppins', sans-serif;
    font-size: 1.82rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {LUX['text_primary']};
    line-height: 1.1;
}}
.kpi-meta {{
    font-size: 0.76rem;
    color: {LUX['text_secondary']};
    margin-top: 7px;
}}

/* Section headings */
.section-heading {{
    font-family: 'Poppins', sans-serif;
    font-size: 0.98rem;
    font-weight: 600;
    color: {LUX['text_primary']};
    letter-spacing: -0.01em;
    margin: 6px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(212, 175, 55, 0.14);
    display: flex;
    align-items: center;
    gap: 8px;
}}
.section-heading .glyph {{
    color: {LUX['gold']};
    font-size: 0.9rem;
}}

/* Luxury cards */
.lux-card {{
    background: linear-gradient(160deg, #1C1C1C 0%, {LUX['bg_card']} 100%);
    border: 1px solid rgba(212, 175, 55, 0.18);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    margin-bottom: 14px;
}}
.lux-card-gold {{
    background: linear-gradient(155deg, #1F1C14 0%, #171612 65%, #141414 100%);
    border: 1px solid rgba(212, 175, 55, 0.55);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55), 0 0 24px rgba(212, 175, 55, 0.08);
}}
.model-badge-best {{
    display: inline-block;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, {LUX['gold']}, {LUX['gold_light']});
    color: #090909;
}}
.model-badge-alt {{
    display: inline-block;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid {LUX['border']};
    color: {LUX['text_secondary']};
}}
.model-stat-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 14px;
}}
.model-stat-box {{
    background: rgba(9, 9, 9, 0.48);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 10px;
    padding: 10px 12px;
}}
.model-stat-label {{
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: {LUX['text_secondary']};
}}
.model-stat-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 600;
    color: {LUX['text_primary']};
    margin-top: 2px;
}}

/* Inline risk spotlight strip */
.risk-spotlight {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(90deg, rgba(224, 82, 82, 0.10), rgba(25, 25, 25, 0.92));
    border: 1px solid rgba(224, 82, 82, 0.30);
    border-left: 3px solid {LUX['danger']};
    border-radius: 12px;
    padding: 11px 16px;
    margin-bottom: 12px;
    font-size: 0.85rem;
}}

/* Risk Badges */
.risk-badge {{
    display: inline-block;
    padding: 8px 22px;
    border-radius: 999px;
    font-family: 'Poppins', sans-serif;
    font-size: 0.9rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin: 6px 0;
}}
.risk-low {{
    background: rgba(39, 174, 96, 0.14);
    border: 1px solid rgba(39, 174, 96, 0.55);
    color: #54D98C;
}}
.risk-medium {{
    background: rgba(230, 162, 60, 0.14);
    border: 1px solid rgba(230, 162, 60, 0.55);
    color: #F2BA66;
}}
.risk-high {{
    background: rgba(224, 82, 82, 0.14);
    border: 1px solid rgba(224, 82, 82, 0.6);
    color: #F07B7B;
}}

/* Prediction result wrapper */
.pred-result-header {{
    background: linear-gradient(145deg, #1E1C16 0%, #161616 100%);
    border: 1px solid rgba(212, 175, 55, 0.36);
    border-radius: 14px;
    padding: 16px 22px;
    margin: 18px 0 14px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.45);
}}

/* Recommendation cards */
.rec-card {{
    background: linear-gradient(160deg, #1C1C1C 0%, #151515 100%);
    border: 1px solid rgba(212, 175, 55, 0.16);
    border-top: 2px solid var(--accent, {LUX['gold']});
    border-radius: 14px;
    padding: 18px 18px;
    height: 100%;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
    transition: transform 0.2s ease, border-color 0.2s ease;
}}
.rec-card:hover {{
    transform: translateY(-2px);
    border-color: rgba(212, 175, 55, 0.4);
}}
.rec-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    color: {LUX['gold']};
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.rec-title {{
    font-family: 'Poppins', sans-serif;
    font-size: 0.96rem;
    font-weight: 600;
    color: {LUX['text_primary']};
    margin-bottom: 6px;
}}
.rec-stat {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    color: {LUX['gold_light']};
    background: rgba(212, 175, 55, 0.08);
    border: 1px solid rgba(212, 175, 55, 0.2);
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    margin-bottom: 10px;
}}
.rec-body {{
    font-size: 0.84rem;
    color: #C7C7C7;
    line-height: 1.55;
}}

/* Buttons — Luxury Champagne Gold CTA */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {{
    background: linear-gradient(135deg, {LUX['gold_light']} 0%, {LUX['gold']} 55%, #B89328 100%) !important;
    color: #090909 !important;
    border: 1px solid rgba(241, 210, 122, 0.5) !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.86rem !important;
    letter-spacing: 0.02em !important;
    padding: 0.55rem 1.25rem !important;
    transition: transform 0.18s ease, box-shadow 0.2s ease, filter 0.2s ease !important;
    box-shadow: 0 4px 16px rgba(212, 175, 55, 0.22) !important;
}}
.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {{
    transform: translateY(-1px) !important;
    filter: brightness(1.06) !important;
    box-shadow: 0 8px 24px rgba(212, 175, 55, 0.34) !important;
    color: #090909 !important;
}}
/* Secondary buttons inside preset row get refined obsidian + gold border */
div[data-testid="stHorizontalBlock"] .stButton > button {{
    background: #1A1A1A !important;
    color: {LUX['gold_light']} !important;
    border: 1px solid rgba(212, 175, 55, 0.38) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35) !important;
    font-weight: 600 !important;
}}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {{
    background: rgba(212, 175, 55, 0.14) !important;
    border-color: {LUX['gold']} !important;
    color: {LUX['text_primary']} !important;
}}

/* Form container */
[data-testid="stForm"] {{
    background: linear-gradient(160deg, #191919 0%, #141414 100%);
    border: 1px solid rgba(212, 175, 55, 0.18);
    border-radius: 16px;
    padding: 22px 24px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}}

/* Inputs, Selectboxes, NumberInputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {{
    background-color: #121212 !important;
    border-color: #2E2E2E !important;
    border-radius: 10px !important;
    color: {LUX['text_primary']} !important;
}}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {{
    border-color: rgba(212, 175, 55, 0.45) !important;
}}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {{
    border-color: {LUX['gold']} !important;
    box-shadow: 0 0 0 1px rgba(212, 175, 55, 0.25) !important;
}}
label, .stSlider label, .stSelectbox label, .stNumberInput label {{
    color: {LUX['text_secondary']} !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}}

/* Sliders in champagne gold (thumb, active track, and value label) */
div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {LUX['gold_light']} !important;
    border-color: {LUX['gold']} !important;
    box-shadow: 0 0 8px rgba(212, 175, 55, 0.45) !important;
}}
div[data-baseweb="slider"] > div > div > div:first-child > div {{
    background: linear-gradient(90deg, {LUX['gold_muted']}, {LUX['gold']}) !important;
}}
[data-testid="stSliderThumbValue"] {{
    color: {LUX['gold_light']} !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
}}
div[data-testid="stSliderTickBar"] {{
    color: {LUX['text_muted']} !important;
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid #262626;
    padding-bottom: 2px;
}}
.stTabs [data-baseweb="tab"] {{
    background: #141414;
    border: 1px solid #262626;
    border-bottom: none;
    border-radius: 10px 10px 0 0;
    padding: 9px 18px;
    color: {LUX['text_secondary']};
    font-weight: 500;
    font-size: 0.85rem;
    transition: all 0.18s ease;
}}
.stTabs [data-baseweb="tab"]:hover {{
    color: {LUX['gold_light']};
    border-color: rgba(212, 175, 55, 0.3);
}}
.stTabs [aria-selected="true"] {{
    background: linear-gradient(180deg, rgba(212, 175, 55, 0.14) 0%, #191919 100%) !important;
    border-color: rgba(212, 175, 55, 0.45) !important;
    color: {LUX['gold_light']} !important;
    font-weight: 600 !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: {LUX['gold']} !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
    background: #161616;
    border: 1px solid rgba(212, 175, 55, 0.16);
    border-radius: 12px;
    overflow: hidden;
}}
[data-testid="stExpander"] summary {{
    font-weight: 600;
    font-size: 0.86rem;
    color: {LUX['text_primary']};
}}
[data-testid="stExpander"] summary:hover {{
    color: {LUX['gold_light']};
}}

/* Alerts & info boxes */
[data-testid="stAlert"] {{
    background: #171612 !important;
    border: 1px solid rgba(212, 175, 55, 0.28) !important;
    border-radius: 12px !important;
    color: {LUX['text_primary']} !important;
}}

/* Dataframes & tables */
[data-testid="stDataFrame"] {{
    border: 1px solid rgba(212, 175, 55, 0.16);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
}}

/* Code blocks */
[data-testid="stCodeBlock"] pre, pre {{
    background: #121212 !important;
    border: 1px solid #2A2A2A !important;
    border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
}}

/* Subtle scrollbar */
::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}
::-webkit-scrollbar-track {{
    background: #0D0D0D;
}}
::-webkit-scrollbar-thumb {{
    background: #33302A;
    border-radius: 4px;
}}
::-webkit-scrollbar-thumb:hover {{
    background: {LUX['gold_muted']};
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Plotly Luxury Theme Helpers
# ---------------------------------------------------------------------------
PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=LUX["bg_surface"],
    font=dict(color=LUX["text_primary"], family="Inter, sans-serif", size=12),
    xaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="#2F2F2F",
        tickfont=dict(color=LUX["text_secondary"]),
        title_font=dict(color=LUX["text_secondary"]),
    ),
    yaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="#2F2F2F",
        tickfont=dict(color=LUX["text_secondary"]),
        title_font=dict(color=LUX["text_secondary"]),
    ),
    margin=dict(l=30, r=20, t=48, b=32),
    legend=dict(
        bgcolor="rgba(17, 17, 17, 0.78)",
        bordercolor="rgba(212, 175, 55, 0.18)",
        borderwidth=1,
        font=dict(color=LUX["text_primary"]),
    ),
    colorway=[LUX["gold"], LUX["success"], LUX["gold_light"], LUX["platinum"], LUX["warning"], LUX["danger"]],
)

# Palette pairings for Retained vs Churned (Emerald vs Champagne Gold)
RET_COLOR = LUX["success"]
CHURN_COLOR = LUX["gold"]


def get_logo_data_uri() -> str:
    svg_path = ASSETS_DIR / "logo.svg"
    if svg_path.exists():
        encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
        return f"data:image/svg+xml;base64,{encoded}"
    return ""


def kpi_card_html(label: str, value: str, meta: str = "", accent: str = LUX["gold"]) -> str:
    return (
        f'<div class="kpi-card" style="--accent:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-meta">{meta}</div>'
        f"</div>"
    )


def style_fig(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        height=height,
        title=dict(
            text=title,
            font=dict(family="Poppins, sans-serif", size=14, color=LUX["text_primary"]),
            x=0.01,
        ),
    )
    return fig


def section_header(glyph: str, text: str) -> None:
    st.markdown(
        f'<div class="section-heading"><span class="glyph">{glyph}</span> {text}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_cleaned_data() -> pd.DataFrame:
    if not CLEANED_DATASET_CSV.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_DATASET_CSV}. Run `python train.py` first."
        )
    return pd.read_csv(CLEANED_DATASET_CSV)


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv_artifact(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_cached_model(model_choice: str):
    return load_model_pipeline(model_choice)


@st.cache_resource(show_spinner=False)
def load_shap_artifacts() -> dict[str, Any]:
    if not SHAP_ARTIFACTS_PATH.exists():
        return {}
    return joblib.load(SHAP_ARTIFACTS_PATH)


@st.cache_data(show_spinner=False)
def score_portfolio_probabilities(df_hash_key: int, _df: pd.DataFrame, model_choice: str) -> np.ndarray:
    pipe, _ = load_cached_model(model_choice)
    return pipe.predict_proba(_df[REQUIRED_FEATURE_COLS])[:, 1]


# ---------------------------------------------------------------------------
# Sidebar — Luxury Obsidian Navigation & Active Model Card
# ---------------------------------------------------------------------------
logo_uri = get_logo_data_uri()
with st.sidebar:
    img_tag = (
        f'<img src="{logo_uri}" width="44" height="44" style="border-radius:11px;"/>'
        if logo_uri
        else "◈"
    )
    st.markdown(
        f"""
        <div class="brand-box">
            {img_tag}
            <div>
                <div class="brand-title">CustomerGuard AI</div>
                <div class="brand-sub">Executive Analytics</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "◈  Home Dashboard",
            "◩  Customer Analytics",
            "◎  Model Performance",
            "◆  Churn Prediction",
            "✦  Business Insights",
        ],
        label_visibility="visible",
    )

    st.markdown("---")

    # Optional local dataset upload override
    with st.expander("↑  Upload Custom Dataset", expanded=False):
        st.caption(
            "Optionally upload a local E-Commerce CSV/XLSX dataset matching the project schema."
        )
        uploaded_file = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"], key="global_uploader")

    # Load dataset (default or uploaded)
    active_df: pd.DataFrame | None = None
    data_source_label = "Kaggle E-Commerce Benchmark"
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                raw_up = pd.read_csv(uploaded_file)
            else:
                xl = pd.ExcelFile(uploaded_file)
                sheet = "E Comm" if "E Comm" in xl.sheet_names else xl.sheet_names[0]
                raw_up = xl.parse(sheet)
            validate_schema(raw_up, require_target=True)
            active_df = clean_dataset_for_eda(raw_up)
            data_source_label = f"Uploaded: {uploaded_file.name}"
            st.success(f"Loaded {len(active_df):,} rows.")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if active_df is None:
        try:
            active_df = load_cleaned_data()
        except Exception as exc:
            st.error(str(exc))
            st.stop()

    best_meta = load_json_artifact(str(BEST_MODEL_META_PATH))
    if best_meta:
        m = best_meta["metrics"]
        st.markdown(
            f"""
            <div class="lux-card lux-card-gold" style="padding:15px 16px; margin-top:10px;">
                <div style="font-size:0.65rem; letter-spacing:0.14em; text-transform:uppercase; color:{LUX['gold']}; font-weight:700;">
                    Active Production Model
                </div>
                <div style="font-family:'Poppins',sans-serif; font-size:1.08rem; font-weight:700; color:{LUX['text_primary']}; margin:4px 0 10px 0;">
                    {best_meta['best_model']}
                </div>
                <div style="font-size:0.77rem; color:#D4D4D4; line-height:1.7; font-family:'JetBrains Mono', monospace;">
                    <span style="color:{LUX['text_secondary']};">F1-Score </span> {m['f1_score']:.4f}<br/>
                    <span style="color:{LUX['text_secondary']};">ROC-AUC  </span> {m['roc_auc']:.4f}<br/>
                    <span style="color:{LUX['text_secondary']};">Recall   </span> {m['recall']:.4f}<br/>
                    <span style="color:{LUX['text_secondary']};">Precision</span> {m['precision']:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div style="font-size:0.72rem; color:{LUX['text_muted']}; margin-top:14px; line-height:1.65; padding:0 4px;">
            <span style="color:{LUX['text_secondary']}; font-weight:600;">Source:</span> {data_source_label}<br/>
            <span style="color:{LUX['text_secondary']}; font-weight:600;">Portfolio:</span> {len(active_df):,} customers<br/>
            <span style="color:{LUX['text_secondary']}; font-weight:600;">Engine:</span> RF · XGBoost · SHAP
        </div>
        """,
        unsafe_allow_html=True,
    )

# Load artifacts once
comparison_json = load_json_artifact(str(MODEL_COMPARISON_JSON))
comparison_df = load_csv_artifact(str(MODEL_COMPARISON_CSV))
eda_summary = load_json_artifact(str(EDA_SUMMARY_PATH))
fi_df = load_csv_artifact(str(FEATURE_IMPORTANCES_CSV))

# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
if page == "◈  Home Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Growfinix ML Internship  ·  Task 3</div>
            <h1 class="hero-title">CustomerGuard <span>AI</span></h1>
            <p class="hero-desc">
                Executive e-commerce churn intelligence powered by tuned <b>Random Forest</b> and
                <b>XGBoost</b> classifiers. Monitor customer retention health, uncover behavioral
                risk patterns, and explain individual churn predictions with <b>SHAP</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_n = len(active_df)
    churned_n = int((active_df[TARGET_COLUMN] == 1).sum())
    active_n = total_n - churned_n
    churn_rate = 100.0 * churned_n / max(total_n, 1)

    # Live model risk scoring overview
    try:
        probs = score_portfolio_probabilities(len(active_df) + hash(data_source_label), active_df, "Best")
        risk_tiers = pd.Series([classify_risk(float(p)) for p in probs])
        high_risk_n = int((risk_tiers == "High Risk").sum())
        med_risk_n = int((risk_tiers == "Medium Risk").sum())
        low_risk_n = int((risk_tiers == "Low Risk").sum())
        scoring_ok = True
    except Exception:
        probs = None
        high_risk_n = med_risk_n = low_risk_n = 0
        scoring_ok = False

    # Four luxury KPI cards with restrained gold/emerald/danger accents
    st.markdown(
        f"""
        <div class="kpi-grid-4">
            {kpi_card_html("Total Customers", f"{total_n:,}", "Verified benchmark records", LUX["gold"])}
            {kpi_card_html("Active Customers", f"{active_n:,}", f"{100 - churn_rate:.1f}% retention rate", LUX["success"])}
            {kpi_card_html("Churned Customers", f"{churned_n:,}", "Observed churn events", LUX["danger"])}
            {kpi_card_html("Overall Churn Rate", f"{churn_rate:.2f}%", f"Imbalance ratio {active_n / max(churned_n, 1):.2f}:1", LUX["warning"])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.02, 1.18], gap="large")

    with col_left:
        section_header("◎", "Customer Risk Overview (Model-Scored)")
        if scoring_ok:
            st.markdown(
                f"""
                <div class="risk-spotlight">
                    <div>
                        <span style="color:{LUX['text_secondary']}; text-transform:uppercase; letter-spacing:0.08em; font-size:0.7rem; font-weight:600;">
                            High-Risk Accounts Scored
                        </span>
                        <div style="font-size:0.76rem; color:{LUX['text_muted']}; margin-top:2px;">
                            Predicted churn probability ≥ {RISK_HIGH_THRESHOLD:.0%}
                        </div>
                    </div>
                    <div style="font-family:'Poppins',sans-serif; font-size:1.55rem; font-weight:700; color:{LUX['danger']};">
                        {high_risk_n:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            risk_df = pd.DataFrame(
                {
                    "Risk Tier": ["Low Risk", "Medium Risk", "High Risk"],
                    "Customers": [low_risk_n, med_risk_n, high_risk_n],
                }
            )
            fig_donut = px.pie(
                risk_df,
                names="Risk Tier",
                values="Customers",
                hole=0.66,
                color="Risk Tier",
                color_discrete_map={
                    "Low Risk": LUX["success"],
                    "Medium Risk": LUX["warning"],
                    "High Risk": LUX["danger"],
                },
            )
            fig_donut.update_traces(
                textinfo="percent",
                textposition="inside",
                textfont=dict(size=12, color="#FFFFFF"),
                marker=dict(line=dict(color=LUX["bg_main"], width=2)),
                hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
                pull=[0, 0.02, 0.04],
            )
            fig_donut.add_annotation(
                text=f"<b>{total_n:,}</b><br><span style='font-size:11px;color:{LUX['text_secondary']}'>Customers</span>",
                showarrow=False,
                font=dict(family="Poppins, sans-serif", size=19, color=LUX["text_primary"]),
            )
            styled_donut = style_fig(fig_donut, "Portfolio Risk Tier Breakdown", 310)
            styled_donut.update_layout(
                margin=dict(l=20, r=20, t=42, b=46),
                legend=dict(
                    orientation="h",
                    y=-0.1,
                    x=0.5,
                    xanchor="center",
                    bgcolor="rgba(0,0,0,0)",
                    bordercolor="rgba(0,0,0,0)",
                ),
            )
            st.plotly_chart(styled_donut, width="stretch")
        else:
            st.info("Run `python train.py` to generate live model risk scores.")

    with col_right:
        section_header("◩", "Churn Rate by Tenure Lifecycle")
        tenure_order = ["New (0-3m)", "Developing (4-12m)", "Established (13-24m)", "Loyal (25m+)"]
        t_stats = (
            active_df.groupby("TenureGroup")[TARGET_COLUMN]
            .agg(count="count", churn_rate="mean")
            .reindex(tenure_order)
            .reset_index()
        )
        t_stats["churn_pct"] = t_stats["churn_rate"] * 100.0
        fig_t = px.bar(
            t_stats,
            x="TenureGroup",
            y="churn_pct",
            text=t_stats["churn_pct"].map(lambda v: f"{v:.1f}%"),
            color="churn_pct",
            color_continuous_scale=[LUX["success"], LUX["gold"], LUX["danger"]],
            hover_data={"count": True, "churn_pct": ":.2f"},
        )
        fig_t.update_traces(
            textposition="outside",
            textfont=dict(color=LUX["text_primary"], size=12),
            marker_line_width=0,
        )
        fig_t.update_coloraxes(showscale=False)
        fig_t.update_yaxes(title="Churn Rate (%)", range=[0, max(t_stats["churn_pct"].max() * 1.25, 10)])
        fig_t.update_xaxes(title="Customer Tenure Segment", tickangle=0)
        styled_t = style_fig(fig_t, "Early-Tenure Churn Vulnerability", 386)
        styled_t.update_layout(margin=dict(l=30, r=24, t=46, b=48))
        st.plotly_chart(styled_t, width="stretch")

    # Bottom overview row: quick snapshot + complaint split
    c1, c2 = st.columns([1.25, 0.75], gap="large")
    with c1:
        section_header("✦", "Production Model Snapshot")
        if not comparison_df.empty:
            display_comp = comparison_df[
                ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Fit Time (s)", "Selected Best"]
            ].rename(columns={"F1-Score": "F1", "ROC-AUC": "AUC", "Fit Time (s)": "Fit (s)", "Selected Best": "Best"})
            st.dataframe(
                display_comp.style.format(
                    {
                        "Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1": "{:.4f}",
                        "AUC": "{:.4f}",
                        "Fit (s)": "{:.3f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            if best_meta:
                st.caption(best_meta.get("selection_reason", ""))
        else:
            st.info("No model comparison file found yet. Execute `python train.py`.")

    with c2:
        section_header("◆", "Complaint Impact")
        comp_stats = active_df.groupby("Complain")[TARGET_COLUMN].mean() * 100.0
        comp_plot = pd.DataFrame(
            {
                "Status": ["No Complaint", "Raised Complaint"],
                "Churn Rate (%)": [comp_stats.get(0, 0.0), comp_stats.get(1, 0.0)],
            }
        )
        fig_c = px.bar(
            comp_plot,
            x="Status",
            y="Churn Rate (%)",
            text=comp_plot["Churn Rate (%)"].map(lambda v: f"{v:.1f}%"),
            color="Status",
            color_discrete_map={"No Complaint": LUX["success"], "Raised Complaint": LUX["gold"]},
        )
        fig_c.update_traces(
            textposition="outside",
            showlegend=False,
            textfont=dict(color=LUX["text_primary"]),
            marker_line_width=0,
        )
        fig_c.update_yaxes(range=[0, max(comp_plot["Churn Rate (%)"].max() * 1.28, 10)])
        st.plotly_chart(style_fig(fig_c, "Churn Rate by Recent Complaint", 260), width="stretch")

# ---------------------------------------------------------------------------
# PAGE 2: CUSTOMER ANALYTICS
# ---------------------------------------------------------------------------
elif page == "◩  Customer Analytics":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Exploratory Intelligence  ·  Segmentation</div>
            <h1 class="hero-title">Customer <span>Analytics</span> Studio</h1>
            <p class="hero-desc">
                Slice engagement, purchase history, payment preferences, and satisfaction
                signals with precision filters to surface high-risk customer cohorts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive filter bar
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cats = ["All"] + sorted(active_df["PreferedOrderCat"].unique().tolist())
        sel_cat = st.selectbox("Order Category", cats)
    with f2:
        pays = ["All"] + sorted(active_df["PreferredPaymentMode"].unique().tolist())
        sel_pay = st.selectbox("Payment Mode", pays)
    with f3:
        maritals = ["All"] + sorted(active_df["MaritalStatus"].unique().tolist())
        sel_marital = st.selectbox("Marital Status", maritals)
    with f4:
        tiers = ["All"] + sorted([str(int(x)) for x in active_df["CityTier"].unique()])
        sel_tier = st.selectbox("City Tier", tiers)

    fdf = active_df.copy()
    if sel_cat != "All":
        fdf = fdf[fdf["PreferedOrderCat"] == sel_cat]
    if sel_pay != "All":
        fdf = fdf[fdf["PreferredPaymentMode"] == sel_pay]
    if sel_marital != "All":
        fdf = fdf[fdf["MaritalStatus"] == sel_marital]
    if sel_tier != "All":
        fdf = fdf[fdf["CityTier"] == int(sel_tier)]

    st.caption(
        f"Showing **{len(fdf):,}** of **{len(active_df):,}** customers  ·  "
        f"Segment Churn Rate: **{100.0 * fdf[TARGET_COLUMN].mean():.2f}%**"
        if len(fdf) > 0
        else "No customers match the selected filter combination."
    )

    if len(fdf) == 0:
        st.warning("Adjust filters to view charts.")
        st.stop()

    fdf_label = fdf.copy()
    fdf_label["ChurnLabel"] = fdf_label[TARGET_COLUMN].map({0: "Retained", 1: "Churned"})
    color_map_rc = {"Retained": RET_COLOR, "Churned": CHURN_COLOR}

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Engagement & Churn", "Purchase Behavior", "Segments & Payment", "Data Quality & Outliers"]
    )

    with tab1:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            fig_dist = px.histogram(
                fdf_label,
                x="Tenure",
                color="ChurnLabel",
                barmode="overlay",
                nbins=30,
                opacity=0.78,
                color_discrete_map=color_map_rc,
            )
            st.plotly_chart(style_fig(fig_dist, "Tenure Distribution (Retained vs Churned)", 360), width="stretch")
        with col2:
            fig_rec = px.box(
                fdf_label,
                x="ChurnLabel",
                y="DaySinceLastOrder",
                color="ChurnLabel",
                color_discrete_map=color_map_rc,
            )
            st.plotly_chart(style_fig(fig_rec, "Days Since Last Order by Churn", 360), width="stretch")

        col3, col4 = st.columns(2, gap="large")
        with col3:
            sat_df = (
                fdf.groupby("SatisfactionScore")[TARGET_COLUMN]
                .agg(customers="count", churn_rate="mean")
                .reset_index()
            )
            sat_df["churn_pct"] = sat_df["churn_rate"] * 100.0
            fig_sat = px.line(
                sat_df,
                x="SatisfactionScore",
                y="churn_pct",
                markers=True,
                color_discrete_sequence=[LUX["gold_light"]],
            )
            fig_sat.update_traces(line=dict(width=3), marker=dict(size=10, color=LUX["gold"], line=dict(width=1.5, color=LUX["bg_main"])))
            fig_sat.update_yaxes(title="Churn Rate (%)")
            st.plotly_chart(style_fig(fig_sat, "Churn Rate vs Satisfaction Score", 340), width="stretch")
        with col4:
            fig_eng = px.violin(
                fdf_label,
                x="ChurnLabel",
                y="EngagementScore",
                color="ChurnLabel",
                box=True,
                color_discrete_map=color_map_rc,
            )
            st.plotly_chart(style_fig(fig_eng, "App Engagement Score (Hours × Devices)", 340), width="stretch")

    with tab2:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            fig_cb = px.histogram(
                fdf_label,
                x="CashbackAmount",
                color="ChurnLabel",
                barmode="overlay",
                nbins=32,
                opacity=0.76,
                color_discrete_map=color_map_rc,
            )
            st.plotly_chart(style_fig(fig_cb, "Cashback Amount Distribution", 360), width="stretch")
        with col2:
            fig_sc = px.scatter(
                fdf_label,
                x="OrderCount",
                y="CashbackAmount",
                color="ChurnLabel",
                opacity=0.66,
                color_discrete_map=color_map_rc,
                hover_data=["Tenure", "SatisfactionScore", "Complain"],
            )
            st.plotly_chart(style_fig(fig_sc, "Order Count vs Cashback Amount", 360), width="stretch")

        col3, col4 = st.columns(2, gap="large")
        with col3:
            hike_df = (
                fdf.groupby("OrderAmountHikeFromlastYear")[TARGET_COLUMN]
                .mean()
                .mul(100)
                .reset_index(name="churn_pct")
            )
            fig_hk = px.bar(
                hike_df,
                x="OrderAmountHikeFromlastYear",
                y="churn_pct",
                color="churn_pct",
                color_continuous_scale=["#1D3C2C", LUX["success"], LUX["gold"], LUX["gold_light"]],
            )
            fig_hk.update_coloraxes(showscale=False)
            fig_hk.update_traces(marker_line_width=0)
            st.plotly_chart(style_fig(fig_hk, "Churn Rate by YoY Order Amount Hike (%)", 340), width="stretch")
        with col4:
            fig_cp = px.box(
                fdf_label,
                x="ChurnLabel",
                y="CouponUsageRate",
                color="ChurnLabel",
                color_discrete_map=color_map_rc,
            )
            st.plotly_chart(style_fig(fig_cp, "Coupon Usage Rate (Coupons / Orders)", 340), width="stretch")

    with tab3:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            cat_df = (
                fdf.groupby("PreferedOrderCat")[TARGET_COLUMN]
                .agg(customers="count", churn_rate="mean")
                .reset_index()
                .sort_values("churn_rate")
            )
            cat_df["churn_pct"] = cat_df["churn_rate"] * 100
            fig_cat = px.bar(
                cat_df,
                x="churn_pct",
                y="PreferedOrderCat",
                orientation="h",
                text=cat_df["churn_pct"].map(lambda v: f"{v:.1f}%"),
                color="churn_pct",
                color_continuous_scale=[LUX["success"], LUX["gold"], LUX["danger"]],
                hover_data={"customers": True},
            )
            fig_cat.update_coloraxes(showscale=False)
            fig_cat.update_traces(textposition="outside", marker_line_width=0)
            fig_cat.update_xaxes(range=[0, max(cat_df["churn_pct"].max() * 1.25, 10)])
            st.plotly_chart(style_fig(fig_cat, "Churn Rate by Order Category", 360), width="stretch")
        with col2:
            pay_df = (
                fdf.groupby("PreferredPaymentMode")[TARGET_COLUMN]
                .agg(customers="count", churn_rate="mean")
                .reset_index()
                .sort_values("churn_rate")
            )
            pay_df["churn_pct"] = pay_df["churn_rate"] * 100
            fig_pay = px.bar(
                pay_df,
                x="churn_pct",
                y="PreferredPaymentMode",
                orientation="h",
                text=pay_df["churn_pct"].map(lambda v: f"{v:.1f}%"),
                color="churn_pct",
                color_continuous_scale=[LUX["success"], LUX["gold"], LUX["danger"]],
                hover_data={"customers": True},
            )
            fig_pay.update_coloraxes(showscale=False)
            fig_pay.update_traces(textposition="outside", marker_line_width=0)
            fig_pay.update_xaxes(range=[0, max(pay_df["churn_pct"].max() * 1.25, 10)])
            st.plotly_chart(style_fig(fig_pay, "Churn Rate by Payment Mode", 360), width="stretch")

        seg_pivot = fdf.pivot_table(
            values=TARGET_COLUMN, index="MaritalStatus", columns="CityTier", aggfunc="mean"
        ).mul(100)
        fig_hm = px.imshow(
            seg_pivot,
            text_auto=".1f",
            color_continuous_scale=["#141414", "#2B2618", LUX["gold_muted"], LUX["gold"], LUX["gold_light"]],
            aspect="auto",
        )
        fig_hm.update_layout(xaxis_title="City Tier", yaxis_title="Marital Status")
        st.plotly_chart(
            style_fig(fig_hm, "Customer Segmentation Heatmap — Churn Rate (%) by Marital Status & City Tier", 320),
            width="stretch",
        )

    with tab4:
        section_header("◈", "Raw Dataset Audit (Phase 3)")
        if eda_summary:
            ov = eda_summary["overview"]
            st.markdown(
                f"""
                <div class="kpi-grid-4">
                    {kpi_card_html("Duplicate Rows", str(ov['duplicate_rows']), "Full-row duplicates", LUX["success"])}
                    {kpi_card_html("Dup. Feature Profiles", str(ov.get('duplicate_feature_profiles', 0)), "Removed before ML split", LUX["warning"])}
                    {kpi_card_html("Missing Cells", f"{ov['total_missing_cells']:,}", "Imputed inside Pipeline", LUX["gold"])}
                    {kpi_card_html("Unique ML Profiles", f"{ov.get('unique_modeling_records', ov['total_records']):,}", f"{ov['numeric_columns']} num · {ov['categorical_columns']} cat", LUX["gold_light"])}
                </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.write("**Missing Values Before Pipeline Imputation**")
                st.dataframe(pd.DataFrame(eda_summary["missing_values"]), width="stretch", hide_index=True)
            with c2:
                st.write("**IQR Outlier Investigation**")
                st.dataframe(pd.DataFrame(eda_summary["outliers_iqr"]), width="stretch", hide_index=True)

            corr_fig_path = FIGURES_DIR / "02_correlation_heatmap.png"
            if corr_fig_path.exists():
                st.image(str(corr_fig_path), caption="Feature Correlation Heatmap (EDA Report Artifact)", width="stretch")
        else:
            st.info("Run `python train.py` to generate the full Phase 3 EDA audit.")

# ---------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "◎  Model Performance":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Rigorous Evaluation  ·  Zero Data Leakage</div>
            <h1 class="hero-title">Model <span>Performance</span> Comparison</h1>
            <p class="hero-desc">
                Head-to-head test evaluation of tuned <b>Random Forest</b> and <b>XGBoost</b> classifiers
                trained on deduplicated stratified splits with 5-fold cross-validation and class-imbalance handling.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not comparison_json or comparison_df.empty:
        st.error("Model evaluation artifacts not found. Run `python train.py` first.")
        st.stop()

    best_name = comparison_json["best_model"]
    rf_info = comparison_json["models"]["Random Forest"]
    xgb_info = comparison_json["models"]["XGBoost"]

    # Luxury side-by-side model comparison cards (Gold-highlighted winner)
    mc1, mc2 = st.columns(2, gap="large")
    for col, info in ((mc1, rf_info), (mc2, xgb_info)):
        is_best = info["model_name"] == best_name
        card_cls = "lux-card lux-card-gold" if is_best else "lux-card"
        badge_html = (
            '<span class="model-badge-best">★ Best Model</span>'
            if is_best
            else '<span class="model-badge-alt">Benchmark</span>'
        )
        title_color = LUX["gold_light"] if is_best else LUX["text_primary"]
        m = info["metrics"]
        cv = info["cv_summary"]
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}" style="padding:22px 24px; margin-bottom:18px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div style="font-family:'Poppins',sans-serif; font-size:1.25rem; font-weight:700; color:{title_color};">
                            {info['model_name']}
                        </div>
                        {badge_html}
                    </div>
                    <div style="font-size:0.78rem; color:{LUX['text_secondary']}; margin-top:4px;">
                        5-Fold CV F1: <b style="color:{LUX['text_primary']};">{cv['f1_mean']:.4f}</b> &nbsp;·&nbsp;
                        Fit Time: <b style="color:{LUX['text_primary']};">{m['training_time_sec']:.3f}s</b> &nbsp;·&nbsp;
                        Tune Time: <b style="color:{LUX['text_primary']};">{m['tuning_time_sec']:.1f}s</b>
                    </div>
                    <div class="model-stat-grid">
                        <div class="model-stat-box">
                            <div class="model-stat-label">F1-Score</div>
                            <div class="model-stat-val" style="color:{title_color};">{m['f1_score']:.4f}</div>
                        </div>
                        <div class="model-stat-box">
                            <div class="model-stat-label">ROC-AUC</div>
                            <div class="model-stat-val">{m['roc_auc']:.4f}</div>
                        </div>
                        <div class="model-stat-box">
                            <div class="model-stat-label">PR-AUC</div>
                            <div class="model-stat-val">{m['pr_auc']:.4f}</div>
                        </div>
                        <div class="model-stat-box">
                            <div class="model-stat-label">Recall</div>
                            <div class="model-stat-val">{m['recall']:.4f}</div>
                        </div>
                        <div class="model-stat-box">
                            <div class="model-stat-label">Precision</div>
                            <div class="model-stat-val">{m['precision']:.4f}</div>
                        </div>
                        <div class="model-stat-box">
                            <div class="model-stat-label">Accuracy</div>
                            <div class="model-stat-val">{m['accuracy']:.4f}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(f"**Selection Rationale:** {comparison_json['selection_reason']}")

    section_header("◈", "Complete Metrics Table")
    comp_display = comparison_df.rename(
        columns={
            "F1-Score": "F1",
            "ROC-AUC": "AUC",
            "CV F1 Mean": "CV F1",
            "CV ROC-AUC Mean": "CV AUC",
            "Fit Time (s)": "Fit (s)",
            "Tuning Time (s)": "Tune (s)",
            "Selected Best": "Best",
        }
    )
    st.dataframe(
        comp_display.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
                "CV F1": "{:.4f}",
                "CV AUC": "{:.4f}",
                "Fit (s)": "{:.3f}",
                "Tune (s)": "{:.1f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=rf_info["roc_curve"]["fpr"],
                y=rf_info["roc_curve"]["tpr"],
                mode="lines",
                name=f"Random Forest (AUC = {rf_info['metrics']['roc_auc']:.4f})",
                line=dict(color=LUX["platinum"], width=2.8),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=xgb_info["roc_curve"]["fpr"],
                y=xgb_info["roc_curve"]["tpr"],
                mode="lines",
                name=f"XGBoost (AUC = {xgb_info['metrics']['roc_auc']:.4f})",
                line=dict(color=LUX["gold"], width=3.2),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#4A4A4A", width=1.4, dash="dash"),
            )
        )
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(style_fig(fig_roc, "ROC Curves (Held-Out Test Set)", 390), width="stretch")

    with c2:
        metrics_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
        labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    name="Random Forest",
                    x=labels,
                    y=[rf_info["metrics"][k] for k in metrics_keys],
                    marker_color="#5A5F66",
                    text=[f"{rf_info['metrics'][k]:.3f}" for k in metrics_keys],
                    textposition="outside",
                    textfont=dict(color=LUX["text_secondary"], size=10),
                ),
                go.Bar(
                    name="XGBoost",
                    x=labels,
                    y=[xgb_info["metrics"][k] for k in metrics_keys],
                    marker_color=LUX["gold"],
                    text=[f"{xgb_info['metrics'][k]:.3f}" for k in metrics_keys],
                    textposition="outside",
                    textfont=dict(color=LUX["gold_light"], size=10),
                ),
            ]
        )
        fig_bar.update_layout(barmode="group", yaxis_range=[0.6, 1.09], yaxis_title="Score")
        st.plotly_chart(style_fig(fig_bar, "Core Evaluation Metrics Comparison", 390), width="stretch")

    section_header("◩", "Test Set Confusion Matrices")
    cm_c1, cm_c2 = st.columns(2, gap="large")
    for col, info, colorscale in (
        (cm_c1, rf_info, ["#121212", "#243B2E", LUX["success"]]),
        (cm_c2, xgb_info, ["#121212", "#4B3D14", LUX["gold"]]),
    ):
        with col:
            cm_arr = np.array(info["confusion_matrix"]["matrix"])
            total_cm = cm_arr.sum()
            text_labels = [
                [
                    f"TN<br><b>{cm_arr[0,0]}</b><br>({100*cm_arr[0,0]/total_cm:.1f}%)",
                    f"FP<br><b>{cm_arr[0,1]}</b><br>({100*cm_arr[0,1]/total_cm:.1f}%)",
                ],
                [
                    f"FN<br><b>{cm_arr[1,0]}</b><br>({100*cm_arr[1,0]/total_cm:.1f}%)",
                    f"TP<br><b>{cm_arr[1,1]}</b><br>({100*cm_arr[1,1]/total_cm:.1f}%)",
                ],
            ]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_arr,
                    x=["Predicted: Retained", "Predicted: Churned"],
                    y=["Actual: Retained", "Actual: Churned"],
                    colorscale=colorscale,
                    showscale=False,
                    text=text_labels,
                    texttemplate="%{text}",
                    textfont=dict(family="Inter, sans-serif", size=14, color="#FFFFFF"),
                    xgap=3,
                    ygap=3,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig_cm, f"{info['model_name']} Confusion Matrix", 340), width="stretch")

    rep_c1, rep_c2 = st.columns(2, gap="large")
    for col, info in ((rep_c1, rf_info), (rep_c2, xgb_info)):
        with col:
            with st.expander(f"◈  {info['model_name']} — Classification Report & Best Hyperparameters", expanded=False):
                st.code(info["classification_report_text"], language="text")
                st.json(info["best_params"])

# ---------------------------------------------------------------------------
# PAGE 4: CHURN PREDICTION
# ---------------------------------------------------------------------------
elif page == "◆  Churn Prediction":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Real-Time Inference  ·  SHAP Explainability</div>
            <h1 class="hero-title">Customer <span>Churn</span> Predictor</h1>
            <p class="hero-desc">
                Evaluate an individual customer profile or score a batch CSV to estimate churn
                probability, assign executive risk tiers, and inspect local SHAP feature drivers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Scoring"])

    with tab_single:
        p_col1, p_col2, p_col3, p_col4 = st.columns([1.05, 1.05, 0.8, 1.25])
        if "pred_defaults" not in st.session_state:
            st.session_state["pred_defaults"] = {
                "Tenure": 6,
                "PreferredLoginDevice": "Mobile Phone",
                "CityTier": 1,
                "WarehouseToHome": 14,
                "PreferredPaymentMode": "Debit Card",
                "Gender": "Male",
                "HourSpendOnApp": 3,
                "NumberOfDeviceRegistered": 4,
                "PreferedOrderCat": "Laptop & Accessory",
                "SatisfactionScore": 3,
                "MaritalStatus": "Married",
                "NumberOfAddress": 4,
                "Complain": 0,
                "OrderAmountHikeFromlastYear": 15,
                "CouponUsed": 1,
                "OrderCount": 2,
                "DaySinceLastOrder": 4,
                "CashbackAmount": 165.0,
            }

        with p_col1:
            if st.button("▲  Load High-Risk Profile", width="stretch"):
                st.session_state["pred_defaults"] = {
                    "Tenure": 1,
                    "PreferredLoginDevice": "Mobile Phone",
                    "CityTier": 3,
                    "WarehouseToHome": 22,
                    "PreferredPaymentMode": "Cash on Delivery",
                    "Gender": "Male",
                    "HourSpendOnApp": 2,
                    "NumberOfDeviceRegistered": 4,
                    "PreferedOrderCat": "Mobile Phone",
                    "SatisfactionScore": 1,
                    "MaritalStatus": "Single",
                    "NumberOfAddress": 8,
                    "Complain": 1,
                    "OrderAmountHikeFromlastYear": 11,
                    "CouponUsed": 0,
                    "OrderCount": 1,
                    "DaySinceLastOrder": 1,
                    "CashbackAmount": 122.0,
                }
        with p_col2:
            if st.button("✓  Load Loyal Profile", width="stretch"):
                st.session_state["pred_defaults"] = {
                    "Tenure": 24,
                    "PreferredLoginDevice": "Computer",
                    "CityTier": 1,
                    "WarehouseToHome": 9,
                    "PreferredPaymentMode": "Credit Card",
                    "Gender": "Female",
                    "HourSpendOnApp": 4,
                    "NumberOfDeviceRegistered": 3,
                    "PreferedOrderCat": "Grocery",
                    "SatisfactionScore": 5,
                    "MaritalStatus": "Married",
                    "NumberOfAddress": 3,
                    "Complain": 0,
                    "OrderAmountHikeFromlastYear": 20,
                    "CouponUsed": 4,
                    "OrderCount": 8,
                    "DaySinceLastOrder": 9,
                    "CashbackAmount": 245.0,
                }
        with p_col4:
            selected_model = st.selectbox("Model for Prediction", ["Best", "XGBoost", "Random Forest"])

        d = st.session_state["pred_defaults"]

        with st.form("churn_prediction_form"):
            section_header("01", "Account & Demographics")
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                tenure = st.number_input("Tenure (Months)", min_value=0, max_value=65, value=int(d["Tenure"]))
                gender = st.selectbox("Gender", ["Male", "Female"], index=["Male", "Female"].index(d["Gender"]))
            with a2:
                marital = st.selectbox(
                    "Marital Status",
                    ["Single", "Married", "Divorced"],
                    index=["Single", "Married", "Divorced"].index(d["MaritalStatus"]),
                )
                city_tier = st.selectbox("City Tier", [1, 2, 3], index=[1, 2, 3].index(int(d["CityTier"])))
            with a3:
                login_dev = st.selectbox(
                    "Preferred Login Device",
                    ["Mobile Phone", "Computer"],
                    index=["Mobile Phone", "Computer"].index(d["PreferredLoginDevice"]),
                )
                num_devices = st.slider("Devices Registered", 1, 6, int(d["NumberOfDeviceRegistered"]))
            with a4:
                warehouse = st.number_input("Warehouse to Home Dist.", min_value=1, max_value=130, value=int(d["WarehouseToHome"]))
                num_addr = st.number_input("Saved Addresses", min_value=1, max_value=25, value=int(d["NumberOfAddress"]))

            section_header("02", "Purchase History & Payments")
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                pay_opts = ["Debit Card", "Credit Card", "UPI", "E wallet", "Cash on Delivery"]
                payment = st.selectbox(
                    "Payment Mode",
                    pay_opts,
                    index=pay_opts.index(d["PreferredPaymentMode"]) if d["PreferredPaymentMode"] in pay_opts else 0,
                )
                cat_opts = ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"]
                order_cat = st.selectbox(
                    "Preferred Order Category",
                    cat_opts,
                    index=cat_opts.index(d["PreferedOrderCat"]) if d["PreferedOrderCat"] in cat_opts else 0,
                )
            with b2:
                order_count = st.number_input("Orders Last Month", min_value=0, max_value=20, value=int(d["OrderCount"]))
                coupon_used = st.number_input("Coupons Used Last Month", min_value=0, max_value=20, value=int(d["CouponUsed"]))
            with b3:
                order_hike = st.slider("Order Amount Hike (%)", 10, 30, int(d["OrderAmountHikeFromlastYear"]))
                days_last = st.number_input("Days Since Last Order", min_value=0, max_value=50, value=int(d["DaySinceLastOrder"]))
            with b4:
                cashback = st.number_input("Cashback Amount ($)", min_value=0.0, max_value=400.0, value=float(d["CashbackAmount"]), step=5.0)
                hours_app = st.slider("Hours Spent on App", 0, 5, int(d["HourSpendOnApp"]))

            section_header("03", "Support & Satisfaction")
            s1, s2 = st.columns(2)
            with s1:
                satisfaction = st.slider("Satisfaction Score (1 = Very Low, 5 = Very High)", 1, 5, int(d["SatisfactionScore"]))
            with s2:
                complain = st.selectbox(
                    "Raised Complaint Last Month?",
                    [0, 1],
                    index=int(d["Complain"]),
                    format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                )

            submitted = st.form_submit_button("◆  Predict Churn Risk", width="stretch")

        if submitted:
            payload = {
                "Tenure": tenure,
                "PreferredLoginDevice": login_dev,
                "CityTier": city_tier,
                "WarehouseToHome": warehouse,
                "PreferredPaymentMode": payment,
                "Gender": gender,
                "HourSpendOnApp": hours_app,
                "NumberOfDeviceRegistered": num_devices,
                "PreferedOrderCat": order_cat,
                "SatisfactionScore": satisfaction,
                "MaritalStatus": marital,
                "NumberOfAddress": num_addr,
                "Complain": complain,
                "OrderAmountHikeFromlastYear": order_hike,
                "CouponUsed": coupon_used,
                "OrderCount": order_count,
                "DaySinceLastOrder": days_last,
                "CashbackAmount": cashback,
            }
            try:
                with st.spinner("Scoring customer profile & computing SHAP contributions..."):
                    result = predict_single(payload, model_choice=selected_model, with_explanation=True)

                prob_pct = result["churn_probability_pct"]
                risk_tier = result["risk_tier"]
                badge_class = (
                    "risk-low"
                    if risk_tier == "Low Risk"
                    else "risk-medium"
                    if risk_tier == "Medium Risk"
                    else "risk-high"
                )
                bar_color = (
                    LUX["success"]
                    if risk_tier == "Low Risk"
                    else LUX["warning"]
                    if risk_tier == "Medium Risk"
                    else LUX["danger"]
                )

                # Luxury Prediction Result Header Card
                st.markdown(
                    f"""
                    <div class="pred-result-header">
                        <div>
                            <div style="font-size:0.68rem; letter-spacing:0.14em; text-transform:uppercase; color:{LUX['gold']}; font-weight:700;">
                                Assessment Complete  ·  {result['model_used']}
                            </div>
                            <div style="font-family:'Poppins',sans-serif; font-size:1.35rem; font-weight:700; color:{LUX['text_primary']}; margin-top:2px;">
                                {result['prediction_label']}
                            </div>
                        </div>
                        <div style="text-align:right;">
                            <span class="risk-badge {badge_class}">{risk_tier}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                res_l, res_r = st.columns([0.92, 1.28], gap="large")
                with res_l:
                    fig_g = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=prob_pct,
                            number={"suffix": "%", "font": {"family": "Poppins, sans-serif", "size": 44, "color": LUX["text_primary"]}},
                            title={"text": "Predicted Churn Probability", "font": {"size": 14, "color": LUX["text_secondary"]}},
                            gauge={
                                "axis": {"range": [0, 100], "tickcolor": LUX["text_muted"], "tickfont": {"color": LUX["text_secondary"]}},
                                "bar": {"color": bar_color, "thickness": 0.32},
                                "bgcolor": "#141414",
                                "bordercolor": "rgba(212, 175, 55, 0.25)",
                                "borderwidth": 1,
                                "steps": [
                                    {"range": [0, RISK_LOW_THRESHOLD * 100], "color": "rgba(39, 174, 96, 0.16)"},
                                    {"range": [RISK_LOW_THRESHOLD * 100, RISK_HIGH_THRESHOLD * 100], "color": "rgba(230, 162, 60, 0.16)"},
                                    {"range": [RISK_HIGH_THRESHOLD * 100, 100], "color": "rgba(224, 82, 82, 0.18)"},
                                ],
                            },
                        )
                    )
                    styled_g = style_fig(fig_g, "", 320)
                    styled_g.update_layout(margin=dict(l=46, r=46, t=44, b=24))
                    st.plotly_chart(styled_g, width="stretch")

                with res_r:
                    section_header("✦", "Top Contributing Factors (SHAP)")
                    factors = result.get("top_factors", [])
                    if factors:
                        fdf_shap = pd.DataFrame(factors).iloc[::-1]
                        max_abs_sv = max(float(np.abs(fdf_shap["shap_value"]).max()), 0.5)
                        fig_shap = go.Figure(
                            go.Bar(
                                x=fdf_shap["shap_value"],
                                y=fdf_shap["feature"],
                                orientation="h",
                                marker_color=[
                                    LUX["danger"] if v > 0 else LUX["success"] for v in fdf_shap["shap_value"]
                                ],
                                marker_line_width=0,
                                text=[f"{v:+.2f}" for v in fdf_shap["shap_value"]],
                                textposition="outside",
                                textfont=dict(color=LUX["text_primary"], size=11),
                                cliponaxis=False,
                            )
                        )
                        styled_shap = style_fig(fig_shap, "Local Risk Attribution", 320)
                        styled_shap.update_layout(
                            xaxis_title="SHAP Contribution  (Red = Higher Risk  ·  Emerald = Lower Risk)",
                            xaxis_range=[-max_abs_sv * 1.38, max_abs_sv * 1.38],
                            margin=dict(l=30, r=42, t=46, b=38),
                        )
                        st.plotly_chart(styled_shap, width="stretch")
                        st.caption(
                            "Local SHAP values explain statistical feature effects inside the trained model "
                            "for this individual prediction; they do not prove causation."
                        )
                    else:
                        st.info("Local SHAP contributions are unavailable for this prediction.")

            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    with tab_batch:
        st.write("Upload a CSV containing customer feature columns to score multiple customers at once.")
        b_model = st.selectbox("Model for Batch Scoring", ["Best", "XGBoost", "Random Forest"], key="batch_model")
        batch_file = st.file_uploader("Upload customer CSV", type=["csv"], key="batch_csv")
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                scored_df = predict_batch(batch_df, model_choice=b_model)
                st.success(f"Scored {len(scored_df):,} customers using **{scored_df['ModelUsed'].iloc[0]}**.")
                st.dataframe(scored_df.head(50), width="stretch")
                csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "↓  Download Scored Predictions CSV",
                    data=csv_bytes,
                    file_name="customerguard_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")

# ---------------------------------------------------------------------------
# PAGE 5: BUSINESS INSIGHTS
# ---------------------------------------------------------------------------
elif page == "✦  Business Insights":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Explainable AI  ·  Retention Strategy</div>
            <h1 class="hero-title">Business <span>Insights</span> Playbook</h1>
            <p class="hero-desc">
                Translate global SHAP attributions, tree feature importances, and high-risk cohort
                analytics into prioritized, executive-ready retention initiatives.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.15, 0.85], gap="large")
    with c1:
        section_header("✦", "Global Churn Drivers (SHAP & Tree Importance)")
        if not fi_df.empty:
            top_n = fi_df.head(14).iloc[::-1]
            sort_col = "mean_abs_shap" if top_n["mean_abs_shap"].sum() > 0 else "xgb_importance"
            x_label = "Mean |SHAP| Impact" if sort_col == "mean_abs_shap" else "Feature Importance"
            fig_fi = px.bar(
                top_n,
                x=sort_col,
                y="feature",
                orientation="h",
                color=sort_col,
                color_continuous_scale=["#3D351B", LUX["gold_muted"], LUX["gold"], LUX["gold_light"]],
            )
            fig_fi.update_coloraxes(showscale=False)
            fig_fi.update_traces(marker_line_width=0)
            fig_fi.update_layout(xaxis_title=x_label, yaxis_title="")
            st.plotly_chart(style_fig(fig_fi, "Top 14 Predictive Features", 430), width="stretch")
        else:
            st.info("Feature importance data not yet generated.")

    with c2:
        section_header("▲", "Highest-Risk Segments")
        seg_rows = []
        for col, label in [
            ("TenureGroup", "Tenure"),
            ("PreferedOrderCat", "Order Category"),
            ("MaritalStatus", "Marital Status"),
            ("PreferredPaymentMode", "Payment Mode"),
            ("Complain", "Complaint Flag"),
        ]:
            grp = active_df.groupby(col)[TARGET_COLUMN].agg(count="count", churn_rate="mean").reset_index()
            top_seg = grp.sort_values("churn_rate", ascending=False).iloc[0]
            seg_rows.append(
                {
                    "Dimension": label,
                    "Top Segment": str(top_seg[col]),
                    "Count": int(top_seg["count"]),
                    "Churn %": round(float(top_seg["churn_rate"] * 100.0), 1),
                }
            )
        st.dataframe(pd.DataFrame(seg_rows), width="stretch", hide_index=True)

        # Compact executive note card right beneath the table to balance column height
        st.markdown(
            f"""
            <div class="lux-card lux-card-gold" style="margin-top:16px; padding:16px 18px;">
                <div style="font-size:0.68rem; letter-spacing:0.12em; text-transform:uppercase; color:{LUX['gold']}; font-weight:700; margin-bottom:6px;">
                    Executive Priority
                </div>
                <div style="font-size:0.86rem; color:#DEDEDE; line-height:1.58;">
                    Retention ROI is highest when targeting <b style="color:{LUX['gold_light']};">early-tenure customers (0–3m)</b>
                    and <b style="color:{LUX['gold_light']};">recent complainants</b> before disengagement solidifies.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Full-width RF vs XGBoost importance agreement chart
    if not fi_df.empty:
        top10 = fi_df.head(10).sort_values("xgb_importance", ascending=True)
        fig_cmp = go.Figure(
            data=[
                go.Bar(name="Random Forest", y=top10["feature"], x=top10["rf_importance"], orientation="h", marker_color="#666A70", marker_line_width=0),
                go.Bar(name="XGBoost", y=top10["feature"], x=top10["xgb_importance"], orientation="h", marker_color=LUX["gold"], marker_line_width=0),
            ]
        )
        fig_cmp.update_layout(barmode="group", xaxis_title="Normalized Tree Importance", yaxis_title="")
        st.plotly_chart(
            style_fig(fig_cmp, "Random Forest vs XGBoost — Top 10 Feature Importance Agreement", 360),
            width="stretch",
        )

    # Evidence-backed luxury recommendation cards
    section_header("◈", "Evidence-Backed Retention Recommendations")
    comp_yes = 100 * active_df.loc[active_df["Complain"] == 1, TARGET_COLUMN].mean()
    comp_no = 100 * active_df.loc[active_df["Complain"] == 0, TARGET_COLUMN].mean()
    new_cust = 100 * active_df.loc[active_df["Tenure"] <= 3, TARGET_COLUMN].mean()
    loyal_cust = 100 * active_df.loc[active_df["Tenure"] > 12, TARGET_COLUMN].mean()
    single_rate = 100 * active_df.loc[active_df["MaritalStatus"] == "Single", TARGET_COLUMN].mean()
    mobile_cat = 100 * active_df.loc[active_df["PreferedOrderCat"] == "Mobile Phone", TARGET_COLUMN].mean()

    r1, r2, r3, r4 = st.columns(4, gap="medium")
    with r1:
        st.markdown(
            f"""
            <div class="rec-card" style="--accent:{LUX['danger']};">
                <div class="rec-num">Priority 01</div>
                <div class="rec-title">Complaint Fast-Track SLA</div>
                <div class="rec-stat">{comp_yes:.1f}% vs {comp_no:.1f}% churn</div>
                <div class="rec-body">
                    Customers who logged a complaint show nearly 3× higher observed churn.
                    Trigger proactive 24-hour resolution outreach and service recovery credits
                    whenever a complaint occurs — especially for newer accounts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f"""
            <div class="rec-card" style="--accent:{LUX['gold']};">
                <div class="rec-num">Priority 02</div>
                <div class="rec-title">First-90-Day Onboarding</div>
                <div class="rec-stat">{new_cust:.1f}% vs {loyal_cust:.1f}% churn</div>
                <div class="rec-body">
                    New customers (Tenure ≤ 3 months) churn far more frequently than established buyers.
                    Introduce milestone cashback unlocks on orders 2–4 and guided app onboarding nudges.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            f"""
            <div class="rec-card" style="--accent:{LUX['gold_light']};">
                <div class="rec-num">Priority 03</div>
                <div class="rec-title">Mobile Phone Category Care</div>
                <div class="rec-stat">{mobile_cat:.1f}% category churn</div>
                <div class="rec-body">
                    High-value, infrequent categories like Mobile Phones exhibit elevated churn.
                    Pair post-purchase warranty check-ins with cross-category accessory bundles to
                    drive repeat engagement.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r4:
        st.markdown(
            f"""
            <div class="rec-card" style="--accent:{LUX['success']};">
                <div class="rec-num">Priority 04</div>
                <div class="rec-title">Targeted Segment Nudges</div>
                <div class="rec-stat">{single_rate:.1f}% Single segment</div>
                <div class="rec-body">
                    Combine model risk scores with payment & demographic signals (e.g., Single status,
                    Cash on Delivery users) to run controlled A/B retention tests with free shipping or
                    loyalty points instead of blanket discounting.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "**Causal Interpretation Disclaimer:** All insights above reflect **statistical associations** observed in "
        "historical data and model SHAP attributions. They guide targeted hypotheses for retention experiments "
        "(e.g., A/B tests) and do **not** establish causation on their own."
    )
