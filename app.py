"""PEXPO Streamlit application.

Educational brain MRI classification demonstration.
Not intended for medical diagnosis or clinical use.
"""

import base64
import csv
import hashlib
import html
import io
import json
import logging
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from config import (
    CLASS_PATH,
    CNN_MODEL_PATH,
    DATA_DIR,
    OUTPUT_DIR,
    PROJECT_DOWNLOAD_URL,
    PROJECT_GITHUB_URL,
    TEST_DIR,
    TRAIN_DIR,
    TRANSFER_MODEL_PATH,
    VAL_DIR,
)
from data import load_class_names
from gradcam import generate_gradcam, make_attention_legend
from preprocess import prepare_image
from utils import load_threshold

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

st.set_page_config(
    page_title="PEXPO | Brain MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEMES = {
    "Light": {
        "page_bg": "#f4f0e7",
        "surface": "#fffdf8",
        "surface-muted": "#ebe6dc",
        "surface-overlay": "rgba(255, 253, 248, .95)",
        "text": "#17283c",
        "text-muted": "#46576c",
        "text-placeholder": "#617287",
        "border": "#cbd2d3",
        "accent": "#34758a",
        "link": "#286d83",
        "button": "#173c60",
        "button-hover": "#24557d",
        "button-text": "#fffdf8",
        "button-disabled": "#596b7d",
        "button-disabled-text": "#ffffff",
        "selected-bg": "#dce7e8",
        "selected-text": "#173c60",
        "notice-bg": "rgba(255, 253, 248, .97)",
        "notice-border": "#bccbd0",
        "page-wash": "rgba(244, 240, 231, .84)",
        "art-overlay": "rgba(244, 240, 231, .28)",
        "hero-ink": "#17283c",
        "hero-muted": "rgba(23, 40, 60, .82)",
        "hero-overlay-strong": "rgba(244, 240, 231, .96)",
        "hero-overlay-mid": "rgba(244, 240, 231, .83)",
        "hero-overlay-soft": "rgba(244, 240, 231, .48)",
        "hero-overlay-clear": "rgba(244, 240, 231, .14)",
        "hero-bottom-strong": "rgba(244, 240, 231, .42)",
        "hero-bottom-soft": "rgba(244, 240, 231, .08)",
        "hero-cta-bg": "rgba(23, 40, 60, .92)",
        "hero-cta-ink": "#fffdf8",
        "hero-cta-border": "rgba(23, 40, 60, .8)",
        "hero-cta-hover": "#24557d",
        "hero-button": "#173c60",
        "hero-button-ink": "#ffffff",
        "hero-button-hover": "#24557d",
        "focus": "#34758a",
        "preview-label-bg": "rgba(255, 253, 248, .94)",
        "preview-shade-top": "rgba(244, 240, 231, .02)",
        "preview-shade-bottom": "rgba(23, 40, 60, .08)",
        "preview-label": "#17283c",
        "preview-note": "#3e4c5d",
        "preview-shadow": "0 1px 5px rgba(255, 253, 248, .9)",
        "scan-grid": "rgba(52, 117, 138, .14)",
        "scan-line": "#34758a",
    },
    "Dark": {
        "page_bg": "#08121e",
        "surface": "#0d1a29",
        "surface-muted": "#132437",
        "surface-overlay": "rgba(13, 26, 41, .95)",
        "text": "#eef1ed",
        "text-muted": "#b9c4ce",
        "text-placeholder": "#a9b5c3",
        "border": "#34485c",
        "accent": "#a0d4dd",
        "link": "#9bd5e0",
        "button": "#244a70",
        "button-hover": "#32648e",
        "button-text": "#ffffff",
        "button-disabled": "#354b60",
        "button-disabled-text": "#dce5e9",
        "selected-bg": "#24394c",
        "selected-text": "#eef1ed",
        "notice-bg": "rgba(13, 26, 41, .97)",
        "notice-border": "#40556b",
        "page-wash": "rgba(8, 18, 30, .70)",
        "art-overlay": "rgba(8, 18, 30, .20)",
        "hero-ink": "#f1e6cf",
        "hero-muted": "rgba(241, 230, 207, .82)",
        "hero-overlay-strong": "rgba(10, 22, 36, .96)",
        "hero-overlay-mid": "rgba(10, 22, 36, .82)",
        "hero-overlay-soft": "rgba(10, 22, 36, .36)",
        "hero-overlay-clear": "rgba(10, 22, 36, .12)",
        "hero-bottom-strong": "rgba(10, 22, 36, .50)",
        "hero-bottom-soft": "rgba(10, 22, 36, .14)",
        "hero-cta-bg": "rgba(10, 22, 36, .58)",
        "hero-cta-ink": "#f1e6cf",
        "hero-cta-border": "rgba(241, 230, 207, .62)",
        "hero-cta-hover": "rgba(241, 230, 207, .12)",
        "hero-button": "#f1e6cf",
        "hero-button-ink": "#0a1624",
        "hero-button-hover": "#fffaf0",
        "focus": "#91c6d1",
        "preview-label-bg": "rgba(8, 18, 30, .94)",
        "preview-shade-top": "rgba(4, 12, 19, .03)",
        "preview-shade-bottom": "rgba(4, 12, 19, .24)",
        "preview-label": "#e8eef0",
        "preview-note": "rgba(235, 241, 241, .82)",
        "preview-shadow": "0 1px 5px rgba(0, 0, 0, .8)",
        "scan-grid": "rgba(145, 198, 209, .16)",
        "scan-line": "#91c6d1",
    },
}

st.session_state.setdefault("pexpo_dark_mode", True)
theme_name = "Dark" if st.session_state["pexpo_dark_mode"] else "Light"
palette = THEMES[theme_name]


def _data_uri(image, image_format="PNG"):
    buffer = io.BytesIO()
    if image_format == "JPEG":
        image.save(buffer, format=image_format, quality=90)
    else:
        image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    media_type = "image/jpeg" if image_format == "JPEG" else "image/png"
    return f"data:{media_type};base64,{encoded}"


def _asset_data_uri(path, image_format="JPEG"):
    if not path.is_file():
        return ""
    try:
        with Image.open(path) as source:
            return _data_uri(source.convert("RGB"), image_format)
    except (OSError, ValueError):
        LOGGER.exception("Could not load the PEXPO hero artwork: %s", path)
        return ""


hero_image = _asset_data_uri(
    PROJECT_ROOT / "assets" / "pexpo-brain-halftone.png",
    "PNG",
)
hero_background = (
    f'url("{hero_image}")'
    if hero_image
    else "linear-gradient(130deg, var(--surface), var(--page-bg) 72%)"
)
github_icon_svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<path fill="#fff" d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.38 '
    '7.85 10.9.58.1.79-.25.79-.56v-2.16c-3.19.69-3.86-1.35-3.86-1.35-.53-'
    '1.33-1.3-1.68-1.3-1.68-1.06-.73.08-.71.08-.71 1.18.08 1.8 1.21 '
    '1.8 1.21 1.04 1.8 2.73 1.28 3.4.98.1-.76.4-1.28.72-1.58-2.54-.29-'
    '5.22-1.27-5.22-5.66 0-1.25.45-2.27 1.2-3.07-.12-.3-.52-1.46.12-'
    '3.04 0 0 .98-.31 3.2 1.17.93-.26 1.93-.39 2.93-.39 1 0 2 .13 '
    '2.93.39 2.22-1.48 3.2-1.17 3.2-1.17.64 1.58.24 2.74.12 3.04.75.8 '
    '1.2 1.82 1.2 3.07 0 4.4-2.69 5.36-5.25 5.65.41.36.77 1.05.77 '
    '2.12v3.14c0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 '
    '18.35.5 12 .5Z"/></svg>'
)
github_icon_data_uri = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(github_icon_svg.encode("utf-8")).decode("ascii")
)

st.markdown(
    f"""
    <style>
        :root {{
            --page-bg: {palette["page_bg"]};
            --surface: {palette["surface"]};
            --surface-muted: {palette["surface-muted"]};
            --surface-overlay: {palette["surface-overlay"]};
            --text: {palette["text"]};
            --text-muted: {palette["text-muted"]};
            --text-placeholder: {palette["text-placeholder"]};
            --border: {palette["border"]};
            --accent: {palette["accent"]};
            --link: {palette["link"]};
            --button: {palette["button"]};
            --button-hover: {palette["button-hover"]};
            --button-text: {palette["button-text"]};
            --button-disabled: {palette["button-disabled"]};
            --button-disabled-text: {palette["button-disabled-text"]};
            --selected-bg: {palette["selected-bg"]};
            --selected-text: {palette["selected-text"]};
            --notice-bg: {palette["notice-bg"]};
            --notice-border: {palette["notice-border"]};
            --page-wash: {palette["page-wash"]};
            --art-overlay: {palette["art-overlay"]};
            --hero-ink: {palette["hero-ink"]};
            --hero-muted: {palette["hero-muted"]};
            --hero-overlay-strong: {palette["hero-overlay-strong"]};
            --hero-overlay-mid: {palette["hero-overlay-mid"]};
            --hero-overlay-soft: {palette["hero-overlay-soft"]};
            --hero-overlay-clear: {palette["hero-overlay-clear"]};
            --hero-bottom-strong: {palette["hero-bottom-strong"]};
            --hero-bottom-soft: {palette["hero-bottom-soft"]};
            --hero-cta-bg: {palette["hero-cta-bg"]};
            --hero-cta-ink: {palette["hero-cta-ink"]};
            --hero-cta-border: {palette["hero-cta-border"]};
            --hero-cta-hover: {palette["hero-cta-hover"]};
            --hero-button: {palette["hero-button"]};
            --hero-button-ink: {palette["hero-button-ink"]};
            --hero-button-hover: {palette["hero-button-hover"]};
            --focus: {palette["focus"]};
            --preview-label-bg: {palette["preview-label-bg"]};
            --preview-shade-top: {palette["preview-shade-top"]};
            --preview-shade-bottom: {palette["preview-shade-bottom"]};
            --preview-label: {palette["preview-label"]};
            --preview-note: {palette["preview-note"]};
            --preview-shadow: {palette["preview-shadow"]};
            --scan-grid: {palette["scan-grid"]};
            --scan-line: {palette["scan-line"]};
            color-scheme: {"dark" if st.session_state["pexpo_dark_mode"] else "light"};
        }}
        .stApp {{
            position: relative;
            isolation: isolate;
            background: transparent;
            color: var(--text);
        }}
        .stApp::before {{
            position: fixed;
            z-index: 0;
            inset: 0;
            content: "";
            pointer-events: none;
            background-color: var(--page-bg);
            background-image: {hero_background};
            background-position: 58% center;
            background-size: cover;
            background-repeat: no-repeat;
        }}
        .stApp::after {{
            position: fixed;
            z-index: 1;
            inset: 0;
            content: "";
            pointer-events: none;
            background-color: var(--art-overlay);
            transition: background-color 220ms ease;
        }}
        html, body, [class*="css"] {{
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        html, body {{
            background: transparent !important;
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stAppDeployButton"],
        [data-testid="stMainMenu"] {{
            display: none;
        }}
        header[data-testid="stHeader"],
        [data-testid="stToolbar"] {{
            display: none !important;
        }}
        [data-testid="stMain"] {{
            position: relative;
            z-index: 2;
            background: transparent;
        }}
        [data-testid="stAppViewContainer"] {{
            position: relative;
            z-index: 2;
            background: var(--page-wash) !important;
            transition: background-color 220ms ease;
        }}
        [data-testid="stMainBlockContainer"],
        .stApp [data-testid="stVerticalBlock"],
        .stApp [data-testid="stHorizontalBlock"],
        .stApp [data-testid="stElementContainer"] {{
            background-color: transparent !important;
        }}
        .block-container {{
            position: relative;
            z-index: 1;
            max-width: 1320px;
            padding: 1.2rem clamp(1rem, 3.5vw, 3rem) 4rem;
            background: transparent !important;
            transition: background-color 220ms ease, color 180ms ease;
        }}
        .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p,
        .stApp label, .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stMarkdownContainer"] {{
            color: var(--text);
        }}
        .stApp [data-testid="stCaptionContainer"],
        .stApp small, .stApp figcaption {{
            color: var(--text-muted);
        }}
        .stApp [data-testid="stCaptionContainer"] {{
            font-size: .82rem;
            line-height: 1.55;
        }}
        .stApp a:not(.pexpo-github-cta) {{
            color: var(--link);
            text-decoration-color: color-mix(in srgb, var(--link) 52%, transparent);
        }}
        .stApp a:not(.pexpo-github-cta):hover {{
            color: var(--text);
        }}
        .stApp code, .stApp pre {{
            border-color: var(--border);
            background: var(--surface-muted);
            color: var(--text);
        }}
        .stApp input::placeholder,
        .stApp textarea::placeholder,
        .stApp [data-baseweb="input"] input::placeholder,
        .stApp [data-baseweb="textarea"] textarea::placeholder {{
            color: var(--text-placeholder) !important;
            opacity: 1;
        }}
        .stApp [aria-disabled="true"],
        .stApp input:disabled {{
            color: var(--text-muted) !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stFileUploader"] section,
        .stApp [data-testid="stExpander"] {{
            transition: color 180ms ease, background-color 220ms ease,
                border-color 180ms ease;
        }}
        .st-key-pexpo_hero {{
            box-sizing: border-box;
            position: relative;
            overflow: hidden;
            width: 100vw !important;
            max-width: 100vw !important;
            min-height: 100vh;
            min-height: 100svh;
            margin-left: calc(50% - 50vw);
            padding: 0 0 1.5rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 0;
            background-image:
                linear-gradient(90deg, var(--hero-overlay-strong) 0%, var(--hero-overlay-mid) 31%, var(--hero-overlay-soft) 62%, var(--hero-overlay-clear) 100%),
                linear-gradient(0deg, var(--hero-bottom-strong), var(--hero-bottom-soft) 48%, var(--hero-bottom-strong));
            background-position: center, center;
            background-size: cover;
            background-repeat: no-repeat;
            transition: background-color 220ms ease;
        }}
        .st-key-pexpo_hero_header {{
            position: absolute;
            z-index: 5;
            top: 1.65rem;
            left: 0;
            width: 100vw;
            max-width: 100vw;
            margin-left: calc(50% - 50vw);
        }}
        .st-key-pexpo_hero_header .stHorizontalBlock {{
            width: min(100% - 2.4rem, 1320px);
            margin: 0 auto;
            align-items: center;
        }}
        .hero-wordmark {{
            color: var(--hero-ink);
            font-size: .82rem;
            font-weight: 700;
            letter-spacing: .2em;
        }}
        .st-key-pexpo_hero_header [data-testid="stWidgetLabel"] {{
            color: var(--hero-muted);
            font-size: .75rem;
            letter-spacing: .08em;
        }}
        .st-key-pexpo_hero_header [data-testid="stToggle"] {{
            justify-content: flex-end;
        }}
        .hero-copy {{
            box-sizing: border-box;
            width: min(100%, 1320px);
            margin: 0 auto;
            padding: clamp(6rem, 14vh, 10rem) clamp(1.2rem, 4vw, 4rem) 0;
        }}
        .hero-kicker {{
            margin: 0 0 1.25rem;
            color: var(--hero-muted);
            font-size: .75rem;
            font-weight: 600;
            letter-spacing: .2em;
            text-transform: uppercase;
        }}
        .stApp h1.hero-title {{
            margin: 0 0 1.25rem !important;
            color: var(--hero-ink) !important;
            font-size: clamp(5rem, 13vw, 10.5rem) !important;
            font-weight: 720 !important;
            letter-spacing: -.06em !important;
            line-height: .86 !important;
        }}
        .stApp p.hero-subtitle {{
            max-width: 37rem !important;
            margin: 0 0 .8rem !important;
            color: var(--hero-muted) !important;
            font-size: clamp(1.1rem, 1.7vw, 1.45rem) !important;
            font-weight: 350 !important;
            letter-spacing: -.025em !important;
            line-height: 1.55 !important;
        }}
        .st-key-pexpo_hero_ctas {{
            margin-top: 1.1rem;
            width: min(32rem, calc(100vw - 2.4rem));
            max-width: 32rem;
            margin-left: max(
                clamp(1.2rem, 4vw, 4rem),
                calc((100vw - 1320px) / 2 + clamp(1.2rem, 4vw, 4rem))
            );
        }}
        .st-key-pexpo_hero_ctas .stHorizontalBlock {{
            gap: .75rem;
        }}
        .pexpo-github-cta {{
            box-sizing: border-box;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: .55rem;
            width: 100%;
            min-height: 2.9rem;
            padding: .6rem 1rem;
            border: 1px solid var(--hero-cta-border);
            border-radius: 4px;
            background: var(--hero-cta-bg);
            color: var(--hero-cta-ink) !important;
            font-size: .9rem;
            font-weight: 620;
            text-decoration: none !important;
            transition: background-color 140ms ease, border-color 140ms ease,
                box-shadow 140ms ease, transform 140ms ease;
        }}
        .pexpo-github-cta::before {{
            content: "";
            display: block;
            flex: none;
            width: 1.05rem;
            height: 1.05rem;
            background: url("{github_icon_data_uri}") center / contain no-repeat;
        }}
        .pexpo-github-cta:hover:not(:disabled) {{
            border-color: var(--hero-cta-border);
            background: var(--hero-cta-hover);
            color: var(--hero-cta-ink) !important;
            transform: translateY(-1px);
        }}
        .pexpo-github-cta:focus-visible {{
            outline: 3px solid var(--focus);
            outline-offset: 3px;
        }}
        .pexpo-github-cta:active:not(:disabled) {{
            transform: translateY(1px);
        }}
        .pexpo-github-cta:disabled {{
            opacity: .8;
            cursor: not-allowed;
        }}
        .st-key-pexpo_hero_ctas button[data-testid^="stBaseButton-"] {{
            border: 1px solid var(--hero-button) !important;
            border-radius: 4px !important;
            background: var(--hero-button) !important;
            color: var(--hero-button-ink) !important;
        }}
        .stApp .st-key-pexpo_hero_ctas button[data-testid^="stBaseButton-"] * {{
            color: var(--hero-button-ink) !important;
        }}
        .st-key-pexpo_hero_ctas button[data-testid^="stBaseButton-"]:hover:not(:disabled) {{
            border-color: var(--hero-button-hover) !important;
            background: var(--hero-button-hover) !important;
            transform: translateY(-1px);
        }}
        .st-key-pexpo_hero_ctas button[data-testid^="stBaseButton-"]:focus-visible {{
            outline: 3px solid var(--focus) !important;
            outline-offset: 3px;
        }}
        .st-key-pexpo_hero_ctas button[data-testid^="stBaseButton-"]:active:not(:disabled) {{
            transform: translateY(1px);
        }}
        .stButton > button,
        .stDownloadButton > button,
        button[data-testid^="stBaseButton-"],
        [data-testid="stFileUploader"] button,
        [data-testid="stLinkButton"] a {{
            min-height: 2.9rem;
            border: 1px solid var(--button) !important;
            border-radius: 7px !important;
            background: var(--button) !important;
            color: var(--button-text) !important;
            font-weight: 620 !important;
            transition: background-color 140ms ease, border-color 140ms ease,
                box-shadow 140ms ease, transform 140ms ease;
        }}
        .stApp button[data-testid^="stBaseButton-"] *,
        .stApp [data-testid="stLinkButton"] a * {{
            color: var(--button-text) !important;
        }}
        .stButton > button:hover:not(:disabled),
        .stDownloadButton > button:hover:not(:disabled),
        button[data-testid^="stBaseButton-"]:hover:not(:disabled),
        [data-testid="stFileUploader"] button:hover:not(:disabled),
        [data-testid="stLinkButton"] a:hover {{
            background: var(--button-hover) !important;
            border-color: var(--button-hover) !important;
            color: var(--button-text) !important;
            transform: translateY(-1px);
        }}
        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible,
        button[data-testid^="stBaseButton-"]:focus-visible,
        [data-testid="stFileUploader"] button:focus-visible,
        [data-testid="stLinkButton"] a:focus-visible {{
            outline: 3px solid var(--focus) !important;
            outline-offset: 3px;
        }}
        .stButton > button:active:not(:disabled),
        .stDownloadButton > button:active:not(:disabled),
        button[data-testid^="stBaseButton-"]:active:not(:disabled),
        [data-testid="stFileUploader"] button:active:not(:disabled) {{
            transform: translateY(1px);
        }}
        .stApp .stButton > button:disabled,
        .stApp .stDownloadButton > button:disabled,
        .stApp button[data-testid^="stBaseButton-"]:disabled,
        .stApp [data-testid="stFileUploader"] button:disabled {{
            background: var(--button-disabled) !important;
            border-color: var(--button-disabled) !important;
            color: var(--button-disabled-text) !important;
            opacity: 1;
            cursor: not-allowed;
            transform: none;
        }}
        .stApp button:disabled *,
        .stApp [data-testid="stFileUploader"] button:disabled * {{
            color: var(--button-disabled-text) !important;
        }}
        [data-testid="stFileUploader"] section {{
            border: 1px dashed var(--border);
            border-radius: 8px;
            background: var(--surface);
            transition: background-color 220ms ease, border-color 180ms ease;
        }}
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] section * {{
            color: var(--text);
        }}
        [data-testid="stFileUploader"] button {{
            background: var(--button) !important;
            border-color: var(--button) !important;
            color: var(--button-text) !important;
        }}
        [data-testid="stFileUploader"] button * {{
            color: var(--button-text) !important;
        }}
        .stApp input[type="checkbox"] {{
            accent-color: var(--accent);
        }}
        .stApp input, .stApp [data-baseweb="select"] > div {{
            color: var(--text);
            background-color: var(--surface);
            border-color: var(--border);
        }}
        .stApp [data-testid="stSelectbox"] input[role="combobox"] {{
            color: var(--text) !important;
            background: var(--surface) !important;
        }}
        .stApp [data-testid="stSelectbox"] button[aria-haspopup="listbox"] {{
            border-color: var(--border) !important;
            background: var(--surface) !important;
            color: var(--text) !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [role="listbox"] {{
            border-color: var(--border) !important;
            background: var(--surface) !important;
            color: var(--text) !important;
        }}
        [role="option"] {{
            color: var(--text) !important;
        }}
        [role="option"]:hover,
        [role="option"][aria-selected="true"],
        [role="option"][data-selected="true"] {{
            background: var(--selected-bg) !important;
            color: var(--selected-text) !important;
        }}
        .stApp [data-testid="stAlert"] {{
            border: 1px solid var(--notice-border);
            background: var(--notice-bg);
            color: var(--text);
        }}
        .stApp [data-testid="stAlert"] p,
        .stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {{
            color: var(--text) !important;
        }}
        .stApp [data-testid="stExpander"] {{
            border-color: var(--border);
            border-radius: 7px;
            background: var(--surface-overlay);
            color: var(--text);
        }}
        .stApp [data-testid="stExpander"] summary,
        .stApp [data-testid="stExpander"] summary *,
        .stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
            color: var(--text) !important;
        }}
        .stApp [data-testid="stMetricLabel"],
        .stApp [data-testid="stMetricDelta"] {{
            color: var(--text-muted) !important;
        }}
        .stApp [data-testid="stMetricValue"] {{
            color: var(--text) !important;
        }}
        .stApp [data-testid="stSpinner"] {{
            color: var(--text);
        }}
        .stApp [data-testid="stTooltipContent"],
        [data-baseweb="tooltip"] {{
            border: 1px solid var(--border);
            background: var(--surface) !important;
            color: var(--text) !important;
        }}
        [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{
            background: var(--accent) !important;
        }}
        [data-testid="stImage"] img {{
            border-radius: 6px;
        }}
        .page-section {{
            margin-top: clamp(3.5rem, 8vw, 7rem);
            margin-bottom: 1.5rem;
        }}
        .section-overline {{
            margin-bottom: .45rem;
            color: var(--accent) !important;
            font-size: .75rem;
            font-weight: 650;
            letter-spacing: .17em;
            text-transform: uppercase;
        }}
        .section-title {{
            margin: 0;
            font-size: clamp(1.7rem, 3vw, 2.5rem);
            font-weight: 520;
            letter-spacing: -.035em;
        }}
        .section-intro {{
            margin-top: .55rem;
            color: var(--text-muted) !important;
            line-height: 1.65;
        }}
        .pexpo-showcase {{
            display: grid;
            grid-template-columns: minmax(0, .78fr) minmax(0, 1.65fr);
            column-gap: clamp(2.5rem, 6vw, 6rem);
            align-items: stretch;
            timeline-scope: --stage-1, --stage-2, --stage-3;
        }}
        .pexpo-showcase__preview {{
            grid-column: 2;
            grid-row: 1;
            position: sticky;
            top: 8vh;
            align-self: start;
            display: flex;
            align-items: center;
            min-height: 84vh;
        }}
        .pexpo-preview-frame {{
            position: relative;
            display: grid;
            place-items: center;
            overflow: hidden;
            width: 100%;
            aspect-ratio: 32 / 17;
            border: 1px solid var(--border);
            border-radius: 7px;
            background:
                radial-gradient(ellipse at 50% 45%, color-mix(in srgb, var(--accent) 13%, transparent), transparent 58%),
                var(--surface-overlay);
            transition: background-color 220ms ease, border-color 180ms ease;
        }}
        .pexpo-preview-frame::after {{
            content: "";
            position: absolute;
            inset: 0;
            pointer-events: none;
            background: linear-gradient(180deg, var(--preview-shade-top), var(--preview-shade-bottom));
        }}
        .pexpo-preview-image {{
            position: absolute;
            inset: 7%;
            width: 86%;
            height: 86%;
            object-fit: contain;
            object-position: center;
            border-radius: 2px;
        }}
        .pexpo-preview-image--base {{
            z-index: 1;
            opacity: 1;
        }}
        .pexpo-preview-image--overlay {{
            z-index: 2;
            opacity: 0;
        }}
        .pexpo-preview-empty {{
            z-index: 1;
            padding: 2rem;
            color: var(--text-muted);
            text-align: center;
            font-size: .9rem;
            line-height: 1.65;
        }}
        .pexpo-preview-meta {{
            position: absolute;
            z-index: 5;
            top: 1rem;
            left: 1rem;
            right: 1rem;
            display: flex;
            justify-content: space-between;
            gap: .8rem;
            padding: .42rem .58rem;
            border: 1px solid var(--border);
            border-radius: 4px;
            background: var(--preview-label-bg);
            color: var(--preview-label);
            font-size: .75rem;
            letter-spacing: .12em;
            text-transform: uppercase;
            text-shadow: var(--preview-shadow);
        }}
        .pexpo-preview-note {{
            position: absolute;
            z-index: 5;
            right: 1rem;
            bottom: 1rem;
            left: 1rem;
            padding: .42rem .58rem;
            border: 1px solid var(--border);
            border-radius: 4px;
            background: var(--preview-label-bg);
            color: var(--preview-note);
            font-size: .75rem;
            line-height: 1.5;
            text-shadow: var(--preview-shadow);
        }}
        .pexpo-showcase__stages {{
            grid-column: 1;
            grid-row: 1;
            min-width: 0;
        }}
        .pexpo-stage {{
            box-sizing: border-box;
            min-height: 112vh;
            display: flex;
            align-items: center;
            padding: 3.5rem 0;
            border-top: 1px solid var(--border);
        }}
        .pexpo-stage:last-child {{
            border-bottom: 1px solid var(--border);
        }}
        .pexpo-stage__copy {{
            max-width: 31rem;
            opacity: 1;
        }}
        .pexpo-stage__label {{
            margin-bottom: 1.1rem;
            color: var(--accent) !important;
            font-size: .75rem;
            font-weight: 650;
            letter-spacing: .15em;
            text-transform: uppercase;
        }}
        .pexpo-stage__title {{
            margin: 0 0 .75rem;
            color: var(--text) !important;
            font-size: clamp(1.45rem, 2.6vw, 2rem);
            font-weight: 520;
            letter-spacing: -.035em;
            line-height: 1.2;
        }}
        .pexpo-stage__description {{
            margin: 0;
            color: var(--text-muted) !important;
            font-size: .98rem;
            line-height: 1.75;
        }}
        .pexpo-stage__note {{
            margin-top: 1rem;
            color: var(--text-muted) !important;
            font-size: .82rem;
            line-height: 1.6;
        }}
        .pexpo-stage__result {{
            display: grid;
            grid-template-columns: 1fr auto;
            gap: .55rem 1rem;
            align-items: baseline;
            margin-top: 1.25rem;
            padding: .8rem 0;
            border-top: 1px solid var(--border);
            border-bottom: 1px solid var(--border);
        }}
        .pexpo-stage__result-label {{
            color: var(--text-muted);
            font-size: .75rem;
            letter-spacing: .1em;
            text-transform: uppercase;
        }}
        .pexpo-stage__result-value {{
            color: var(--text);
            font-size: .92rem;
            font-weight: 600;
            text-align: right;
            text-transform: capitalize;
        }}
        .pexpo-stage__rule {{
            width: 100%;
            height: 1px;
            margin-top: 1.65rem;
            background: var(--border);
        }}
        .pexpo-stage__progress {{
            display: block;
            width: 0;
            height: 1px;
            background: var(--accent);
        }}
        @supports (animation-timeline: view()) {{
            .pexpo-showcase__stages article:nth-child(1) {{
                view-timeline-name: --stage-1;
                view-timeline-axis: block;
            }}
            .pexpo-showcase__stages article:nth-child(2) {{
                view-timeline-name: --stage-2;
                view-timeline-axis: block;
            }}
            .pexpo-showcase__stages article:nth-child(3) {{
                view-timeline-name: --stage-3;
                view-timeline-axis: block;
            }}
            .pexpo-stage:nth-child(1) .pexpo-stage__copy {{
                animation: pexpo-step-focus 1s linear both;
                animation-timeline: --stage-1;
                animation-range: cover 0% cover 100%;
            }}
            .pexpo-stage:nth-child(2) .pexpo-stage__copy {{
                animation: pexpo-step-focus 1s linear both;
                animation-timeline: --stage-2;
                animation-range: cover 0% cover 100%;
            }}
            .pexpo-stage:nth-child(3) .pexpo-stage__copy {{
                animation: pexpo-step-focus 1s linear both;
                animation-timeline: --stage-3;
                animation-range: cover 0% cover 100%;
            }}
            .pexpo-preview-image--overlay {{
                animation: pexpo-overlay-reveal 1s linear both;
                animation-timeline: --stage-3;
                animation-range: cover 0% cover 100%;
            }}
            .pexpo-stage__progress {{
                animation: pexpo-stage-progress 1s linear both;
                animation-timeline: --stage-1;
                animation-range: cover 0% cover 100%;
            }}
            .pexpo-stage:nth-child(2) .pexpo-stage__progress {{
                animation-timeline: --stage-2;
            }}
            .pexpo-stage:nth-child(3) .pexpo-stage__progress {{
                animation-timeline: --stage-3;
            }}
        }}
        @keyframes pexpo-step-focus {{
            0%, 100% {{ opacity: 1; transform: translateY(8px); }}
            25%, 75% {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes pexpo-overlay-reveal {{
            0%, 15%, 100% {{ opacity: 0; clip-path: inset(0 100% 0 0); }}
            55%, 80% {{ opacity: 1; clip-path: inset(0 0 0 0); }}
        }}
        @keyframes pexpo-stage-progress {{
            from {{ width: 0; }}
            to {{ width: 100%; }}
        }}
        @supports not (animation-timeline: view()) {{
            .pexpo-stage__copy {{ opacity: 1; }}
            .pexpo-preview-image--overlay {{ opacity: .38; }}
        }}
        .upload-heading {{
            margin: 0 0 .35rem;
            font-size: clamp(1.45rem, 2.6vw, 2rem);
            font-weight: 520;
            letter-spacing: -.035em;
        }}
        .upload-kicker {{
            color: var(--accent) !important;
            font-size: .75rem;
            font-weight: 650;
            letter-spacing: .15em;
            text-transform: uppercase;
        }}
        .scan-meta {{
            margin: .75rem 0;
            color: var(--text-muted) !important;
            font-size: .79rem;
        }}
        .review-frame {{
            min-height: 20rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: clamp(1.15rem, 2.4vw, 2rem);
            border: 1px solid var(--border);
            background: var(--surface-overlay);
        }}
        .review-frame [data-testid="stImage"] img {{
            max-height: 60vh;
            object-fit: contain;
        }}
        .review-file-meta {{
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            margin: .25rem 0 .75rem;
            padding: .4rem .55rem;
            border: 1px solid var(--border);
            border-radius: 4px;
            background: var(--surface-overlay);
            color: var(--text-muted);
            font-size: .75rem;
            letter-spacing: .08em;
            text-transform: uppercase;
        }}
        .result-context {{
            margin-top: .55rem;
            color: var(--text-muted) !important;
            font-size: .82rem;
            line-height: 1.6;
        }}
        .prediction-result {{
            margin: 1rem 0;
            padding: .85rem 1rem;
            border: 1px solid var(--border);
            border-left: 3px solid var(--accent);
            border-radius: 4px;
            background: var(--surface-overlay);
        }}
        .prediction-result__label {{
            color: var(--text-muted) !important;
            font-size: .75rem;
            letter-spacing: .12em;
            text-transform: uppercase;
        }}
        .prediction-result__value {{
            margin-top: .2rem;
            color: var(--text) !important;
            font-size: 1.35rem;
            font-weight: 620;
            text-transform: capitalize;
        }}
        .attention-heading {{
            margin-top: 2.8rem;
            padding-top: 1.2rem;
            border-top: 1px solid var(--border);
        }}
        .attention-image-label {{
            margin: .5rem 0 .2rem;
            color: var(--text-muted) !important;
            font-size: .75rem;
            text-align: center;
        }}
        .attention-disclaimer {{
            margin: .9rem 0;
            color: var(--text-muted) !important;
            font-size: .8rem;
            line-height: 1.65;
        }}
        .gradcam-explanation {{
            margin-top: 1rem;
            padding: 1rem;
            border: 1px solid var(--border);
            border-radius: 5px;
            background: var(--surface-overlay);
            color: var(--text-muted);
            font-size: .82rem;
            line-height: 1.65;
        }}
        .gradcam-explanation__section + .gradcam-explanation__section {{
            margin-top: .9rem;
            padding-top: .8rem;
            border-top: 1px solid var(--border);
        }}
        .gradcam-explanation__label {{
            margin-bottom: .28rem;
            color: var(--accent);
            font-size: .75rem;
            font-weight: 650;
            letter-spacing: .14em;
            text-transform: uppercase;
        }}
        .gradcam-explanation p {{
            margin: 0;
            color: var(--text-muted);
        }}
        .gradcam-explanation ul {{
            margin: .3rem 0 0;
            padding-left: 1.1rem;
        }}
        .gradcam-explanation li + li {{
            margin-top: .22rem;
        }}
        .model-metrics [data-testid="stMetric"] {{
            padding: .35rem 0;
        }}
        .model-metrics [data-testid="stMetricLabel"] {{
            color: var(--text-muted);
            font-size: .82rem;
        }}
        .page-footer {{
            margin-top: 3rem;
            padding-top: 1.1rem;
            border-top: 1px solid var(--border);
            color: var(--text-muted) !important;
            font-size: .82rem;
            line-height: 1.65;
        }}
        .page-footer__byline {{
            float: right;
            margin-left: 1rem;
            color: var(--text-muted);
            font-size: .75rem;
            letter-spacing: .12em;
            text-transform: uppercase;
        }}
        @media (max-width: 760px) {{
            .block-container {{
                padding: .8rem 1rem 2.5rem;
            }}
            .st-key-pexpo_hero {{
                min-height: 90vh;
                min-height: 90svh;
                background-image:
                    linear-gradient(90deg, var(--hero-overlay-strong), var(--hero-overlay-soft)),
                    linear-gradient(0deg, var(--hero-bottom-strong), var(--hero-bottom-soft));
                background-position: center, center;
            }}
            .stApp::before {{
                background-position: 68% center;
            }}
            .st-key-pexpo_hero_header {{
                top: 1rem;
            }}
            .st-key-pexpo_hero_header .stHorizontalBlock {{
                width: calc(100% - 2rem);
            }}
            .hero-wordmark {{
                font-size: .75rem;
            }}
            .hero-copy {{
                padding: 6rem 1.2rem 0;
            }}
            .stApp h1.hero-title {{
                font-size: clamp(4.5rem, 19vw, 7rem) !important;
            }}
            .stApp p.hero-subtitle {{
                font-size: clamp(1.2rem, 5vw, 1.55rem) !important;
            }}
            .st-key-pexpo_hero_ctas {{
                width: calc(100vw - 2.4rem);
                max-width: 32rem;
                margin-left: 1.2rem;
            }}
            .pexpo-showcase {{
                grid-template-columns: minmax(0, 1fr);
                row-gap: 1.3rem;
            }}
            .pexpo-showcase__preview {{
                grid-column: 1;
                grid-row: 1;
                position: relative;
                top: auto;
                z-index: auto;
            }}
            .pexpo-preview-frame {{
                aspect-ratio: 32 / 17;
            }}
            .pexpo-showcase__stages {{
                grid-column: 1;
                grid-row: 2;
            }}
            .pexpo-stage {{
                min-height: 68vh;
                padding: 2rem 0;
            }}
            .pexpo-stage__copy {{
                max-width: 34rem;
            }}
        }}
        @media (min-width: 761px) {{
            .st-key-pexpo_hero {{
                margin-left: calc(50% - 50vw + 5px);
            }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                scroll-behavior: auto !important;
                transition-duration: .01ms !important;
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
            }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _validated_external_url(value, setting_name):
    if not value:
        return None
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc:
        LOGGER.error("%s must be an absolute HTTPS URL.", setting_name)
        st.error(f"{setting_name} must be an absolute HTTPS URL.")
        return None
    return value


github_url = _validated_external_url(
    PROJECT_GITHUB_URL or "https://github.com/donnohowtocode01/PEXPO",
    "PEXPO_GITHUB_URL",
)
download_url = _validated_external_url(PROJECT_DOWNLOAD_URL, "PEXPO_DOWNLOAD_URL")


@st.cache_data(show_spinner=False)
def _project_source_archive():
    files = [
        path
        for path in PROJECT_ROOT.glob("*.py")
        if path.is_file()
    ]
    files.extend(
        PROJECT_ROOT / relative_path
        for relative_path in (
            "README.md",
            "LICENSE",
            "requirements.txt",
            "models/pexpo_cnn.keras",
            "models/class_indices.json",
            "models/threshold_pexpo_cnn.json",
            "outputs/training_history.json",
            "assets/pexpo-brain-halftone.png",
        )
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            if path.is_file():
                bundle.write(path, path.relative_to(PROJECT_ROOT))
    return archive.getvalue()


github_cta_markup = (
    f"""
    <a class="pexpo-github-cta"
       href="{html.escape(github_url, quote=True)}"
       target="_blank" rel="noopener noreferrer">
        <span class="pexpo-github-icon" aria-hidden="true"></span>
        <span>Star on GitHub</span>
    </a>
    """
    if github_url
    else f"""
    <button class="pexpo-github-cta" type="button" disabled
            title="Set PEXPO_GITHUB_URL to the project's repository URL.">
        <span class="pexpo-github-icon" aria-hidden="true"></span>
        <span>Star on GitHub</span>
    </button>
    """
)

with st.container(key="pexpo_hero"):
    with st.container(key="pexpo_hero_header"):
        wordmark_column, theme_column = st.columns(
            [6, 1],
            vertical_alignment="center",
        )
        with wordmark_column:
            st.markdown('<div class="hero-wordmark">PEXPO</div>', unsafe_allow_html=True)
        with theme_column:
            st.toggle("Dark mode", key="pexpo_dark_mode")

    st.markdown(
        """
        <div class="hero-copy">
            <p class="hero-kicker">Brain MRI classification</p>
            <h1 class="hero-title">PEXPO</h1>
            <p class="hero-subtitle">
                An educational brain MRI classification experience, with model
                attention visualised using Grad-CAM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="pexpo_hero_ctas"):
        github_column, download_column = st.columns(2, gap="small")
        with github_column:
            st.html(github_cta_markup)
        with download_column:
            if download_url:
                st.link_button(
                    "Download",
                    download_url,
                    icon=":material/download:",
                    use_container_width=True,
                )
            else:
                st.download_button(
                    "Download",
                    data=_project_source_archive(),
                    file_name="pexpo-source.zip",
                    mime="application/zip",
                    icon=":material/download:",
                    use_container_width=True,
                    help="Downloads the project source and the active baseline model.",
                )

if not CLASS_PATH.is_file():
    st.error("Class mapping is missing. Train a model before using PEXPO.")
    st.stop()

available_models = {}
if CNN_MODEL_PATH.is_file():
    available_models["Baseline CNN (single active model)"] = CNN_MODEL_PATH
if TRANSFER_MODEL_PATH.is_file():
    available_models["MobileNetV2 (Transfer Learning)"] = TRANSFER_MODEL_PATH

if not available_models:
    st.error("No trained models were found. Train a model before using PEXPO.")
    st.stop()

try:
    class_names = load_class_names()
except (OSError, ValueError, TypeError):
    LOGGER.exception("Could not load the PEXPO class mapping.")
    st.error("Could not load the class mapping. Check the trained model files.")
    st.stop()

if len(class_names) != 2:
    st.error("PEXPO requires a model trained with exactly two classes.")
    st.stop()


@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


def _image_count(folder):
    if not folder.is_dir():
        return 0
    return sum(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        for path in folder.rglob("*")
    )


def _saved_test_metrics(model_path):
    errors_path = OUTPUT_DIR / f"errors_{model_path.stem}.csv"
    class_counts = {
        name: _image_count(TEST_DIR / name)
        for name in class_names
    }
    total = sum(class_counts.values())
    if total == 0 or not errors_path.is_file():
        return None

    try:
        with errors_path.open(encoding="utf-8", newline="") as error_file:
            errors = list(csv.DictReader(error_file))
    except (OSError, csv.Error):
        LOGGER.exception("Could not read the saved PEXPO evaluation report.")
        return None

    if any(
        row.get("actual") not in class_counts
        or row.get("predicted") not in class_counts
        for row in errors
    ):
        LOGGER.error("Saved PEXPO evaluation report contains invalid class labels.")
        return None

    false_negatives = sum(
        row["actual"] == "yes" and row["predicted"] == "no"
        for row in errors
    )
    false_positives = sum(
        row["actual"] == "no" and row["predicted"] == "yes"
        for row in errors
    )
    true_positives = class_counts.get("yes", 0) - false_negatives
    if len(errors) > total or true_positives < 0 or false_positives > class_counts.get("no", 0):
        LOGGER.error("Saved PEXPO evaluation report does not match the test image counts.")
        return None

    predicted_positive = true_positives + false_positives
    return {
        "accuracy": (total - len(errors)) / total,
        "precision": true_positives / predicted_positive if predicted_positive else None,
        "recall": (
            true_positives / class_counts["yes"]
            if class_counts.get("yes", 0)
            else None
        ),
        "count": total,
        "source": "Saved test evaluation",
    }


def _saved_validation_metrics():
    history_path = OUTPUT_DIR / "training_history.json"
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
        validation_losses = history.get("val_loss", [])
        if not validation_losses:
            return None
        best_epoch = int(np.argmin(validation_losses))
        accuracy = history.get("val_accuracy", [])
        recall = history.get("val_recall", [])
        return {
            "accuracy": accuracy[best_epoch] if best_epoch < len(accuracy) else None,
            "precision": None,
            "recall": recall[best_epoch] if best_epoch < len(recall) else None,
            "source": "Validation set at the lowest validation-loss epoch",
        }
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return None


def _sample_path(label):
    candidates = (
        TRAIN_DIR / label / ("Y1.jpg" if label == "yes" else "1 no.jpeg"),
        DATA_DIR / "raw" / label / ("Y1.jpg" if label == "yes" else "1 no.jpeg"),
    )
    return next((path for path in candidates if path.is_file()), None)


def _select_sample(path):
    st.session_state.pop("pexpo_uploaded_file", None)
    st.session_state["pexpo_sample_path"] = path
    st.session_state.pop("pexpo_prediction", None)


def _clear_active_scan():
    for key in ("pexpo_uploaded_file", "pexpo_sample_path", "pexpo_prediction"):
        st.session_state.pop(key, None)


def _active_scan(model_path):
    uploaded_file = st.session_state.get("pexpo_uploaded_file")
    sample_value = st.session_state.get("pexpo_sample_path")
    sample = Path(sample_value) if sample_value else None
    if uploaded_file is None and (sample is None or not sample.is_file()):
        return None, None, None, None, None, None

    try:
        image_bytes = (
            uploaded_file.getvalue()
            if uploaded_file is not None
            else sample.read_bytes()
        )
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, ValueError):
        LOGGER.exception("Could not open the active PEXPO image.")
        return (
            None,
            None,
            None,
            "Could not open this image. Upload a valid JPG or PNG.",
            None,
            None,
        )

    filename = uploaded_file.name if uploaded_file is not None else sample.name
    file_key = (
        hashlib.sha256(image_bytes).hexdigest(),
        str(model_path.resolve()),
    )
    return image, filename, file_key, None, len(image_bytes), image_bytes


def _scan_animation_html(image, filename):
    image_uri = _data_uri(image)
    safe_filename = html.escape(filename or "active MRI", quote=True)
    image_ratio = image.width / image.height
    markup = f"""<style>
        .scan-shell, .scan-shell * {{ box-sizing: border-box; }}
        .scan-shell {{
          --border: {palette["border"]};
          --surface-overlay: {palette["surface-overlay"]};
          --text: {palette["text"]};
          --text-muted: {palette["text-muted"]};
          --accent: {palette["accent"]};
          --page-bg: {palette["page_bg"]};
          --scan-grid: {palette["scan-grid"]};
          --scan-line: {palette["scan-line"]};
          display: block;
          width: 100%;
          padding: 14px;
          border: 1px solid var(--border);
          background: var(--surface-overlay);
          color: var(--text);
          font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          transition: background-color 220ms ease, color 180ms ease, border-color 180ms ease;
        }}
        .scan-topline, .scan-bottomline {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          color: var(--text-muted);
          font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
          font-size: 12px;
          letter-spacing: .13em;
          text-transform: uppercase;
        }}
        .scan-topline {{ margin-bottom: 12px; }}
        .scan-status {{
          display: inline-flex;
          align-items: center;
          gap: 8px;
          color: var(--text);
        }}
        .scan-dot {{
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: var(--accent);
          box-shadow: 0 0 9px color-mix(in srgb, var(--accent) 78%, transparent);
          animation: scan-pulse 1.1s ease-in-out infinite alternate;
        }}
        .scan-image-wrap {{
          position: relative;
          overflow: hidden;
          width: min(100%, calc(520px * {image_ratio:.6f}));
          aspect-ratio: {image.width} / {image.height};
          margin: 0 auto;
          background: var(--page-bg);
        }}
        .scan-image-wrap img {{
          position: absolute;
          inset: 0;
          display: block;
          width: 100%;
          height: 100%;
          object-fit: contain;
        }}
        .scan-grid {{
          position: absolute;
          inset: 0;
          pointer-events: none;
          opacity: .14;
          background-image:
            linear-gradient(var(--scan-grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--scan-grid) 1px, transparent 1px),
            repeating-linear-gradient(0deg, transparent 0 7px, color-mix(in srgb, var(--text) 5%, transparent) 8px);
          background-size: 48px 48px, 48px 48px, 100% 8px;
          mix-blend-mode: screen;
        }}
        .scan-line {{
          position: absolute;
          z-index: 2;
          top: 0;
          left: 0;
          width: 100%;
          height: 1px;
          background: var(--scan-line);
          box-shadow: 0 0 6px 1px color-mix(in srgb, var(--accent) 42%, transparent);
          animation: scan-sweep 1.8s cubic-bezier(.45, 0, .55, 1) infinite alternate;
        }}
        .scan-line::after {{
          position: absolute;
          top: 50%;
          right: 0;
          left: 0;
          height: 44px;
          content: "";
          transform: translateY(-50%);
          background: linear-gradient(
            to bottom,
            transparent,
            color-mix(in srgb, var(--accent) 8%, transparent) 42%,
            color-mix(in srgb, var(--accent) 15%, transparent) 50%,
            color-mix(in srgb, var(--accent) 8%, transparent) 58%,
            transparent
          );
        }}
        .scan-bottomline {{ margin-top: 11px; }}
        .scan-file {{
          overflow: hidden;
          max-width: 100%;
          text-overflow: ellipsis;
          white-space: nowrap;
        }}
        @keyframes scan-sweep {{
          from {{ top: 0; }}
          to {{ top: calc(100% - 1px); }}
        }}
        @keyframes scan-pulse {{
          from {{ opacity: .45; }}
          to {{ opacity: 1; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
          .scan-line, .scan-dot {{ animation: none; }}
          .scan-line {{ top: 50%; }}
        }}
      </style>
      <div class="scan-shell" role="status" aria-live="polite">
        <div class="scan-topline">
        <span class="scan-status"><i class="scan-dot"></i>Analysing MRI</span>
          <span>PEXPO / MRI</span>
        </div>
        <div class="scan-image-wrap">
          <img src="{image_uri}" alt="Scanning uploaded MRI: {safe_filename}">
          <div class="scan-grid"></div>
          <div class="scan-line"></div>
        </div>
        <div class="scan-bottomline">
          <span class="scan-file">{safe_filename}</span>
        </div>
      </div>
    """
    return markup


def _render_showcase(
    active_image,
    active_filename,
    active_prediction,
    selected_model,
):
    active_visualization = (
        active_prediction["visualization"] if active_prediction else None
    )
    if active_image is None:
        base_image_markup = """
            <div class="pexpo-preview-empty">
                Upload an MRI scan below to follow it through each stage.
                No sample prediction or attention map is shown by default.
            </div>
        """
        active_name = "No MRI loaded"
        note = "The active scan, prediction, and attention map stay linked."
    else:
        base_image_markup = (
            '<img class="pexpo-preview-image pexpo-preview-image--base" '
            f'src="{_data_uri(active_image)}" alt="Uploaded image preview">'
        )
        active_name = active_filename or "Active upload"
        note = "The active image remains linked to its prediction and model attention."

    overlay_markup = ""
    if active_visualization is not None:
        overlay_image = Image.fromarray(active_visualization.overlay)
        overlay_markup = (
            '<img class="pexpo-preview-image pexpo-preview-image--overlay" '
            f'src="{_data_uri(overlay_image)}" alt="Original MRI with generated Grad-CAM overlay">'
        )
        stage_note = (
            '<p class="pexpo-stage__note">This is model attention, not a '
            "clinically confirmed tumour boundary.</p>"
        )
    else:
        if active_image is None:
            stage_note = (
                '<p class="pexpo-stage__note">Load and analyse a scan below '
                "to generate its Grad-CAM visualisation.</p>"
            )
        else:
            stage_note = (
                '<p class="pexpo-stage__note">Analyse this scan below to '
                "generate its actual Grad-CAM visualisation.</p>"
            )

    if active_prediction is None:
        prediction_markup = (
            '<p class="pexpo-stage__note">The classification and raw model '
            "score appear here after analysis.</p>"
        )
    else:
        score_class = html.escape(str(class_names[1]))
        predicted_class = html.escape(active_prediction["class_name"])
        model_name = html.escape(selected_model)
        prediction_markup = f"""
            <div class="pexpo-stage__result" aria-label="Active model result">
                <span class="pexpo-stage__result-label">Predicted class</span>
                <strong class="pexpo-stage__result-value">{predicted_class}</strong>
                <span class="pexpo-stage__result-label">Selected model</span>
                <strong class="pexpo-stage__result-value">{model_name}</strong>
                <span class="pexpo-stage__result-label">
                    Raw score · {score_class}, not calibrated
                </span>
                <strong class="pexpo-stage__result-value">
                    {active_prediction["score"]:.3f}
                </strong>
                <span class="pexpo-stage__result-label">Classification threshold</span>
                <strong class="pexpo-stage__result-value">
                    {active_prediction["threshold"]:.3f}
                </strong>
            </div>
        """

    markup = f"""
        <div class="pexpo-showcase">
            <div class="pexpo-showcase__preview">
                <div class="pexpo-preview-frame">
                    <div class="pexpo-preview-meta">
                        <span>PEXPO / ACTIVE SCAN</span>
                        <span>{html.escape(active_name)}</span>
                    </div>
                    {base_image_markup}
                    {overlay_markup}
                    <div class="pexpo-preview-note">{html.escape(note)}</div>
                </div>
            </div>
            <div class="pexpo-showcase__stages">
                <article class="pexpo-stage" id="pexpo-stage-1">
                    <div class="pexpo-stage__copy">
                        <div class="pexpo-stage__label">01 / IMAGE INPUT</div>
                        <h3 class="pexpo-stage__title">
                            {"The active scan" if active_image is not None else "The active image preview"}
                        </h3>
                        <p class="pexpo-stage__description">
                            {html.escape(note)}
                        </p>
                        <div class="pexpo-stage__rule">
                            <span class="pexpo-stage__progress"></span>
                        </div>
                    </div>
                </article>
                <article class="pexpo-stage" id="pexpo-stage-2">
                    <div class="pexpo-stage__copy">
                        <div class="pexpo-stage__label">02 / MODEL PREDICTION</div>
                        <h3 class="pexpo-stage__title">Prediction and raw model score</h3>
                        <p class="pexpo-stage__description">
                            The result, score, selected model and threshold belong to this scan.
                        </p>
                        {prediction_markup}
                        <div class="pexpo-stage__rule">
                            <span class="pexpo-stage__progress"></span>
                        </div>
                    </div>
                </article>
                <article class="pexpo-stage" id="pexpo-stage-3">
                    <div class="pexpo-stage__copy">
                        <div class="pexpo-stage__label">03 / MODEL ATTENTION</div>
                        <h3 class="pexpo-stage__title">Grad-CAM visualisation</h3>
                        <p class="pexpo-stage__description">
                            Grad-CAM visualisation highlights image regions that
                            contributed to the model's prediction.
                        </p>
                        {stage_note}
                        <div class="pexpo-stage__rule">
                            <span class="pexpo-stage__progress"></span>
                        </div>
                    </div>
                </article>
            </div>
        </div>
    """
    st.html(markup)


model_options = list(available_models)
selected_model = st.session_state.get("pexpo_model_select", model_options[0])
if selected_model not in available_models:
    selected_model = model_options[0]
preview_model_path = available_models[selected_model]
(
    image,
    active_filename,
    file_key,
    image_error,
    image_size_bytes,
    _,
) = _active_scan(preview_model_path)
prediction = st.session_state.get("pexpo_prediction")
if prediction and prediction["file_key"] != file_key:
    st.session_state.pop("pexpo_prediction", None)
    prediction = None
current_visualization = (
    prediction["visualization"]
    if image is not None and prediction and prediction["file_key"] == file_key
    else None
)
active_prediction = (
    prediction
    if image is not None and prediction and prediction["file_key"] == file_key
    else None
)

with st.container():
    st.markdown(
        """
        <div class="page-section">
            <div class="section-overline">MRI input / 01</div>
            <h2 class="section-title">Start with a scan.</h2>
            <p class="section-intro">
                Upload a brain MRI, review the image, then analyse it with the selected model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    upload_column, preview_column = st.columns(
        [0.86, 1.14],
        gap="large",
        vertical_alignment="top",
    )
    with upload_column:
        selected_model = st.selectbox(
            "Active model",
            model_options,
            key="pexpo_model_select",
        )
        model_path = available_models[selected_model]
        sample_columns = st.columns(2, gap="small")
        for column, label in zip(sample_columns, ("yes", "no")):
            sample = _sample_path(label)
            with column:
                if sample is not None:
                    st.button(
                        f"Load {label.upper()} sample",
                        key=f"pexpo_sample_{label}",
                        use_container_width=True,
                        on_click=_select_sample,
                        args=(str(sample),),
                    )
                else:
                    st.button(
                        f"{label.upper()} sample unavailable",
                        key=f"pexpo_sample_missing_{label}",
                        disabled=True,
                        use_container_width=True,
                        help="No matching project sample image is available.",
                    )

        uploaded_file = st.file_uploader(
            "Drop an MRI image here or browse files",
            type=["jpg", "jpeg", "png"],
            key="pexpo_uploaded_file",
            help="Accepted formats: JPG, JPEG and PNG.",
        )
        st.caption("Accepted formats: JPG, JPEG, PNG.")
        st.caption(
            "Automated MRI-vs-non-MRI verification is currently unavailable; "
            "only brain MRI scans should be analysed."
        )
        if image_error:
            st.error(image_error)
        st.button(
            "Replace / clear active MRI",
            key="pexpo_clear_scan",
            on_click=_clear_active_scan,
            disabled=image is None,
            use_container_width=True,
        )

    scan_slot = st.empty()
    with preview_column:
        if image is not None:
            size_label = (
                f"{image_size_bytes / 1024:.1f} KB"
                if image_size_bytes < 1024 * 1024
                else f"{image_size_bytes / (1024 * 1024):.2f} MB"
            )
            st.markdown(
                f"""
                <div class="review-file-meta">
                    <span>Active MRI / {html.escape(active_filename)}</span>
                    <span>{image.width} × {image.height} px · {size_label}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            scan_slot.image(image, caption="Original uploaded MRI", width="stretch")
        else:
            st.markdown(
                '<div class="review-frame"><span class="upload-kicker">MRI preview</span>'
                '<p class="section-intro">The uploaded image will appear here.</p></div>',
                unsafe_allow_html=True,
            )

        warnings = []
        if image is not None and min(image.size) < 64:
            warnings.append("This image is very small.")
        if image is not None:
            pixels = np.asarray(image, dtype="float32")
            if pixels.std() < 5:
                warnings.append("This image has very little visual variation.")
            channel_difference = np.mean(
                [
                    np.abs(pixels[..., 0] - pixels[..., 1]).mean(),
                    np.abs(pixels[..., 1] - pixels[..., 2]).mean(),
                    np.abs(pixels[..., 0] - pixels[..., 2]).mean(),
                ]
            )
            if channel_difference > 20:
                warnings.append(
                    "This image is strongly coloured and may not be a typical MRI."
                )
        for warning in warnings:
            st.warning(warning)

    st.markdown(
        """
        <div class="page-section">
            <div class="upload-kicker">Model analysis / 02</div>
            <h2 class="upload-heading">Analyse the active scan</h2>
            <p class="section-intro">
                Prediction and model attention remain linked to this uploaded image.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    analyse_col, status_col = st.columns([1, 3], vertical_alignment="center")
    with analyse_col:
        analyse_clicked = st.button(
            "Analyse MRI",
            type="primary",
            use_container_width=True,
            disabled=image is None,
            key="pexpo_analyse",
        )
    with status_col:
        if image is None:
            st.caption("Load an MRI image to enable analysis.")

    if analyse_clicked and image is not None and file_key is not None:
        st.session_state.pop("pexpo_prediction", None)
        scan_markup = _scan_animation_html(image, active_filename)
        with scan_slot.container():
            st.html(scan_markup)
        try:
            with st.spinner("Loading model..."):
                model = load_model(str(model_path))
                threshold = load_threshold(model_path)
            with st.spinner("Analyzing scan..."):
                image_array = prepare_image(image)
                score = float(model.predict(image_array, verbose=0)[0][0])
        except Exception:
            LOGGER.exception("PEXPO could not complete the image prediction.")
            scan_slot.image(image, caption="Original uploaded MRI", width="stretch")
            st.error("Could not complete the prediction. Please try again.")
        else:
            predicted_index = 1 if score >= threshold else 0
            with scan_slot.container():
                st.image(
                    image,
                    caption="Prediction complete · preparing model attention",
                    width="stretch",
                )
                st.markdown(
                    f"""
                    <div class="prediction-result">
                        <div class="prediction-result__label">Predicted dataset class</div>
                        <div class="prediction-result__value">
                            {html.escape(class_names[predicted_index])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Raw score for '{class_names[1]}' (not calibrated): "
                    f"{score:.3f} · Active threshold: {threshold:.3f}"
                )
            result = {
                "file_key": file_key,
                "class_name": class_names[predicted_index],
                "score": score,
                "threshold": threshold,
                "visualization": None,
            }
            try:
                with st.spinner("Generating model attention visualization..."):
                    result["visualization"] = generate_gradcam(
                        model,
                        image_array,
                        image,
                        predicted_index,
                    )
            except Exception:
                LOGGER.exception(
                    "PEXPO could not generate a Grad-CAM visualization."
                )
            st.session_state["pexpo_prediction"] = result
            st.rerun()

    prediction = st.session_state.get("pexpo_prediction")
    if image is not None and prediction and prediction["file_key"] == file_key:
        st.markdown(
            f"""
            <div class="prediction-result">
                <div class="prediction-result__label">Predicted dataset class</div>
                <div class="prediction-result__value">
                    {html.escape(prediction["class_name"])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Raw score for '{class_names[1]}' (not calibrated): "
            f"{prediction['score']:.3f} · Active threshold: "
            f"{prediction['threshold']:.3f} · {selected_model}"
        )
        if prediction["visualization"] is None:
            st.info(
                "The prediction is available, but a model attention visualization "
                "could not be generated for this image."
            )

    current_visualization = (
        prediction["visualization"]
        if image is not None
        and prediction
        and prediction["file_key"] == file_key
        else None
    )

    if image is None:
        st.caption("The prediction and Grad-CAM showcase appears near the bottom.")
    elif current_visualization is None:
        st.caption("Run the analysis to generate the prediction and model attention.")
    else:
        st.caption("Grad-CAM has been generated from this active image and model.")

st.markdown(
    """
    <div class="page-section">
        <div class="section-overline">Model details</div>
    </div>
    """,
    unsafe_allow_html=True,
)
with st.expander("Metrics / model card", expanded=False):
    st.markdown(f"**Active model:** {html.escape(selected_model)}")
    st.markdown(
        "**Dataset source:** [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) "
        "· folder classes `no` and `yes`."
    )
    train_count = _image_count(TRAIN_DIR)
    validation_count = _image_count(VAL_DIR)
    if train_count or validation_count:
        st.write(
            f"**Training / validation split:** 70% / 15% configured; "
            f"{train_count} training and {validation_count} validation images present."
        )
    else:
        st.write("**Training / validation split:** 70% / 15% configured; image counts unavailable.")

    saved_test = _saved_test_metrics(model_path)
    saved_validation = _saved_validation_metrics()
    metrics = saved_test or saved_validation or {}
    metric_source = metrics.get("source", "No saved evaluation metrics available")
    st.caption(metric_source)
    metric_columns = st.columns(3)
    for column, metric_name in zip(
        metric_columns,
        ("accuracy", "precision", "recall"),
    ):
        value = metrics.get(metric_name)
        label = metric_name.capitalize()
        with column:
            st.metric(
                label,
                f"{value:.1%}" if value is not None else "Not tracked",
            )
    if saved_test:
        st.caption(f"Saved test evaluation covers {saved_test['count']} images.")
    elif saved_validation:
        st.caption(
            "Precision was not tracked in the saved training history; "
            "validation metrics are from the epoch with the lowest validation loss."
        )
    else:
        st.caption(
            "No saved evaluation data is available for this model. "
            "Run evaluate.py to create a test-set report."
        )

    matrix_path = OUTPUT_DIR / f"confusion_matrix_{model_path.stem}.png"
    if matrix_path.is_file():
        st.image(str(matrix_path), caption="Saved test-set confusion matrix", width=360)
    else:
        st.caption(
            "Confusion matrix unavailable. Run evaluate.py to generate the "
            "active model's test-set matrix."
        )

    try:
        active_threshold = load_threshold(model_path)
    except (OSError, ValueError, TypeError):
        LOGGER.exception("Could not read the active model's threshold.")
        st.caption("Threshold unavailable: check the active model's threshold metadata.")
    else:
        st.caption(
            f"Threshold: {active_threshold:.3f}, selected on validation data. "
            f"Scores at or above it map to '{class_names[1]}'."
        )

st.markdown(
    """
    <div class="page-section" id="pexpo-analysis-showcase">
        <div class="section-overline">Model results / 03</div>
        <h2 class="section-title">From image to model attention.</h2>
        <p class="section-intro">
            Scroll through the active scan, its prediction, and the Grad-CAM
            visualisation generated for that same image.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
_render_showcase(
    image,
    active_filename,
    active_prediction,
    selected_model,
)

with st.expander(
    "MODEL ATTENTION — GRAD-CAM",
    expanded=current_visualization is not None
    or (image is not None and active_prediction is not None),
):
    if current_visualization is not None:
        original_column, heatmap_column, overlay_column = st.columns(3, gap="medium")
        with original_column:
            st.markdown(
                '<div class="attention-image-label">Original MRI</div>',
                unsafe_allow_html=True,
            )
            st.image(image, width="stretch")
        with heatmap_column:
            st.markdown(
                '<div class="attention-image-label">Grad-CAM heatmap</div>',
                unsafe_allow_html=True,
            )
            st.image(current_visualization.colored_heatmap, width="stretch")
            model_name = html.escape(selected_model)
            predicted_class = html.escape(active_prediction["class_name"])
            positive_class = html.escape(str(class_names[1]))
            st.markdown(
                f"""
                <div class="gradcam-explanation">
                    <section class="gradcam-explanation__section">
                        <div class="gradcam-explanation__label">What you're seeing</div>
                        <p>
                            Grad-CAM highlights image regions that contributed to
                            the model's classification decision.
                        </p>
                    </section>
                    <section class="gradcam-explanation__section">
                        <div class="gradcam-explanation__label">How to interpret it</div>
                        <ul>
                            <li>Warmer or brighter areas indicate greater relative attention in this visualisation.</li>
                            <li>The heatmap is model attention, not a verified tumour boundary.</li>
                            <li>A highlighted region does not independently prove a tumour is present.</li>
                            <li>Interpret the heatmap alongside the original MRI.</li>
                        </ul>
                    </section>
                    <section class="gradcam-explanation__section">
                        <div class="gradcam-explanation__label">Model interpretation</div>
                        <p>
                            {model_name} assigned the dataset class
                            <strong>{predicted_class}</strong>. Its raw score for
                            <strong>{positive_class}</strong> was
                            <strong>{active_prediction["score"]:.3f}</strong>,
                            compared with a threshold of
                            <strong>{active_prediction["threshold"]:.3f}</strong>.
                            This reflects learned visual patterns; the score is
                            not calibrated and does not verify a tumour.
                        </p>
                    </section>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with overlay_column:
            st.markdown(
                '<div class="attention-image-label">Attention overlay</div>',
                unsafe_allow_html=True,
            )
            st.image(current_visualization.overlay, width="stretch")
        st.image(
            make_attention_legend(),
            caption="Relative model-attention scale",
            width="stretch",
        )
        st.caption(
            "Warmer colours indicate stronger relative influence on the model's "
            "prediction. This is model attention, not a tumour boundary or "
            "clinical finding."
        )
    elif active_prediction is not None:
        st.info(
            "The prediction is available, but this model did not produce a valid "
            "Grad-CAM map for the active image. No placeholder heatmap is shown."
        )
    elif image is not None:
        st.caption("Run the analysis to generate Grad-CAM for this active MRI.")
    else:
        st.caption("Upload and analyse an MRI to generate its Grad-CAM visualisation.")

st.markdown(
    """
    <div class="page-footer">
        <span class="page-footer__byline">by Aditya</span>
        Educational demonstration only. Not clinically validated; never use for
        diagnosis or treatment. Grad-CAM shows model attention, not a confirmed
        tumour location.
    </div>
    """,
    unsafe_allow_html=True,
)
