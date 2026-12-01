import base64
import hashlib
import mimetypes
import textwrap
import difflib
import html
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from future_race_predictor import (
    FEATURE_COLUMNS,
    TARGET_SEASON_ROSTER,
    build_future_feature_frame,
    fill_remaining_by_history,
    get_current_driver_roster,
    get_race_catalog,
    get_roster_as_of,
    predict_event,
    validate_warehouse,
)
from future_race_predictor import normalize_event_name
import for1sight_v3 as V3

st.set_page_config(
    page_title="Prediction Analysis | For1Sight",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
try:
    from for1sight_shared import apply_sidebar_width
    apply_sidebar_width()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE_PATH = ROOT / "for1sight_warehouse" / "prediction_training_v2_8_prerace.parquet"
# V3 finishing-position models (built by build_prediction_training_v3.py + train_v3_models.py)
MODEL_DIR = ROOT / "models" / "v3"
MODEL_FILES = dict(V3.MODEL_FILES)
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata_v3.json"
PREDICTION_YEAR = 2027
HISTORICAL_START_YEAR = 2024
HISTORICAL_END_YEAR = 2026

# ---------------------------------------------------------------------------
# Hybrid F1 analytics styling: motorsport red + restrained analytics blue.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --f1-red: #e10600;
        --f1-blue: #55b8f2;
        --panel: #11151d;
        --panel-2: #171d28;
        --line: rgba(148,163,184,.20);
        --muted: #9aa8ba;
    }
    .block-container {padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px;}
    [data-testid="stAppViewContainer"] {
        background:
          radial-gradient(ellipse at 8% 0%, rgba(225,6,0,.12), transparent 32%),
          radial-gradient(ellipse at 95% 12%, rgba(40,130,190,.10), transparent 30%);
    }
    .hero {
        padding: 1.35rem 1.55rem;
        border: 1px solid rgba(225,6,0,.38);
        border-left: 5px solid var(--f1-red);
        border-radius: 16px;
        background: linear-gradient(115deg, rgba(225,6,0,.13), rgba(20,29,43,.94) 48%, rgba(33,78,111,.20));
        margin-bottom: 1.15rem;
    }
    .hero-kicker {font-size:.72rem; letter-spacing:.16em; color:#ff7772; font-weight:800;}
    .hero-title {font-size:2.05rem; line-height:1.15; font-weight:850; margin:.28rem 0 .35rem;}
    .hero-sub {color:#b7c3d2; font-size:.94rem;}
    .section-head {
        display:flex; align-items:center; gap:.65rem;
        margin:1.4rem 0 .8rem; font-size:1.22rem; font-weight:800;
    }
    .section-num {
        display:inline-flex; align-items:center; justify-content:center;
        width:2rem; height:2rem; border-radius:8px;
        background:rgba(225,6,0,.16); border:1px solid rgba(225,6,0,.45);
        color:#ff6a65; font-size:.9rem;
    }
    .section-note {color:var(--muted); font-size:.84rem; margin-top:-.35rem; margin-bottom:.8rem;}
    .metric-card {
        background:linear-gradient(145deg, rgba(25,34,48,.98), rgba(15,20,29,.98));
        border:1px solid var(--line); border-radius:13px; padding:1rem 1.05rem;
        min-height:112px;
    }
    .metric-label {font-size:.74rem; color:#9eacbd; text-transform:uppercase; letter-spacing:.08em; font-weight:750;}
    .metric-value {font-size:1.65rem; font-weight:850; color:#f4f7fb; margin-top:.25rem;}
    .metric-foot {font-size:.76rem; color:#91a0b2; margin-top:.15rem;}
    .pill {
        display:inline-block; padding:.22rem .58rem; border-radius:999px;
        border:1px solid rgba(85,184,242,.35); background:rgba(85,184,242,.10);
        color:#9bd8ff; font-size:.72rem; font-weight:750; letter-spacing:.04em;
    }
    .subtle-card {
        background:rgba(18,24,34,.78); border:1px solid var(--line);
        border-radius:13px; padding:1rem 1.1rem;
    }
    div[data-testid="stForm"] {
        background:rgba(17,22,31,.76); border:1px solid var(--line);
        padding:1rem; border-radius:14px;
    }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
        background:linear-gradient(90deg,#e10600,#b90000); border:0; font-weight:800;
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
        background:linear-gradient(90deg,#ff241d,#d20a04); border:0;
    }
    [data-testid="stMetric"] {
        background:rgba(17,22,31,.72); border:1px solid var(--line);
        padding:.75rem .9rem; border-radius:12px;
    }
    [data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:10px; overflow:hidden;}
    .footnote {font-size:.76rem; color:#9aa8ba;}
    
    .for1sight-driver-card {
        --team-accent: #55b8f2;
        height: 100%;
        min-width: 0;
        overflow: hidden;
        border: 1px solid rgba(148,163,184,.22);
        border-top: 3px solid var(--team-accent);
        border-radius: 12px;
        background: linear-gradient(155deg, rgba(20,27,38,.98), rgba(7,10,15,.98));
        box-shadow: 0 5px 16px rgba(0,0,0,.18);
        transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
    }
    .for1sight-driver-card:hover {
        transform: translateY(-3px);
        border-color: var(--team-accent);
        box-shadow: 0 9px 22px rgba(0,0,0,.30);
    }
    .for1sight-driver-photo {
        position: relative;
        height: 148px;
        width: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
        background: linear-gradient(145deg,#182333,#0c1119);
    }
    .driver-portrait {
        display: block;
        width: 100%;
        height: 148px;
        object-fit: contain;
        object-position: center bottom;
    }
    .driver-portrait-placeholder {
        width: 100%;
        height: 148px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #55b8f2;
        font-size: 2rem;
    }
    .for1sight-driver-number {
        position: absolute;
        top: 8px;
        right: 8px;
        padding: 4px 9px;
        border-radius: 7px;
        color: #fff;
        background: var(--team-accent);
        font-size: .78rem;
        font-weight: 850;
        line-height: 1.2;
        box-shadow: 0 2px 8px rgba(0,0,0,.25);
    }
    .for1sight-driver-details {
        padding: 9px 10px 10px;
        border-left: 3px solid var(--team-accent);
    }
    .for1sight-driver-name {
        overflow: hidden;
        white-space: nowrap;
        text-overflow: ellipsis;
        color: #f8fafc;
        font-size: .91rem;
        font-weight: 750;
        line-height: 1.25;
        margin-bottom: 8px;
    }
    .for1sight-driver-team-row {
        display: flex;
        align-items: center;
        gap: 9px;
        min-height: 34px;
    }
    .for1sight-driver-logo-wrap {
        width: 68px;
        height: 34px;
        flex: 0 0 68px;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        overflow: hidden;
    }
    .driver-team-logo {
        display: block;
        max-width: 68px;
        max-height: 32px;
        width: auto;
        height: auto;
        object-fit: contain;
    }
    .driver-team-logo-fallback {
        color: var(--team-accent);
        font-size: .8rem;
        font-weight: 900;
        letter-spacing: .08em;
    }
    .for1sight-driver-team-name {
        min-width: 0;
        overflow: hidden;
        white-space: nowrap;
        text-overflow: ellipsis;
        color: #9fb0c4;
        font-size: .74rem;
        line-height: 1.2;
    }

    .prediction-podium-card {
        position: relative;
        display: flex;
        align-items: center;
        gap: 14px;
        width: 100%;
        min-width: 0;
        min-height: 132px;
        padding: 12px 14px;
        overflow: hidden;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,.22);
        box-shadow: 0 8px 22px rgba(0,0,0,.22);
        margin-bottom: 10px;
    }
    .prediction-podium-card::before {
        content: "";
        position: absolute;
        inset: 0 auto 0 0;
        width: 5px;
        background: var(--podium-accent, #D4AF37);
    }
    .prediction-podium-photo-wrap {
        width: 86px;
        height: 106px;
        flex: 0 0 86px;
        display: flex;
        align-items: flex-end;
        justify-content: center;
        overflow: hidden;
        border-radius: 10px;
        background: rgba(7,11,17,.35);
        border: 1px solid rgba(255,255,255,.16);
    }
    .prediction-podium-photo {
        display: block;
        width: 100%;
        height: 100%;
        object-fit: contain;
        object-position: center bottom;
    }
    .prediction-podium-photo-fallback {
        display:flex;
        align-items:center;
        justify-content:center;
        width:100%;
        height:100%;
        font-size:2rem;
    }
    .prediction-podium-meta {
        min-width: 0;
        flex: 1 1 auto;
        overflow: hidden;
    }
    .prediction-podium-topline {
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:8px;
        margin-bottom:5px;
    }
    .prediction-podium-kicker {
        color: rgba(255,255,255,.88);
        font-size: .68rem;
        font-weight: 850;
        letter-spacing: .10em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .prediction-podium-rank {
        display:inline-flex;
        align-items:center;
        padding:3px 8px;
        border-radius:999px;
        background:rgba(0,0,0,.24);
        color:#fff;
        font-size:.67rem;
        font-weight:900;
        letter-spacing:.06em;
        white-space:nowrap;
    }
    .prediction-podium-identity {
        display:flex;
        align-items:baseline;
        gap:9px;
        min-width:0;
        margin-bottom:3px;
    }
    .prediction-podium-code {
        flex:0 0 auto;
        color:#fff;
        font-size:1.75rem;
        line-height:1;
        font-weight:950;
        white-space:nowrap;
    }
    .prediction-podium-name {
        min-width:0;
        color:#fff;
        font-size:.92rem;
        font-weight:750;
        overflow:hidden;
        white-space:nowrap;
        text-overflow:ellipsis;
    }
    .prediction-podium-team-row {
        display:flex;
        align-items:center;
        gap:7px;
        min-width:0;
        min-height:23px;
        margin:3px 0 4px;
    }
    .prediction-podium-team-logo {
        display:block;
        max-width:48px;
        max-height:21px;
        width:auto;
        height:auto;
        object-fit:contain;
        flex:0 0 auto;
    }
    .prediction-podium-team {
        min-width:0;
        color:rgba(255,255,255,.82);
        font-size:.76rem;
        overflow:hidden;
        white-space:nowrap;
        text-overflow:ellipsis;
    }
    .prediction-podium-score {
        color:#fff;
        font-size:.80rem;
        font-weight:850;
        white-space:nowrap;
    }
    .prediction-podium-foot {
        color:rgba(255,255,255,.68);
        font-size:.66rem;
        margin-top:2px;
    }
    .movement-driver-card {
        display:flex;
        align-items:center;
        gap:11px;
        min-height:91px;
        padding:10px 11px;
        border-radius:12px;
        margin-bottom:9px;
        background:linear-gradient(145deg,rgba(25,34,48,.98),rgba(15,20,29,.98));
    }
    .movement-driver-photo {
        width:57px;
        height:69px;
        flex:0 0 57px;
        display:flex;
        align-items:flex-end;
        justify-content:center;
        overflow:hidden;
        border-radius:8px;
        background:rgba(0,0,0,.22);
    }
    .movement-driver-photo img {
        width:100%;
        height:100%;
        object-fit:contain;
        object-position:center bottom;
    }
    .movement-driver-info {min-width:0;flex:1;}
    .movement-driver-heading {
        display:flex;
        align-items:baseline;
        flex-wrap:wrap;
        gap:7px;
        margin:2px 0;
    }
    .movement-driver-code {font-size:1.35rem;font-weight:950;color:#fff;}
    .movement-driver-delta {font-size:.95rem;font-weight:900;}
    .movement-driver-name {
        color:#edf3fa;font-size:.78rem;font-weight:700;
        overflow:hidden;white-space:nowrap;text-overflow:ellipsis;
    }
    .movement-driver-route {color:#aab8c8;font-size:.70rem;}
    .movement-kpi {
        background:linear-gradient(145deg,rgba(25,34,48,.98),rgba(15,20,29,.98));
        border:1px solid rgba(148,163,184,.20);
        border-radius:10px;
        padding:9px 10px;
        min-height:72px;
    }
    .movement-kpi-label {
        color:#aab8c8;font-size:.66rem;font-weight:750;
        letter-spacing:.04em;line-height:1.25;
    }
    .movement-kpi-value {
        color:#f7fafc;font-size:1.25rem;font-weight:900;
        line-height:1.2;margin-top:5px;
    }


</style>
    """,
    unsafe_allow_html=True,
)


def section_heading(number: str, title: str, note: str = ""):
    st.markdown(
        f'<div class="section-head"><span class="section-num">{number}</span>'
        f'<span>{title}</span></div>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, foot: str = ""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading For1Sight warehouse...")
def load_warehouse(path: str, modified_ns: int):
    return pd.read_parquet(path, engine="pyarrow")


@st.cache_data(show_spinner=False)
def load_fixed_roster(path: str, modified_ns: int, roster_year: int):
    """Cache the fixed-season roster; the warehouse itself is already cached."""
    warehouse = load_warehouse(path, modified_ns)
    return get_current_driver_roster(warehouse, roster_year=roster_year)


@st.cache_data(show_spinner=False)
def load_cached_roster_features(
    path: str,
    modified_ns: int,
    target_year: int,
    driver_codes: tuple[str, ...],
):
    """Prepare pre-race historical driver/team features once per roster and target year.

    V2.8's get_roster_as_of() intentionally calculates history strictly before
    target_year; the selected reference round is not a model feature. Therefore
    changing the selected Grand Prix should not repeat this calculation.
    """
    warehouse = load_warehouse(path, modified_ns)
    return get_roster_as_of(
        warehouse,
        target_year=int(target_year),
        target_round=None,
        driver_codes=list(driver_codes),
    )


@st.cache_data(show_spinner=False)
def load_cached_historical_catalog(path: str, modified_ns: int):
    """Cache the combined 2024–2026 historical event catalogue."""
    warehouse = load_warehouse(path, modified_ns)
    return build_historical_event_catalog(warehouse)


@st.cache_resource(show_spinner="Loading the V3 prediction models...")
def load_models(model_dir: str, artifact_signature: tuple = ()):
    """Load the three V3 models and their metadata, and verify the feature schema."""
    folder = Path(model_dir)
    models = {}
    for model_name, filename in MODEL_FILES.items():
        model_path = folder / filename
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing V3 model artifact: {model_path}")
        model = joblib.load(model_path)
        model_features = getattr(model, "feature_names_in_", None)
        if model_features is not None and list(model_features) != list(V3.V3_FEATURES):
            raise ValueError(f"{model_name} feature schema does not match the V3 feature list.")
        models[model_name] = model

    if not MODEL_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Missing V3 metadata: {MODEL_METADATA_PATH}")
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return models, metadata


@st.cache_data(show_spinner="Loading 2026 driver details from FastF1...")
def load_current_season_driver_details(year: int, latest_round: int):
    """Load driver profile details, trying Race first and then other available sessions."""
    import fastf1
    cache_dir = ROOT / "cache" / "fastf1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    errors = []
    for session_name in ("R", "Q", "FP3", "FP2", "FP1"):
        try:
            session = fastf1.get_session(int(year), int(latest_round), session_name)
            session.load(laps=False, telemetry=False, weather=False, messages=False)
            results = session.results.copy()
            wanted = ["Abbreviation", "FullName", "TeamName", "DriverNumber", "HeadshotUrl"]
            available = [column for column in wanted if column in results.columns]
            if "Abbreviation" not in available:
                errors.append(f"{session_name}: no driver abbreviation field")
                continue
            records = results[available].fillna("").to_dict("records")
            if records:
                return records
            errors.append(f"{session_name}: no driver result rows")
        except Exception as exc:
            errors.append(f"{session_name}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "FastF1 could not load driver profiles for this event. " + " | ".join(errors[-3:])
    )


def _asset_key(value: str) -> str:
    """Normalize names so local asset filenames match despite spaces/punctuation."""
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", value.lower())


@st.cache_data(show_spinner=False)
def find_local_asset(folder_name: str, display_name: str, asset_year: int | None = None):
    """Find local assets, including season subfolders such as headshots/2026/."""
    base = ROOT / "assets" / folder_name
    if not base.is_dir() or not display_name:
        return None

    wanted = _asset_key(display_name)
    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}

    # Prefer the requested season folder, then search all nested folders.
    search_roots = []
    if asset_year is not None:
        season_folder = base / str(int(asset_year))
        if season_folder.is_dir():
            search_roots.append(season_folder)
    search_roots.append(base)

    candidates = []
    seen = set()
    for search_root in search_roots:
        for item in search_root.rglob("*"):
            if item.is_file() and item.suffix.lower() in valid_extensions:
                resolved = str(item.resolve())
                if resolved not in seen:
                    candidates.append(item)
                    seen.add(resolved)

    # If multiple seasons contain the same driver, prefer the selected season.
    if asset_year is not None:
        candidates.sort(
            key=lambda item: (
                0 if str(int(asset_year)) in item.parts else 1,
                len(item.parts),
                item.name.lower(),
            )
        )

    keyed = {_asset_key(item.stem): item for item in candidates}
    if wanted in keyed:
        return keyed[wanted]

    if folder_name == "logos":
        team_aliases = {
            "scuderiaferrari": ["ferrari"],
            "mercedesamgf1team": ["mercedes"],
            "redbullracing": ["redbull"],
            "mclaren": ["mclaren"],
            "astonmartinf1team": ["astonmartin"],
            "bwtalpinef1team": ["alpine"],
            "alpinef1team": ["alpine"],
            "haasf1team": ["haas"],
            "stakef1teamkicksauber": ["sauber", "kicksauber"],
            "kicksauber": ["sauber", "kicksauber"],
            "audif1team": ["audi"],
            "rbf1team": ["rb", "racingbulls", "visacashapprb"],
            "racingbulls": ["racingbulls", "rb"],
            "cadillacf1team": ["cadillac"],
            "williams": ["williams"],
        }
        for alias in team_aliases.get(wanted, []):
            if alias in keyed:
                return keyed[alias]
        for key, path in keyed.items():
            if len(key) >= 4 and (wanted.endswith(key) or key.endswith(wanted)):
                return path

    if folder_name == "headshots" and keyed:
        # Handles small filename variations, e.g. georgerussel.jpg vs
        # the FastF1 display name "George Russell".
        close = difflib.get_close_matches(wanted, list(keyed.keys()), n=1, cutoff=0.88)
        if close:
            return keyed[close[0]]

    return None


def display_driver_name(code: str, driver_lookup: dict):
    info = driver_lookup.get(str(code).upper(), {})
    full_name = info.get("FullName") or info.get("full_name")
    if full_name:
        return full_name
    return str(code).upper()


def display_driver_option(code: str, driver_lookup: dict):
    """Compact selector label: full driver name and racing number only."""
    info = driver_lookup.get(str(code).upper(), {})
    name = info.get("FullName") or str(code).upper()
    number = info.get("DriverNumber")
    suffix = f" · #{number}" if number else ""
    return f"{name}{suffix}"


def team_accent_colour(team: str) -> str:
    """Return a consistent constructor colour for starting-grid row accents."""
    team_key = _asset_key(str(team))
    team_colours = [
        (("ferrari",), "#E10600"),
        (("mercedes",), "#00D2BE"),
        (("redbull",), "#3671C6"),
        (("mclaren",), "#FF8700"),
        (("astonmartin",), "#00665E"),
        (("alpine",), "#0093CC"),
        (("williams",), "#005AFF"),
        (("haas",), "#B6BABD"),
        (("audi", "sauber", "kicksauber"), "#D71920"),
        (("racingbulls", "visacashapprb", "rbf1", "rbf1team"), "#6692FF"),
        (("cadillac",), "#D6B46A"),
    ]
    for aliases, colour in team_colours:
        if any(alias in team_key for alias in aliases):
            return colour
    return "#55B8F2"


def render_starting_grid_row(position: int, code: str, driver_lookup: dict, constructor: str):
    """Render one confirmed grid entry as a compact, full-width row."""
    info = driver_lookup.get(str(code).upper(), {})
    full_name = str(info.get("FullName") or str(code).upper())
    number = str(info.get("DriverNumber") or "—")
    team = str(constructor or info.get("TeamName") or "Team details unavailable")
    accent = team_accent_colour(team)

    with st.container(border=True):
        stripe_col, position_col, name_col, team_col, number_col = st.columns(
            [0.12, 0.65, 3.2, 2.1, 0.8],
            vertical_alignment="center",
        )
        with stripe_col:
            st.markdown(
                f"<div style='width:6px;height:38px;border-radius:5px;background:{accent};margin:auto;'></div>",
                unsafe_allow_html=True,
            )
        with position_col:
            st.markdown(f"**P{position}**")
        with name_col:
            st.markdown(f"**{full_name}**")
        with team_col:
            st.caption(team)
        with number_col:
            st.markdown(f"**#{number}**")


def render_driver_card(code: str, driver_lookup: dict, constructor_fallback: str = "", asset_year: int | None = None):
    info = driver_lookup.get(str(code).upper(), {})
    name = str(info.get("FullName") or str(code).upper())
    team = str(info.get("TeamName") or constructor_fallback or "Team details unavailable")
    number = str(info.get("DriverNumber") or "—")

    local_headshot = find_local_asset("headshots", name, asset_year=asset_year)
    local_logo = find_local_asset("logos", team, asset_year=asset_year)

    # Team accents are visual identifiers only; prediction calculations are untouched.
    team_key = _asset_key(team)
    team_colours = [
        (("ferrari",), "#E10600"),
        (("mercedes",), "#00D2BE"),
        (("redbull",), "#3671C6"),
        (("mclaren",), "#FF8700"),
        (("astonmartin",), "#00665E"),
        (("alpine",), "#0093CC"),
        (("williams",), "#005AFF"),
        (("haas",), "#B6BABD"),
        (("audi", "sauber", "kicksauber"), "#D71920"),
        (("racingbulls", "visacashapprb", "rbf1"), "#6692FF"),
        (("cadillac",), "#D6B46A"),
    ]
    accent = "#55B8F2"
    for aliases, colour in team_colours:
        if any(alias in team_key for alias in aliases):
            accent = colour
            break

    safe_name = html.escape(name)
    safe_team = html.escape(team)
    safe_number = html.escape(number)

    if local_headshot:
        headshot_mime = mimetypes.guess_type(local_headshot.name)[0] or "image/jpeg"
        headshot_b64 = base64.b64encode(local_headshot.read_bytes()).decode("ascii")
        portrait_html = (
            f'<img class="driver-portrait" src="data:{headshot_mime};base64,{headshot_b64}" '
            f'alt="{safe_name}">'
        )
    else:
        portrait_html = '<div class="driver-portrait-placeholder">🏎️</div>'

    if local_logo:
        logo_mime = mimetypes.guess_type(local_logo.name)[0] or "image/jpeg"
        logo_b64 = base64.b64encode(local_logo.read_bytes()).decode("ascii")
        logo_html = (
            f'<img class="driver-team-logo" src="data:{logo_mime};base64,{logo_b64}" '
            f'alt="{safe_team} logo">'
        )
    else:
        logo_html = '<span class="driver-team-logo-fallback">F1</span>'

    st.markdown(
        f"""
        <div class="for1sight-driver-card" style="--team-accent:{accent};">
            <div class="for1sight-driver-photo">
                {portrait_html}
                <span class="for1sight-driver-number">#{safe_number}</span>
            </div>
            <div class="for1sight-driver-details">
                <div class="for1sight-driver-name" title="{safe_name}">{safe_name}</div>
                <div class="for1sight-driver-team-row">
                    <div class="for1sight-driver-logo-wrap">{logo_html}</div>
                    <div class="for1sight-driver-team-name" title="{safe_team}">{safe_team}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_podium_card(
    code: str,
    position_label: str,
    score: float,
    driver_lookup: dict,
    constructor: str,
    asset_year: int | None = None,
    position: int = 1,
):
    """Render compact horizontal podium cards with medal-based P1/P2/P3 colours."""
    info = driver_lookup.get(str(code).upper(), {})
    full_name = str(info.get("FullName") or str(code).upper())
    team = str(info.get("TeamName") or constructor or "Team details unavailable")
    local_headshot = find_local_asset("headshots", full_name, asset_year=asset_year)
    local_logo = find_local_asset("logos", team, asset_year=asset_year)

    medal_styles = {
        1: {
            "name": "GOLD",
            "accent": "#D4AF37",
            "background": "linear-gradient(110deg,rgba(155,112,16,.98),rgba(88,65,16,.96) 48%,rgba(28,25,18,.98))",
        },
        2: {
            "name": "SILVER",
            "accent": "#C0C0C0",
            "background": "linear-gradient(110deg,rgba(115,127,141,.98),rgba(61,70,82,.96) 48%,rgba(24,29,37,.98))",
        },
        3: {
            "name": "BRONZE",
            "accent": "#CD7F32",
            "background": "linear-gradient(110deg,rgba(151,83,34,.98),rgba(91,53,29,.96) 48%,rgba(30,23,20,.98))",
        },
    }
    medal = medal_styles.get(int(position), medal_styles[3])
    safe_code = html.escape(str(code).upper())
    safe_name = html.escape(full_name)
    safe_team = html.escape(team)

    if local_headshot:
        headshot_mime = mimetypes.guess_type(local_headshot.name)[0] or "image/jpeg"
        headshot_b64 = base64.b64encode(local_headshot.read_bytes()).decode("ascii")
        portrait_html = (
            f'<img class="prediction-podium-photo" src="data:{headshot_mime};base64,'
            f'{headshot_b64}" alt="{safe_name}">'
        )
    else:
        portrait_html = '<div class="prediction-podium-photo-fallback">🏎️</div>'

    if local_logo:
        logo_mime = mimetypes.guess_type(local_logo.name)[0] or "image/png"
        logo_b64 = base64.b64encode(local_logo.read_bytes()).decode("ascii")
        logo_html = (
            f'<img class="prediction-podium-team-logo" src="data:{logo_mime};base64,'
            f'{logo_b64}" alt="{safe_team} logo">'
        )
    else:
        logo_html = '<span class="prediction-podium-team">F1</span>'

    st.markdown(
        f"""
        <div class="prediction-podium-card"
             style="--podium-accent:{medal['accent']};background:{medal['background']};
                    border-color:{hex_to_rgba(medal['accent'], .68)};">
            <div class="prediction-podium-photo-wrap">{portrait_html}</div>
            <div class="prediction-podium-meta">
                <div class="prediction-podium-topline">
                    <div class="prediction-podium-kicker">PREDICTED {int(position)} · {medal['name']}</div>
                    <div class="prediction-podium-rank">{medal['name']} MEDAL</div>
                </div>
                <div class="prediction-podium-identity">
                    <div class="prediction-podium-code">{safe_code}</div>
                    <div class="prediction-podium-name" title="{safe_name}">{safe_name}</div>
                </div>
                <div class="prediction-podium-team-row">
                    {logo_html}
                    <div class="prediction-podium-team" title="{safe_team}">{safe_team}</div>
                </div>
                <div class="prediction-podium-score">Relative model score: {float(score):.2%}</div>
                <div class="prediction-podium-foot">Gradient Boosting prediction output</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def find_v28_model_dir():
    """Return the V3 model folder only when all three models and the metadata exist."""
    required_paths = [MODEL_DIR / filename for filename in MODEL_FILES.values()] + [MODEL_METADATA_PATH]
    return MODEL_DIR if all(path.is_file() for path in required_paths) else None


def model_artifact_signature(model_dir: Path) -> tuple:
    """Cache key that changes whenever any deployment artifact or metadata changes."""
    paths = [model_dir / filename for filename in MODEL_FILES.values()]
    paths.append(MODEL_METADATA_PATH)
    return tuple(
        (path.name, path.stat().st_mtime_ns, path.stat().st_size)
        for path in paths if path.is_file()
    )


def show_grid_table(grid):
    return pd.DataFrame(
        {"Grid": [f"P{i}" for i in range(1, len(grid) + 1)], "Driver": grid}
    )


def build_historical_event_catalog(warehouse: pd.DataFrame) -> pd.DataFrame:
    """Build selectable model event references from the 2024–2026 warehouse.

    V2.8 uses event_norm as a categorical model feature. Therefore, retain one
    catalogue row per event_norm rather than merging differently named Grand Prix
    events that may happen at the same physical venue.
    """
    required = {"year", "round", "event_name", "event_norm"}
    missing = sorted(required - set(warehouse.columns))
    if missing:
        raise ValueError("Cannot build historical circuit catalogue; missing columns: " + ", ".join(missing))

    catalog = warehouse[["year", "round", "event_name", "event_norm"]].copy()
    catalog["year"] = pd.to_numeric(catalog["year"], errors="coerce")
    catalog["round"] = pd.to_numeric(catalog["round"], errors="coerce")
    catalog["event_name"] = catalog["event_name"].fillna("").astype(str).str.strip()
    catalog["event_norm"] = catalog["event_norm"].fillna("").astype(str).str.strip()
    catalog = catalog.loc[
        catalog["year"].between(HISTORICAL_START_YEAR, HISTORICAL_END_YEAR)
        & catalog["event_name"].ne("")
        & catalog["event_norm"].ne("")
    ].copy()
    if catalog.empty:
        raise ValueError("No Grand Prix records were found for the 2024–2026 historical period.")

    catalog = catalog.sort_values(["year", "round"], kind="mergesort")
    seasons_by_event = (
        catalog.groupby("event_norm")["year"]
        .apply(lambda values: sorted({int(value) for value in values.dropna()}))
        .to_dict()
    )
    # Keep the latest event label/round for the model's event_norm category.
    catalog = catalog.drop_duplicates("event_norm", keep="last").copy()
    catalog["historical_seasons"] = catalog["event_norm"].map(
        lambda key: seasons_by_event.get(key, [])
    )
    catalog["historical_seasons_label"] = catalog["historical_seasons"].map(
        lambda years: ", ".join(str(year) for year in years)
    )
    return catalog.sort_values("event_name").reset_index(drop=True)


def scenario_signature(event, year, round_no, grid):
    payload = "|".join([str(event), str(year), str(round_no), *[str(x) for x in grid]])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def render_scrollable_prediction_chart(
    result: pd.DataFrame,
    model_name: str,
    roster: pd.DataFrame,
    driver_lookup: dict,
    value_column: str,
    metric_label: str,
    chart_title: str,
):
    """
    Render all 22 drivers in a fixed-height scrollable bar chart.
    Bar lengths are scaled to the largest value for readability;
    displayed values retain their actual model output.
    """
    chart_data = result.sort_values(
        value_column, ascending=False, kind="mergesort"
    ).copy()

    values = pd.to_numeric(chart_data[value_column], errors="coerce").fillna(0.0)
    max_value = max(float(values.max()), 1e-12)
    bars = []

    for rank, (_, row) in enumerate(chart_data.iterrows(), start=1):
        code = str(row["driver_code"]).upper()
        try:
            constructor = str(roster.loc[code, "constructor"])
        except (KeyError, TypeError):
            constructor = "Unknown"
        accent = team_accent_colour(constructor)
        value = max(0.0, float(row[value_column]))
        width = max(1.2, min(100.0, value / max_value * 100.0))
        selected_style = (
            "border:2px solid #fff;box-shadow:0 0 0 1px rgba(255,255,255,.45);"
            if rank == 1 else ""
        )
        full_name = str(driver_lookup.get(code, {}).get("FullName") or code)
        display_name = full_name.split()[-1].upper() if full_name else code
        safe_code = html.escape(display_name)
        safe_team = html.escape(constructor)
        value_text = f"{value:.1%}"
        bars.append(
            f"<div class='entry' title='{safe_code} · {safe_team} · {value_text}'>"
            f"<span class='rank'>P{rank}</span>"
            f"<div class='track' style='{selected_style}'>"
            f"<div class='fill' style='width:{width:.2f}%;background:{accent};"
            f"opacity:{1.0 if rank == 1 else .80};'></div>"
            f"<div class='barlabel'><span class='driver'>{safe_code}</span>"
            f"<span class='value'>· {value_text}</span></div>"
            f"</div></div>"
        )

    safe_title = html.escape(chart_title)
    safe_model = html.escape(model_name)
    markup = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}
    body{{margin:0;background:#111722;color:#f5f7fc;font:12px Arial,sans-serif}}
    .card{{border:1px solid #303848;border-radius:12px;padding:15px 12px;background:#111722}}
    h3{{font-size:12px;letter-spacing:.07em;margin:0 0 8px;color:#f2f5fa}}
    p{{color:#a4afc0;font-size:11px;margin:0 0 12px}}
    .scroll{{height:242px;overflow-y:auto;padding-right:7px;
      scrollbar-color:#657085 #151a23;scrollbar-width:thin}}
    .entry{{display:flex;gap:7px;align-items:center;margin-bottom:8px;height:24px}}
    .rank{{width:25px;flex-shrink:0;font-size:10px;color:#c3cfdf;text-align:right}}
    .track{{height:23px;flex:1;position:relative;background:#202734;border-radius:3px;overflow:hidden}}
    .fill{{height:100%;border-radius:2px;min-width:3px}}
    .barlabel{{position:absolute;inset:0;display:flex;align-items:center;gap:5px;
      padding-left:7px;color:white;font-size:10px;font-weight:800;
      text-shadow:0 1px 3px #000,0 0 3px #000;white-space:nowrap}}
    .barlabel .value{{font-size:9px;font-weight:650}}
    .foot{{margin-top:8px;color:#9daabd;font-size:10px}}
    </style></head><body><div class='card'>
    <h3>{safe_title}</h3>
    <p>{safe_model} · Scroll to view all {len(bars)} drivers · P1 outlined in white</p>
    <div class='scroll'>{''.join(bars)}</div>
    <div class='foot'>{html.escape(metric_label)} · Constructor colours</div>
    </div></body></html>"""
    st.components.v1.html(markup, height=430, scrolling=False)


def render_result_chart(
    result: pd.DataFrame, model_name: str, roster: pd.DataFrame, driver_lookup: dict
):
    render_scrollable_prediction_chart(
        result=result,
        model_name=model_name,
        roster=roster,
        driver_lookup=driver_lookup,
        value_column="race_win_probability",
        metric_label="Normalised relative model score",
        chart_title="RELATIVE MODEL SCORE",
    )


def render_probability_chart(
    result: pd.DataFrame, model_name: str, roster: pd.DataFrame, driver_lookup: dict
):
    render_scrollable_prediction_chart(
        result=result,
        model_name=model_name,
        roster=roster,
        driver_lookup=driver_lookup,
        value_column="raw_win_score",
        metric_label="Uncalibrated model-estimated win probability",
        chart_title="MODEL-ESTIMATED WIN PROBABILITY",
    )


def hex_to_rgba(hex_colour: str, alpha: float = 1.0) -> str:
    colour = str(hex_colour or "#55B8F2").strip().lstrip("#")
    if len(colour) != 6:
        return f"rgba(85,184,242,{alpha})"
    try:
        r = int(colour[0:2], 16)
        g = int(colour[2:4], 16)
        b = int(colour[4:6], 16)
    except ValueError:
        return f"rgba(85,184,242,{alpha})"
    return f"rgba({r},{g},{b},{alpha})"



def prepare_position_movement(
    result: pd.DataFrame,
    roster: pd.DataFrame,
    driver_lookup: dict,
) -> pd.DataFrame:
    """Add predicted position movement and team/driver display metadata."""
    data = result.copy()
    data["starting_grid"] = pd.to_numeric(data["starting_grid"], errors="coerce")
    data["predicted_rank"] = pd.to_numeric(data["predicted_rank"], errors="coerce")
    data = data.dropna(subset=["starting_grid", "predicted_rank"]).copy()
    data["starting_grid"] = data["starting_grid"].astype(int)
    data["predicted_rank"] = data["predicted_rank"].astype(int)
    data["positions_gained"] = data["starting_grid"] - data["predicted_rank"]
    data["movement"] = np.select(
        [data["positions_gained"] > 0, data["positions_gained"] < 0],
        ["Gain", "Loss"],
        default="Same",
    )
    data["driver_code"] = data["driver_code"].astype(str).str.upper()
    data["driver_name"] = data["driver_code"].map(
        lambda code: str(driver_lookup.get(code, {}).get("FullName") or code)
    )
    data["constructor"] = data["driver_code"].map(
        lambda code: str(roster.loc[code, "constructor"])
        if code in roster.index else "Unknown"
    )
    data["team_colour"] = data["constructor"].map(team_accent_colour)
    return data


def build_start_to_finish_chart(
    result: pd.DataFrame,
    roster: pd.DataFrame,
    driver_lookup: dict,
    title: str = "Starting Grid to Race Finish",
    view: str = "All 22 drivers",
    compact: bool = False,
):
    """Create a Sankey chart with true grid/finish labels and team-coloured flows."""
    data = prepare_position_movement(result, roster, driver_lookup)
    if data.empty:
        return None

    if view == "Top 10 predicted finishers":
        data = data.nsmallest(10, "predicted_rank")
    elif view == "Top 15 predicted finishers":
        data = data.nsmallest(15, "predicted_rank")

    data = data.sort_values("starting_grid", kind="mergesort").reset_index(drop=True)
    start_positions = sorted(data["starting_grid"].unique().tolist())
    finish_positions = sorted(data["predicted_rank"].unique().tolist())
    start_index = {position: idx for idx, position in enumerate(start_positions)}
    finish_index = {position: idx for idx, position in enumerate(finish_positions)}

    start_labels = []
    for position in start_positions:
        row = data.loc[data["starting_grid"] == position].iloc[0]
        start_labels.append(f"P{position} · {row['driver_code']}")

    finish_labels = []
    for position in finish_positions:
        row = data.loc[data["predicted_rank"] == position].iloc[0]
        finish_labels.append(f"P{position} · {row['driver_code']}")

    labels = start_labels + finish_labels
    node_count = len(labels)
    y_start = (
        np.linspace(0.015, 0.985, len(start_positions)).tolist()
        if len(start_positions) > 1 else [0.5]
    )
    y_finish = (
        np.linspace(0.015, 0.985, len(finish_positions)).tolist()
        if len(finish_positions) > 1 else [0.5]
    )
    x_positions = [0.015] * len(start_positions) + [0.985] * len(finish_positions)
    y_positions = y_start + y_finish

    node_colours = ["rgba(65,80,103,0.95)"] * node_count
    node_lines = ["rgba(255,255,255,0.22)"] * node_count
    sources, targets, values, link_colours, customdata = [], [], [], [], []

    for _, row in data.iterrows():
        start_pos = int(row["starting_grid"])
        finish_pos = int(row["predicted_rank"])
        colour = str(row["team_colour"])
        sources.append(start_index[start_pos])
        targets.append(len(start_positions) + finish_index[finish_pos])
        # Constant visual weight: each driver represents one car. A value >1
        # thickens the Sankey ribbons without implying a larger quantity.
        values.append(2.8)
        link_colours.append(hex_to_rgba(colour, 0.58))
        customdata.append([
            row["driver_name"], row["driver_code"], row["constructor"],
            f"P{start_pos}", f"P{finish_pos}",
            f"{int(row['positions_gained']):+d}",
        ])
        node_colours[start_index[start_pos]] = hex_to_rgba(colour, 0.95)
        node_colours[len(start_positions) + finish_index[finish_pos]] = hex_to_rgba(colour, 0.95)

    fig = go.Figure(
        data=[go.Sankey(
            arrangement="fixed",
            node=dict(
                pad=5 if compact else 13,
                thickness=12 if compact else 17,
                line=dict(color=node_lines, width=1),
                label=labels,
                color=node_colours,
                x=x_positions,
                y=y_positions,
                hovertemplate="%{label}<extra></extra>",
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color=link_colours,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    "Constructor: %{customdata[2]}<br>"
                    "Starting grid: %{customdata[3]}<br>"
                    "Predicted finish: %{customdata[4]}<br>"
                    "Positions gained/lost: %{customdata[5]}<extra></extra>"
                ),
            ),
        )]
    )
    if compact:
        fig.update_layout(font=dict(size=10, color="#DCE6F2", family="Titillium Web, sans-serif"),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=4, r=4, t=6, b=6), height=PA_SANKEY_H,
                          hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8")))
        return fig
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#F2F5FA"), x=0.02),
        font=dict(size=11, color="#DCE6F2"),
        paper_bgcolor="rgba(17,21,29,1)",
        plot_bgcolor="rgba(17,21,29,1)",
        margin=dict(l=18, r=18, t=58, b=22),
        height=max(700, 155 + len(data) * 29),
    )
    return fig


def render_position_movement_insights(
    result: pd.DataFrame,
    roster: pd.DataFrame,
    driver_lookup: dict,
    asset_year: int | None = None,
):
    """Render position movers, a centred movement donut and compact KPI cards."""
    movement = prepare_position_movement(result, roster, driver_lookup)
    if movement.empty:
        st.info("Position movement insights are unavailable for this prediction.")
        return

    gainers = movement[movement["positions_gained"] > 0].sort_values(
        "positions_gained", ascending=False, kind="mergesort"
    )
    losers = movement[movement["positions_gained"] < 0].sort_values(
        "positions_gained", ascending=True, kind="mergesort"
    )
    gain_row = gainers.iloc[0] if not gainers.empty else None
    loss_row = losers.iloc[0] if not losers.empty else None

    def movement_card(row, title, colour, empty_text):
        if row is None:
            st.markdown(
                f"""
                <div class="movement-driver-card" style="border:1px solid {colour};">
                    <div class="movement-driver-photo"><span style="font-size:1.7rem;">🏎️</span></div>
                    <div class="movement-driver-info">
                        <div style="font-size:.68rem;color:#aab8c8;font-weight:850;letter-spacing:.08em;">{title}</div>
                        <div class="movement-driver-name" style="margin-top:8px;">{empty_text}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        code_raw = str(row["driver_code"]).upper()
        code = html.escape(code_raw)
        name = html.escape(str(row["driver_name"]))
        team = html.escape(str(row["constructor"]))
        photo = find_local_asset(
            "headshots",
            str(driver_lookup.get(code_raw, {}).get("FullName") or row["driver_name"]),
            asset_year=asset_year,
        )
        if photo:
            photo_mime = mimetypes.guess_type(photo.name)[0] or "image/jpeg"
            photo_b64 = base64.b64encode(photo.read_bytes()).decode("ascii")
            photo_html = (
                f'<img src="data:{photo_mime};base64,{photo_b64}" alt="{name}">'
            )
        else:
            photo_html = '<span style="font-size:1.7rem;">🏎️</span>'

        delta = int(row["positions_gained"])
        delta_label = f"+{delta}" if delta > 0 else str(delta)
        route = f"P{int(row['starting_grid'])} → P{int(row['predicted_rank'])}"
        st.markdown(
            f"""
            <div class="movement-driver-card"
                 style="border:1px solid {hex_to_rgba(colour,.62)};
                        border-left:4px solid {colour};">
                <div class="movement-driver-photo">{photo_html}</div>
                <div class="movement-driver-info">
                    <div style="font-size:.68rem;color:#aab8c8;font-weight:850;letter-spacing:.08em;">{title}</div>
                    <div class="movement-driver-heading">
                        <span class="movement-driver-code">{code}</span>
                        <span class="movement-driver-delta" style="color:{colour};">{delta_label} POS</span>
                    </div>
                    <div class="movement-driver-name" title="{name}">{name}</div>
                    <div class="movement-driver-route">{team} · {route}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    movement_card(
        gain_row, "BIGGEST POSITION GAIN", "#20C997",
        "No driver predicted to gain positions",
    )
    movement_card(
        loss_row, "BIGGEST POSITION LOSS", "#F05A67",
        "No driver predicted to lose positions",
    )

    counts = movement["movement"].value_counts()
    gain_count = int(counts.get("Gain", 0))
    loss_count = int(counts.get("Loss", 0))
    same_count = int(counts.get("Same", 0))
    total_drivers = int(len(movement))

    distribution = pd.DataFrame({
        "Movement": ["Gained positions", "Lost positions", "Same position"],
        "Drivers": [gain_count, loss_count, same_count],
    })

    pie = go.Figure(go.Pie(
        labels=distribution["Movement"],
        values=distribution["Drivers"],
        hole=0.66,
        sort=False,
        marker=dict(
            colors=["#20C997", "#F05A67", "#8291A5"],
            line=dict(color="#11151d", width=3),
        ),
        textinfo="percent",
        textposition="inside",
        hovertemplate="%{label}: %{value} drivers (%{percent})<extra></extra>",
    ))
    pie.update_layout(
        height=230,
        margin=dict(l=2, r=2, t=4, b=30),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.20,
            xanchor="center", x=0.5, font=dict(size=9, color="#DCE6F2"),
        ),
        annotations=[dict(
            text=f"<b>{total_drivers}</b><br><span style='font-size:10px'>DRIVERS</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=19, color="#F2F5FA"),
        )],
        paper_bgcolor="rgba(17,21,29,0)",
        plot_bgcolor="rgba(17,21,29,0)",
        font=dict(color="#DCE6F2"),
    )
    st.markdown("**Driver position movement distribution**")
    st.plotly_chart(pie, use_container_width=True, config={"displayModeBar": False})

    average_movement = float(movement["positions_gained"].abs().mean())
    kpis = [
        ("DRIVERS GAINED", f"{gain_count}/{total_drivers}"),
        ("DRIVERS LOST", f"{loss_count}/{total_drivers}"),
        ("UNCHANGED", f"{same_count}/{total_drivers}"),
        ("AVG. POSITIONS MOVED", f"{average_movement:.1f}"),
    ]
    kpi_cols = st.columns(2, gap="small")
    for col, (label, value) in zip(kpi_cols * 2, kpis):
        with col:
            st.markdown(
                f"""
                <div class="movement-kpi">
                    <div class="movement-kpi-label">{label}</div>
                    <div class="movement-kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# V3 redesign layer: visual helpers only. Prediction logic is unchanged.
# ---------------------------------------------------------------------------
_LIGHT_KEYFRAMES = "".join(
    f"@keyframes f1light{i}{{0%,{6 + i * 9}%{{background:#35100e;box-shadow:none}}"
    f"{12 + i * 9}%,78%{{background:#ff1e1e;box-shadow:0 0 12px rgba(255,30,30,.9)}}"
    f"84%,100%{{background:#35100e;box-shadow:none}}}}"
    for i in range(5)
)
_LIGHT_RULES = "".join(
    f".startlights span:nth-child({i + 1}){{animation:f1light{i} 5s infinite}}"
    for i in range(5)
)

_V3_CSS = """
.hero-v3{position:relative;overflow:hidden}
.hero-v3::after{content:"";position:absolute;right:-30px;top:0;bottom:0;width:240px;opacity:.07;
  background:repeating-conic-gradient(#fff 0% 25%,transparent 0% 50%) 0 0/28px 28px;
  transform:skewX(-14deg);pointer-events:none}
.hero-top{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap}
.startlights{display:flex;gap:8px;padding:9px 12px;border-radius:12px;
  background:rgba(0,0,0,.35);border:1px solid rgba(255,255,255,.10)}
.startlights span{width:16px;height:16px;border-radius:50%;background:#35100e}
.hero-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:.7rem;margin-top:1rem}
.hero-stat{padding:.55rem .8rem;border-radius:10px;background:rgba(255,255,255,.045);
  border:1px solid rgba(255,255,255,.09)}
.hero-stat b{display:block;font-size:1.25rem;font-weight:900;color:#fff}
.hero-stat span{font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:#9fb0c4;font-weight:700}

.stepper{display:flex;gap:.6rem;flex-wrap:wrap;margin:.2rem 0 1rem}
.step{display:flex;align-items:center;gap:.6rem;flex:1 1 180px;padding:.55rem .8rem;border-radius:12px;
  border:1px solid var(--line);background:rgba(17,22,31,.72);color:#9aa8ba;font-size:.84rem;font-weight:750}
.step small{display:block;font-weight:500;color:#8ea0b5;font-size:.7rem}
.step-dot{width:1.6rem;height:1.6rem;border-radius:50%;display:inline-flex;align-items:center;
  justify-content:center;font-size:.78rem;font-weight:900;background:rgba(148,163,184,.15);flex:0 0 auto}
.step.done{border-color:rgba(32,201,151,.5);color:#d8fff1}
.step.done .step-dot{background:#20c997;color:#07130f}
.step.active{border-color:rgba(225,6,0,.7);color:#fff;
  box-shadow:0 0 0 1px rgba(225,6,0,.25),0 0 18px rgba(225,6,0,.18)}
.step.active .step-dot{background:#e10600;color:#fff}

.circuit-card{display:flex;align-items:center;gap:1rem;padding:.9rem 1.1rem;border-radius:14px;
  border:1px solid var(--line);border-left:4px solid var(--f1-blue);
  background:linear-gradient(120deg,rgba(33,78,111,.22),rgba(17,22,31,.85))}
.circuit-flag{font-size:2.6rem;line-height:1}
.circuit-name{font-size:1.15rem;font-weight:850;color:#f4f7fb}
.chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.45rem}

.grid-stage{display:grid;grid-template-columns:1fr 1fr;column-gap:2.2rem;max-width:760px;
  margin:.4rem auto 1rem;padding:1rem 1.2rem;border-radius:14px;border:1px solid var(--line);
  background:repeating-linear-gradient(0deg,rgba(255,255,255,.02) 0 2px,transparent 2px 4px),#0d1118}
.grid-slot{display:flex;align-items:center;gap:.6rem;height:50px;padding:0 .8rem;border-radius:8px;
  background:rgba(255,255,255,.045);border-left:5px solid var(--team-accent,#55b8f2);min-width:0}
.grid-slot:nth-child(odd){margin-bottom:24px}
.grid-slot:nth-child(even){margin-top:24px}
.grid-slot:first-child{box-shadow:0 0 0 1px rgba(212,175,55,.65)}
.grid-pos{width:2.2rem;font-weight:900;color:#9aa8ba;font-size:.82rem}
.grid-code{font-size:1.1rem;font-weight:950;color:#fff}
.grid-name{flex:1;min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;
  color:#9fb0c4;font-size:.72rem;font-weight:700}
.grid-num{color:#dce6f2;font-weight:850;font-size:.8rem}

.cons-row{display:flex;align-items:center;gap:.8rem;flex-wrap:wrap;padding:.6rem .8rem;margin-bottom:.45rem;
  border-radius:10px;border:1px solid var(--line);background:rgba(17,22,31,.72)}
.cons-model{min-width:150px;font-weight:800;color:#f4f7fb;font-size:.85rem}
.cons-chip{display:inline-block;padding:.18rem .55rem;margin-right:.35rem;border-radius:999px;
  font-size:.74rem;font-weight:800;background:rgba(255,255,255,.07);color:#dce6f2}
.cons-chip.win{background:rgba(212,175,55,.2);color:#ffe08a;border:1px solid rgba(212,175,55,.5)}
.cons-badge{margin-left:auto;font-size:.66rem;font-weight:900;letter-spacing:.08em;
  padding:.2rem .55rem;border-radius:6px}
.cons-badge.ok{background:rgba(32,201,151,.16);color:#6ff0c8}
.cons-badge.diff{background:rgba(240,90,103,.16);color:#ff9aa3}

.empty-state{text-align:center;padding:2rem 1rem;border:1px dashed rgba(148,163,184,.35);
  border-radius:14px;background:rgba(17,22,31,.5);color:#9aa8ba;margin-top:1rem}
.empty-state .big{font-size:2.2rem}
.empty-state b{color:#f4f7fb}
.pipeline{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;margin-bottom:.8rem}
.pipe-node{padding:.35rem .7rem;border-radius:8px;background:rgba(85,184,242,.10);
  border:1px solid rgba(85,184,242,.3);color:#bfe6ff;font-size:.76rem;font-weight:750}
.pipe-arrow{color:#6f7f93}

@media (max-width:640px){
  .grid-stage{grid-template-columns:1fr}
  .grid-slot:nth-child(n){margin:0 0 6px}
}
@media (prefers-reduced-motion:reduce){
  .startlights span{animation:none !important;background:#ff1e1e}
}
"""
st.markdown(
    "<style>" + _V3_CSS + _LIGHT_KEYFRAMES + _LIGHT_RULES + "</style>",
    unsafe_allow_html=True,
)


def _flat(markup: str) -> str:
    """Collapse indented HTML to one line so Markdown never treats it as a code block."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


_EVENT_FLAGS = [
    ("bahrain", "🇧🇭"), ("saudi", "🇸🇦"), ("australia", "🇦🇺"), ("japan", "🇯🇵"),
    ("chin", "🇨🇳"), ("miami", "🇺🇸"), ("lasvegas", "🇺🇸"), ("unitedstates", "🇺🇸"),
    ("emilia", "🇮🇹"), ("imola", "🇮🇹"), ("ital", "🇮🇹"), ("monaco", "🇲🇨"),
    ("canad", "🇨🇦"), ("spanish", "🇪🇸"), ("spain", "🇪🇸"), ("madrid", "🇪🇸"),
    ("barcelona", "🇪🇸"), ("austria", "🇦🇹"), ("british", "🇬🇧"), ("hungar", "🇭🇺"),
    ("belgi", "🇧🇪"), ("dutch", "🇳🇱"), ("netherland", "🇳🇱"), ("azerbaijan", "🇦🇿"),
    ("singapore", "🇸🇬"), ("mexic", "🇲🇽"), ("saopaulo", "🇧🇷"), ("brazil", "🇧🇷"),
    ("qatar", "🇶🇦"), ("abudhabi", "🇦🇪"),
]


def event_flag(event_name: str) -> str:
    """Decorative flag for a Grand Prix name; falls back to a chequered flag."""
    key = _asset_key(event_name)
    for needle, flag in _EVENT_FLAGS:
        if needle in key:
            return flag
    return "🏁"


def render_stepper(slot, circuit_done: bool, grid_done: bool, predicted: bool):
    """Three-step progress tracker rendered into a placeholder at the top of the page."""
    steps = [
        ("1", "Circuit", "Pick a Grand Prix", circuit_done),
        ("2", "Starting grid", "Build your 22-car grid", grid_done),
        ("3", "Predict", "Run all three models", predicted),
    ]
    first_open = next((i for i, step in enumerate(steps) if not step[3]), None)
    parts = []
    for i, (num, title, sub, done) in enumerate(steps):
        state = "done" if done else ("active" if i == first_open else "")
        dot = "✓" if done else num
        parts.append(
            f'<div class="step {state}"><span class="step-dot">{dot}</span>'
            f'<span>{title}<small>{sub}</small></span></div>'
        )
    slot.markdown(f'<div class="stepper">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_staggered_grid(grid, driver_lookup: dict, roster_asof: pd.DataFrame):
    """Track-style two-column staggered grid (pole on the left, P2 slightly behind)."""
    slots = []
    for position, code in enumerate(grid, start=1):
        code_up = str(code).upper()
        info = driver_lookup.get(code_up, {})
        number = html.escape(str(info.get("DriverNumber") or "—"))
        full_name = str(info.get("FullName") or display_driver_name(code_up, driver_lookup) or code_up)
        surname = html.escape(full_name.split()[-1].upper())
        try:
            team = str(roster_asof.loc[code, "constructor"])
        except (KeyError, TypeError):
            team = "Unknown"
        accent = team_accent_colour(team)
        slots.append(
            f'<div class="grid-slot" style="--team-accent:{accent};" title="{html.escape(team)}">'
            f'<span class="grid-pos">P{position}</span>'
            f'<span class="grid-code">{html.escape(code_up)}</span>'
            f'<span class="grid-name">{surname}</span>'
            f'<span class="grid-num">#{number}</span></div>'
        )
    st.markdown(f'<div class="grid-stage">{"".join(slots)}</div>', unsafe_allow_html=True)


def compute_model_consensus(model_predictions: dict, model_names: list) -> dict:
    """Compare the winners/podiums of the available models (lead model = first name)."""
    rows = []
    for name in model_names:
        frame = model_predictions[name].sort_values("predicted_rank").reset_index(drop=True)
        top3 = [str(code).upper() for code in frame["driver_code"].head(3)]
        first = float(frame.loc[0, "race_win_probability"])
        second = float(frame.loc[1, "race_win_probability"]) if len(frame) > 1 else 0.0
        rows.append({"model": name, "winner": top3[0], "top3": top3, "margin": first - second})
    lead_winner = rows[0]["winner"]
    agree = sum(1 for row in rows if row["winner"] == lead_winner)
    overlap = len(set.intersection(*[set(row["top3"]) for row in rows])) if rows else 0
    return {"rows": rows, "lead_winner": lead_winner, "agree": agree,
            "total": len(rows), "overlap": overlap}


def render_consensus_table(consensus: dict):
    rows_html = []
    for row in consensus["rows"]:
        chips = "".join(
            f'<span class="cons-chip {"win" if i == 0 else ""}">P{i + 1} {html.escape(code)}</span>'
            for i, code in enumerate(row["top3"])
        )
        agrees = row["winner"] == consensus["lead_winner"]
        badge = (
            '<span class="cons-badge ok">SAME WINNER</span>' if agrees
            else '<span class="cons-badge diff">DIFFERENT WINNER</span>'
        )
        rows_html.append(
            f'<div class="cons-row"><div class="cons-model">{html.escape(row["model"])}</div>'
            f'<div>{chips}</div>{badge}</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def build_consensus_chart(model_predictions: dict, model_names: list, top_n: int = 8):
    """Grouped bars: relative score of the leading drivers, side by side for each model."""
    frames = []
    for name in model_names:
        part = model_predictions[name][["driver_code", "race_win_probability"]].copy()
        part["Model"] = name
        frames.append(part)
    long = pd.concat(frames, ignore_index=True)
    leaders = (
        long.sort_values("race_win_probability", ascending=False)
        .groupby("Model").head(top_n)["driver_code"].unique().tolist()
    )
    long = long[long["driver_code"].isin(leaders)].copy()
    order = (
        long.groupby("driver_code")["race_win_probability"].mean()
        .sort_values(ascending=False).index.tolist()
    )
    fig = px.bar(
        long, x="driver_code", y="race_win_probability", color="Model", barmode="group",
        category_orders={"driver_code": order, "Model": model_names},
        color_discrete_map={
            "Gradient Boosting": "#E10600",
            "Random Forest": "#55B8F2",
            "Linear Regression": "#F5C542",
        },
        labels={"driver_code": "Driver", "race_win_probability": "Win chance"},
    )
    fig.update_layout(
        template="plotly_dark", height=380, margin=dict(l=8, r=8, t=18, b=8),
        yaxis_tickformat=".0%", xaxis_title="", legend_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_empty_results_state(grid_ready: bool):
    if grid_ready:
        icon, title, body = "🏁", "Grid locked in. Ready to race?", \
            "Press <b>Predict Race – All Three Models</b> above to see the podium, charts and model consensus."
    else:
        icon, title, body = "🚦", "Your prediction will appear here", \
            "Choose a circuit, build a starting grid (manual, top-5 + historical fill, or random), then run the models."
    st.markdown(
        f'<div class="empty-state"><div class="big">{icon}</div><b>{title}</b><br>{body}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# V4 redesign layer (Historical Performance style). Prediction logic unchanged.
# ---------------------------------------------------------------------------
try:
    import sys as _sys
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    import for1sight_shared as F  # shared race results, logos, image resizing
except Exception:  # the page still works without the shared helpers
    F = None

PA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,700;0,800;0,900;1,800;1,900&family=Titillium+Web:wght@400;600;700;900&display=swap');
.pa-hero{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:18px 24px;border:1px solid #273245;border-left:5px solid #E10600;
  border-radius:16px;background:linear-gradient(110deg,rgba(225,6,0,.18),rgba(17,24,38,.95) 58%);margin-bottom:14px;}
.pa-hero .k{color:#ff5a5a;font-size:.7rem;font-weight:900;letter-spacing:.2em;}
.pa-hero h1{margin:.15rem 0 .2rem;padding:0;font-family:'Exo 2',sans-serif;font-size:2rem;font-weight:900;font-style:italic;color:#fff;text-transform:uppercase;line-height:1.05;}
.pa-hero .s{color:#AEB9C9;font-size:.9rem;max-width:760px;}
.pa-chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.7rem;}
.pa-chips span{display:inline-flex;align-items:center;gap:.35rem;padding:.25rem .7rem;border-radius:999px;font-size:.72rem;font-weight:800;letter-spacing:.05em;
  color:#DDE4EE;border:1px solid rgba(148,163,184,.22);background:rgba(255,255,255,.05);}
.pa-chips span b{font-family:'Exo 2',sans-serif;color:#fff;font-size:.85rem;}
.pa-hero .lights{display:flex;gap:7px;padding:9px 12px;border-radius:12px;background:rgba(0,0,0,.35);border:1px solid #2b3445;}
.pa-hero .lights i{width:16px;height:16px;border-radius:50%;background:#E10600;box-shadow:0 0 10px rgba(225,6,0,.8);}
.stepper{margin:.2rem 0 .4rem !important;}
.stepper .step{padding:.45rem .8rem !important;}
.pa-sec{display:flex;align-items:center;gap:.7rem;margin:2rem 0 .9rem;}
.pa-sec::before{content:"";width:4px;height:26px;background:#E10600;border-radius:2px;}
.pa-sec .ic{width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;flex:0 0 auto;
  background:linear-gradient(135deg,rgba(225,6,0,.95),rgba(150,4,0,.95));box-shadow:0 3px 10px rgba(225,6,0,.3);}
.pa-sec .ic svg{width:18px;height:18px;}
.pa-sec h3{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-size:1.3rem;font-weight:800;font-style:italic;color:#fff;text-transform:uppercase;letter-spacing:.05em;}
.pa-sec small{color:#9AA8BA;font-size:.85rem;align-self:flex-end;padding-bottom:.2rem;}
[class*="st-key-pacard_"]{background:rgba(18,22,31,.86);border:1px solid rgba(148,163,184,.18);border-radius:16px;padding:14px 16px 8px;gap:.55rem;}
[class*="st-key-pacard_"] [data-testid="stPlotlyChart"]{background:transparent !important;border:none !important;}
.pa-ct{display:flex;align-items:baseline;gap:.6rem;white-space:nowrap;overflow:hidden;height:22px;}
.pa-ct b{font-size:.74rem;letter-spacing:.15em;text-transform:uppercase;color:#C9D3E1;font-weight:800;}
.pa-ct span{font-size:.78rem;color:#7F8EA3;overflow:hidden;text-overflow:ellipsis;}
.pa-facts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));grid-auto-rows:1fr;gap:.6rem;height:420px;}
.pa-fact{background:rgba(26,32,45,.92);border:1px solid rgba(148,163,184,.18);border-left:3px solid #E10600;border-radius:12px;padding:.7rem .9rem;
  display:flex;flex-direction:column;justify-content:center;}
.pa-fact small{font-size:.62rem;letter-spacing:.14em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.pa-fact b{font-family:'Exo 2',sans-serif;font-size:1.4rem;font-weight:900;color:#fff;line-height:1.15;margin:.15rem 0;}
.pa-fact span{font-size:.74rem;color:#8EA0B5;}
.pa-teams{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem;}
.pa-team{position:relative;display:flex;flex-direction:column;gap:.45rem;padding:.6rem .7rem;border-radius:12px;overflow:hidden;
  border:1px solid color-mix(in srgb,var(--tc) 40%,rgba(148,163,184,.18));
  background:linear-gradient(135deg,color-mix(in srgb,var(--tc) 22%,transparent),rgba(26,32,45,.95) 70%);}
.pa-team .th{display:flex;align-items:center;gap:.5rem;}
.pa-team .th img{height:22px;max-width:60px;object-fit:contain;filter:drop-shadow(0 0 4px rgba(255,255,255,.25));}
.pa-team .th b{font-size:.78rem;color:#fff;letter-spacing:.03em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pa-team .ds{display:grid;grid-template-columns:1fr 1fr;gap:.4rem;}
.pa-drv{display:flex;align-items:center;gap:.45rem;background:rgba(0,0,0,.22);border-radius:9px;padding:.25rem .4rem;min-width:0;}
.pa-drv img{width:38px;height:38px;border-radius:50%;object-fit:cover;object-position:top center;background:rgba(255,255,255,.06);flex:0 0 auto;}
.pa-drv div{display:flex;flex-direction:column;line-height:1.1;min-width:0;}
.pa-drv div b{font-family:'Exo 2',sans-serif;color:#fff;font-size:.9rem;}
.pa-drv div span{color:#8EA0B5;font-size:.66rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.grid-stage{grid-template-columns:repeat(4,minmax(0,1fr)) !important;max-width:none !important;column-gap:1rem !important;}
.grid-stage .grid-slot{height:38px !important;}
.grid-stage .grid-slot:nth-child(odd){margin-bottom:10px !important;}
.grid-stage .grid-slot:nth-child(even){margin-top:10px !important;}
@media (max-width:900px){.grid-stage{grid-template-columns:repeat(2,minmax(0,1fr)) !important;}}
.pa-podium{display:flex;align-items:flex-end;gap:.9rem;margin-bottom:.6rem;}
.pa-step{position:relative;flex:1 1 0;min-width:0;border-radius:14px 14px 10px 10px;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end;
  background:linear-gradient(180deg,color-mix(in srgb,var(--tc) 26%,transparent),rgba(26,32,45,.95) 78%);
  border:1px solid color-mix(in srgb,var(--tc) 45%,rgba(148,163,184,.18));border-bottom:4px solid var(--medal);}
.pa-step .lg{position:absolute;top:.75rem;left:.9rem;height:32px;max-width:100px;object-fit:contain;filter:drop-shadow(0 0 6px rgba(255,255,255,.28));}
.pa-step .pp{position:absolute;top:.5rem;right:.8rem;font-family:'Exo 2',sans-serif;font-size:2.3rem;font-weight:900;font-style:italic;color:var(--medal);line-height:1;}
.pa-step .bd{display:flex;align-items:flex-end;gap:.6rem;padding:0 .9rem .8rem;}
.pa-step .bd img{height:128px;width:auto;object-fit:contain;flex:0 0 auto;}
.pa-step .nm{min-width:0;padding-bottom:.1rem;}
.pa-step .nm span{display:block;font-size:.8rem;color:#cfd8e6;}
.pa-step .nm b{display:block;font-family:'Exo 2',sans-serif;font-size:1.25rem;color:#fff;text-transform:uppercase;line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pa-step .tm{font-size:.78rem;color:var(--tc);font-weight:800;filter:brightness(1.35);margin-top:.15rem;}
.pa-step .sc{font-size:.78rem;color:#cfd8e6;margin-top:.35rem;}
.pa-step .sc b{font-family:'Exo 2',sans-serif;color:#fff;font-size:1rem;}
/* ---- round 2: circuit facts with icons ---- */
.pa-facts{height:420px;}
.pa-fact{position:relative;flex-direction:row;align-items:center;justify-content:flex-start;gap:.8rem;overflow:hidden;
  border:1px solid rgba(148,163,184,.16);border-radius:12px;background:linear-gradient(135deg,rgba(225,6,0,.12),rgba(26,32,45,.96) 58%);}
.pa-fact::after{content:"";position:absolute;left:0;right:0;bottom:0;height:2px;background:linear-gradient(90deg,#E10600,transparent 70%);}
.pa-fact .fi{width:40px;height:40px;border-radius:11px;display:grid;place-items:center;flex:0 0 auto;color:#FF4D45;
  background:rgba(225,6,0,.13);border:1px solid rgba(225,6,0,.38);}
.pa-fact .fi svg{width:21px;height:21px;}
.pa-fact .fx{display:flex;flex-direction:column;min-width:0;}
.pa-fact b{font-size:1.3rem;}
/* keep the 3 x 2 fact grid inside its 420px card: rows may not grow past their share */
.pa-facts{grid-auto-rows:unset;grid-template-rows:repeat(3,minmax(0,1fr));}
.pa-fact{min-height:0;padding:.55rem .85rem;}
.pa-fact small,.pa-fact b,.pa-fact span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
/* ---- round 2: plain (non-staggered) starting grid ---- */
.grid-stage{row-gap:.55rem !important;margin:.4rem 0 1rem !important;}
.grid-stage .grid-slot,.grid-stage .grid-slot:nth-child(odd),.grid-stage .grid-slot:nth-child(even){margin:0 !important;height:42px !important;}
/* ---- round 2: podium chips ---- */
.pa-step .chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.55rem;}
.pa-chip{display:flex;flex-direction:column;padding:.3rem .6rem;border-radius:9px;line-height:1.15;
  background:rgba(0,0,0,.32);border:1px solid rgba(148,163,184,.22);}
.pa-chip.ms{border-color:color-mix(in srgb,var(--medal) 60%,transparent);background:color-mix(in srgb,var(--medal) 12%,rgba(0,0,0,.3));}
.pa-chip small{font-size:.56rem;letter-spacing:.14em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.pa-chip b{font-family:'Exo 2',sans-serif;font-size:1.02rem;color:#fff;font-weight:900;white-space:nowrap;}
.pa-chip b i{font-style:normal;font-size:.72rem;margin-left:.35rem;font-weight:800;}
.pa-chip .up{color:#2ECC71}.pa-chip .dn{color:#F05A67}.pa-chip .eq{color:#9AA8BA}
/* ---- round 2: decorated KPI cards ---- */
.pa-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem;margin:.1rem 0 .4rem;}
.pa-kpi{position:relative;overflow:hidden;display:flex;flex-direction:column;gap:.35rem;padding:.85rem 1rem .9rem 1.1rem;border-radius:14px;min-height:150px;
  border:1px solid color-mix(in srgb,var(--ac) 35%,rgba(148,163,184,.16));
  background:linear-gradient(135deg,color-mix(in srgb,var(--ac) 17%,transparent),rgba(22,28,40,.96) 62%);}
.pa-kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--ac);}
.pa-kpi .kh{display:flex;align-items:center;gap:.5rem;}
.pa-kpi .kh i{width:28px;height:28px;border-radius:8px;display:grid;place-items:center;flex:0 0 auto;color:var(--ac);
  background:color-mix(in srgb,var(--ac) 18%,transparent);border:1px solid color-mix(in srgb,var(--ac) 40%,transparent);}
.pa-kpi .kh i svg{width:16px;height:16px;}
.pa-kpi .kh small{font-size:.64rem;letter-spacing:.15em;text-transform:uppercase;color:#AEB9C9;font-weight:800;}
.pa-kpi .kv{font-family:'Exo 2',sans-serif;font-size:1.6rem;font-weight:900;color:#fff;line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pa-kpi .kf{font-size:.74rem;color:#8EA0B5;line-height:1.35;}
.pa-kpi .kf b{color:#DDE4EE;}
.pa-kpi.has-face{padding-right:96px;}
.pa-kpi .face{position:absolute;right:.2rem;bottom:0;height:118px;width:auto;object-fit:contain;filter:drop-shadow(0 4px 10px rgba(0,0,0,.5));}
.pa-meter{display:flex;gap:2px;height:8px;border-radius:5px;overflow:hidden;background:rgba(148,163,184,.14);margin-top:auto;}
.pa-meter span{display:block;height:100%;}
.pa-mchips{display:flex;flex-wrap:wrap;gap:.3rem;margin-top:auto;}
.pa-mchips span{font-size:.68rem;font-weight:800;padding:.15rem .45rem;border-radius:6px;color:#DDE4EE;background:rgba(255,255,255,.06);border:1px solid rgba(148,163,184,.22);}
.pa-mchips span.on{color:#0B0F16;background:var(--ac);border-color:var(--ac);}
.pa-ticks{display:grid;grid-template-columns:repeat(22,1fr);gap:2px;margin-top:auto;}
.pa-ticks span{height:10px;border-radius:2px;background:rgba(148,163,184,.18);}
.pa-ticks span.on{background:var(--ac);box-shadow:0 0 8px var(--ac);}
/* ---- round 2: grid-to-finish movers panel ---- */
.pa-movers{display:grid;grid-template-columns:1fr 1fr;gap:.7rem;}
.pa-mv{position:relative;overflow:hidden;border-radius:14px;padding:.8rem .9rem;height:176px;box-sizing:border-box;display:flex;flex-direction:column;gap:.25rem;
  border:1px solid color-mix(in srgb,var(--mc) 45%,transparent);background:linear-gradient(160deg,color-mix(in srgb,var(--mc) 20%,transparent),rgba(22,28,40,.96) 62%);}
.pa-mv small{font-size:.62rem;letter-spacing:.15em;text-transform:uppercase;color:#AEB9C9;font-weight:800;}
.pa-mv .big{position:absolute;right:.8rem;top:.4rem;font-family:'Exo 2',sans-serif;font-size:2.3rem;font-weight:900;font-style:italic;color:var(--mc);line-height:1;}
.pa-mv .who{display:flex;align-items:center;gap:.65rem;margin-top:.45rem;min-width:0;}
.pa-mv .who img{width:58px;height:58px;border-radius:50%;object-fit:cover;object-position:top center;flex:0 0 auto;
  border:2px solid var(--tc);background:rgba(255,255,255,.06);}
.pa-mv .who div{min-width:0;}
.pa-mv .who b{display:block;font-family:'Exo 2',sans-serif;font-size:1.35rem;color:#fff;line-height:1;}
.pa-mv .who span{display:block;font-size:.72rem;color:#9AA8BA;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pa-mv .route{display:flex;align-items:center;gap:.5rem;margin-top:auto;font-family:'Exo 2',sans-serif;font-weight:900;color:#fff;font-size:1rem;}
.pa-mv .route em{position:relative;flex:1;height:2px;background:linear-gradient(90deg,rgba(255,255,255,.2),var(--mc));}
.pa-mv .route em::after{content:"";position:absolute;right:-2px;top:-5px;border-left:8px solid var(--mc);border-top:6px solid transparent;border-bottom:6px solid transparent;}
.pa-mv.none{justify-content:center;align-items:center;text-align:center;color:#9AA8BA;font-size:.85rem;}
.pa-splitcard{background:rgba(18,22,31,.86);border:1px solid rgba(148,163,184,.18);border-radius:16px;padding:14px 16px;}
.pa-split{display:flex;gap:3px;height:14px;border-radius:7px;overflow:hidden;margin:.55rem 0 .7rem;}
.pa-split span{display:block;height:100%;}
.pa-split-leg{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5rem;}
.pa-split-leg div{display:flex;flex-direction:column;line-height:1.15;}
.pa-split-leg small{font-size:.6rem;letter-spacing:.13em;text-transform:uppercase;color:#9AA8BA;font-weight:800;display:flex;align-items:center;gap:.3rem;}
.pa-split-leg small i{width:8px;height:8px;border-radius:2px;display:inline-block;}
.pa-split-leg b{font-family:'Exo 2',sans-serif;font-size:1.35rem;font-weight:900;color:#fff;}
@media (max-width:1100px){.pa-kpis{grid-template-columns:repeat(2,minmax(0,1fr));}}
.pa-note{margin:.2rem 0 1rem;padding:.8rem 1rem;border-radius:12px;font-size:.9rem;line-height:1.45;color:#F3E3B5;
  background:linear-gradient(135deg,rgba(245,197,66,.14),rgba(26,32,45,.92) 70%);border:1px solid rgba(245,197,66,.45);}
.pa-note b{color:#FFD873;}
@media (max-width:1100px){.pa-teams{grid-template-columns:repeat(2,minmax(0,1fr));}.pa-facts{height:auto;}}
@media (max-width:700px){.pa-podium{flex-direction:column;align-items:stretch}.pa-step{min-height:0!important}}
</style>
"""

_PA_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{}</svg>'
PA_ICONS = {
    "01": '<path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.4"/>',
    "02": '<circle cx="9" cy="8" r="3.2"/><circle cx="17" cy="9" r="2.6"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M14.5 14.6c3.3-.6 6.5 1.6 6.5 5.4"/>',
    "03": '<rect x="3.5" y="4" width="17" height="16" rx="2"/><path d="M3.5 9.5h17M3.5 15h17M12 4v16"/>',
    "04": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7M10 17h4"/>',
    "05": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "06": '<path d="M3 6h5c4 0 4 12 8 12h5M3 18h5c2 0 3-3 4-6"/>',
    "07": '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
    "08": '<path d="M5 4h11l3 3v13H5z"/><path d="M9 10h6M9 14h6"/>',
}


PA_FACT_ICONS = {
    "length": '<path d="M3 17l14-14 4 4-14 14z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "laps": '<path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/>',
    "distance": '<circle cx="6" cy="18" r="2.2"/><circle cx="18" cy="6" r="2.2"/><path d="M8 18h6a4 4 0 0 0 0-8h-4a4 4 0 0 1 0-8h6"/>',
    "first": '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "data": '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v13c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-13M4.5 12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>',
    "winner": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7"/>',
    "trophy": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7"/>',
    "gap": '<path d="M4 18V9M10 18V5M16 18v-5M2 21h20"/>',
    "agree": '<path d="M20 6L9 17l-5-5"/>',
    "grid": '<rect x="4" y="3.5" width="6" height="7" rx="1"/><rect x="14" y="8" width="6" height="7" rx="1"/><rect x="4" y="14" width="6" height="7" rx="1"/>',
}
PA_MODEL_SHORT = {"Gradient Boosting": "GB", "Random Forest": "RF", "Linear Regression": "LR"}

_display_driver_name_fastf1 = display_driver_name


@st.cache_data(show_spinner=False)
def _roster_full_names(season: int) -> dict:
    """Driver code -> full name from the saved season roster (used when FastF1 is unavailable)."""
    if F is None:
        return {}
    try:
        roster_json = F.get_season_roster(int(season)) or {}
    except Exception:
        return {}
    return {str(d.get("name_acronym", "")).upper(): f"{d.get('first_name', '')} {d.get('last_name', '')}".strip()
            for drivers in roster_json.values() for d in drivers if d.get("name_acronym")}


def display_driver_name(code: str, driver_lookup: dict):
    """FastF1 full name first; the saved 2026 roster as a fallback so names and headshots still resolve offline."""
    name = _display_driver_name_fastf1(code, driver_lookup)
    if name == str(code).upper():
        name = _roster_full_names(TARGET_SEASON_ROSTER).get(str(code).upper(), name)
    return name


def section_heading(number: str, title: str, note: str = ""):
    """Section header in the dashboard-wide style (icon badge, uppercase italic title, short note)."""
    icon = PA_ICONS.get(str(number), PA_ICONS["05"])
    st.markdown(f'<div class="pa-sec"><span class="ic">{_PA_SVG.format(icon)}</span><h3>{html.escape(title)}</h3>'
                f'<small>{html.escape(note)}</small></div>', unsafe_allow_html=True)


def pa_card_title(title: str, sub: str = ""):
    st.markdown(f'<div class="pa-ct"><b>{html.escape(title)}</b><span>{html.escape(sub)}</span></div>', unsafe_allow_html=True)


def pa_image_uri(path, width: int = 240) -> str:
    """Down-scaled cached data URI (keeps the page light even with 3 MB headshots)."""
    if not path:
        return ""
    if F is not None:
        try:
            return F.image_uri(path, width)
        except Exception:
            pass
    mime = mimetypes.guess_type(Path(path).name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def pa_headshot(code: str, driver_lookup: dict, width: int = 160) -> str:
    name = display_driver_name(code, driver_lookup)
    return pa_image_uri(find_local_asset("headshots", name, asset_year=TARGET_SEASON_ROSTER), width)


def pa_logo(team: str, width: int = 160) -> str:
    return pa_image_uri(find_local_asset("logos", str(team), asset_year=TARGET_SEASON_ROSTER), width)


# ---------- circuit map + facts --------------------------------------------------
PA_GEOJSON = ROOT / "for1sight_warehouse" / "f1_circuits.geojson"
PA_GEOJSON_URL = "https://raw.githubusercontent.com/bacinger/f1-circuits/master/f1-circuits.geojson"


@st.cache_data(ttl=86400, show_spinner=False)
def pa_circuit_outlines():
    data = None
    if PA_GEOJSON.exists():
        try:
            data = json.loads(PA_GEOJSON.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
    if data is None:
        try:
            import requests
            res = requests.get(PA_GEOJSON_URL, timeout=20)
            res.raise_for_status()
            data = res.json()
            PA_GEOJSON.write_text(json.dumps(data), encoding="utf-8")
        except Exception:
            return []
    out = []
    for feat in (data or {}).get("features", []):
        geom = feat.get("geometry") or {}
        kind = geom.get("type")
        lines = [geom.get("coordinates") or []] if kind == "LineString" else (geom.get("coordinates") or [] if kind in ("MultiLineString", "Polygon") else [])
        pts = [p for line in lines for p in line if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 5:
            continue
        out.append((lines, float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])), feat.get("properties") or {}))
    return out


def pa_outline_for(lat, lon, max_km: float = 6.0):
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        return None
    best, best_km = None, max_km
    for item in pa_circuit_outlines():
        _, clon, clat, _ = item
        km = float(np.hypot((clat - lat) * 111.0, (clon - lon) * 111.0 * np.cos(np.radians(lat))))
        if km < best_km:
            best, best_km = item, km
    return best


def pa_mapbox_token() -> str:
    import os
    try:
        token = st.secrets.get("MAPBOX_TOKEN", "") or ""
    except Exception:
        token = ""
    return str(token or os.environ.get("MAPBOX_TOKEN", "")).strip()


@st.cache_data(ttl=3600, show_spinner=False)
def pa_event_facts(event_norm: str, seasons: tuple) -> dict:
    """Circuit location, laps and most recent winner for a catalogue event (from the Jolpica results snapshots)."""
    facts = {"lat": None, "lon": None, "circuit": "", "locality": "", "country": "", "laps": None,
             "winner": None, "winner_year": None, "winner_team": ""}
    if F is None:
        return facts
    for year in sorted(seasons, reverse=True):
        try:
            races = F.fetch_api_results(int(year)) or []
        except Exception:
            continue
        for race in races:
            if normalize_event_name(race.get("raceName", "")) != event_norm:
                continue
            loc = (race.get("Circuit") or {}).get("Location") or {}
            results = race.get("Results") or []
            if facts["lat"] is None:
                try:
                    facts.update(lat=float(loc.get("lat")), lon=float(loc.get("long")))
                except (TypeError, ValueError):
                    pass
                facts.update(circuit=(race.get("Circuit") or {}).get("circuitName", ""), locality=loc.get("locality", ""),
                             country=loc.get("country", ""))
            if results and facts["winner"] is None:
                win = next((r for r in results if str(r.get("position")) == "1"), results[0])
                facts.update(winner=(win.get("Driver") or {}).get("code") or (win.get("Driver") or {}).get("familyName"),
                             winner_year=int(year), winner_team=(win.get("Constructor") or {}).get("name", ""),
                             laps=max(int(r.get("laps") or 0) for r in results))
            if facts["lat"] is not None and facts["winner"] is not None:
                return facts
    return facts


def pa_circuit_map(facts: dict, outline) -> None:
    lat, lon = facts.get("lat"), facts.get("lon")
    if lat is None or lon is None:
        st.info("Circuit coordinates are not available for this Grand Prix.")
        return
    use_map = hasattr(go, "Scattermap")
    trace = go.Scattermap if use_map else go.Scattermapbox
    fig = go.Figure()
    if outline:
        lines = outline[0]
        for line in lines:
            xs, ys = [p[0] for p in line], [p[1] for p in line]
            fig.add_trace(trace(lon=xs, lat=ys, mode="lines", line=dict(width=10, color="rgba(225,6,0,.25)"), hoverinfo="skip", showlegend=False))
            fig.add_trace(trace(lon=xs, lat=ys, mode="lines", line=dict(width=3.5, color="#FF2A1F"), hoverinfo="skip", showlegend=False))
        all_x = [p[0] for line in lines for p in line]
        all_y = [p[1] for line in lines for p in line]
        centre = dict(lon=(min(all_x) + max(all_x)) / 2, lat=(min(all_y) + max(all_y)) / 2)
        span = max((max(all_x) - min(all_x)) * np.cos(np.radians(centre["lat"])), max(all_y) - min(all_y), 0.004)
        zoom = float(np.clip(np.log2(360 / span) - 1.15, 11, 16.5))
        sf = lines[0][0]
        fig.add_trace(trace(lon=[sf[0]], lat=[sf[1]], mode="markers", marker=dict(size=13, color="#FFFFFF"),
                            hovertemplate=f"<b>{html.escape(facts.get('circuit') or '')}</b><br>Start / finish line<extra></extra>",
                            showlegend=False))
    else:
        centre, zoom = dict(lon=lon, lat=lat), 13.4
        fig.add_trace(trace(lon=[lon], lat=[lat], mode="markers", marker=dict(size=14, color="#FF2A1F"),
                            hovertemplate=f"<b>{html.escape(facts.get('circuit') or '')}</b><extra></extra>", showlegend=False))
    token = pa_mapbox_token()
    if token:
        tiles = f"https://api.mapbox.com/styles/v1/mapbox/dark-v11/tiles/256/{{z}}/{{x}}/{{y}}@2x?access_token={token}"
        layout = dict(style="white-bg", center=centre, zoom=zoom,
                      layers=[dict(below="traces", sourcetype="raster", sourceattribution="© Mapbox © OpenStreetMap", source=[tiles])])
    else:
        layout = dict(style="carto-darkmatter", center=centre, zoom=zoom, layers=[])
    fig.update_layout(**({"map": layout} if use_map else {"mapbox": layout}))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8")))
    st.plotly_chart(fig, use_container_width=True, key="pa_circuit_map", config={"displaylogo": False, "scrollZoom": True})


def pa_circuit_facts(facts: dict, outline, seasons_label: str, catalogue_size: int) -> None:
    props = outline[3] if outline else {}
    length = None
    if props.get("length"):
        length = float(props["length"]) / 1000 if float(props["length"]) > 100 else float(props["length"])
    laps = facts.get("laps")
    _seasons = [x.strip() for x in str(seasons_label or "").replace("–", ",").split(",") if x.strip()]
    cards = [
        ("Track length", f"{length:.3f} km" if length else "—", "one lap of the circuit"),
        ("Race laps", f"{laps}" if laps else "—", f"latest race ({facts.get('winner_year') or '—'})"),
        ("Race distance", f"≈ {laps * length:.1f} km" if laps and length else "—", "laps × track length"),
        ("First Grand Prix", f"{props.get('firstgp')}" if props.get("firstgp") else "—", f"circuit opened {props.get('opened')}" if props.get("opened") else ""),
        ("Seasons in data", f"{len(_seasons)} season{'s' if len(_seasons) != 1 else ''}" if _seasons else "—",
         " · ".join(_seasons) if _seasons else f"{catalogue_size} events in the catalogue"),
        ("Last winner here", f"{facts.get('winner') or '—'}" + (f" · {facts['winner_year']}" if facts.get("winner_year") else ""),
         html.escape(str(facts.get("winner_team") or ""))),
    ]
    icons = [PA_FACT_ICONS[k] for k in ("length", "laps", "distance", "first", "data", "winner")]
    st.markdown('<div class="pa-facts">' + "".join(
        f'<div class="pa-fact"><div class="fi">{_PA_SVG.format(ic)}</div><div class="fx"><small>{k}</small>'
        f'<b>{html.escape(str(v))}</b><span>{s}</span></div></div>' for (k, v, s), ic in zip(cards, icons)) + "</div>",
        unsafe_allow_html=True)


# ---------- 02 lineup ----------------------------------------------------------
def render_team_lineup(codes: list, driver_lookup: dict, roster_asof: pd.DataFrame) -> None:
    teams: dict[str, list] = {}
    for code in codes:
        try:
            team = str(roster_asof.loc[code, "constructor"])
        except (KeyError, TypeError):
            team = "Unknown"
        teams.setdefault(team, []).append(code)
    cards = []
    for team, members in teams.items():
        accent = team_accent_colour(team)
        logo = pa_logo(team, 140)
        logo_html = f'<img src="{html.escape(logo, quote=True)}" alt="">' if logo else ""
        drivers = []
        for code in members:
            info = driver_lookup.get(code, {})
            full = display_driver_name(code, driver_lookup)
            face = pa_headshot(code, driver_lookup, 110)
            num = str(info.get("DriverNumber") or "")
            img = f'<img src="{html.escape(face, quote=True)}" alt="">' if face else '<img alt="">'
            drivers.append(f'<div class="pa-drv" title="{html.escape(full, quote=True)}">{img}<div><b>{html.escape(code)}</b>'
                           f'<span>{"#" + html.escape(num) + " · " if num else ""}{html.escape(full.split()[-1] if full else code)}</span></div></div>')
        cards.append(f'<div class="pa-team" style="--tc:{accent}"><div class="th">{logo_html}<b>{html.escape(team)}</b></div>'
                     f'<div class="ds">{"".join(drivers)}</div></div>')
    st.markdown(f'<div class="pa-teams">{"".join(cards)}</div>', unsafe_allow_html=True)


# ---------- 04 podium ------------------------------------------------------------
def pa_podium_chips(finish: int, score: float, start: int) -> str:
    delta = start - finish
    cls, txt = ("up", f"▲{delta}") if delta > 0 else (("dn", f"▼{-delta}") if delta < 0 else ("eq", "="))
    return ('<div class="chips">'
            f'<div class="pa-chip ms"><small>Win chance</small><b>{score:.1%}</b></div>'
            f'<div class="pa-chip"><small>Grid → finish</small><b>P{start} → P{finish}<i class="{cls}">{txt}</i></b></div>'
            '</div>')


def pa_kpi(icon: str, label: str, value: str, foot: str, accent: str, extra: str = "", face: str = "") -> str:
    face_html = f'<img class="face" src="{html.escape(face, quote=True)}" alt="">' if face else ""
    return (f'<div class="pa-kpi{" has-face" if face else ""}" style="--ac:{accent}">{face_html}'
            f'<div class="kh"><i>{_PA_SVG.format(PA_FACT_ICONS[icon])}</i><small>{html.escape(label)}</small></div>'
            f'<div class="kv">{value}</div><div class="kf">{foot}</div>{extra}</div>')


def render_prediction_kpis(lead_result: pd.DataFrame, consensus: dict, driver_lookup: dict, roster_asof: pd.DataFrame) -> None:
    rows = lead_result.sort_values("predicted_rank").reset_index(drop=True)
    win, second = rows.iloc[0], rows.iloc[1] if len(rows) > 1 else rows.iloc[0]
    code = str(win["driver_code"]).upper()
    code2 = str(second["driver_code"]).upper()
    try:
        team = str(roster_asof.loc[code, "constructor"])
    except (KeyError, TypeError):
        team = "Unknown"
    try:
        team2 = str(roster_asof.loc[code2, "constructor"])
    except (KeyError, TypeError):
        team2 = "Unknown"
    tc = team_accent_colour(team)
    full = display_driver_name(code, driver_lookup)
    first, last = (full.rsplit(" ", 1) if " " in full else ("", full))
    s1, s2 = float(win["race_win_probability"]), float(second["race_win_probability"])
    start = int(win["starting_grid"])
    gained = start - 1
    cards = [
        pa_kpi("trophy", "Predicted winner", html.escape(last.upper()), f"{html.escape(first)} · {html.escape(team)}", tc,
               face=pa_headshot(code, driver_lookup, 220)),
        pa_kpi("gap", "Win-chance margin", f"{s1 - s2:.1%}",
               f"<b>{html.escape(code)}</b> {s1:.1%} vs <b>{html.escape(code2)}</b> {s2:.1%} · lead model", "#F5C542",
               extra=(f'<div class="pa-meter"><span style="width:{s1 / max(s1 + s2, 1e-9) * 100:.1f}%;background:{tc}"></span>'
                      f'<span style="flex:1;background:{team_accent_colour(team2)}"></span></div>')),
        pa_kpi("agree", "Model agreement", f"{consensus['agree']}/{consensus['total']} models",
               f"pick <b>{html.escape(consensus['lead_winner'])}</b> to win · {consensus['overlap']}/3 podium drivers shared", "#55B8F2",
               extra='<div class="pa-mchips">' + "".join(
                   f'<span class="{"on" if r["winner"] == consensus["lead_winner"] else ""}">'
                   f'{PA_MODEL_SHORT.get(r["model"], r["model"][:2])} · {html.escape(r["winner"])}</span>' for r in consensus["rows"]) + "</div>"),
        pa_kpi("grid", "Winner starts from", f"P{start}",
               ("converts pole into the win" if gained == 0 else f"gains <b>{gained}</b> place{'s' if gained != 1 else ''} to win")
               + " · slot on your grid", "#2ECC71",
               extra='<div class="pa-ticks">' + "".join(
                   f'<span class="{"on" if i == start else ""}"></span>' for i in range(1, 23)) + "</div>"),
    ]
    st.markdown(f'<div class="pa-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_prediction_podium(lead_result: pd.DataFrame, driver_lookup: dict, roster_asof: pd.DataFrame) -> None:
    rows = lead_result.head(3).reset_index(drop=True)
    medals = {1: "#F5C542", 2: "#C9D1DC", 3: "#D08A52"}
    heights = {1: 250, 2: 222, 3: 196}
    blocks = []
    for pos in (2, 1, 3):
        if pos > len(rows):
            continue
        row = rows.iloc[pos - 1]
        code = str(row["driver_code"]).upper()
        try:
            team = str(roster_asof.loc[code, "constructor"])
        except (KeyError, TypeError):
            team = "Unknown"
        full = display_driver_name(code, driver_lookup)
        first, last = (full.rsplit(" ", 1) + [""])[:2] if " " in full else ("", full)
        face = pa_headshot(code, driver_lookup, 260)
        logo = pa_logo(team, 160)
        blocks.append(
            f'<div class="pa-step" style="--tc:{team_accent_colour(team)};--medal:{medals[pos]};min-height:{heights[pos]}px">'
            + (f'<img class="lg" src="{html.escape(logo, quote=True)}" alt="">' if logo else "")
            + f'<div class="pp">P{pos}</div><div class="bd">'
            + (f'<img src="{html.escape(face, quote=True)}" alt="">' if face else "")
            + f'<div class="nm"><span>{html.escape(first)}</span><b>{html.escape(last or code)}</b><div class="tm">{html.escape(team)}</div>'
              + pa_podium_chips(pos, float(row["race_win_probability"]), int(row["starting_grid"]))
            + '</div></div></div>')
    st.markdown(f'<div class="pa-podium">{"".join(blocks)}</div>', unsafe_allow_html=True)


# ---------- 05 charts -------------------------------------------------------------
def pa_bar_chart(result: pd.DataFrame, value_column: str, roster: pd.DataFrame, driver_lookup: dict,
                 show_all: bool, value_label: str, key: str, x_max: float | None = None, compact: bool = False) -> None:
    data = result.sort_values(value_column, ascending=False, kind="mergesort").reset_index(drop=True)
    if not show_all:
        data = data.head(10)
    codes = [str(c).upper() for c in data["driver_code"]]
    teams = []
    for c in codes:
        try:
            teams.append(str(roster.loc[c, "constructor"]))
        except (KeyError, TypeError):
            teams.append("Unknown")
    names = [display_driver_name(c, driver_lookup) for c in codes]
    labels = [f"P{i} · {c}" for i, c in enumerate(codes, start=1)]
    vals = pd.to_numeric(data[value_column], errors="coerce").fillna(0.0).tolist()
    fig = go.Figure(go.Bar(
        y=labels, x=vals, orientation="h",
        marker=dict(color=[team_accent_colour(t) for t in teams], line=dict(width=[2.5] + [0] * (len(vals) - 1), color="#FFFFFF")),
        text=[f"{v:.1%}" for v in vals], textposition="outside", textfont=dict(size=12, color="#EEF2F8"), cliponaxis=False,
        customdata=[[n, t, int(g)] for n, t, g in zip(names, teams, data["starting_grid"])],
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>" + value_label + ": %{x:.2%}<br>Starts P%{customdata[2]}<extra></extra>",
        showlegend=False))
    if compact:
        fig.update_traces(textfont=dict(size=11, color="#EEF2F8"))
    fig.update_layout(template="plotly_dark", height=(max(260, 25 * len(vals) + 50) if compact else max(300, 34 * len(vals) + 60)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Titillium Web, sans-serif", color="#C9D3E1", size=12 if compact else 13),
                      margin=dict(l=4, r=8, t=6, b=6) if compact else dict(l=8, r=60, t=10, b=8),
                      bargap=0.28, hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8", size=13)))
    fig.update_xaxes(tickformat=".0%", gridcolor="rgba(148,163,184,.08)", zeroline=False,
                     range=[0, x_max if x_max else (max(vals) * 1.18 if vals else 1)], nticks=5 if compact else None)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=11 if compact else 12))
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displaylogo": False, "displayModeBar": False})


def pa_model_bar_row(model_predictions: dict, model_names: list, value_column: str, value_label: str,
                     roster: pd.DataFrame, driver_lookup: dict, show_all: bool, key_prefix: str) -> None:
    """The three models side by side, on one shared x-axis range so bar lengths compare across models."""
    tops = {}
    for name in model_names:
        frame = model_predictions[name].copy()
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce").fillna(0.0)
        tops[name] = frame.sort_values(value_column, ascending=False, kind="mergesort").iloc[0]
    v_max = max(float(top[value_column]) for top in tops.values()) or 1.0
    cols = st.columns(len(model_names), gap="small")
    for col, name in zip(cols, model_names):
        top = tops[name]
        with col:
            with st.container(key=f"pacard_{key_prefix}_{_asset_key(name)}"):
                pa_card_title(name, f"top pick {str(top['driver_code']).upper()} · {float(top[value_column]):.1%}"
                              + (" · lead model" if name == "Gradient Boosting" else ""))
                pa_bar_chart(model_predictions[name], value_column, roster, driver_lookup, show_all, value_label,
                             f"{key_prefix}_{_asset_key(name)}", x_max=v_max * 1.32, compact=True)


def build_consensus_dot_chart(model_predictions: dict, model_names: list, roster: pd.DataFrame, top_n: int = 10):
    """One row per driver (lead model's top 10), one dot per model at its predicted position."""
    lead = model_predictions[model_names[0]].sort_values("predicted_rank")
    order = [str(c).upper() for c in lead["driver_code"].head(top_n)]
    colours = {"Gradient Boosting": "#E10600", "Random Forest": "#55B8F2", "Linear Regression": "#F5C542"}
    symbols = {"Gradient Boosting": "circle", "Random Forest": "diamond", "Linear Regression": "square"}
    fig = go.Figure()
    spread_x, spread_y = [], []
    for code in order:
        ranks = []
        for name in model_names:
            frame = model_predictions[name]
            hit = frame[frame["driver_code"].astype(str).str.upper() == code]
            if not hit.empty:
                ranks.append(int(hit.iloc[0]["predicted_rank"]))
        if ranks:
            spread_x += [min(ranks), max(ranks), None]
            spread_y += [code, code, None]
    fig.add_trace(go.Scatter(x=spread_x, y=spread_y, mode="lines", line=dict(color="rgba(238,242,248,.25)", width=6),
                             hoverinfo="skip", showlegend=False))
    for name in model_names:
        frame = model_predictions[name].copy()
        frame["code"] = frame["driver_code"].astype(str).str.upper()
        frame = frame[frame["code"].isin(order)]
        fig.add_trace(go.Scatter(x=frame["predicted_rank"], y=frame["code"], mode="markers", name=name,
                                 marker=dict(size=13, color=colours.get(name, "#AAB5C5"), symbol=symbols.get(name, "circle"),
                                             line=dict(width=1.5, color="#0F131B")),
                                 customdata=frame[["race_win_probability"]].to_numpy(),
                                 hovertemplate="<b>%{y}</b> · " + name + "<br>Predicted P%{x} · win chance %{customdata[0]:.1%}<extra></extra>"))
    fig.update_layout(template="plotly_dark", height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Titillium Web, sans-serif", color="#C9D3E1", size=13), margin=dict(l=8, r=10, t=34, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8", size=13)))
    fig.update_xaxes(title="Predicted finishing position (short bar = models agree)", dtick=1, range=[0.5, max(12, top_n + 2)],
                     gridcolor="rgba(148,163,184,.08)", zeroline=False)
    fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed", showgrid=False)
    return fig


# ---------- 06 movers panel --------------------------------------------------------
PA_SANKEY_H = 600


def pa_movers_chart_h(n_movers: int) -> int:
    return max(240, 17 * int(n_movers) + 24)


def pa_sankey_h(n_movers: int) -> int:
    """Sankey height that lines the left card up with the stacked cards on the right."""
    return 338 + pa_movers_chart_h(n_movers)
PA_GAIN, PA_LOSS, PA_SAME = "#20C997", "#F05A67", "#8291A5"


def pa_mover_card(row, title: str, colour: str, driver_lookup: dict) -> str:
    if row is None:
        return f'<div class="pa-mv none" style="--mc:{colour}"><small>{html.escape(title)}</small><div>No driver predicted</div></div>'
    code = str(row["driver_code"]).upper()
    team = str(row["constructor"])
    face = pa_headshot(code, driver_lookup, 140)
    img = f'<img src="{html.escape(face, quote=True)}" alt="">' if face else ""
    delta = int(row["positions_gained"])
    return (f'<div class="pa-mv" style="--mc:{colour};--tc:{team_accent_colour(team)}"><small>{html.escape(title)}</small>'
            f'<div class="big">{delta:+d}</div>'
            f'<div class="who">{img}<div><b>{html.escape(code)}</b><span>{html.escape(str(row["driver_name"]))}</span>'
            f'<span>{html.escape(team)}</span></div></div>'
            f'<div class="route">P{int(row["starting_grid"])}<em></em>P{int(row["predicted_rank"])}</div></div>')


def render_movers_panel(result: pd.DataFrame, roster: pd.DataFrame, driver_lookup: dict) -> None:
    movement = prepare_position_movement(result, roster, driver_lookup)
    if movement.empty:
        st.info("Position movement insights are unavailable for this prediction.")
        return
    movement["driver_name"] = movement["driver_code"].map(lambda c: display_driver_name(c, driver_lookup))
    gainers = movement[movement["positions_gained"] > 0].sort_values(["positions_gained", "predicted_rank"], ascending=[False, True])
    losers = movement[movement["positions_gained"] < 0].sort_values(["positions_gained", "predicted_rank"], ascending=[True, True])
    st.markdown('<div class="pa-movers">'
                + pa_mover_card(gainers.iloc[0] if not gainers.empty else None, "Biggest gain", PA_GAIN, driver_lookup)
                + pa_mover_card(losers.iloc[0] if not losers.empty else None, "Biggest loss", PA_LOSS, driver_lookup)
                + "</div>", unsafe_allow_html=True)

    movers = movement[movement["positions_gained"] != 0].sort_values(["positions_gained", "predicted_rank"], ascending=[False, True])
    with st.container(key="pacard_movers_chart"):
        pa_card_title("Places gained or lost", "every driver who changes position · lead model")
        if movers.empty:
            st.info("Every driver is predicted to finish where they start.")
        else:
            vals = movers["positions_gained"].astype(int).tolist()
            lim = max(abs(v) for v in vals) + 1.6
            fig = go.Figure(go.Bar(
                y=movers["driver_code"].tolist(), x=vals, orientation="h",
                marker=dict(color=[PA_GAIN if v > 0 else PA_LOSS for v in vals]),
                text=[f"{v:+d}" for v in vals], textposition="outside", cliponaxis=False,
                textfont=dict(size=11, color="#EEF2F8"),
                customdata=movers[["driver_name", "constructor", "starting_grid", "predicted_rank"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>P%{customdata[2]} → P%{customdata[3]} (%{x:+d})<extra></extra>",
                showlegend=False))
            fig.update_layout(template="plotly_dark", height=pa_movers_chart_h(len(vals)), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(family="Titillium Web, sans-serif", color="#C9D3E1", size=11), margin=dict(l=4, r=8, t=4, b=4),
                              bargap=0.22, hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8")))
            fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor="rgba(238,242,248,.35)", gridcolor="rgba(148,163,184,.08)",
                             dtick=2, tickfont=dict(size=10))
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10))
            st.plotly_chart(fig, use_container_width=True, key="pa_movers_chart", config={"displayModeBar": False})

    n = int(len(movement))
    gain_n, loss_n = int((movement["positions_gained"] > 0).sum()), int((movement["positions_gained"] < 0).sum())
    same_n = n - gain_n - loss_n
    avg = float(movement["positions_gained"].abs().mean())
    seg = "".join(f'<span style="flex:{c} 1 0;background:{col}"></span>' for c, col in ((gain_n, PA_GAIN), (same_n, PA_SAME), (loss_n, PA_LOSS)) if c)
    leg = "".join(f'<div><small><i style="background:{col}"></i>{lab}</small><b>{val}</b></div>' for lab, val, col in (
        ("Gained", f"{gain_n}/{n}", PA_GAIN), ("Unchanged", f"{same_n}/{n}", PA_SAME), ("Lost", f"{loss_n}/{n}", PA_LOSS),
        ("Avg. moved", f"{avg:.1f}", "transparent")))
    st.markdown('<div class="pa-splitcard"><div class="pa-ct"><b>How the field moves</b><span>22 cars · places moved per driver</span></div>'
                f'<div class="pa-split">{seg}</div><div class="pa-split-leg">{leg}</div></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(PA_CSS, unsafe_allow_html=True)
st.markdown(
    _flat(f"""
    <div class="pa-hero"><div>
      <div class="k">FOR1SIGHT · BIG DATA ANALYTICS · V3 RACE PREDICTION</div>
      <h1>Race Prediction Lab</h1>
      <div class="s">Pick a Grand Prix, set a hypothetical 2027 starting grid and watch three machine-learning models call the podium.</div>
      <div class="pa-chips"><span><b>2027</b> prediction season</span><span><b>22</b> drivers · fixed 2026 roster</span>
        <span><b>3</b> ML models</span><span><b>{len(V3.V3_FEATURES)}</b> model features</span><span>Gradient Boosting · lead model</span></div>
    </div><div class="lights" title="Lights out and away we go!"><i></i><i></i><i></i><i></i><i></i></div></div>
    """),
    unsafe_allow_html=True,
)
stepper_slot = st.empty()

if not WAREHOUSE_PATH.exists():
    st.error(f"Prediction warehouse not found: {WAREHOUSE_PATH}")
    st.info("Place prediction_training_v2_8_prerace.parquet inside the project's for1sight_warehouse folder.")
    st.stop()

model_dir = find_v28_model_dir()
if model_dir is None:
    st.error("The V3 prediction models could not be located in `models/v3/`.")
    st.markdown("Build them once from the project folder:")
    st.code("python build_prediction_training_v3.py\npython train_v3_models.py")
    st.stop()

try:
    warehouse = load_warehouse(str(WAREHOUSE_PATH), WAREHOUSE_PATH.stat().st_mtime_ns)
    validate_warehouse(warehouse)
    models, manifest = load_models(
        str(model_dir),
        model_artifact_signature(model_dir),
    )
    roster, roster_year = load_fixed_roster(
        str(WAREHOUSE_PATH), WAREHOUSE_PATH.stat().st_mtime_ns,
        TARGET_SEASON_ROSTER,
    )
    race_catalog = get_race_catalog(warehouse)
except Exception as exc:
    st.error(f"Unable to initialise prediction workspace: {exc}")
    st.stop()

if len(roster) < 2 or race_catalog.empty:
    st.error("The warehouse does not contain enough driver or race information.")
    st.stop()


# ---------------------------------------------------------------------------
# 01 Historical Grand Prix / circuit reference selection
# ---------------------------------------------------------------------------
section_heading(
    "01",
    "Circuit",
    "pick a Grand Prix from the 2024–2026 catalogue · the prediction is for 2027",
)

try:
    historical_catalog = load_cached_historical_catalog(
        str(WAREHOUSE_PATH), WAREHOUSE_PATH.stat().st_mtime_ns
    )
except Exception as exc:
    st.error(f"Unable to build the 2024–2026 Grand Prix catalogue: {exc}")
    st.stop()

race_labels = historical_catalog["event_name"].astype(str).tolist()
selected_event = st.selectbox(
    "Historical Grand Prix / circuit reference",
    race_labels,
    key="prediction_event_v28_final",
    help="The event name is passed to the model as a categorical feature (event_norm).",
)
selected_row = historical_catalog.loc[
    historical_catalog["event_name"].astype(str).eq(selected_event)
].iloc[0]
PREDICTION_YEAR = 2027
event_norm = str(selected_row["event_norm"])
reference_year = int(selected_row["year"])
reference_round = int(selected_row["round"]) if pd.notna(selected_row["round"]) else 1
historical_seasons_label = str(selected_row["historical_seasons_label"])

_facts = pa_event_facts(event_norm, tuple(int(y) for y in selected_row["historical_seasons"]))
_outline = pa_outline_for(_facts.get("lat"), _facts.get("lon"))
_c_map, _c_facts = st.columns([1.45, 1], gap="medium")
with _c_map:
    with st.container(key="pacard_map"):
        pa_card_title(selected_event, f"{_facts.get('circuit') or ''} · {_facts.get('locality') or ''} · scroll to zoom")
        pa_circuit_map(_facts, _outline)
with _c_facts:
    with st.container(key="pacard_facts"):
        pa_card_title("Circuit facts", "track · race · history")
        pa_circuit_facts(_facts, _outline, historical_seasons_label, len(historical_catalog))

# Fixed 2026 roster: use the latest single event in the latest warehouse season.
roster = roster.copy()
roster["driver_code_norm"] = roster["driver_code_norm"].astype(str).str.upper()
roster = roster.drop_duplicates("driver_code_norm")
codes = roster["driver_code_norm"].tolist()
roster["constructor"] = roster["constructor"].fillna("Unknown").astype(str)
roster = roster.set_index("driver_code_norm", drop=False)

latest_round_for_roster = int(pd.to_numeric(roster["round"], errors="coerce").dropna().max())
driver_lookup = {}
try:
    details = load_current_season_driver_details(TARGET_SEASON_ROSTER, latest_round_for_roster)
    for item in details:
        code = str(item.get("Abbreviation", "")).upper()
        if code:
            driver_lookup[code] = item
except ImportError:
    st.info("Install FastF1 (`pip install fastf1`) to show driver full names, numbers and headshots.")
except Exception as exc:
    st.warning(
        "FastF1 driver profile data could not be loaded. Driver codes and warehouse team names "
        f"will be used as a fallback. Details: {exc}"
    )

# FastF1 is cached: the first profile retrieval may take longer, while subsequent
# Streamlit reruns reuse the cached driver details.

# Retain only the fixed 2026 entry list; no separate editable entry-list section.
if len(codes) != 22:
    st.warning(
        f"The fixed 2026 warehouse roster contains {len(codes)} drivers, not 22. "
        "The standard-grid simulator requires the 22-driver 2026 lineup. Update the warehouse "
        "with the correct 2026 event roster before proceeding."
    )
    st.stop()

roster_asof = load_cached_roster_features(
    str(WAREHOUSE_PATH),
    WAREHOUSE_PATH.stat().st_mtime_ns,
    int(PREDICTION_YEAR),
    tuple(codes),
)
roster_asof["driver_code_norm"] = roster_asof["driver_code_norm"].astype(str).str.upper()
roster_asof = roster_asof.set_index("driver_code_norm", drop=False)
roster_key = hashlib.sha1("|".join(codes).encode("utf-8")).hexdigest()[:10]
roster_asof["constructor"] = roster_asof["constructor"].fillna("Unknown").astype(str)

section_heading(
    "02",
    "2026 driver lineup",
    "the 22 drivers are fixed to the 2026 roster · grouped by team · hover a driver for the full name",
)
render_team_lineup(codes, driver_lookup, roster_asof)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 03 Starting grid
# ---------------------------------------------------------------------------
section_heading(
    "03",
    "Starting grid",
    "set every slot yourself, pick the top five and randomise the rest, or randomise everything",
)
_GRID_MODES = ["Manual grid", "Choose P1–P5 + random fill", "Randomise entire grid"]
PA_EMPTY_SLOT = "— Select driver —"


def pa_slot_pickers(prefix: str, n: int, per_row: int, defaults: list | None = None) -> list:
    """One selectbox per grid slot; a driver placed in one slot is removed from every other slot's list,
    so a duplicate can never be chosen."""
    keys = [f"{prefix}_{i}" for i in range(n)]
    valid = [PA_EMPTY_SLOT] + list(codes)
    for i, k in enumerate(keys):
        if st.session_state.get(k) not in valid:
            st.session_state[k] = defaults[i] if defaults and i < len(defaults) else PA_EMPTY_SLOT
    current = [st.session_state[k] for k in keys]
    for row_start in range(0, n, per_row):
        cols = st.columns(per_row)
        for off, col in enumerate(cols):
            i = row_start + off
            if i >= n:
                continue
            taken = {c for j, c in enumerate(current) if j != i and c != PA_EMPTY_SLOT}
            options = [PA_EMPTY_SLOT] + [c for c in codes if c not in taken]
            with col:
                with st.container(border=True):
                    st.markdown(f"**P{i + 1}**")
                    st.selectbox(
                        f"Driver for P{i + 1}", options, key=keys[i], label_visibility="collapsed",
                        format_func=lambda v: v if v == PA_EMPTY_SLOT else display_driver_option(v, driver_lookup),
                    )
    return [st.session_state[k] for k in keys]


def pa_clear_slots(prefix: str, n: int, defaults: list | None = None) -> None:
    for i in range(n):
        st.session_state[f"{prefix}_{i}"] = defaults[i] if defaults and i < len(defaults) else PA_EMPTY_SLOT


@st.fragment
def pa_manual_grid_editor() -> None:
    prefix = f"pa_manual_slot_{roster_key}"
    picks = pa_slot_pickers(prefix, 22, 6)
    filled = sum(p != PA_EMPTY_SLOT for p in picks)
    info_col, clear_col = st.columns([4, 1], vertical_alignment="center")
    with info_col:
        st.caption(f"{filled}/22 slots assigned · a driver you place disappears from the other lists, so duplicates are not possible")
    with clear_col:
        st.button("Clear all slots", key="pa_manual_clear", use_container_width=True, on_click=pa_clear_slots, args=(prefix, 22))
    if st.button("Use this starting grid", type="primary", use_container_width=True, key="pa_manual_confirm"):
        if filled < 22:
            st.error(f"Please assign all 22 starting positions ({22 - filled} still empty).")
        else:
            st.session_state.for1sight_scenario_grid = list(picks)
            st.rerun()


@st.fragment
def pa_top5_editor() -> None:
    prefix = f"pa_top5_slot_{roster_key}"
    picks = pa_slot_pickers(prefix, 5, 5, defaults=list(codes[:5]))
    if st.button("Fill P6–P22 randomly", type="primary", use_container_width=True, key="pa_top5_confirm"):
        if any(p == PA_EMPTY_SLOT for p in picks):
            st.error("Please choose a driver for each of P1–P5.")
        else:
            rest = [c for c in codes if c not in picks]
            st.session_state.for1sight_scenario_grid = list(picks) + [str(c) for c in np.random.default_rng().permutation(rest)]
            st.rerun()


if st.session_state.get("prediction_grid_mode") not in _GRID_MODES:
    st.session_state.prediction_grid_mode = _GRID_MODES[0]
mode = st.segmented_control("Grid configuration", _GRID_MODES, key="prediction_grid_mode",
                            label_visibility="collapsed") or _GRID_MODES[0]

if "for1sight_scenario_grid" not in st.session_state:
    st.session_state.for1sight_scenario_grid = None

if mode == "Manual grid":
    st.markdown("**Assign one driver to every starting position**")
    pa_manual_grid_editor()

elif mode == "Choose P1–P5 + random fill":
    st.markdown("**Choose your top five**")
    st.caption("P6–P22 are then filled in a random order from the remaining 17 drivers.")
    pa_top5_editor()

else:
    st.markdown(
        '<div class="subtle-card">Generate a random hypothetical grid. '
        'This is a scenario simulation, not an official qualifying order.</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "🎲 Randomise all 22 starting positions",
        type="primary",
        use_container_width=True,
        key="randomise_grid_simple_v28",
    ):
        st.session_state.for1sight_scenario_grid = list(
            np.random.default_rng().permutation(codes)
        )

grid = st.session_state.get("for1sight_scenario_grid")
if grid:
    if len(grid) != 22 or len(set(grid)) != 22 or set(grid) != set(codes):
        st.warning(
            "The saved grid no longer matches the current 22-driver entry list. Generate a new grid."
        )
        st.session_state.for1sight_scenario_grid = None
        grid = None

if grid:
    pa_card_title("Your starting grid", "confirmed hypothetical order · reads left to right · colours show the constructor")
    render_staggered_grid(grid, driver_lookup, roster_asof)

    if st.button(
        "Clear starting grid and configure again",
        use_container_width=True,
        key="clear_grid_simple_v28",
    ):
        st.session_state.for1sight_scenario_grid = None
        st.rerun()

    current_signature = scenario_signature(
        selected_event, PREDICTION_YEAR, reference_round, grid
    )
    if st.button(
        "🏁 Predict Race – All Three Models",
        type="primary",
        use_container_width=True,
        key="predict_race_gradient_boosting_v28",
    ):
        try:
            with st.spinner("Building V3 pre-race features and simulating the race with all three models..."):
                constructor_of = {str(code).upper(): str(roster_asof.loc[code, "constructor"]) for code in grid}
                v3_out = V3.predict_race(models, manifest, warehouse, grid, constructor_of,
                                         event_norm, int(PREDICTION_YEAR),
                                         n_sims=int(manifest.get("simulation", {}).get("n_sims", 5000)))
                grid_agreement = float(v3_out.pop("_grid_form_agreement"))
                outputs = {}
                for _name, _res in v3_out.items():
                    _res = _res.copy()
                    # the page's two score slots: simulated win chance and simulated podium chance
                    _res["race_win_probability"] = _res["win_probability"]
                    _res["raw_win_score"] = _res["podium_probability"]
                    outputs[_name] = _res
                required_models = set(MODEL_FILES)
                missing_models = required_models.difference(outputs)
                if missing_models:
                    raise ValueError("The V3 prediction engine did not return: " + ", ".join(sorted(missing_models)))
            st.session_state.for1sight_model_predictions_v3 = outputs
            st.session_state.for1sight_gb_prediction = outputs["Gradient Boosting"]
            st.session_state.for1sight_prediction_context_v3 = {
                "event": selected_event,
                "event_norm": event_norm,
                "prediction_year": int(PREDICTION_YEAR),
                "reference_year": int(reference_year),
                "historical_seasons": historical_seasons_label,
                "reference_round": int(reference_round),
                "grid": list(grid),
                "signature": current_signature,
                "grid_form_agreement": grid_agreement,
            }
            _winner_code = str(outputs["Gradient Boosting"].iloc[0]["driver_code"]).upper()
            st.success("All three V3 models finished their predictions.")
            st.toast(f"Lights out! Predicted winner: {display_driver_name(_winner_code, driver_lookup)}", icon="🏁")
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")

# ---------------------------------------------------------------------------
# 04 Prediction results – three V3 models
# ---------------------------------------------------------------------------
model_predictions = st.session_state.get("for1sight_model_predictions_v3")
# Backward compatibility for a session created before the three-model update.
if not isinstance(model_predictions, dict):
    legacy_result = st.session_state.get("for1sight_gb_prediction")
    model_predictions = (
        {"Gradient Boosting": legacy_result}
        if isinstance(legacy_result, pd.DataFrame) else {}
    )

context = st.session_state.get("for1sight_prediction_context_v3", {})
active_grid = st.session_state.get("for1sight_scenario_grid")
active_signature = (
    scenario_signature(selected_event, PREDICTION_YEAR, reference_round, active_grid)
    if active_grid and len(active_grid) == 22
    else None
)
results_are_current = bool(
    model_predictions
    and context.get("signature")
    and context.get("signature") == active_signature
)

if model_predictions and not results_are_current:
    st.info(
        "The displayed prediction belongs to a previous circuit or starting-grid scenario. "
        "Run the prediction again to refresh the results."
    )

render_stepper(
    stepper_slot,
    circuit_done=True,
    grid_done=bool(active_grid),
    predicted=results_are_current,
)

if not model_predictions:
    render_empty_results_state(bool(active_grid))

if results_are_current:
    available_models = [
        name for name in ("Gradient Boosting", "Random Forest", "Linear Regression")
        if isinstance(model_predictions.get(name), pd.DataFrame)
    ]
    lead_result = model_predictions.get("Gradient Boosting")
    if not isinstance(lead_result, pd.DataFrame):
        lead_result = model_predictions[available_models[0]]

    lead_result = lead_result.sort_values("predicted_rank").reset_index(drop=True)
    consensus = compute_model_consensus(model_predictions, available_models)

    section_heading(
        "04",
        "Predicted podium",
        f"{context['event']} · 2027 scenario · lead model: Gradient Boosting · history from {context['historical_seasons']}",
    )

    _agree = context.get("grid_form_agreement")
    _limit = float(manifest.get("grid_realism", {}).get("threshold_p05", 0.44))
    if _agree is not None and float(_agree) < _limit:
        st.markdown(
            f'<div class="pa-note"><b>⚠ This grid is unlike real races.</b> The cars at the front are not the ones '
            f'with the best recent form (grid-to-form match {float(_agree):.2f}; real races are usually above '
            f'{_limit:.2f}). The ML models learned that the grid normally reflects car speed, so they trust it. '
            f'Treat this result as a what-if rather than a realistic forecast.</div>',
            unsafe_allow_html=True,
        )

    # Podium stage: equal-width blocks on one baseline, P1 tallest (same as Historical Performance)
    render_prediction_podium(lead_result, driver_lookup, roster_asof)

    render_prediction_kpis(lead_result, consensus, driver_lookup, roster_asof)

    section_heading(
        "05",
        "Model predictions",
        "simulated win chance, podium chance and how far the three models agree",
    )

    score_tab, probability_tab, consensus_tab = st.tabs(
        ["🏆 Win chance", "🥇 Podium chance", "🤝 Model Consensus"]
    )

    with score_tab:
        _c_cap, _c_t = st.columns([4, 1], vertical_alignment="center")
        with _c_cap:
            st.caption("Share of simulated races each driver wins. Each model predicts every driver's finishing "
                       "position; the race is then replayed many times with that model's own typical error on unseen "
                       "seasons added. Sums to 100% per model. All three charts share one scale.")
        with _c_t:
            score_all = st.toggle("Show all 22", key="relative_score_all_v28")
        pa_model_bar_row(model_predictions, available_models, "race_win_probability", "Win chance",
                         roster_asof, driver_lookup, score_all, "score")

    with probability_tab:
        _c_cap, _c_t = st.columns([4, 1], vertical_alignment="center")
        with _c_cap:
            st.caption("Share of simulated races each driver finishes in the top three. Sums to 300% per model "
                       "(three podium places). All three charts share one scale.")
        with _c_t:
            prob_all = st.toggle("Show all 22", key="winning_probability_all_v28")
        pa_model_bar_row(model_predictions, available_models, "raw_win_score", "Podium chance",
                         roster_asof, driver_lookup, prob_all, "prob")

    with consensus_tab:
        st.caption(
            "Do the three models see the race the same way? Each row shows a model's predicted top three; "
            "the chart places every model's predicted position for the lead model's top 10 (a short grey bar = the models agree)."
        )
        render_consensus_table(consensus)
        st.plotly_chart(
            build_consensus_dot_chart(model_predictions, available_models, roster_asof),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    section_heading(
        "06",
        "Grid to finish",
        "how each car is predicted to move from its grid slot · biggest movers on the right",
    )
    sankey_col, insights_col = st.columns([0.58, 0.42], gap="medium")
    with sankey_col:
        with st.container(key="pacard_sankey"):
            pa_card_title("Starting grid → predicted finish", "all 22 cars · lead model · hover a ribbon for the driver")
            flow_chart = build_start_to_finish_chart(
                lead_result, roster_asof, driver_lookup, view="All 22 drivers", compact=True
            )
            if flow_chart is not None:
                _n_movers = int((pd.to_numeric(lead_result["starting_grid"], errors="coerce")
                                 != pd.to_numeric(lead_result["predicted_rank"], errors="coerce")).sum())
                flow_chart.update_layout(height=pa_sankey_h(_n_movers))
                st.plotly_chart(flow_chart, use_container_width=True, key="pa_sankey",
                                config={"displayModeBar": False, "displaylogo": False})
            else:
                st.info("The start-to-finish flow chart could not be generated for this scenario.")
    with insights_col:
        render_movers_panel(lead_result, roster_asof, driver_lookup)

    with st.expander("View complete prediction data", expanded=False):
        table_model = st.selectbox(
            "Model for detailed table",
            available_models,
            index=available_models.index("Gradient Boosting") if "Gradient Boosting" in available_models else 0,
            key="prediction_detail_model_v28",
        )
        table_result = model_predictions[table_model].sort_values("predicted_rank").reset_index(drop=True)
        display = table_result[["predicted_rank", "driver_code", "starting_grid", "predicted_position_score",
                                "expected_position", "race_win_probability", "raw_win_score", "points_probability"]].copy()
        display = display.rename(columns={
            "predicted_rank": "Predicted position",
            "driver_code": "Driver",
            "starting_grid": "Starting grid",
            "predicted_position_score": "Model position estimate",
            "expected_position": "Average simulated finish",
            "race_win_probability": "Win chance",
            "raw_win_score": "Podium chance",
            "points_probability": "Points chance",
        })
        st.dataframe(
            display.style.format({
                "Model position estimate": "{:.2f}",
                "Average simulated finish": "{:.1f}",
                "Win chance": "{:.1%}",
                "Podium chance": "{:.1%}",
                "Points chance": "{:.1%}",
            }),
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# 08 Model evidence, methodology and artefacts (tabs keep the page short)
# ---------------------------------------------------------------------------
st.markdown("---")
section_heading(
    "08",
    "Model Evidence & Methodology",
    "How well have these models performed historically, and how does the simulator work?",
)
evidence_tab, method_tab, artifact_tab = st.tabs(
    ["📊 Tested accuracy", "🧭 How it works", "🗂️ Artifacts"]
)

_EVAL_COLS = {"method": "Method", "races": "Races", "top1_pct": "Winner correct (%)",
              "winner_in_top3_pct": "Winner in top 3 (%)", "podium_hits": "Podium drivers right (of 3)",
              "top10_hits": "Top-10 drivers right (of 10)", "spearman": "Order correlation",
              "mae": "Avg. position error", "pick_is_pole_pct": "Picks the pole sitter (%)"}


def _eval_frame(records: list) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    return frame[[c for c in _EVAL_COLS if c in frame.columns]].rename(columns=_EVAL_COLS)


with evidence_tab:
    _ev = manifest.get("evaluation", {})
    _test = _eval_frame(_ev.get("final_test_2026", []))
    _val = _eval_frame(_ev.get("validation_2025", []))
    st.caption(
        "Accuracy on seasons the models had not seen: trained on 2024 → checked on 2025; trained on 2024–2025 → "
        "tested on 2026. 'Grid order' is the simple rule 'everyone finishes where they start'. These numbers come "
        "from the saved model metadata, not from the current 2027 scenario."
    )
    if not _test.empty:
        _lead = _test[_test["Method"] == "Gradient Boosting"].iloc[0]
        _grid = _test[_test["Method"] == "Baseline: grid order"].iloc[0]
        _c = st.columns(4, gap="small")
        with _c[0]:
            metric_card("Winner correct · 2026", f"{_lead['Winner correct (%)']:.1f}%",
                        f"Gradient Boosting · grid rule {_grid['Winner correct (%)']:.1f}%")
        with _c[1]:
            metric_card("Podium drivers right", f"{_lead['Podium drivers right (of 3)']:.2f} / 3",
                        f"grid rule {_grid['Podium drivers right (of 3)']:.2f}")
        with _c[2]:
            metric_card("Order correlation", f"{_lead['Order correlation']:.2f}",
                        f"1 = perfect order · grid rule {_grid['Order correlation']:.2f}")
        with _c[3]:
            metric_card("Test sample", f"{int(_lead['Races'])} races", "2026 season, unseen in training")

        _long = _test.melt(id_vars="Method", value_vars=["Winner correct (%)", "Winner in top 3 (%)"],
                           var_name="Metric", value_name="Value")
        _fig = px.bar(_long, x="Method", y="Value", color="Metric", barmode="group",
                      text=_long["Value"].map(lambda v: f"{v:.1f}%"), color_discrete_sequence=["#e10600", "#55b8f2"])
        _fig.update_layout(template="plotly_dark", height=340, margin=dict(l=8, r=8, t=20, b=8), yaxis_title="%",
                           xaxis_title="", yaxis_range=[0, 105], legend_title="2026 test",
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(_fig, use_container_width=True, config={"displayModeBar": False})

        _fmt = {"Winner correct (%)": "{:.1f}", "Winner in top 3 (%)": "{:.1f}", "Podium drivers right (of 3)": "{:.2f}",
                "Top-10 drivers right (of 10)": "{:.2f}", "Order correlation": "{:.3f}", "Avg. position error": "{:.2f}",
                "Picks the pole sitter (%)": "{:.1f}"}
        st.markdown("**Final test · trained 2024–2025 → tested on 2026**")
        st.dataframe(_test.style.format(_fmt), use_container_width=True, hide_index=True)
        st.markdown("**Validation · trained 2024 → checked on 2025** (model settings were chosen on this season)")
        st.dataframe(_val.style.format(_fmt), use_container_width=True, hide_index=True)
        _prob = pd.DataFrame(_ev.get("probability_check_2026", []))
        if not _prob.empty:
            st.markdown("**How trustworthy are the win / podium chances? · 2026** (Brier score: lower is better)")
            st.dataframe(_prob.rename(columns={
                "model": "Model", "brier_win": "Brier · win", "brier_podium": "Brier · podium", "logloss_win": "Log-loss · win",
                "mean_p_win_of_actual_winner": "Avg. win chance given to real winners",
                "mean_p_podium_of_actual_podium": "Avg. podium chance given to real podium finishers"}),
                use_container_width=True, hide_index=True)
        st.caption(
            "Reading: on 2026 the lead model picks the winner as often as the grid rule and is slightly better on podium "
            "drivers, top-10 drivers, order correlation and position error. With 16 test races these differences are small "
            "and not statistically conclusive."
        )
    else:
        st.info("No evaluation results were found in the model metadata.")

with method_tab:
    st.markdown(
        '<div class="pipeline">'
        '<span class="pipe-node">Circuit reference</span><span class="pipe-arrow">→</span>'
        '<span class="pipe-node">2026 roster (22)</span><span class="pipe-arrow">→</span>'
        '<span class="pipe-node">Starting grid</span><span class="pipe-arrow">→</span>'
        f'<span class="pipe-node">{len(V3.V3_FEATURES)} pre-race features</span><span class="pipe-arrow">→</span>'
        '<span class="pipe-node">3 position models</span><span class="pipe-arrow">→</span>'
        '<span class="pipe-node">Simulated race × 5,000</span><span class="pipe-arrow">→</span>'
        '<span class="pipe-node">P1–P22 + win / podium chance</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **Workflow**
        1. Select a Grand Prix event reference from the combined 2024–2026 historical catalogue.
        2. Use the fixed 22-driver lineup from the 2026 warehouse season.
        3. Configure a hypothetical starting grid manually, through Top-5 + random fill, or by randomisation.
        4. Build the ten V3 pre-race features (recent finishes and points, retirement rate, places gained, results at this
           Grand Prix, team form, grid slot and gap to the team-mate's slot) from races strictly before 2027.
        5. Each model (Gradient Boosting leads, plus Random Forest and Linear Regression) predicts every driver's finishing
           position; the order of these predictions is the P1–P22 ranking.
        6. The race is replayed 5,000 times, adding each model's own typical error on unseen seasons, to turn positions
           into win, podium and points chances.

        **Important interpretation notes**
        - The prediction target is fixed internally to 2027; no prediction-season selector is shown.
        - The 2026 driver lineup is fixed because the project dataset covers 2024–2026.
        - The selected Grand Prix matters through each driver's past results at that event.
        - Different Grand Prix event categories are not automatically merged just because they may use the same physical circuit; the current warehouse does not provide a separate circuit identifier in the validated schema.
        - The simulator does not use 2027 practice, qualifying or live race information.
        - Win and podium chances assume drivers' errors are independent and do not model pit strategy, safety cars or weather.
        - When the grid is far from the drivers' recent form (much less ordered than in real races), a note warns that the
          models trust the grid and the result is a what-if.
        - The Top-5 option fills P6–P22 in a random order; the grid itself is a scenario input, not an ML prediction.
        - Historical model evaluation metrics are separate from the interactive 2027 scenario output.
        """
    )

with artifact_tab:
    st.write(f"**Warehouse:** `{WAREHOUSE_PATH.relative_to(ROOT)}`")
    st.write(f"**Model folder:** `{model_dir.relative_to(ROOT)}`")
    st.write(f"**Prediction target:** {PREDICTION_YEAR}")
    st.write(f"**Fixed driver roster:** {TARGET_SEASON_ROSTER}")
    st.write(f"**Model version:** {manifest.get('version', 'V3')} · scikit-learn {manifest.get('sklearn_version', '?')}")
    st.write(f"**Model features ({len(V3.V3_FEATURES)}):** " + ", ".join(f"`{f}`" for f in V3.V3_FEATURES))
    st.write("**Models:** Gradient Boosting (lead), Random Forest and Linear Regression (Ridge) · regression of "
             "log(finishing position)")
    _split = manifest.get("split", {})
    st.write(f"**Validation:** {_split.get('validation', '–')} · **Final test:** {_split.get('final_test', '–')} · "
             f"**Deployed models trained on:** {', '.join(map(str, _split.get('deployment_training_seasons', [])))}")
