"""For1Sight — Driver Comparison dashboard.

Place this file in the project's pages/ directory and keep for1sight_shared.py
in the project root. The page is offline-first for race results, qualifying data,
standings snapshots, driver images and the local Parquet lap warehouse.
"""
from __future__ import annotations

import html
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Driver Comparison | For1Sight", page_icon="🏁", layout="wide", initial_sidebar_state="expanded")
try:
    from for1sight_shared import apply_sidebar_width
    apply_sidebar_width()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "pages" else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import for1sight_shared as F  # noqa: E402
from telemetry_reader import (  # noqa: E402
    TelemetryDataError,
    load_telemetry_audit,
    load_telemetry_lap_samples,
    load_telemetry_pair_candidates,
)
from telemetry_replay import build_interactive_track_replay  # noqa: E402

SEASONS = [2024, 2025, 2026]
WAREHOUSE = F.WAREHOUSE_DIR

# -----------------------------------------------------------------------------
# Visual system (compact dashboard theme)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;800;900&display=swap');
    :root { --panel:#111826; --panel2:#151d2b; --line:#273245; --muted:#8fa0b6; --red:#ff304d; }
    .stApp {
        background:
          radial-gradient(ellipse at 80% 0%, rgba(255,48,77,.13) 0%, transparent 38%),
          linear-gradient(145deg, #080b11 0%, #0f1520 58%, #090d14 100%);
        color: #f3f5fa; font-family: 'Titillium Web', sans-serif;
    }
    html, body, [class*="css"], button, input { font-family: 'Titillium Web', sans-serif; }
    [data-testid="stHeader"] { background: transparent !important; }
    .block-container { max-width: 1600px; padding: 2.6rem 1.6rem 2rem; }
    [data-testid="stVerticalBlock"] { gap: .6rem; }
    [data-testid="stPlotlyChart"] {
        background: var(--panel); border: 1px solid var(--line);
        border-radius: 12px; overflow: hidden;
    }
    [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
    .stButton > button { background:#202a38; color:#f4f7fb; border:1px solid #3a4658; border-radius:9px; font-weight:800; }

    /* ---- inputs ---- */
    [data-testid="stSelectbox"] label p { color:#9fb0c6; font-size:.62rem; font-weight:800; letter-spacing:.12em; }
    [data-baseweb="select"] > div { min-height: 36px; }

    /* ---- tabs ---- */
    .stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { height:38px; padding:0 14px; font-weight:800; letter-spacing:.04em; color:var(--muted); }
    .stTabs [aria-selected="true"] { color:#fff !important; background:rgba(255,48,77,.12); border-radius:8px 8px 0 0; }
    .stTabs [data-baseweb="tab-highlight"] { background:var(--red) !important; }

    /* ---- page hero ---- */
    .dash-hero {
        display:flex; justify-content:space-between; align-items:center; gap:14px;
        padding:12px 18px; border:1px solid var(--line); border-left:4px solid var(--red);
        border-radius:12px; background:linear-gradient(110deg, rgba(255,48,77,.12), rgba(17,24,38,.95) 55%);
    }
    .dash-kicker { color:var(--red); font-size:.64rem; font-weight:900; letter-spacing:.22em; }
    .dash-title { color:#fff; font-size:1.55rem; font-weight:900; line-height:1.1; }
    .dash-sub { color:var(--muted); font-size:.8rem; margin-top:2px; }
    .dash-chip { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.68rem; font-weight:800;
        letter-spacing:.08em; color:#cfd8e6; border:1px solid var(--line); background:rgba(255,255,255,.04); }

    /* ---- panel headings (replace big in-chart titles) ---- */
    .panel-head { display:flex; align-items:baseline; gap:8px; margin:4px 0 0; padding-left:8px; border-left:3px solid var(--red); }
    .panel-title { font-size:.76rem; font-weight:900; letter-spacing:.12em; text-transform:uppercase; color:#e8eef7; }
    .panel-sub { font-size:.68rem; color:var(--muted); }
    .pair-legend { display:flex; flex-wrap:wrap; gap:18px; align-items:center; font-size:.78rem; color:#d5deeb; padding:2px 2px; }
    .pair-legend .lg { display:inline-flex; align-items:center; gap:7px; font-weight:700; }
    .pair-legend .lg i { display:inline-block; width:24px; height:4px; border-radius:2px; }
    .f1-muted { color:#9aa7b9; font-size:.74rem; }
    .f1-section { font-size:.9rem; font-weight:900; letter-spacing:.08em; margin:.1rem 0 .3rem; }

    /* ---- compact driver profile ---- */
    .driver-profile {
        --team:#888888; position:relative; isolation:isolate; overflow:hidden;
        display:grid; grid-template-columns:92px minmax(0,1fr) 216px; gap:14px; align-items:center;
        padding:12px 16px; border:1px solid color-mix(in srgb, var(--team) 42%, #273245);
        border-left:4px solid var(--team); border-radius:14px;
        background:linear-gradient(120deg, color-mix(in srgb, var(--team) 16%, #141b28) 0%, #101722 66%);
    }
    .driver-profile::before {
        content:""; position:absolute; z-index:-1; inset:6% 30% 6% 30%;
        background-image:var(--logo-image, none); background-position:center;
        background-repeat:no-repeat; background-size:contain; opacity:.07; filter:grayscale(1); pointer-events:none;
    }
    .profile-portrait { height:104px; width:92px; object-fit:contain; object-position:center bottom; filter:drop-shadow(0 4px 8px rgba(0,0,0,.3)); }
    .dp-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .driver-slot { display:inline-flex; padding:2px 8px; border-radius:20px; font-size:.58rem; font-weight:900; letter-spacing:.16em; color:#fff; background:var(--team); }
    .driver-number { color:var(--team); font-size:1.35rem; line-height:1; font-weight:900; font-style:italic; }
    .driver-name { color:#f7f9fc; font-size:1.3rem; line-height:1.1; font-weight:900; margin-top:5px; }
    .driver-team { color:#aebace; font-size:.78rem; margin-top:2px; }
    .winrate-row { display:flex; align-items:center; gap:8px; margin-top:8px; }
    .winrate-label { color:#9fb0c6; font-size:.58rem; letter-spacing:.14em; font-weight:900; }
    .winrate-value { color:var(--team); font-size:1.05rem; font-weight:900; min-width:48px; }
    .winrate-track { height:6px; flex:1; background:#2b3544; border-radius:10px; overflow:hidden; }
    .winrate-fill { height:100%; border-radius:10px; background:var(--team); }
    .winrate-detail { color:#8493a8; font-size:.64rem; margin-top:3px; }
    .profile-metrics { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:6px; }
    .profile-metric { background:rgba(8,12,19,.5); border:1px solid rgba(160,177,199,.10); border-radius:8px; padding:6px 9px; }
    .profile-metric-head { display:flex; align-items:center; gap:5px; color:#9fb0c6; font-size:.56rem; letter-spacing:.1em; font-weight:800; }
    .profile-metric-value { color:var(--team); font-size:1.05rem; line-height:1.15; font-weight:900; margin-top:2px; }
    @media(max-width:1150px){ .driver-profile{grid-template-columns:80px 1fr;} .profile-metrics{grid-column:1 / -1;} }

    /* ---- head-to-head scoreboard cards ---- */
    .compare-card { background:linear-gradient(145deg,#1a2330,#121923); border:1px solid #2b3647; border-radius:12px; padding:9px 12px; height:100%; }
    .compare-card-head { display:flex; align-items:center; gap:6px; color:#a6b3c5; font-size:.62rem; font-weight:900; letter-spacing:.11em; }
    .compare-card-values { display:flex; justify-content:space-between; align-items:baseline; gap:6px; margin-top:6px; }
    .compare-value { font-size:1.3rem; line-height:1.1; font-weight:900; white-space:nowrap; }
    .compare-vs { color:#7f8ca0; font-size:.64rem; font-weight:800; }
    .compare-split { display:flex; height:4px; border-radius:4px; overflow:hidden; background:#243044; margin-top:7px; }
    .compare-split > div { height:100%; }
    .compare-card-foot { color:#8493a8; font-size:.62rem; line-height:1.25; margin-top:5px; }
    .legend-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }

    /* ---- circuit / telemetry ---- */
    .circuit-hero { padding:10px 16px; border:1px solid #2d3a4d; border-left:4px solid var(--red); border-radius:12px;
        background:linear-gradient(115deg, rgba(27,39,56,.96), rgba(12,18,29,.96)); }
    .circuit-eyebrow { color:#ff5369; font-size:.58rem; font-weight:900; letter-spacing:.22em; text-transform:uppercase; }
    .circuit-hero-title { color:#f5f7fb; font-size:1.25rem; font-weight:900; line-height:1.15; }
    .circuit-hero-subtitle { color:#aab8ca; font-size:.74rem; margin-top:2px; }
    .tele-row { display:flex; gap:8px; align-items:stretch; flex-wrap:wrap; margin-bottom:6px; }
    .tele-id { display:flex; flex-direction:column; justify-content:center; min-width:150px; border-left:3px solid var(--c); padding:2px 10px; }
    .tele-code { color:#fff; font-size:.95rem; font-weight:900; letter-spacing:.08em; }
    .tele-name { color:#aab8ca; font-size:.7rem; }
    .tele-chip { flex:1; min-width:108px; background:rgba(18,27,40,.72); border:1px solid #2a3749; border-radius:9px; padding:6px 10px; }
    .tele-chip .l { color:#93a2b7; font-size:.56rem; letter-spacing:.1em; font-weight:800; text-transform:uppercase; }
    .tele-chip .v { color:#fff; font-size:1.08rem; font-weight:900; line-height:1.2; }
    [data-testid="stMetric"] { background:rgba(18,27,40,.72); border:1px solid #2a3749; border-radius:10px; padding:8px 12px; }
    [data-testid="stMetricLabel"] p { color:#93a2b7; font-size:.62rem; font-weight:700; }
    [data-testid="stMetricValue"] { color:#f5f7fb; font-size:1.2rem; font-weight:900; }
    hr { border-color:#273245 !important; margin:.6rem 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def safe_float(value: Any) -> float | None:
    try:
        if value is None or str(value).strip() in {"", "None", "nan"}:
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def safe_int(value: Any) -> int | None:
    number = safe_float(value)
    return int(number) if number is not None and number.is_integer() else None


def clean_hex(value: Any, fallback: str = "888888") -> str:
    raw = str(value or fallback).strip().lstrip("#")
    return "#" + (raw.upper() if re.fullmatch(r"[0-9a-fA-F]{6}", raw) else fallback.upper())


def hex_rgb(color: str) -> tuple[int, int, int]:
    c = clean_hex(color).lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def rgba(color: str, alpha: float) -> str:
    r, g, b = hex_rgb(color)
    return f"rgba({r},{g},{b},{alpha:.3f})"


def lighten(color: str, amount: float = .34) -> str:
    r, g, b = hex_rgb(color)
    return "#" + "".join(f"{round(v + (255-v)*amount):02X}" for v in (r, g, b))


def dim(color: str, opacity: float = .5, background: str = "#141A24") -> str:
    """The colour as it looks at `opacity` on the dark panel (a plain hex, so every chart and CSS rule accepts it)."""
    fr, fg, fb = hex_rgb(color)
    br, bg, bb = hex_rgb(background)
    return "#" + "".join(f"{round(f * opacity + b * (1 - opacity)):02X}" for f, b in ((fr, br), (fg, bg), (fb, bb)))


def icon_svg(name: str, color: str = "#AAB5C5", size: int = 16) -> str:
    # Minimal inline line icons; no external icon package is required.
    paths = {
        "trophy": '<path d="M8 4h8v4a4 4 0 0 1-8 0V4Z"/><path d="M8 6H5v2a4 4 0 0 0 4 4M16 6h3v2a4 4 0 0 1-4 4M12 12v4m-4 3h8m-7-3h6"/>',
        "points": '<path d="M4 19V5m0 14h17"/><path d="m7 15 4-4 3 2 6-7"/><path d="M17 6h3v3"/>',
        "flag": '<path d="M5 21V4"/><path d="M5 5c5-3 8 3 14 0v10c-6 3-9-3-14 0"/>',
        "medal": '<circle cx="12" cy="8" r="5"/><path d="m8.5 12-2 9 5.5-3 5.5 3-2-9"/>',
        "timer": '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l3 2M9 2h6m-3 0v3"/>',
        "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>',
        "gauge": '<path d="M4 18a9 9 0 1 1 16 0"/><path d="m12 13 4-5M7 18h10"/>',
        "qualifying": '<path d="M4 19V5m0 14h17"/><path d="m7 15 4-5 3 2 5-7"/>',
        "check": '<path d="m5 12 4 4L19 6"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{paths.get(name, paths["gauge"])}</svg>')


def driver_id_from_result(result: dict) -> str:
    driver = result.get("Driver") or {}
    return str(driver.get("driverId") or driver.get("code") or "").strip()


def numeric_race_position(result: dict) -> int | None:
    # positionOrder is the numeric official classification order; position is fallback.
    return safe_int(result.get("positionOrder")) or safe_int(result.get("position"))


def is_actual_start(status: str) -> bool:
    text = (status or "").strip().lower()
    return not any(term in text for term in ("did not start", "withdrew", "did not qualify", "did not prequalify"))


def is_classified_finish(status: str, position_text: Any = None) -> bool:
    """Official classification: Jolpica positionText is a number for every classified car (incl. 'Lapped');
    R / D / W / N mean retired, disqualified, withdrawn, not classified. Status text is only a fallback."""
    if position_text is not None and str(position_text).strip():
        return str(position_text).strip().isdigit()
    text = (status or "").strip().lower()
    return text in ("finished", "lapped") or bool(re.match(r"^\+\s*\d+\s+laps?", text))


def short_event_name(name: str) -> str:
    label = re.sub(r"\s+Grand Prix$", " GP", str(name), flags=re.I)
    label = re.sub(r"\s+Grand Prix\s*$", " GP", label, flags=re.I)
    return label


def panel_head(title: str, sub: str = "") -> None:
    """Slim heading rendered above a chart (replaces large in-figure titles)."""
    st.markdown(
        f"<div class='panel-head'><span class='panel-title'>{html.escape(title)}</span>"
        f"<span class='panel-sub'>{html.escape(sub)}</span></div>",
        unsafe_allow_html=True,
    )


def pair_legend(name_a: str, color_a: str, name_b: str, color_b: str, dashed_b: bool = False) -> None:
    """One shared legend for a whole row of charts, so individual charts need none."""
    swatch_b = (f"background:repeating-linear-gradient(90deg,{color_b} 0 6px,transparent 6px 10px)"
                if dashed_b else f"background:{color_b}")
    st.markdown(
        f"<div class='pair-legend'>"
        f"<span class='lg'><i style='background:{color_a}'></i>{html.escape(name_a)}</span>"
        f"<span class='lg'><i style='{swatch_b}'></i>{html.escape(name_b)}</span></div>",
        unsafe_allow_html=True,
    )


def plot_theme(fig: go.Figure, title: str = "", height: int = 280, legend: bool = False) -> go.Figure:
    """Compact chart styling. `title` is accepted for backwards compatibility but the
    heading is drawn above the chart with panel_head() to save vertical space."""
    fig.update_layout(
        title=None, height=height, autosize=True,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(12,18,28,.55)",
        font=dict(family="Titillium Web, sans-serif", color="#E8EDF5", size=10),
        margin=dict(l=44, r=14, t=14, b=34),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=9)),
        hoverlabel=dict(bgcolor="#172131", bordercolor="#526176", font=dict(color="#FFFFFF", size=11)),
    )
    axis_style = dict(gridcolor="rgba(94,112,137,.20)", zerolinecolor="#485468", linecolor="#344258",
                      tickfont=dict(size=9), title_font=dict(size=10, color="#AAB7C8"))
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def event_axis(fig: go.Figure, race_meta: list[dict], names: bool = False) -> None:
    """Round numbers by default (compact); full Grand Prix names for wide charts."""
    pairs = [(safe_int(r.get("round")), short_event_name(r.get("raceName", f"Round {r.get('round')}")))
             for r in race_meta if safe_int(r.get("round")) is not None]
    if names:
        fig.update_xaxes(type="linear", tickmode="array", tickvals=[p[0] for p in pairs],
                         ticktext=[p[1] for p in pairs], tickangle=-45, automargin=True,
                         tickfont=dict(size=8), title=None)
        fig.update_layout(margin=dict(l=44, r=14, t=14, b=74))
    else:
        step = 1 if len(pairs) <= 14 else 2
        fig.update_xaxes(type="linear", tickmode="array", tickvals=[p[0] for p in pairs][::step],
                         ticktext=[str(p[0]) for p in pairs][::step], tickangle=0,
                         title="Round", title_standoff=2)


def render_plotly_chart(fig: go.Figure, *, scroll_zoom: bool = True, extra_height: int = 12) -> None:
    """Render a Plotly figure with a small height allowance (prevents an inner scrollbar)."""
    figure_height = fig.layout.height
    try:
        figure_height = int(figure_height) if figure_height is not None else 300
    except (TypeError, ValueError):
        figure_height = 300
    st.plotly_chart(
        fig,
        width="stretch",
        height=max(200, figure_height + extra_height),
        config={"displaylogo": False, "scrollZoom": scroll_zoom, "displayModeBar": "hover"},
    )

# -----------------------------------------------------------------------------
# Offline-first season caches
# -----------------------------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def load_qualifying_results(season: int, refresh: bool = False) -> list[dict]:
    cache = WAREHOUSE / f"qualifying_results_{int(season)}.json"
    if cache.exists() and not refresh:
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("complete") and isinstance(payload.get("races"), list):
                return payload["races"]
        except (OSError, ValueError, TypeError):
            pass

    by_round: dict[int, dict] = {}
    offset, page_size, expected_total = 0, 100, None
    try:
        while True:
            response = requests.get(
                f"https://api.jolpi.ca/ergast/f1/{int(season)}/qualifying.json",
                params={"limit": page_size, "offset": offset}, timeout=25,
            )
            response.raise_for_status()
            mrdata = response.json()["MRData"]
            total, limit = int(mrdata["total"]), int(mrdata["limit"])
            if expected_total is None:
                expected_total = total
            elif total != expected_total:
                raise ValueError("Qualifying results changed during download; retry refresh.")
            if limit <= 0:
                raise ValueError("Jolpica returned an invalid pagination limit.")
            for race in mrdata.get("RaceTable", {}).get("Races", []):
                rnd = int(race["round"])
                target = by_round.setdefault(rnd, {k: v for k, v in race.items() if k != "QualifyingResults"})
                target.setdefault("QualifyingResults", []).extend(race.get("QualifyingResults", []))
            offset += limit
            if offset >= total:
                break

        cleaned = []
        for rnd in sorted(by_round):
            race = by_round[rnd]
            unique = {}
            for result in race.get("QualifyingResults", []):
                key = driver_id_from_result(result)
                if key:
                    unique[key] = result
            race["QualifyingResults"] = list(unique.values())
            cleaned.append(race)
        WAREHOUSE.mkdir(parents=True, exist_ok=True)
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps({"complete": True, "season": int(season), "races": cleaned}, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(cache)
        return cleaned
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError):
        # Offline fallback: retain the last complete snapshot if it exists.
        if cache.exists():
            try:
                payload = json.loads(cache.read_text(encoding="utf-8"))
                return payload.get("races", [])
            except (OSError, ValueError, TypeError):
                pass
        return []


@st.cache_data(ttl=86400, show_spinner=False)
def load_driver_standings(season: int, refresh: bool = False) -> list[dict]:
    cache = WAREHOUSE / f"driver_standings_{int(season)}.json"
    if cache.exists() and not refresh:
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("standings") is not None:
                return payload["standings"]
        except (OSError, ValueError, TypeError):
            pass
    try:
        response = requests.get(
            f"https://api.jolpi.ca/ergast/f1/{int(season)}/driverStandings.json",
            params={"limit": 100}, timeout=20,
        )
        response.raise_for_status()
        lists = response.json().get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
        standings = lists[0].get("DriverStandings", []) if lists else []
        WAREHOUSE.mkdir(parents=True, exist_ok=True)
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps({"season": int(season), "standings": standings}, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(cache)
        return standings
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError):
        if cache.exists():
            try:
                return json.loads(cache.read_text(encoding="utf-8")).get("standings", [])
            except (OSError, ValueError, TypeError):
                pass
        return []


# -----------------------------------------------------------------------------
# Build season driver catalog from actual race results
# -----------------------------------------------------------------------------
def build_driver_catalog(season: int, races: list[dict]) -> list[dict]:
    roster = F.get_season_roster(season) or {}
    roster_by_name: dict[tuple[str, str], dict] = {}
    for team_name, entries in roster.items():
        for item in entries:
            key = (str(item.get("first_name", "")).casefold(), str(item.get("last_name", "")).casefold())
            if all(key):
                roster_by_name[key] = {**item, "team_name": team_name}

    appearances: dict[str, list[dict]] = defaultdict(list)
    driver_info: dict[str, dict] = {}
    for race in races:
        for result in race.get("Results", []):
            d = result.get("Driver") or {}
            key = driver_id_from_result(result)
            if not key:
                continue
            constructor = (result.get("Constructor") or {}).get("name", "Unknown constructor")
            appearances[key].append({"team": constructor, "round": safe_int(race.get("round")) or 0})
            name_key = (str(d.get("givenName", "")).casefold(), str(d.get("familyName", "")).casefold())
            roster_item = roster_by_name.get(name_key, {})
            if key not in driver_info:
                team_counts = Counter()
                driver_info[key] = {
                    "driver_id": key,
                    "first_name": d.get("givenName", "Unknown"),
                    "last_name": d.get("familyName", "Driver"),
                    "driver_number": result.get("number") or d.get("permanentNumber") or roster_item.get("driver_number"),
                    "name_acronym": d.get("code") or roster_item.get("name_acronym") or str(d.get("familyName", "DRV"))[:3].upper(),
                    "nationality": d.get("nationality") or roster_item.get("nationality", ""),
                    "team_name": constructor,
                    "team_colour": clean_hex(roster_item.get("team_colour") or F.get_fallback_color(constructor)),
                    "headshot_url": roster_item.get("headshot_url", ""),
                }
    # If a driver represented multiple teams, use the constructor with the most race entries.
    for key, records in appearances.items():
        team = Counter(x["team"] for x in records).most_common(1)[0][0]
        info = driver_info[key]
        info["team_name"] = team
        # Use the matching season roster colour if it exists; otherwise the known team palette.
        for (first, last), item in roster_by_name.items():
            if first == info["first_name"].casefold() and last == info["last_name"].casefold():
                if item.get("team_name", "").casefold() == team.casefold():
                    info["team_colour"] = clean_hex(item.get("team_colour") or F.get_fallback_color(team))
                    info["headshot_url"] = item.get("headshot_url") or info.get("headshot_url", "")
                    break
        info["starts_recorded"] = len(records)
    return sorted(driver_info.values(), key=lambda d: (d["last_name"].casefold(), d["first_name"].casefold()))


def get_driver_records(races: list[dict], driver_id: str) -> pd.DataFrame:
    rows = []
    for race in races:
        result = next((r for r in race.get("Results", []) if driver_id_from_result(r) == driver_id), None)
        if not result:
            continue
        driver = result.get("Driver") or {}
        constructor = result.get("Constructor") or {}
        rows.append({
            "round": safe_int(race.get("round")),
            "event": race.get("raceName", "Grand Prix"),
            "date": race.get("date", ""),
            "position": numeric_race_position(result),
            "grid": safe_int(result.get("grid")),
            "points": safe_float(result.get("points")) or 0.0,
            "status": str(result.get("status") or ""),
            "actual_start": is_actual_start(str(result.get("status") or "")),
            "classified_finish": is_classified_finish(str(result.get("status") or ""), result.get("positionText")),
            "constructor": constructor.get("name", ""),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("round") if not df.empty else df


def result_lookup(races: list[dict]) -> dict[tuple[int, str], dict]:
    lookup = {}
    for race in races:
        rnd = safe_int(race.get("round"))
        if rnd is None:
            continue
        for result in race.get("Results", []):
            key = driver_id_from_result(result)
            if key:
                lookup[(rnd, key)] = result
    return lookup


def qualifying_lookup(qualifying: list[dict]) -> dict[tuple[int, str], dict]:
    lookup = {}
    for race in qualifying:
        rnd = safe_int(race.get("round"))
        if rnd is None:
            continue
        for result in race.get("QualifyingResults", []):
            key = driver_id_from_result(result)
            if key:
                lookup[(rnd, key)] = result
    return lookup


def driver_standings_lookup(standings: list[dict]) -> dict[str, dict]:
    return {str((item.get("Driver") or {}).get("driverId")): item for item in standings if (item.get("Driver") or {}).get("driverId")}

# -----------------------------------------------------------------------------
# Driver stats and normalized performance indices
# -----------------------------------------------------------------------------
def build_qualifying_frame(qualifying: list[dict], driver_id: str) -> pd.DataFrame:
    rows = []
    for race in qualifying:
        rnd = safe_int(race.get("round"))
        result = next((x for x in race.get("QualifyingResults", []) if driver_id_from_result(x) == driver_id), None)
        if not result:
            continue
        rows.append({"round": rnd, "event": race.get("raceName", "Grand Prix"), "position": safe_int(result.get("position")),
                     "q1": result.get("Q1"), "q2": result.get("Q2"), "q3": result.get("Q3")})
    df = pd.DataFrame(rows)
    return df.sort_values("round") if not df.empty else df


def summary_for_driver(driver: dict, records: pd.DataFrame, standings_map: dict[str, dict], qualifying_df: pd.DataFrame) -> dict:
    driver_id = driver["driver_id"]
    official = standings_map.get(driver_id, {})
    starts = int(records["actual_start"].sum()) if not records.empty else 0
    valid_positions = records["position"].dropna() if not records.empty else pd.Series(dtype=float)
    wins = int((valid_positions == 1).sum())
    podiums = int((valid_positions <= 3).sum())
    gp_points = float(records["points"].sum()) if not records.empty else 0.0
    official_points = safe_float(official.get("points"))
    points = official_points if official_points is not None else gp_points
    wdc = safe_int(official.get("position"))
    poles = int((qualifying_df["position"] == 1).sum()) if not qualifying_df.empty else 0
    win_rate = (wins / starts * 100.0) if starts else 0.0
    return {
        "starts": starts, "wins": wins, "podiums": podiums, "points": points,
        "gp_points": gp_points, "wdc": wdc, "poles": poles, "win_rate": win_rate,
        "avg_finish": float(valid_positions.mean()) if len(valid_positions) else None,
        "dnfs": int((~records["classified_finish"] & records["actual_start"]).sum()) if not records.empty else 0,
    }


def build_season_indices(all_drivers: list[dict], records_by_id: dict[str, pd.DataFrame], qframes: dict[str, pd.DataFrame], field_size: int) -> dict[str, dict]:
    # All axes are normalized relative to the same season field (0–100).
    max_position = max(field_size - 1, 1)
    points_per_start = {}
    for d in all_drivers:
        df = records_by_id.get(d["driver_id"], pd.DataFrame())
        starts = int(df["actual_start"].sum()) if not df.empty else 0
        points = float(df["points"].sum()) if not df.empty else 0.0
        points_per_start[d["driver_id"]] = points / starts if starts else 0.0
    best_pps = max(points_per_start.values(), default=0.0)

    output = {}
    for d in all_drivers:
        key = d["driver_id"]
        df = records_by_id.get(key, pd.DataFrame())
        qdf = qframes.get(key, pd.DataFrame())
        finish_positions = df["position"].dropna().astype(float) if not df.empty else pd.Series(dtype=float)
        q_positions = qdf["position"].dropna().astype(float) if not qdf.empty else pd.Series(dtype=float)
        grids = df["grid"].dropna().astype(float) if not df.empty else pd.Series(dtype=float)
        race_mean = float(finish_positions.mean()) if len(finish_positions) else None
        q_mean = float(q_positions.mean()) if len(q_positions) else None
        # Lower average position maps to a higher index.
        race_index = max(0.0, min(100.0, 100.0 * (field_size - race_mean) / max_position)) if race_mean is not None else None
        quali_index = max(0.0, min(100.0, 100.0 * (field_size - q_mean) / max_position)) if q_mean is not None else None
        # Consistency rewards a smaller standard deviation of finishing position.
        finish_std = float(finish_positions.std(ddof=0)) if len(finish_positions) >= 2 else None
        consistency = max(0.0, min(100.0, 100.0 * (1.0 - min(finish_std / max(field_size / 2.0, 1.0), 1.0)))) if finish_std is not None else None
        # 50 is neutral (no net grid-to-finish gain); gains > 50, losses < 50.
        # Exclude pit-lane/unknown grid values (0) from this index.
        gain_rows = df.dropna(subset=["grid", "position"]).copy() if not df.empty else pd.DataFrame()
        if not gain_rows.empty:
            gain_rows = gain_rows[(gain_rows["grid"] > 0) & (gain_rows["position"] > 0)]
        deltas = (gain_rows["grid"] - gain_rows["position"]) if not gain_rows.empty else pd.Series(dtype=float)
        mean_gain = float(deltas.mean()) if len(deltas) else None
        position_gain = max(0.0, min(100.0, 50.0 + 50.0 * mean_gain / max_position)) if mean_gain is not None else None
        starts_mask = df["actual_start"] if not df.empty else pd.Series(dtype=bool)
        finish_rate = (float(df.loc[starts_mask, "classified_finish"].mean()) * 100.0) if len(starts_mask) and starts_mask.any() else None
        pps = points_per_start[key]
        points_efficiency = (100.0 * pps / best_pps) if best_pps > 0 else None
        output[key] = {
            "Qualifying Pace": quali_index,
            "Race Result": race_index,
            "Race Consistency": consistency,
            "Position Gain": position_gain,
            "Reliability": finish_rate,
            "GP Points / Start": points_efficiency,
        }
    return output


def index_methodology_text() -> str:
    return (
        "All radar values are transparent 0–100 season-relative indices, not official FIA ratings. "
        "Qualifying Pace and Race Result convert average position against the season's maximum field size "
        "(P1 = 100; last place = 0). Race Consistency is 100 × [1 − min(population SD of classified positions ÷ half the field size, 1)]. "
        "Position Gain is centred at 50 (no net grid-to-finish change); gains score above 50 and losses below 50, "
        "scaled by the field size. Reliability is the percentage of recorded starts classified as Finished or +1 Lap etc. "
        "GP Points / Start is the driver's race-result points per start divided by the highest such rate in the season × 100. "
        "Missing data is shown as unavailable, not zero. Sprint points are not included in GP Points / Start."
    )

# -----------------------------------------------------------------------------
# Rendering helpers
# -----------------------------------------------------------------------------
def profile_card(driver: dict, label: str, accent: str, variant: str, stats: dict) -> None:
    name = f"{driver['first_name']} {driver['last_name']}"
    team = driver.get("team_name", "Unknown constructor")
    team_logo_rel = F.get_team_logo(team)
    logo_src = F.get_local_image_base64(ROOT / team_logo_rel) if team_logo_rel else ""
    portrait_path = ROOT / F.clean_driver_filename(driver["first_name"], driver["last_name"], st.session_state.compare_season)
    portrait_src = F.get_local_image_base64(portrait_path) or driver.get("headshot_url") or F.DEFAULT_HEADSHOT
    if logo_src:
        watermark_style = f"--logo-image:url('data:image/png;base64,{logo_src.split(',', 1)[-1]}')"
    else:
        watermark_style = "--logo-image:none"
    win_rate = stats["win_rate"]
    wdc_value = f"P{stats['wdc']}" if stats["wdc"] is not None else "—"
    points_value = f"{stats['points']:,.0f}" if float(stats["points"]).is_integer() else f"{stats['points']:,.1f}"
    metrics = [
        ("trophy", "WDC", wdc_value),
        ("points", "POINTS", points_value),
        ("flag", "WINS", str(stats["wins"])),
        ("medal", "PODIUMS", str(stats["podiums"])),
    ]
    metric_html = "".join(
        f"<div class='profile-metric'><div class='profile-metric-head'>{icon_svg(icon, accent, 12)}<span>{text}</span></div>"
        f"<div class='profile-metric-value'>{value}</div></div>"
        for icon, text, value in metrics
    )
    number = html.escape(str(driver.get("driver_number") or "—"))
    card = (
        f"<div class='driver-profile profile-{variant}' style=\"--team:{accent}; {watermark_style}\">"
        f"<img class='profile-portrait' src=\"{html.escape(portrait_src, quote=True)}\" alt=\"{html.escape(name, quote=True)}\">"
        f"<div class='dp-main'>"
        f"<div class='dp-top'><span class='driver-slot'>{label}</span><span class='driver-number'>#{number}</span></div>"
        f"<div class='driver-name'>{html.escape(name)}</div>"
        f"<div class='driver-team'>{html.escape(team)}</div>"
        f"<div class='winrate-row'><span class='winrate-label'>WIN RATE</span>"
        f"<span class='winrate-value'>{win_rate:.1f}%</span>"
        f"<div class='winrate-track'><div class='winrate-fill' style='width:{max(0, min(100, win_rate)):.1f}%'></div></div></div>"
        f"<div class='winrate-detail'>{stats['wins']} wins · {stats['starts'] - stats['wins']} non-wins · {stats['starts']} starts</div>"
        f"</div>"
        f"<div class='profile-metrics'>{metric_html}</div>"
        f"</div>"
    )
    st.markdown(card, unsafe_allow_html=True)


def overview_card(title: str, icon: str, value_a: str, value_b: str, accent_a: str, accent_b: str,
                  foot: str, share_a: float | None = None) -> None:
    split = ""
    if share_a is not None:
        pct = max(0.0, min(100.0, share_a * 100))
        split = (f"<div class='compare-split'><div style='width:{pct:.1f}%;background:{accent_a}'></div>"
                 f"<div style='width:{100 - pct:.1f}%;background:{accent_b}'></div></div>")
    st.markdown(
        f"<div class='compare-card'>"
        f"<div class='compare-card-head'>{icon_svg(icon, '#AAB5C5', 13)} <span>{html.escape(title.upper())}</span></div>"
        f"<div class='compare-card-values'>"
        f"<span class='compare-value' style='color:{accent_a}'>{html.escape(value_a)}</span>"
        f"<span class='compare-vs'>VS</span>"
        f"<span class='compare-value' style='color:{accent_b}'>{html.escape(value_b)}</span></div>"
        f"{split}<div class='compare-card-foot'>{html.escape(foot)}</div></div>",
        unsafe_allow_html=True,
    )


def make_radar(indices_a: dict, indices_b: dict, name_a: str, name_b: str, color_a: str, color_b: str) -> go.Figure:
    categories = list(indices_a.keys())
    vals_a = [indices_a.get(k) if indices_a.get(k) is not None else np.nan for k in categories]
    vals_b = [indices_b.get(k) if indices_b.get(k) is not None else np.nan for k in categories]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals_a + vals_a[:1], theta=categories + categories[:1], fill="toself", name=name_a,
        line=dict(color=color_a, width=2.5), fillcolor=rgba(color_a, .19),
        marker=dict(size=5, color=color_a, symbol="circle"),
        hovertemplate="%{theta}<br>Index: %{r:.1f}/100<extra>" + name_a + "</extra>",
    ))
    fig.add_trace(go.Scatterpolar(
        r=vals_b + vals_b[:1], theta=categories + categories[:1], fill="toself", name=name_b,
        line=dict(color=color_b, width=2.5), fillcolor=rgba(color_b, .12),
        marker=dict(size=5, color=color_b, symbol="diamond"),
        hovertemplate="%{theta}<br>Index: %{r:.1f}/100<extra>" + name_b + "</extra>",
    ))
    fig.update_layout(
        height=310, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,18,27,.45)",
        font=dict(family="Titillium Web, sans-serif", color="#E8EDF5", size=9),
        margin=dict(l=52, r=52, t=18, b=18), showlegend=False,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], tickvals=[25, 50, 75, 100],
                            gridcolor="#344052", linecolor="#465267", tickfont=dict(size=8, color="#AAB5C5")),
            angularaxis=dict(gridcolor="#344052", linecolor="#465267", tickfont=dict(size=9, color="#DCE3ED")),
        ),
    )
    return fig


def points_display(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"

# -----------------------------------------------------------------------------
# HDFS Silver/Gold race telemetry analytics
# -----------------------------------------------------------------------------


def _driver_display_name(driver: dict) -> str:
    """Return the driver's readable full name for telemetry labels."""
    return f"{driver.get('first_name', '')} {driver.get('last_name', '')}".strip()


def _driver_code(driver: dict) -> str:
    """Return the driver's three-letter telemetry identifier."""
    return str(driver.get("name_acronym") or driver.get("last_name", "DRV")[:3]).strip().upper()


def _telemetry_progress_percent(frame: pd.DataFrame) -> tuple[pd.Series, str]:
    """Use ETL relative distance; fall back transparently to lap distance."""
    relative = pd.to_numeric(frame.get("rel_distance"), errors="coerce")
    valid = relative.notna()
    if valid.mean() >= 0.80 and relative[valid].between(-0.01, 1.01).mean() >= 0.80:
        return relative.clip(0, 1) * 100.0, "ETL relative distance"

    distance = pd.to_numeric(frame.get("distance_m"), errors="coerce")
    valid_distance = distance.dropna()
    if len(valid_distance) >= 2 and valid_distance.max() > valid_distance.min():
        progress = (distance - valid_distance.min()) / (valid_distance.max() - valid_distance.min()) * 100.0
        return progress, "normalised lap distance fallback"

    sample_index = pd.to_numeric(frame.get("sample_index"), errors="coerce")
    if sample_index.notna().sum() >= 2 and sample_index.max() > sample_index.min():
        progress = (sample_index - sample_index.min()) / (sample_index.max() - sample_index.min()) * 100.0
        return progress, "sample-index fallback"

    return pd.Series(np.nan, index=frame.index), "unavailable"


def _telemetry_metric_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    speed = pd.to_numeric(frame.get("speed_kmh"), errors="coerce")
    throttle = pd.to_numeric(frame.get("throttle_pct"), errors="coerce")
    rpm = pd.to_numeric(frame.get("rpm"), errors="coerce")
    brake = pd.to_numeric(frame.get("brake"), errors="coerce")
    brake_valid = brake.dropna()
    return {
        "top_speed": float(speed.max()) if speed.notna().any() else np.nan,
        "average_speed": float(speed.mean()) if speed.notna().any() else np.nan,
        "average_throttle": float(throttle.mean()) if throttle.notna().any() else np.nan,
        "maximum_rpm": float(rpm.max()) if rpm.notna().any() else np.nan,
        "braking_samples": int((brake_valid > 0).sum()),
        "braking_pct": float((brake_valid > 0).mean() * 100.0) if len(brake_valid) else np.nan,
    }



def _telemetry_numeric_profile(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Return one row per progress value without averaging discrete states.

    Continuous telemetry (GPS, speed, throttle and RPM) is averaged when
    duplicate progress values occur. Gear and brake are states, so the last
    recorded sample at that progress is retained instead of creating values
    such as gear 5.5 or brake 0.4.
    """
    keep = ["progress_pct", *columns]
    available = [column for column in keep if column in frame.columns]
    if "progress_pct" not in available:
        return pd.DataFrame(columns=keep)

    profile = frame[available].copy()
    for column in available:
        profile[column] = pd.to_numeric(profile[column], errors="coerce")
    profile = profile.dropna(subset=["progress_pct"])
    if profile.empty:
        return profile

    # Preserve telemetry sample order for duplicate progress values.
    if "sample_index" in frame.columns:
        profile["__sample_order"] = pd.to_numeric(
            frame.loc[profile.index, "sample_index"], errors="coerce"
        )
        profile = profile.sort_values(
            ["progress_pct", "__sample_order"], kind="mergesort"
        ).drop(columns=["__sample_order"])
    else:
        profile = profile.sort_values("progress_pct", kind="mergesort")

    discrete = {"gear", "brake", "drs"}
    aggregate_columns = [column for column in columns if column in profile.columns]
    aggregations = {
        column: (
            lambda values: values.dropna().iloc[-1] if values.notna().any() else np.nan
        ) if column in discrete else "mean"
        for column in aggregate_columns
    }
    result = profile.groupby("progress_pct", as_index=False, sort=True).agg(aggregations)
    for column in discrete.intersection(result.columns):
        result[column] = pd.to_numeric(result[column], errors="coerce").round()
    return result


def _telemetry_interpolate(
    profile: pd.DataFrame, column: str, grid: np.ndarray
) -> np.ndarray | None:
    """Interpolate one telemetry channel only inside its recorded progress range."""
    if column not in profile.columns or profile.empty:
        return None
    valid = profile[["progress_pct", column]].dropna().sort_values("progress_pct")
    if len(valid) < 2:
        return None
    xp = valid["progress_pct"].to_numpy(dtype=float)
    fp = valid[column].to_numpy(dtype=float)
    unique = np.concatenate(([True], np.diff(xp) > 1e-9))
    xp, fp = xp[unique], fp[unique]
    if len(xp) < 2 or np.any(np.diff(xp) <= 0):
        return None
    if grid.min() < xp.min() or grid.max() > xp.max():
        return None
    return np.interp(grid, xp, fp)


def _audit_flag_for_driver(
    quality: pd.DataFrame, driver_code: str, column: str
) -> bool | None:
    """Read a boolean quality flag without treating missing values as valid."""
    if quality.empty or column not in quality.columns or "driver_code" not in quality.columns:
        return None
    rows = quality[quality["driver_code"].astype(str).str.upper() == driver_code.upper()]
    if rows.empty:
        return None
    value = rows.iloc[0][column]
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def _gps_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Return valid x/y coordinates indexed by normalised lap progress."""
    profile = _telemetry_numeric_profile(frame, ("x", "y"))
    if not {"x", "y"}.issubset(profile.columns):
        return pd.DataFrame(columns=["progress_pct", "x", "y"])
    profile = profile.dropna(subset=["x", "y"]).sort_values("progress_pct")
    if len(profile) < 10 or profile["progress_pct"].nunique() < 10:
        return pd.DataFrame(columns=["progress_pct", "x", "y"])
    return profile.reset_index(drop=True)


def _matched_gps_separation(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    quality: pd.DataFrame,
    code_a: str,
    code_b: str,
) -> tuple[pd.DataFrame, str | None]:
    """Calculate Euclidean x/y separation at matched normalised lap progress."""
    map_a = _audit_flag_for_driver(quality, code_a, "track_map_usable")
    map_b = _audit_flag_for_driver(quality, code_b, "track_map_usable")
    if map_a is not True or map_b is not True:
        return pd.DataFrame(), "Gold quality audit does not confirm track-map usability for both drivers."
    gps_a, gps_b = _gps_profile(frame_a), _gps_profile(frame_b)
    if gps_a.empty or gps_b.empty:
        return pd.DataFrame(), "At least one driver has insufficient valid GPS x/y samples."
    lower = max(float(gps_a["progress_pct"].min()), float(gps_b["progress_pct"].min()))
    upper = min(float(gps_a["progress_pct"].max()), float(gps_b["progress_pct"].max()))
    if upper <= lower:
        return pd.DataFrame(), "The two GPS traces do not have an overlapping lap-progress range."
    point_count = max(100, min(500, min(len(gps_a), len(gps_b))))
    grid = np.linspace(lower, upper, point_count)
    ax = _telemetry_interpolate(gps_a, "x", grid)
    ay = _telemetry_interpolate(gps_a, "y", grid)
    bx = _telemetry_interpolate(gps_b, "x", grid)
    by = _telemetry_interpolate(gps_b, "y", grid)
    if any(value is None for value in (ax, ay, bx, by)):
        return pd.DataFrame(), "GPS coordinates could not be aligned reliably across the selected lap."
    separation = np.hypot(ax - bx, ay - by)
    result = pd.DataFrame({
        "progress_pct": grid,
        "separation_m": separation,
        "driver_a_x": ax,
        "driver_a_y": ay,
        "driver_b_x": bx,
        "driver_b_y": by,
    })
    result = result.replace([np.inf, -np.inf], np.nan).dropna(subset=["separation_m"])
    if len(result) < 20:
        return pd.DataFrame(), "Too few matched GPS positions remain for a reliable comparison."
    return result, None


def _telemetry_layout(fig: go.Figure, title: str = "", height: int = 250) -> go.Figure:
    """Compact telemetry chart body. Headings are drawn above with panel_head()."""
    fig.update_layout(
        template="plotly_dark", height=height, autosize=True, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Titillium Web, sans-serif", color="#DCE5F1", size=12),
        margin=dict(l=56, r=14, t=12, b=44),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#172131", bordercolor="#526176",
                        font=dict(family="Titillium Web, sans-serif", color="#FFFFFF", size=11)),
    )
    fig.update_xaxes(
        title="Lap progress (%)", range=[0, 100], gridcolor="rgba(94,112,137,.22)", zeroline=False,
        showline=True, linecolor="#344258", ticks="outside", tickfont=dict(size=11, color="#AAB7C8"),
        title_font=dict(size=12, color="#B8C5D6"), title_standoff=4,
    )
    fig.update_yaxes(
        gridcolor="rgba(94,112,137,.22)", zerolinecolor="#526176", showline=True, linecolor="#344258",
        ticks="outside", tickfont=dict(size=11, color="#AAB7C8"), title_font=dict(size=12, color="#B8C5D6"),
        title_standoff=4,
    )
    return fig


def _circuit_chart_heading(icon: str, title: str, subtitle: str = "") -> None:
    panel_head(title, subtitle)


def _fmt(value, template: str) -> str:
    return template.format(value) if pd.notna(value) else "—"


def _telemetry_stat_rows(rows: list[tuple[str, str, str, dict]]) -> None:
    """One compact row per driver: identity + five metric chips."""
    html_rows = []
    for code, name, accent, s in rows:
        chips = [
            ("Top speed", _fmt(s["top_speed"], "{:.1f} km/h")),
            ("Avg speed", _fmt(s["average_speed"], "{:.1f} km/h")),
            ("Avg throttle", _fmt(s["average_throttle"], "{:.1f}%")),
            ("Max RPM", _fmt(s["maximum_rpm"], "{:,.0f}")),
            ("Braking", _fmt(s["braking_pct"], "{:.1f}%")),
        ]
        chip_html = "".join(f"<div class='tele-chip'><div class='l'>{l}</div><div class='v'>{v}</div></div>" for l, v in chips)
        html_rows.append(
            f"<div class='tele-row'><div class='tele-id' style='--c:{html.escape(accent)}'>"
            f"<span class='tele-code'>{html.escape(code)}</span><span class='tele-name'>{html.escape(name)}</span></div>"
            f"{chip_html}</div>"
        )
    st.markdown("".join(html_rows), unsafe_allow_html=True)


def render_race_telemetry_section(
    season: int,
    driver_a: dict,
    driver_b: dict,
    color_a: str,
    color_b: str,
) -> None:
    """Validated same-lap Race telemetry from the HDFS warehouse, laid out as a compact dashboard."""
    code_a, code_b = _driver_code(driver_a), _driver_code(driver_b)
    name_a, name_b = _driver_display_name(driver_a), _driver_display_name(driver_b)

    try:
        with st.spinner("Reading Gold comparison candidates from HDFS..."):
            candidates = load_telemetry_pair_candidates(season, code_a, code_b)
    except TelemetryDataError as exc:
        st.warning("Race telemetry is not available in this app session yet.")
        st.caption(str(exc))
        st.info(
            "The lap-time and sector analysis remains available independently. Start HDFS, "
            "confirm the Race telemetry Silver/Gold outputs exist, and check FOR1SIGHT_HDFS_URI "
            "if your NameNode is not localhost:9000."
        )
        return

    if candidates.empty:
        st.info(
            f"No Gold comparison candidate was found for {code_a} vs {code_b} in {season}. "
            "The pair table lists drivers who have common Race laps that passed the "
            "driving-style telemetry quality checks. Try another driver pair or season."
        )
        return

    event_options = candidates["event_name"].astype(str).tolist()
    default_event_index = next(
        (i for i, value in enumerate(event_options) if "australian grand prix" in value.casefold()), 0,
    )

    dc_section("Lap selection", "pick a Grand Prix and a lap both drivers completed with validated telemetry", "flag")
    with st.container(border=True):
        filter_cols = st.columns([2, 1, 3], gap="medium")
        with filter_cols[0]:
            selected_event = st.selectbox(
                "TELEMETRY GRAND PRIX", event_options, index=default_event_index,
                key=f"telemetry_event_{season}_{code_a}_{code_b}",
            )
        selected_pair = candidates[candidates["event_name"].astype(str) == selected_event].iloc[0]
        common_laps = []
        for token in str(selected_pair.get("common_laps", "")).split(","):
            try:
                common_laps.append(int(token.strip()))
            except (TypeError, ValueError):
                continue
        if not common_laps:
            st.warning("The selected Gold comparison candidate has no readable common-lap list.")
            return
        lap_index = common_laps.index(1) if 1 in common_laps else 0
        with filter_cols[1]:
            selected_lap = st.selectbox(
                "COMMON RACE LAP", common_laps, index=lap_index,
                key=f"telemetry_lap_{season}_{code_a}_{code_b}_{selected_pair['event_slug']}",
                format_func=lambda value: f"Lap {value}",
            )
        with filter_cols[2]:
            st.markdown(
                f"<div class='f1-muted' style='padding-top:1.55rem'>Gold validates "
                f"{int(selected_pair['common_lap_count']):,} common laps for {code_a} and {code_b} · session: Race</div>",
                unsafe_allow_html=True,
            )

    try:
        with st.spinner(f"Loading lap {selected_lap} Silver telemetry samples..."):
            quality = load_telemetry_audit(season, str(selected_pair["event_slug"]), code_a, code_b, selected_lap)
            samples = load_telemetry_lap_samples(season, str(selected_pair["event_slug"]), code_a, code_b, selected_lap)
    except TelemetryDataError as exc:
        st.error("The selected telemetry records could not be loaded.")
        st.caption(str(exc))
        if exc.__cause__ is not None:
            st.caption(f"Cause: {type(exc.__cause__).__name__}: {exc.__cause__}")
        return

    if samples.empty:
        st.warning("No validated Silver samples were returned for this event, driver pair and lap.")
        return

    driver_frames = {
        code_a: samples[samples["driver_code"].astype(str).str.upper() == code_a].copy(),
        code_b: samples[samples["driver_code"].astype(str).str.upper() == code_b].copy(),
    }
    missing = [code for code, frame in driver_frames.items() if frame.empty]
    if missing:
        st.warning("Telemetry samples are missing for: " + ", ".join(missing))
        return

    for frame in driver_frames.values():
        frame.sort_values("sample_index", inplace=True)
        frame["progress_pct"], frame.attrs["progress_method"] = _telemetry_progress_percent(frame)

    summaries = {code: _telemetry_metric_summary(driver_frames[code]) for code in (code_a, code_b)}
    driver_specs = ((code_a, name_a, color_a, "solid"), (code_b, name_b, color_b, "solid"))

    separation, separation_error = _matched_gps_separation(
        driver_frames[code_a], driver_frames[code_b], quality, code_a, code_b
    )
    sa_, sb_ = summaries[code_a], summaries[code_b]

    # ------------------------------------------------------------------ 1. lap summary (A vs B cards)
    dc_section("Lap summary", f"{selected_event} · lap {selected_lap} · ✓ marks the better figure", "points")
    lap_items = [
        ("Top speed", "speed", "top_speed", "{:.1f}", " km/h", "higher", "faster"),
        ("Average speed", "gauge", "average_speed", "{:.1f}", " km/h", "higher", "faster on average"),
        ("Average throttle", "throttle", "average_throttle", "{:.1f}", "%", "higher", "more time on the throttle"),
        ("Time on the brakes", "brake", "braking_pct", "{:.1f}", "%", "lower", "less time braking"),
        ("Max RPM", "rpm", "maximum_rpm", "{:,.0f}", " rpm", None, "higher peak"),
    ]
    cards = [dc_lap_card(label, icon, sa_.get(key), sb_.get(key), fmt, unit, better, verb, code_a, code_b, color_a, color_b)
             for label, icon, key, fmt, unit, better, verb in lap_items]
    if not separation_error and separation is not None and not separation.empty:
        sep = separation["separation_m"]
        cards.append(dc_sep_card(float(sep.mean()), float(sep.median()), float(sep.max())))
    st.markdown(f'<div class="dc-laps">{"".join(cards)}</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ 2. circuit replay (fixed 0.5x speed)
    dc_section("Circuit replay", "both cars on the GPS track at matched lap progress · played at 0.5× speed", "radar")
    map_quality_a = _audit_flag_for_driver(quality, code_a, "track_map_usable")
    map_quality_b = _audit_flag_for_driver(quality, code_b, "track_map_usable")
    replay_profiles = {
        code: _telemetry_numeric_profile(driver_frames[code], ("x", "y", "speed_kmh", "throttle_pct", "brake", "gear", "rpm"))
        for code in (code_a, code_b)
    }
    with st.container(key="dccard_replay"):
        dc_card_title("Interactive replay", "▶ Play or drag the slider · A = solid marker, B = white marker · live telemetry on the right")
        if map_quality_a is not True or map_quality_b is not True:
            st.warning("Interactive replay is disabled because Gold does not confirm track-map quality for both drivers.")
        else:
            try:
                replay_fig = build_interactive_track_replay(
                    replay_profiles[code_a], replay_profiles[code_b],
                    code_a=code_a, code_b=code_b, name_a=name_a, name_b=name_b,
                    color_a=color_a, color_b=color_b, playback_speed=0.5, frame_count=120, compact=False,
                    same_team=str(driver_a.get("team_name", "")).casefold() == str(driver_b.get("team_name", "")).casefold(),
                )
                render_plotly_chart(replay_fig, scroll_zoom=True, extra_height=40)
            except ValueError as exc:
                st.info(f"Interactive replay is unavailable for this lap: {exc}")

    # ------------------------------------------------------------------ 3. telemetry traces
    dc_section("Telemetry traces", f"{code_a} vs {code_b} · plotted against lap progress · hover for exact values", "trend")
    st.markdown(f'<div class="dc-legend"><span><i style="background:{color_a}"></i>{html.escape(name_a)}</span>'
                f'<span><i style="background:{color_b}"></i>{html.escape(name_b)}</span></div>', unsafe_allow_html=True)
    speed_fig, throttle_fig, brake_fig, rpm_fig, gear_fig = (go.Figure() for _ in range(5))
    for code, name, color, dash in driver_specs:
        frame = driver_frames[code]
        x = frame["progress_pct"]
        speed_fig.add_trace(go.Scatter(
            x=x, y=pd.to_numeric(frame["speed_kmh"], errors="coerce"), mode="lines", name=name,
            line=dict(color=color, width=2.6, dash=dash),
            customdata=frame[["distance_m", "gear", "rpm"]].to_numpy(),
            hovertemplate=(f"<b>{name}</b><br>Lap progress: %{{x:.1f}}%<br>Speed: %{{y:.1f}} km/h"
                           "<br>Distance: %{customdata[0]:.1f} m<br>Gear: %{customdata[1]}"
                           "<br>RPM: %{customdata[2]:,.0f}<extra></extra>"),
        ))
        throttle_fig.add_trace(go.Scatter(
            x=x, y=pd.to_numeric(frame["throttle_pct"], errors="coerce"), mode="lines", name=name,
            line=dict(color=color, width=2.2, dash=dash),
            hovertemplate=f"<b>{name}</b><br>Lap progress: %{{x:.1f}}%<br>Throttle: %{{y:.1f}}%<extra></extra>",
        ))
        brake_fig.add_trace(go.Scatter(
            x=x, y=pd.to_numeric(frame["brake"], errors="coerce"), mode="lines", name=name,
            line=dict(color=color, width=2.0, dash=dash, shape="hv"),
            hovertemplate=(f"<b>{name}</b><br>Lap progress: %{{x:.1f}}%"
                           "<br>Brake state: %{y:.0f} (1 = on, 0 = off)<extra></extra>"),
        ))
        rpm_fig.add_trace(go.Scatter(
            x=x, y=pd.to_numeric(frame["rpm"], errors="coerce"), mode="lines", name=name,
            line=dict(color=color, width=2.1, dash=dash),
            hovertemplate=f"<b>{name}</b><br>Lap progress: %{{x:.1f}}%<br>RPM: %{{y:,.0f}}<extra></extra>",
        ))
        gear_fig.add_trace(go.Scatter(
            x=x, y=pd.to_numeric(frame["gear"], errors="coerce"), mode="lines", name=name,
            line=dict(color=color, width=2.0, dash=dash, shape="hv"),
            hovertemplate=f"<b>{name}</b><br>Lap progress: %{{x:.1f}}%<br>Gear: %{{y:.0f}}<extra></extra>",
        ))
    trace_h = 300
    _telemetry_layout(speed_fig, height=trace_h)
    speed_fig.update_yaxes(title="km/h", rangemode="tozero")
    _telemetry_layout(throttle_fig, height=trace_h)
    throttle_fig.update_yaxes(title="Throttle (%)", range=[0, 105], dtick=25)
    _telemetry_layout(brake_fig, height=trace_h)
    brake_fig.update_yaxes(title="Brake", range=[-0.1, 1.15], tickvals=[0, 1], ticktext=["Off", "On"])
    _telemetry_layout(gear_fig, height=trace_h)
    gear_fig.update_yaxes(title="Gear", range=[0.5, 8.5], tickvals=list(range(1, 9)), dtick=1)
    _telemetry_layout(rpm_fig, height=trace_h)
    rpm_fig.update_yaxes(title="RPM")

    pairs = [
        (("speed", "Speed profile", "km/h through the lap", speed_fig), ("throttle", "Throttle application", "accelerator input (%)", throttle_fig)),
        (("brake", "Braking zones", "recorded on / off state", brake_fig), ("gear", "Gear selection", "recorded gear", gear_fig)),
    ]
    for left, right in pairs:
        cols = st.columns(2, gap="medium")
        for col, (key, title, sub, fig) in zip(cols, (left, right)):
            with col:
                with st.container(key=f"dccard_tele_{key}"):
                    dc_card_title(title, sub)
                    st.plotly_chart(fig, width="stretch", key=f"dc_tele_{key}", config={"displaylogo": False, "displayModeBar": "hover"})
    cols = st.columns(2, gap="medium")
    with cols[0]:
        with st.container(key="dccard_tele_rpm"):
            dc_card_title("Engine RPM", "engine speed")
            st.plotly_chart(rpm_fig, width="stretch", key="dc_tele_rpm", config={"displaylogo": False, "displayModeBar": "hover"})
    with cols[1]:
        with st.container(key="dccard_tele_sep"):
            if separation_error:
                dc_card_title("GPS separation", "matched lap progress")
                st.info(separation_error)
            else:
                mean_sep = float(separation["separation_m"].mean())
                dc_card_title("GPS separation", f"metres between the two cars · dashed = mean {mean_sep:.0f} m")
                dev_fig = go.Figure()
                dev_fig.add_trace(go.Scatter(
                    x=separation["progress_pct"], y=separation["separation_m"], mode="lines",
                    name=f"{code_a}–{code_b}", line=dict(color="#F4C95D", width=2.2),
                    fill="tozeroy", fillcolor="rgba(244,201,93,.12)",
                    hovertemplate="Lap progress: %{x:.1f}%<br>Separation: %{y:.1f} m<extra></extra>",
                ))
                dev_fig.add_hline(y=mean_sep, line=dict(dash="dash", color="#DCE3ED", width=1))
                _telemetry_layout(dev_fig, height=trace_h)
                dev_fig.update_yaxes(title="metres", rangemode="tozero")
                st.plotly_chart(dev_fig, width="stretch", key="dc_tele_sep", config={"displaylogo": False, "displayModeBar": "hover"})

    # ------------------------------------------------------------------ notes
    methods = sorted({
        str(value) for frame in driver_frames.values()
        for value in frame.get("rel_distance_source", pd.Series(dtype=str)).dropna().unique()
    })
    progress_methods = sorted({str(frame.attrs.get("progress_method", "unknown")) for frame in driver_frames.values()})
    with st.expander("Methodology & chart guide", expanded=False):
        st.markdown(
            "- **Speed / throttle / RPM / gear:** plotted against normalised lap progress for the same Race lap.\n"
            "- **Brake state:** the recorded 0/1 channel, not brake pressure.\n"
            "- **GPS separation:** Euclidean distance between the two recorded x/y positions at matched progress; "
            "not a time gap or lateral racing-line offset.\n\n"
            f"Distance source in Silver: {', '.join(methods) if methods else 'not recorded'} · "
            f"Alignment: {', '.join(progress_methods) if progress_methods else 'unknown'}.\n\n"
            "These are descriptive comparisons. Car setup, tyres, fuel load, traffic, weather and strategy influence the traces."
        )


def render_circuit_performance_tab(
    season: int,
    driver_a: dict,
    driver_b: dict,
    color_a: str,
    color_b: str,
) -> None:
    """Compact HDFS telemetry and circuit replay dashboard."""
    st.markdown(DC_CSS, unsafe_allow_html=True)
    render_race_telemetry_section(season, driver_a, driver_b, color_a, color_b)


# -----------------------------------------------------------------------------
# Season Head-to-Head (redesign in the Historical Performance / team page style)
# -----------------------------------------------------------------------------
DC_PAIR_H = 400
DC_SURFACE = "#0F131B"
DC_GREEN, DC_RED = "#2ECC71", "#F05A67"

DC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,700;0,800;0,900;1,800;1,900&display=swap');
.dc-hero{display:flex;justify-content:space-between;align-items:center;gap:14px;padding:16px 22px;margin-bottom:18px;border:1px solid #273245;
  border-left:5px solid #E10600;border-radius:16px;background:linear-gradient(110deg,rgba(225,6,0,.18),rgba(17,24,38,.95) 58%);}
.dc-hero .k{color:#ff5a5a;font-size:.7rem;font-weight:900;letter-spacing:.2em;}
.dc-hero h1{margin:.15rem 0 .1rem;padding:0;font-family:'Exo 2',sans-serif;font-size:2rem;font-weight:900;font-style:italic;color:#fff;text-transform:uppercase;line-height:1.05;}
.dc-hero .s{color:#9AA8BA;font-size:.85rem;}
.dc-sec{display:flex;align-items:center;gap:.7rem;margin:2.1rem 0 1rem;}
.dc-sec::before{content:"";width:4px;height:26px;background:#E10600;border-radius:2px;}
.dc-sec .ic{width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;flex:0 0 auto;
  background:linear-gradient(135deg,rgba(225,6,0,.95),rgba(150,4,0,.95));box-shadow:0 3px 10px rgba(225,6,0,.3);}
.dc-sec .ic svg{width:18px;height:18px;}
.dc-sec h3{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-size:1.3rem;font-weight:800;font-style:italic;color:#fff;text-transform:uppercase;letter-spacing:.05em;}
.dc-sec small{color:#9AA8BA;font-size:.85rem;align-self:flex-end;padding-bottom:.2rem;}
[class*="st-key-dccard_"]{background:rgba(18,22,31,.86);border:1px solid rgba(148,163,184,.18);border-radius:16px;padding:14px 16px 8px;gap:.55rem;}
[class*="st-key-dccard_"] [data-testid="stPlotlyChart"]{background:transparent !important;border:none !important;border-radius:0 !important;}
.dc-ct{display:flex;align-items:baseline;gap:.6rem;white-space:nowrap;overflow:hidden;height:22px;}
.dc-ct b{font-size:.74rem;letter-spacing:.15em;text-transform:uppercase;color:#C9D3E1;font-weight:800;}
.dc-ct span{font-size:.78rem;color:#7F8EA3;overflow:hidden;text-overflow:ellipsis;}
.dc-match{display:grid;grid-template-columns:minmax(0,1fr) 64px minmax(0,1fr);gap:.6rem;align-items:center;}
.dc-vs{width:56px;height:56px;border-radius:50%;display:grid;place-items:center;margin:auto;font-family:'Exo 2',sans-serif;font-weight:900;
  font-style:italic;font-size:1.2rem;color:#fff;background:linear-gradient(135deg,#E10600,#8f0400);box-shadow:0 0 0 4px rgba(225,6,0,.18),0 6px 18px rgba(0,0,0,.4);}
.dc-drv{position:relative;display:flex;gap:1rem;align-items:flex-end;padding:.9rem 1.1rem 0;border-radius:16px;overflow:hidden;min-height:196px;
  border:1px solid color-mix(in srgb,var(--dc) 45%,rgba(148,163,184,.18));
  background:linear-gradient(135deg,color-mix(in srgb,var(--dc) 28%,transparent),rgba(26,32,45,.95) 72%);}
.dc-drv.b{flex-direction:row-reverse;text-align:right;background:linear-gradient(225deg,color-mix(in srgb,var(--dc) 28%,transparent),rgba(26,32,45,.95) 72%);}
.dc-drv .num{position:absolute;top:.2rem;font-family:'Exo 2',sans-serif;font-size:4rem;font-weight:900;font-style:italic;color:rgba(255,255,255,.07);right:1rem;}
.dc-drv.b .num{right:auto;left:1rem;}
.dc-drv img.face{height:180px;width:auto;object-fit:contain;flex:0 0 auto;}
.dc-drv .info{flex:1;min-width:0;padding-bottom:.85rem;}
.dc-drv .slot{display:inline-block;padding:.1rem .55rem;border-radius:20px;font-size:.6rem;font-weight:900;letter-spacing:.16em;color:#fff;background:var(--dc);}
.dc-drv .first{color:#cfd8e6;font-size:.88rem;margin-top:.35rem;}
.dc-drv .last{font-family:'Exo 2',sans-serif;font-size:1.55rem;font-weight:900;color:#fff;text-transform:uppercase;line-height:1.05;}
.dc-drv .team{display:flex;align-items:center;gap:.4rem;color:#AEBACE;font-size:.82rem;margin:.15rem 0 .45rem;}
.dc-drv.b .team{justify-content:flex-end;}
.dc-drv .team img{height:18px;max-width:54px;object-fit:contain;filter:drop-shadow(0 0 4px rgba(255,255,255,.25));}
.dc-rate{display:flex;align-items:center;gap:.5rem;margin:.1rem 0 .5rem;}
.dc-drv.b .dc-rate{flex-direction:row-reverse;}
.dc-rate small{font-size:.58rem;letter-spacing:.14em;color:#9fb0c6;font-weight:900;}
.dc-rate b{font-family:'Exo 2',sans-serif;color:var(--dc);font-size:1.05rem;filter:brightness(1.3);}
.dc-rate i{flex:1;height:6px;background:rgba(255,255,255,.08);border-radius:4px;overflow:hidden;display:flex;}
.dc-drv.b .dc-rate i{justify-content:flex-end;}
.dc-rate i s{display:block;height:100%;background:var(--dc);border-radius:4px;}
.dc-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.35rem;}
.dc-stats div{background:rgba(0,0,0,.25);border-radius:8px;padding:.3rem .45rem;}
.dc-stats small{display:block;font-size:.56rem;letter-spacing:.12em;text-transform:uppercase;color:#8EA0B5;font-weight:800;}
.dc-stats b{font-family:'Exo 2',sans-serif;color:#fff;font-size:1.02rem;}
.dc-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.7rem;}
.dc-card{background:rgba(26,32,45,.92);border:1px solid rgba(148,163,184,.18);border-top:3px solid #E10600;border-radius:14px;padding:.8rem .95rem;}
.dc-card .h{display:flex;align-items:center;gap:.5rem;}
.dc-card .h span.i{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;background:rgba(225,6,0,.15);}
.dc-card .h b{font-size:.64rem;letter-spacing:.13em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.dc-card .v{display:flex;justify-content:space-between;align-items:baseline;margin:.45rem 0 .3rem;}
.dc-card .v strong{font-family:'Exo 2',sans-serif;font-size:1.65rem;font-weight:900;line-height:1;}
.dc-card .v em{font-style:normal;color:#6F7F94;font-size:.66rem;font-weight:800;letter-spacing:.12em;}
.dc-card .bar{display:flex;height:6px;border-radius:4px;overflow:hidden;gap:2px;background:rgba(255,255,255,.06);}
.dc-card .bar i{display:block;height:100%;}
.dc-card .f{color:#8EA0B5;font-size:.72rem;margin-top:.4rem;}
.dc-card .f b{color:#E6ECF5;}
.dc-legend{display:flex;flex-wrap:wrap;gap:.5rem;margin:.6rem 0 0;}
.dc-legend span{display:inline-flex;align-items:center;gap:.45rem;padding:.25rem .7rem;border-radius:999px;border:1px solid rgba(148,163,184,.2);
  background:rgba(255,255,255,.04);font-size:.8rem;color:#DDE4EE;font-weight:700;}
.dc-legend i{display:inline-block;width:22px;height:4px;border-radius:2px;}
.dc-kpis{display:grid;gap:.7rem;margin:0 0 1.1rem;}
.dc-laps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.75rem;margin-bottom:.4rem;}
.dc-lap{background:rgba(26,32,45,.92);border:1px solid rgba(148,163,184,.18);border-top:3px solid var(--ac,#8EA0B5);border-radius:14px;padding:.75rem .95rem .7rem;}
.dc-lap .hd{display:flex;align-items:center;gap:.5rem;margin-bottom:.5rem;}
.dc-lap .hd .ic{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;color:var(--ac,#8EA0B5);background:color-mix(in srgb,var(--ac,#8EA0B5) 18%,transparent);}
.dc-lap .hd .ic svg{width:17px;height:17px;}
.dc-lap .hd b{font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.dc-lap .rw{display:grid;grid-template-columns:2.7rem 1fr 6.6rem 1rem;align-items:center;gap:.5rem;margin:.32rem 0;opacity:.62;}
.dc-lap .rw.win{opacity:1;}
.dc-lap .rw .cd{font-size:.72rem;font-weight:900;color:#fff;border-left:3px solid var(--c);padding-left:.35rem;}
.dc-lap .rw i{height:10px;border-radius:5px;background:rgba(255,255,255,.06);overflow:hidden;display:block;}
.dc-lap .rw i s{display:block;height:100%;border-radius:5px;}
.dc-lap .rw b{font-family:'Exo 2',sans-serif;font-size:1.15rem;font-weight:900;color:#fff;text-align:right;white-space:nowrap;}
.dc-lap .rw b small{font-family:'Titillium Web',sans-serif;font-size:.66rem;color:#8EA0B5;font-weight:700;margin-left:.2rem;}
.dc-lap .rw em{font-style:normal;color:#2ECC71;font-weight:900;font-size:1rem;}
.dc-lap .big{font-family:'Exo 2',sans-serif;font-size:1.6rem;font-weight:900;color:#fff;line-height:1.1;}
.dc-lap .big small{font-family:'Titillium Web',sans-serif;font-size:.75rem;color:#8EA0B5;font-weight:700;}
.dc-lap .ft{font-size:.76rem;color:#9AA8BA;margin-top:.45rem;border-top:1px solid rgba(148,163,184,.1);padding-top:.4rem;}
.dc-lap .ft b{color:#E6ECF5;}
.dc-lap .ft .nb{color:#6F7F94;}
.dc-kpi{background:rgba(26,32,45,.92);border:1px solid rgba(148,163,184,.18);border-left:4px solid var(--ac);border-radius:12px;padding:.65rem .9rem;}
.dc-kpi small{display:block;font-size:.62rem;letter-spacing:.14em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.dc-kpi b{display:block;font-family:'Exo 2',sans-serif;font-size:1.45rem;font-weight:900;color:#fff;line-height:1.15;margin:.15rem 0 .1rem;}
.dc-kpi span{font-size:.74rem;color:#8EA0B5;line-height:1.35;}
.dc-kpi span b{display:inline;font-family:inherit;font-size:inherit;color:#E6ECF5;font-weight:800;margin:0;}
.dc-grid{overflow-x:auto;margin-top:.3rem;}
.dc-grid table{border-collapse:separate;border-spacing:3px;width:100%;font-size:.74rem;}
.dc-grid th{color:#8EA0B5;font-weight:800;font-size:.62rem;letter-spacing:.06em;text-align:center;padding:.1rem 0;}
.dc-grid td{text-align:center;height:28px;min-width:28px;border-radius:6px;font-weight:800;color:#fff;background:rgba(255,255,255,.035);}
.dc-grid td.lbl{text-align:left;background:none;white-space:nowrap;padding-right:.4rem;min-width:52px;}
.dc-grid td.lbl b{display:inline-block;border-left:3px solid var(--dc);padding-left:.4rem;}
.dc-grid td.win{background:#F5C542;color:#1A1300;}.dc-grid td.pod{background:#BFC8D4;color:#11151D;}.dc-grid td.p3{background:#D08A52;color:#1A0F05;}
.dc-grid td.pts{background:rgba(46,204,113,.42);}.dc-grid td.nopts{background:rgba(148,163,184,.16);color:#C9D3E1;}
.dc-grid td.dnf{background:rgba(240,90,103,.32);color:#FFB3B9;}.dc-grid td.abs{background:none;color:#4A5566;}
.dc-glegend{display:flex;flex-wrap:wrap;gap:.8rem;margin:.45rem 0 .2rem;font-size:.72rem;color:#9AA8BA;}
.dc-glegend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:.3rem;vertical-align:-2px;}
@media (max-width:1100px){.dc-laps{grid-template-columns:repeat(2,minmax(0,1fr));}.dc-kpis{grid-template-columns:repeat(2,minmax(0,1fr)) !important;}.dc-cards{grid-template-columns:repeat(2,minmax(0,1fr));}.dc-match{grid-template-columns:1fr;}.dc-vs{display:none;}}
</style>
"""

_DC_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{}</svg>'
DC_ICONS = {
    "duel": '<path d="M4 4l9 9M20 4l-9 9M8 16l-3 3M16 16l3 3M6.5 14.5l3 3M17.5 14.5l-3 3"/>',
    "flag": '<path d="M5 21V4"/><path d="M5 4h13v9H5"/><path d="M9.3 4v9M13.6 4v9M5 8.5h13"/>',
    "radar": '<path d="M12 3l8.5 6.2-3.2 10H6.7l-3.2-10z"/><path d="M12 8l3.8 2.8-1.4 4.4H9.6l-1.4-4.4z"/>',
    "trend": '<path d="M3 17l5-5 4 3 8-8"/><path d="M3 21h18"/>',
    "points": '<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/>',
    "users": '<circle cx="9" cy="8" r="3.2"/><circle cx="17" cy="9" r="2.6"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M14.5 14.6c3.3-.6 6.5 1.6 6.5 5.4"/>',
}
DC_RACE_CODES = {"miami": "MIA", "las vegas": "LVG", "emilia": "EMI", "united states": "USA", "mexico": "MEX", "são paulo": "BRA",
                 "sao paulo": "BRA", "barcelona": "BAR", "madrid": "MAD", "spanish": "ESP"}


def dc_section(title: str, subtitle: str, icon: str) -> None:
    st.markdown(f'<div class="dc-sec"><span class="ic">{_DC_SVG.format(DC_ICONS[icon])}</span><h3>{html.escape(title)}</h3>'
                f'<small>{html.escape(subtitle)}</small></div>', unsafe_allow_html=True)


def dc_card_title(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="dc-ct"><b>{html.escape(title)}</b><span>{html.escape(sub)}</span></div>', unsafe_allow_html=True)


def dc_race_code(race: dict) -> str:
    name = str(race.get("raceName", "")).lower()
    for key, code in DC_RACE_CODES.items():
        if key in name:
            return code
    country = ((race.get("Circuit") or {}).get("Location") or {}).get("country", "")
    return F.country_code(country) if country else f"R{race.get('round')}"


def dc_style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Titillium Web, sans-serif", color="#C9D3E1", size=13), margin=dict(l=8, r=10, t=12, b=8),
        hovermode="closest", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(family="Titillium Web, sans-serif", color="#EEF2F8", size=13)))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.08)", zeroline=False, linecolor="rgba(148,163,184,.25)", tickfont=dict(size=12))
    fig.update_yaxes(gridcolor="rgba(148,163,184,.08)", zeroline=False, linecolor="rgba(148,163,184,.25)", tickfont=dict(size=12))
    return fig


def dc_lap_seconds(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    try:
        if ":" in text:
            m, sec = text.split(":", 1)
            return int(m) * 60 + float(sec)
        return float(text)
    except ValueError:
        return None


def dc_kpis(items: list[tuple[str, str, str, str]]) -> None:
    """Row of takeaway cards: (label, value, explanation html, accent colour)."""
    cards = "".join(f'<div class="dc-kpi" style="--ac:{c}"><small>{html.escape(l)}</small><b>{html.escape(v)}</b><span>{sub}</span></div>'
                    for l, v, sub, c in items)
    st.markdown(f'<div class="dc-kpis" style="grid-template-columns:repeat({len(items)},minmax(0,1fr))">{cards}</div>', unsafe_allow_html=True)


def dc_results_grid(race_meta: list[dict], labels: dict, rows) -> str:
    head = "".join(f'<th title="{html.escape(r.get("raceName", ""), quote=True)}">{html.escape(labels.get(safe_int(r["round"]), ""))}</th>' for r in race_meta)
    body = []
    for code, df, color in rows:
        d = df.set_index("round") if not df.empty else pd.DataFrame()
        cells = []
        for r in race_meta:
            rnd = safe_int(r["round"])
            if d.empty or rnd not in d.index:
                cells.append('<td class="abs">·</td>')
                continue
            x = d.loc[rnd]
            tip = html.escape(f"{x['event']}: grid P{x['grid'] or 'L'}, " + (f"finished P{int(x['position'])}" if x["classified_finish"] else f"did not finish ({x['status']})")
                              + f" · {x['points']:g} pts", quote=True)
            if not x["classified_finish"]:
                cells.append(f'<td class="dnf" title="{tip}">✕</td>')
                continue
            p = int(x["position"])
            cls = "win" if p == 1 else "pod" if p == 2 else "p3" if p == 3 else "pts" if x["points"] > 0 else "nopts"
            cells.append(f'<td class="{cls}" title="{tip}">{p}</td>')
        body.append(f'<tr><td class="lbl"><b style="--dc:{color}">{html.escape(code)}</b></td>{"".join(cells)}</tr>')
    return (f'<div class="dc-grid"><table><tr><th></th>{head}</tr>{"".join(body)}</table><div class="dc-glegend">'
            '<span><i style="background:#F5C542"></i>Win</span><span><i style="background:#BFC8D4"></i>P2</span><span><i style="background:#D08A52"></i>P3</span>'
            '<span><i style="background:rgba(46,204,113,.42)"></i>Points</span><span><i style="background:rgba(148,163,184,.16)"></i>No points</span>'
            '<span><i style="background:rgba(240,90,103,.32)"></i>✕ Did not finish</span><span>· hover a cell for details</span></div></div>')


LAP_ICONS = {
    "speed": '<path d="M4 18a9 9 0 1 1 16 0"/><path d="M12 13l4.5-5"/>',
    "gauge": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "throttle": '<rect x="7" y="3" width="10" height="18" rx="2"/><path d="M7 14h10"/>',
    "brake": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>',
    "rpm": '<path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 4v5h-5"/>',
    "gap": '<path d="M4 12h16"/><path d="M7 8l-4 4 4 4M17 8l4 4-4 4"/>',
}


def dc_lap_card(label, icon, va, vb, fmt, unit, better, verb, code_a, code_b, color_a, color_b) -> str:
    """A-vs-B card: one bar per driver, ✓ on the better figure and a plain-language verdict."""
    svg = f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{LAP_ICONS[icon]}</svg>'
    if va is None or vb is None or pd.isna(va) or pd.isna(vb):
        return (f'<div class="dc-lap"><div class="hd"><span class="ic">{svg}</span><b>{html.escape(label)}</b></div>'
                f'<div class="ft">not recorded for both drivers</div></div>')
    va, vb = float(va), float(vb)
    top = max(abs(va), abs(vb)) or 1.0
    diff = va - vb
    if abs(diff) < 1e-9:
        win = None
    elif better == "higher":
        win = "A" if diff > 0 else "B"
    elif better == "lower":
        win = "A" if diff < 0 else "B"
    else:
        win = None
    accent = color_a if win == "A" else color_b if win == "B" else "#8EA0B5"
    rows = []
    for tag, code, v, col in (("A", code_a, va, color_a), ("B", code_b, vb, color_b)):
        is_win = win == tag
        rows.append(f'<div class="rw{" win" if is_win else ""}"><span class="cd" style="--c:{col}">{html.escape(code)}</span>'
                    f'<i><s style="width:{max(v / top * 100, 2):.1f}%;background:{col}"></s></i>'
                    f'<b>{fmt.format(v)}<small>{html.escape(unit.strip())}</small></b><em>{"✓" if is_win else ""}</em></div>')
    if abs(diff) < 1e-9:
        verdict = "Identical"
    elif win:
        verdict = f'<b style="color:{accent}">{html.escape(code_a if win == "A" else code_b)}</b> {verb} · {fmt.format(abs(diff))}{unit}'
    else:
        leader = code_a if diff > 0 else code_b
        verdict = f'<b>{html.escape(leader)}</b> {verb} · {fmt.format(abs(diff))}{unit} <span class="nb">(neither is better)</span>'
    return (f'<div class="dc-lap" style="--ac:{accent}"><div class="hd"><span class="ic">{svg}</span><b>{html.escape(label)}</b></div>'
            f'{"".join(rows)}<div class="ft">{verdict}</div></div>')


def dc_sep_card(mean_m: float, median_m: float, max_m: float) -> str:
    svg = f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{LAP_ICONS["gap"]}</svg>'
    return (f'<div class="dc-lap" style="--ac:#F4C95D"><div class="hd"><span class="ic">{svg}</span><b>Distance between the cars</b></div>'
            f'<div class="big">{mean_m:.0f}<small> m average</small></div>'
            f'<div class="rw"><span class="cd" style="--c:#F4C95D">MED</span><i><s style="width:{median_m / max(max_m, 1) * 100:.1f}%;background:#F4C95D"></s></i><b>{median_m:.0f}<small>m</small></b><em></em></div>'
            f'<div class="rw"><span class="cd" style="--c:#F4C95D">MAX</span><i><s style="width:100%;background:#F4C95D"></s></i><b>{max_m:.0f}<small>m</small></b><em></em></div>'
            f'<div class="ft">GPS distance at the same point of the lap · not a time gap</div></div>')


def dc_show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "displayModeBar": "hover"})


def dc_profile_html(driver: dict, slot: str, accent: str, variant: str, stats: dict, season: int) -> str:
    name_first, name_last = driver["first_name"], driver["last_name"]
    portrait = (F.get_local_image_base64(ROOT / F.clean_driver_filename(name_first, name_last, season))
                or driver.get("headshot_url") or F.DEFAULT_HEADSHOT)
    logo = F.image_uri(F.team_logo_file(driver.get("team_name", "")), 120)
    starts = stats["starts"]
    rate = (stats["podiums"] / starts * 100) if starts else 0.0
    wdc = f"P{stats['wdc']}" if stats["wdc"] is not None else "—"
    metrics = [("WDC", wdc), ("Points", points_display(stats["points"])), ("Wins", stats["wins"]), ("Podiums", stats["podiums"])]
    cells = "".join(f"<div><small>{k}</small><b>{v}</b></div>" for k, v in metrics)
    logo_html = f'<img src="{html.escape(logo, quote=True)}" alt="">' if logo else ""
    return (f'<div class="dc-drv {variant}" style="--dc:{accent}"><span class="num">{html.escape(str(driver.get("driver_number") or ""))}</span>'
            f'<img class="face" src="{html.escape(portrait, quote=True)}" alt=""><div class="info"><span class="slot">{slot}</span>'
            f'<div class="first">{html.escape(name_first)}</div><div class="last">{html.escape(name_last)}</div>'
            f'<div class="team">{logo_html}{html.escape(F.team_short_name(driver.get("team_name", "")))}</div>'
            f'<div class="dc-rate"><small>PODIUM RATE</small><b>{rate:.1f}%</b><i><s style="width:{min(rate, 100):.1f}%"></s></i></div>'
            f'<div class="dc-stats">{cells}</div></div></div>')


def dc_h2h_card(title: str, icon: str, va: str, vb: str, ca: str, cb: str, foot: str, share_a: float | None) -> str:
    bar = ""
    if share_a is not None:
        pct = max(0.0, min(100.0, share_a * 100))
        bar = f'<div class="bar"><i style="width:{pct:.1f}%;background:{ca}"></i><i style="width:{100 - pct:.1f}%;background:{cb}"></i></div>'
    return (f'<div class="dc-card"><div class="h"><span class="i">{icon_svg(icon, "#FF5A5A", 15)}</span><b>{html.escape(title)}</b></div>'
            f'<div class="v"><strong style="color:{ca}">{html.escape(va)}</strong><em>VS</em><strong style="color:{cb}">{html.escape(vb)}</strong></div>'
            f'{bar}<div class="f">{foot}</div></div>')


def dc_cumulative_points(season: int, races: list[dict], driver: dict, records: pd.DataFrame) -> pd.DataFrame:
    """Grand Prix + sprint points accumulated round by round (matches the official championship total)."""
    rounds = sorted({safe_int(r.get("round")) for r in races if safe_int(r.get("round")) is not None})
    gp = records.set_index("round")["points"].to_dict() if not records.empty else {}
    sprint = defaultdict(float)
    for row in F.load_sprint_points(season) or []:
        if str(row.get("driver", "")).casefold() == driver["last_name"].casefold():
            sprint[safe_int(row.get("round"))] += float(row.get("points") or 0)
    out = pd.DataFrame({"round": rounds})
    out["gp"] = out["round"].map(lambda r: float(gp.get(r, 0) or 0))
    out["sprint"] = out["round"].map(lambda r: sprint.get(r, 0.0))
    out["cumulative"] = (out["gp"] + out["sprint"]).cumsum()
    return out


def render_season_h2h(season, races, all_drivers, driver_a, driver_b, records_by_id, qframes, qualifying_races,
                      summary_a, summary_b, color_a, color_b, same_team):
    st.markdown(DC_CSS, unsafe_allow_html=True)
    full_a = f"{driver_a['first_name']} {driver_a['last_name']}"
    full_b = f"{driver_b['first_name']} {driver_b['last_name']}"
    code_a, code_b = str(driver_a.get("name_acronym") or "A"), str(driver_b.get("name_acronym") or "B")
    dash_b = "solid"  # solid lines for both drivers; teammates are told apart by opacity

    # ---- 1. the match-up ---------------------------------------------------
    dc_section("The match-up", f"{season} season · official standings and results", "users")
    st.markdown(f'<div class="dc-match">{dc_profile_html(driver_a, "DRIVER A", color_a, "a", summary_a, season)}<div class="dc-vs">VS</div>'
                f'{dc_profile_html(driver_b, "DRIVER B", color_b, "b", summary_b, season)}</div>', unsafe_allow_html=True)

    # ---- 2. head-to-head counts -----------------------------------------------
    max_field_size = max(max((len(r.get("Results", [])) for r in races), default=20), 2)
    indices = build_season_indices(all_drivers, records_by_id, qframes, max_field_size)
    indices_a, indices_b = indices.get(driver_a["driver_id"], {}), indices.get(driver_b["driver_id"], {})
    results_lookup = result_lookup(races)
    qual_lookup = qualifying_lookup(qualifying_races)
    common_rounds = sorted({rnd for rnd, key in results_lookup if key == driver_a["driver_id"]}
                           & {rnd for rnd, key in results_lookup if key == driver_b["driver_id"]})
    race_ahead = race_behind = race_ties = race_compared = 0
    for rnd in common_rounds:
        pa = numeric_race_position(results_lookup.get((rnd, driver_a["driver_id"]), {}))
        pb = numeric_race_position(results_lookup.get((rnd, driver_b["driver_id"]), {}))
        if pa is None or pb is None:
            continue
        race_compared += 1
        race_ahead += pa < pb
        race_behind += pb < pa
        race_ties += pa == pb
    common_q = sorted({rnd for rnd, key in qual_lookup if key == driver_a["driver_id"]}
                      & {rnd for rnd, key in qual_lookup if key == driver_b["driver_id"]})
    qual_ahead = qual_behind = qual_ties = qual_compared = 0
    for rnd in common_q:
        qa = safe_int(qual_lookup[(rnd, driver_a["driver_id"])].get("position"))
        qb = safe_int(qual_lookup[(rnd, driver_b["driver_id"])].get("position"))
        if qa is None or qb is None:
            continue
        qual_compared += 1
        qual_ahead += qa < qb
        qual_behind += qb < qa
        qual_ties += qa == qb

    def _share(a: float, b: float) -> float | None:
        return a / (a + b) if (a + b) > 0 else None

    points_gap = summary_a["points"] - summary_b["points"]
    podium_gap = summary_a["podiums"] - summary_b["podiums"]
    lead_pts = code_a if points_gap > 0 else code_b
    lead_pod = code_a if podium_gap > 0 else code_b
    cards = [
        dc_h2h_card("Race head-to-head", "flag", str(race_ahead), str(race_behind), color_a, color_b,
                    f"<b>{race_compared}</b> comparable races · {race_ties} ties", _share(race_ahead, race_behind)),
        dc_h2h_card("Qualifying head-to-head", "qualifying", str(qual_ahead), str(qual_behind), color_a, color_b,
                    f"<b>{qual_compared}</b> shared sessions · {qual_ties} ties", _share(qual_ahead, qual_behind)),
        dc_h2h_card("Championship points", "points", points_display(summary_a["points"]), points_display(summary_b["points"]),
                    color_a, color_b, (f"<b>{html.escape(lead_pts)}</b> ahead by <b>{abs(points_gap):,.0f}</b> pts" if points_gap else "Level on points"),
                    _share(summary_a["points"], summary_b["points"])),
        dc_h2h_card("Podiums", "medal", str(summary_a["podiums"]), str(summary_b["podiums"]), color_a, color_b,
                    (f"<b>{html.escape(lead_pod)}</b> +{abs(podium_gap)} podium{'s' if abs(podium_gap) != 1 else ''}" if podium_gap else "Same number of podiums"),
                    _share(summary_a["podiums"], summary_b["podiums"])),
    ]
    dc_section("Head-to-head", "who finished and qualified ahead when both took part", "duel")
    st.markdown(f'<div class="dc-cards">{"".join(cards)}</div>', unsafe_allow_html=True)

    # ---- 3. performance indices ------------------------------------------------------
    cats = list(indices_a.keys())
    gaps = []
    for k in cats:
        va, vb = indices_a.get(k), indices_b.get(k)
        if va is not None and vb is not None and pd.notna(va) and pd.notna(vb):
            gaps.append((k, float(va) - float(vb)))
    won_a = sum(1 for _, g in gaps if g > 0.5)
    won_b = sum(1 for _, g in gaps if g < -0.5)
    edge_a = max(gaps, key=lambda kv: kv[1]) if gaps else None
    edge_b = min(gaps, key=lambda kv: kv[1]) if gaps else None
    lead_code, lead_c = (code_a, color_a) if won_a >= won_b else (code_b, color_b)
    dc_section("Performance indices", "0–100 season-relative scores · method in the notes at the bottom", "radar")
    dc_kpis([
        ("Indices won", f"{code_a} {won_a} · {code_b} {won_b}", f"<b>{html.escape(lead_code)}</b> leads on more of the six indices"
         if won_a != won_b else "Level across the six indices", lead_c if won_a != won_b else "#8EA0B5"),
        (f"Biggest edge · {code_a}", f"+{edge_a[1]:.0f}" if edge_a and edge_a[1] > 0.5 else "—",
         f"in <b>{html.escape(edge_a[0])}</b>" if edge_a and edge_a[1] > 0.5 else f"{html.escape(code_a)} leads no index", color_a),
        (f"Biggest edge · {code_b}", f"+{-edge_b[1]:.0f}" if edge_b and edge_b[1] < -0.5 else "—",
         f"in <b>{html.escape(edge_b[0])}</b>" if edge_b and edge_b[1] < -0.5 else f"{html.escape(code_b)} leads no index", color_b),
    ])
    c_radar, c_gap = st.columns(2, gap="medium")
    with c_radar:
        with st.container(key="dccard_radar"):
            dc_card_title("Performance radar", f"{code_a} · {code_b} on the same six indices")
            radar = make_radar(indices_a, indices_b, full_a, full_b, color_a, color_b)
            radar.update_layout(height=DC_PAIR_H, font=dict(size=12), margin=dict(l=70, r=70, t=24, b=24),
                                hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8", size=13)))
            radar.update_polars(angularaxis=dict(tickfont=dict(size=12, color="#DCE3ED")), radialaxis=dict(tickfont=dict(size=10)))
            dc_show(radar, "dc_radar")
    with c_gap:
        with st.container(key="dccard_gap"):
            dc_card_title("Index gap", f"bar points to whoever is stronger · length = size of the gap")
            if gaps:
                lim = max(10.0, max(abs(g) for _, g in gaps) * 1.3)
                fig = go.Figure(go.Bar(
                    y=[k for k, _ in gaps], x=[g for _, g in gaps], orientation="h",
                    marker=dict(color=[color_a if g > 0 else color_b for _, g in gaps], line=dict(width=1, color=DC_SURFACE)),
                    text=[f"+{abs(g):.0f} {code_a if g > 0 else code_b}" if abs(g) >= 0.5 else "level" for _, g in gaps],
                    textposition="outside", textfont=dict(size=12, color="#EEF2F8"), cliponaxis=False,
                    customdata=[[indices_a.get(k), indices_b.get(k)] for k, _ in gaps],
                    hovertemplate="<b>%{y}</b><br>" + html.escape(code_a) + " %{customdata[0]:.0f} · " + html.escape(code_b)
                                  + " %{customdata[1]:.0f}<extra></extra>", showlegend=False))
                fig.add_vline(x=0, line=dict(color="rgba(238,242,248,.45)", width=1.5))
                fig.add_annotation(x=0.99, xref="paper", y=1.02, yref="paper", text=f"{html.escape(code_a)} stronger ▶", xanchor="right",
                                   yanchor="bottom", showarrow=False, font=dict(size=12, color=color_a))
                fig.add_annotation(x=0.01, xref="paper", y=1.02, yref="paper", text=f"◀ {html.escape(code_b)} stronger", xanchor="left",
                                   yanchor="bottom", showarrow=False, font=dict(size=12, color=color_b))
                dc_style(fig, DC_PAIR_H)
                fig.update_layout(margin=dict(l=8, r=16, t=30, b=8), bargap=0.38)
                fig.update_xaxes(range=[-lim, lim], title="Index points", zeroline=False)
                fig.update_yaxes(autorange="reversed", showgrid=False)
                dc_show(fig, "dc_index_gap")

    # ---- 4. race by race --------------------------------------------------------------
    race_meta = [r for r in races if safe_int(r.get("round")) is not None]
    labels = {safe_int(r["round"]): dc_race_code(r) for r in race_meta}
    order = [labels[k] for k in sorted(labels)]
    df_a, df_b = records_by_id[driver_a["driver_id"]], records_by_id[driver_b["driver_id"]]
    A = df_a.set_index("round") if not df_a.empty else pd.DataFrame()
    B = df_b.set_index("round") if not df_b.empty else pd.DataFrame()
    shared = sorted(set(A.index) & set(B.index)) if not A.empty and not B.empty else []
    ahead_seq = []  # (round, 'A'/'B'/None) by official classification order
    for rnd in shared:
        pa, pb = A.loc[rnd, "position"], B.loc[rnd, "position"]
        ahead_seq.append((rnd, None if pd.isna(pa) or pd.isna(pb) or pa == pb else ("A" if pa < pb else "B")))

    def longest_streak(tag):
        best, cur, start, best_span = 0, 0, None, (None, None)
        for rnd, who in ahead_seq:
            if who == tag:
                cur += 1
                start = rnd if cur == 1 else start
                if cur > best:
                    best, best_span = cur, (start, rnd)
            else:
                cur = 0
        return best, best_span

    sa, span_a = longest_streak("A")
    sb, span_b = longest_streak("B")
    s_who, s_len, s_span, s_col = (code_a, sa, span_a, color_a) if sa >= sb else (code_b, sb, span_b, color_b)
    margins = []
    for rnd in shared:
        if A.loc[rnd, "classified_finish"] and B.loc[rnd, "classified_finish"]:
            margins.append((rnd, float(B.loc[rnd, "position"] - A.loc[rnd, "position"])))
    big = max(margins, key=lambda kv: abs(kv[1])) if margins else None
    fin_a = df_a[df_a["classified_finish"]]["position"] if not df_a.empty else pd.Series(dtype=float)
    fin_b = df_b[df_b["classified_finish"]]["position"] if not df_b.empty else pd.Series(dtype=float)
    dnf_a = int((~df_a["classified_finish"] & df_a["actual_start"]).sum()) if not df_a.empty else 0
    dnf_b = int((~df_b["classified_finish"] & df_b["actual_start"]).sum()) if not df_b.empty else 0
    dc_section("Race by race", "who finished ahead every Grand Prix, and by how much", "flag")
    dc_kpis([
        ("Longest streak ahead", f"{s_len} in a row" if s_len else "—",
         f"<b>{html.escape(s_who)}</b> · {labels.get(s_span[0], '')}–{labels.get(s_span[1], '')}" if s_len else "no streaks", s_col),
        ("Biggest margin", f"{abs(big[1]):.0f} places" if big and big[1] else "—",
         f"<b>{html.escape(code_a if big[1] > 0 else code_b)}</b> ahead at {labels.get(big[0], '')}" if big and big[1] else "no shared finishes",
         (color_a if big[1] > 0 else color_b) if big and big[1] else "#8EA0B5"),
        ("Average finish", f"P{fin_a.mean():.1f} · P{fin_b.mean():.1f}" if len(fin_a) and len(fin_b) else "—",
         f"{html.escape(code_a)} · {html.escape(code_b)} · classified finishes only", color_a if len(fin_a) and len(fin_b) and fin_a.mean() <= fin_b.mean() else color_b),
        ("Retirements", f"{dnf_a} · {dnf_b}", f"{html.escape(code_a)} · {html.escape(code_b)} · starts that did not finish",
         "#F05A67" if dnf_a + dnf_b else "#2ECC71"),
    ])
    floor = max_field_size + 2
    with st.container(key="dccard_races"):
        dc_card_title("Finishing positions", "each race: line in the colour of whoever finished ahead · ✕ = did not finish")
        fig = go.Figure()
        for rnd in shared:
            ya = A.loc[rnd, "position"] if A.loc[rnd, "classified_finish"] else floor
            yb = B.loc[rnd, "position"] if B.loc[rnd, "classified_finish"] else floor
            who = dict(ahead_seq).get(rnd)
            col = color_a if who == "A" else (color_b if who == "B" else "#5B6577")
            fig.add_trace(go.Scatter(x=[labels[rnd]] * 2, y=[ya, yb], mode="lines", line=dict(color=col, width=4),
                                     opacity=0.75, hoverinfo="skip", showlegend=False))
        for df, name, code, color, marker in ((df_a, full_a, code_a, color_a, "circle"), (df_b, full_b, code_b, color_b, "diamond")):
            if df.empty:
                continue
            fin = df[df["classified_finish"] & df["position"].notna()]
            fig.add_trace(go.Scatter(
                x=[labels.get(r) for r in fin["round"]], y=fin["position"], mode="markers", name=name,
                marker=dict(color=color, size=12, symbol=marker, line=dict(color=DC_SURFACE, width=2)),
                customdata=fin[["event", "status", "grid", "points"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b><br>" + html.escape(code) + " P%{y} · grid P%{customdata[2]} · %{customdata[3]} pts<extra></extra>"))
            out = df[~df["classified_finish"] & df["actual_start"]]
            if not out.empty:
                fig.add_trace(go.Scatter(
                    x=[labels.get(r) for r in out["round"]], y=[floor] * len(out), mode="markers", showlegend=False,
                    marker=dict(symbol="x", size=14, color=color, line=dict(width=1.5, color="#FFFFFF")),
                    customdata=out[["event", "status"]].to_numpy(),
                    hovertemplate="<b>%{customdata[0]}</b><br>" + html.escape(code) + " did not finish: %{customdata[1]}<extra></extra>"))
        dc_style(fig, 380, legend=True)
        fig.update_layout(margin=dict(l=8, r=10, t=34, b=8))
        ticks = [1, 3, 5, 10, 15, 20, floor]
        fig.update_yaxes(autorange=False, range=[floor + 0.8, 0.4], tickmode="array", tickvals=ticks,
                         ticktext=[f"P{t}" for t in ticks[:-1]] + ["DNF"], title=None)
        fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=0, tickfont=dict(size=11))
        dc_show(fig, "dc_race_by_race")
        st.markdown(dc_results_grid(race_meta, labels, ((code_a, df_a, color_a), (code_b, df_b, color_b))), unsafe_allow_html=True)

    # ---- 5. championship battle -----------------------------------------------------------
    cum_a = dc_cumulative_points(season, races, driver_a, df_a)
    cum_b = dc_cumulative_points(season, races, driver_b, df_b)
    gap = (cum_a["cumulative"] - cum_b["cumulative"]).to_numpy()
    rounds_cum = cum_a["round"].tolist()
    final_gap = float(gap[-1]) if len(gap) else 0.0
    i_max = int(np.argmax(np.abs(gap))) if len(gap) else 0
    sign = np.sign(gap)
    leaders = [s for s in sign if s != 0]
    lead_changes = sum(1 for x, y in zip(leaders, leaders[1:]) if x != y)
    n_rounds = max(len(rounds_cum), 1)
    dc_section("Championship battle", "points built up over the season and how the gap between them moved", "points")
    dc_kpis([
        ("Final gap", f"{abs(final_gap):g} pts" if final_gap else "Level",
         f"<b>{html.escape(code_a if final_gap > 0 else code_b)}</b> ahead after round {rounds_cum[-1]}" if final_gap and rounds_cum else "level on points",
         color_a if final_gap > 0 else color_b if final_gap < 0 else "#8EA0B5"),
        ("Largest lead", f"{abs(gap[i_max]):g} pts" if len(gap) and gap[i_max] else "—",
         f"<b>{html.escape(code_a if gap[i_max] > 0 else code_b)}</b> after {labels.get(rounds_cum[i_max], '')}" if len(gap) and gap[i_max] else "never apart",
         (color_a if gap[i_max] > 0 else color_b) if len(gap) and gap[i_max] else "#8EA0B5"),
        ("Lead changes", f"{lead_changes}", "times the points lead swapped between them", "#55B8F2"),
        ("Points per race weekend", f"{cum_a['cumulative'].iloc[-1] / max(len(df_a), 1):.1f} · {cum_b['cumulative'].iloc[-1] / max(len(df_b), 1):.1f}" if len(cum_a) else "—",
         f"{html.escape(code_a)} · {html.escape(code_b)} · per weekend each driver raced ({len(df_a)} · {len(df_b)})",
         color_a if cum_a['cumulative'].iloc[-1] / max(len(df_a), 1) >= cum_b['cumulative'].iloc[-1] / max(len(df_b), 1) else color_b),
    ])
    c_cum, c_gap2 = st.columns(2, gap="medium")
    with c_cum:
        with st.container(key="dccard_cum"):
            dc_card_title("Cumulative points", "Grand Prix + sprint · ends on the official total")
            fig = go.Figure()
            for cum, name, code, color, dash, marker in ((cum_a, full_a, code_a, color_a, "solid", "circle"), (cum_b, full_b, code_b, color_b, dash_b, "diamond")):
                fig.add_trace(go.Scatter(x=[labels.get(r) for r in cum["round"]], y=cum["cumulative"], mode="lines+markers", name=name,
                                         line=dict(color=color, width=3, dash=dash), marker=dict(color=color, size=6, symbol=marker),
                                         customdata=(cum["gp"] + cum["sprint"]).to_numpy(),
                                         hovertemplate="%{x}: <b>%{y:g}</b> pts (+%{customdata:g})<extra>" + html.escape(code) + "</extra>"))
                end_a, end_b = cum_a["cumulative"].iloc[-1], cum_b["cumulative"].iloc[-1]
                me_end, other_end = (end_a, end_b) if code == code_a else (end_b, end_a)
                close = abs(end_a - end_b) < max(end_a, end_b, 1) * 0.07
                shift = (10 if me_end >= other_end else -10) if close else 0
                fig.add_annotation(x=labels.get(cum["round"].iloc[-1]), y=me_end, text=f"<b>{me_end:g}</b>", xanchor="left", xshift=8,
                                   yshift=shift, showarrow=False, font=dict(size=13, color=color))
            dc_style(fig, DC_PAIR_H, legend=True)
            fig.update_layout(margin=dict(l=8, r=44, t=34, b=8))
            fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=-55, tickfont=dict(size=10.5))
            fig.update_yaxes(title="Points", rangemode="tozero")
            dc_show(fig, "dc_cum_points")
    with c_gap2:
        with st.container(key="dccard_ptsgap"):
            dc_card_title("Points gap", f"above zero = {code_a} ahead · below zero = {code_b} ahead")
            x = [labels.get(r) for r in rounds_cum]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=np.maximum(gap, 0), mode="lines", line=dict(color=color_a, width=0), fill="tozeroy",
                                     fillcolor=rgba(color_a, .45), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=np.minimum(gap, 0), mode="lines", line=dict(color=color_b, width=0), fill="tozeroy",
                                     fillcolor=rgba(color_b, .45), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=gap, mode="lines+markers", line=dict(color="#EEF2F8", width=2),
                                     marker=dict(size=6, color=["#EEF2F8" if g == 0 else (color_a if g > 0 else color_b) for g in gap]),
                                     customdata=[[code_a if g > 0 else code_b, abs(g)] for g in gap],
                                     hovertemplate="After %{x}: <b>%{customdata[0]}</b> ahead by %{customdata[1]:g} pts<extra></extra>", showlegend=False))
            fig.add_hline(y=0, line=dict(color="rgba(238,242,248,.45)", width=1))
            if len(gap) and gap[i_max]:
                fig.add_annotation(x=x[i_max], y=gap[i_max], text=f"max {abs(gap[i_max]):g}", showarrow=True, arrowhead=0, ay=-26 if gap[i_max] > 0 else 26,
                                   ax=0, font=dict(size=11, color="#EEF2F8"), arrowcolor="rgba(238,242,248,.6)")
            dc_style(fig, DC_PAIR_H)
            lim = max(abs(gap).max() * 1.35, 10) if len(gap) else 10
            fig.update_yaxes(title="Points gap", range=[-lim, lim])
            fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=-55, tickfont=dict(size=10.5))
            dc_show(fig, "dc_points_gap")

    # ---- 6. saturday vs sunday ---------------------------------------------------------------
    qa_df, qb_df = qframes[driver_a["driver_id"]], qframes[driver_b["driver_id"]]
    q_gaps = []
    if not qa_df.empty and not qb_df.empty:
        QA, QB = qa_df.set_index("round"), qb_df.set_index("round")
        for rnd in sorted(set(QA.index) & set(QB.index)):
            for col in ("q3", "q2", "q1"):
                ta, tb = dc_lap_seconds(QA.loc[rnd, col]), dc_lap_seconds(QB.loc[rnd, col])
                if ta is not None and tb is not None:
                    q_gaps.append((rnd, tb - ta, col.upper()))
                    break
    med = float(np.median([g for _, g, _ in q_gaps])) if q_gaps else None
    q3_a = int(qa_df["q3"].map(lambda v: dc_lap_seconds(v) is not None).sum()) if not qa_df.empty else 0
    q3_b = int(qb_df["q3"].map(lambda v: dc_lap_seconds(v) is not None).sum()) if not qb_df.empty else 0

    def gains(df):
        if df.empty:
            return pd.DataFrame(columns=["round", "gain"])
        v = df[(df["grid"] > 0) & df["classified_finish"] & df["position"].notna()].copy()
        v["gain"] = v["grid"] - v["position"]
        return v

    ga, gb = gains(df_a), gains(df_b)
    best = None
    for g, code, color in ((ga, code_a, color_a), (gb, code_b, color_b)):
        if not g.empty:
            row = g.sort_values("gain", ascending=False).iloc[0]
            if best is None or row["gain"] > best[0]:
                best = (row["gain"], code, labels.get(row["round"], ""), int(row["grid"]), int(row["position"]), color)
    avg_ga = ga["gain"].mean() if not ga.empty else float("nan")
    avg_gb = gb["gain"].mean() if not gb.empty else float("nan")
    dc_section("Saturday vs Sunday", "qualifying speed against race-day progress", "trend")
    dc_kpis([
        ("Median qualifying gap", f"{abs(med):.3f}s" if med is not None else "—",
         f"<b>{html.escape(code_a if med > 0 else code_b)}</b> quicker · same session, {len(q_gaps)} rounds" if med else "no shared lap times",
         (color_a if med > 0 else color_b) if med else "#8EA0B5"),
        ("Q3 appearances", f"{q3_a} · {q3_b}", f"{html.escape(code_a)} · {html.escape(code_b)} · reached the top-10 shoot-out",
         color_a if q3_a >= q3_b else color_b),
        ("Places gained per race", f"{avg_ga:+.1f} · {avg_gb:+.1f}" if pd.notna(avg_ga) and pd.notna(avg_gb) else "—",
         f"{html.escape(code_a)} · {html.escape(code_b)} · grid to finish, classified races",
         color_a if pd.notna(avg_ga) and pd.notna(avg_gb) and avg_ga >= avg_gb else color_b),
        ("Best recovery drive", f"+{best[0]:.0f} places" if best and best[0] > 0 else "—",
         f"<b>{html.escape(best[1])}</b> at {best[2]}: P{best[3]} → P{best[4]}" if best and best[0] > 0 else "no places gained", best[5] if best else "#8EA0B5"),
    ])
    c_q, c_g = st.columns(2, gap="medium")
    with c_q:
        with st.container(key="dccard_qgap"):
            dc_card_title("Qualifying gap per round", "same session (Q3, else Q2, else Q1) · bars capped, hover for exact gap")
            if q_gaps:
                y = [g for _, g, _ in q_gaps]
                lim = float(min(max(np.percentile(np.abs(y), 90) * 1.35, 0.3), 2.0))
                x = [labels.get(r) for r, _, _ in q_gaps]
                fig = go.Figure(go.Bar(
                    x=x, y=[max(min(v, lim), -lim) for v in y], marker=dict(color=[color_a if v > 0 else color_b for v in y], line=dict(width=1, color=DC_SURFACE)),
                    customdata=[[abs(v), code_a if v > 0 else code_b, s] for v, (_, _, s) in zip(y, q_gaps)],
                    hovertemplate="%{x}: <b>%{customdata[1]}</b> quicker by %{customdata[0]:.3f}s (%{customdata[2]})<extra></extra>", showlegend=False))
                fig.add_hline(y=0, line=dict(color="rgba(238,242,248,.4)", width=1))
                fig.add_hline(y=med, line=dict(color="rgba(238,242,248,.55)", width=1.5, dash="dash"))
                fig.add_annotation(x=0.01, xref="paper", y=lim, text=f"▲ {html.escape(code_a)} quicker", xanchor="left", yanchor="top",
                                   showarrow=False, font=dict(size=12, color=color_a))
                fig.add_annotation(x=0.01, xref="paper", y=-lim, text=f"▼ {html.escape(code_b)} quicker", xanchor="left", yanchor="bottom",
                                   showarrow=False, font=dict(size=12, color=color_b))
                dc_style(fig, DC_PAIR_H)
                fig.update_yaxes(title="Gap (s)", range=[-lim * 1.08, lim * 1.08])
                fig.update_xaxes(categoryorder="array", categoryarray=[o for o in order if o in set(x)], tickangle=-55, tickfont=dict(size=10.5))
                dc_show(fig, "dc_quali_gap")
            else:
                st.info("Qualifying lap times are not available for both drivers.")
    with c_g:
        with st.container(key="dccard_gain"):
            dc_card_title("Places gained per race", "grid minus finish · classified races · labels = best drives")
            fig = go.Figure()
            for g, name, code, color in ((ga, full_a, code_a, color_a), (gb, full_b, code_b, color_b)):
                if g.empty:
                    continue
                top = set(g.sort_values("gain", ascending=False).head(2)["round"])
                fig.add_trace(go.Bar(x=[labels.get(r) for r in g["round"]], y=g["gain"], name=name,
                                     marker=dict(color=color, line=dict(width=0.5, color=DC_SURFACE)),
                                     text=[f"+{v:.0f}" if r in top and v > 0 else "" for r, v in zip(g["round"], g["gain"])],
                                     textposition="outside", textfont=dict(size=13, color="#EEF2F8"), cliponaxis=False,
                                     customdata=g[["event", "grid", "position"]].to_numpy(),
                                     hovertemplate="<b>%{customdata[0]}</b><br>" + html.escape(code) + ": P%{customdata[1]} → P%{customdata[2]} (%{y:+d})<extra></extra>"))
            if fig.data:
                dc_style(fig, DC_PAIR_H, legend=True)
                fig.add_hline(y=0, line=dict(color="rgba(238,242,248,.45)", width=1))
                fig.update_layout(barmode="group", bargap=0.2, margin=dict(l=8, r=10, t=34, b=8))
                fig.update_yaxes(title="Places")
                fig.update_xaxes(categoryorder="array", categoryarray=order, tickangle=-55, tickfont=dict(size=10.5))
                dc_show(fig, "dc_gain")
            else:
                st.info("Starting-grid and finishing-position records are not available for both drivers.")

    with st.expander("Round key, index methodology & data notes", expanded=False):
        st.markdown("**Round key** · " + " · ".join(f"`R{r['round']}` {labels.get(safe_int(r['round']))} · {short_event_name(r['raceName'])}"
                                                     for r in race_meta))
        st.markdown("---")
        st.write(index_methodology_text())
        st.caption(
            "Indices are calculated against the selected season's full driver field and are not a prediction or an official F1 rating. "
            "Championship points use the official standings snapshot when available; the cumulative and gap charts add Grand Prix and sprint points. "
            "A car counts as a finisher when it is officially classified (including lapped cars). "
            "Missing sessions are not treated as zero. Grid penalties and pit-lane starts can affect position-change interpretation.")


# -----------------------------------------------------------------------------
# Page header and selectors
# -----------------------------------------------------------------------------
st.markdown(DC_CSS, unsafe_allow_html=True)
st.markdown(
    "<div class='dc-hero'><div><div class='k'>FOR1SIGHT / RACE INTELLIGENCE</div>"
    "<h1>Driver Comparison</h1>"
    "<div class='s'>Head-to-head performance analytics · compare any two drivers across the selected season</div></div>"
    "<div><span class='dash-chip'>SEASON H2H</span> <span class='dash-chip'>TELEMETRY</span></div></div>",
    unsafe_allow_html=True,
)

if "compare_season" not in st.session_state:
    st.session_state.compare_season = int(st.session_state.get("global_season", 2026))
if st.session_state.compare_season not in SEASONS:
    st.session_state.compare_season = SEASONS[-1]

with st.container(border=True):
    filter_cols = st.columns([.9, 1.55, 1.55], gap="medium")
    with filter_cols[0]:
        season = st.selectbox("SEASON", SEASONS, index=SEASONS.index(st.session_state.compare_season), key="compare_season_select")
    if season != st.session_state.compare_season:
        st.session_state.compare_season = season
    with st.spinner(f"Loading {season} season race data..."):
        races = F.fetch_api_results(season)
    if not races:
        st.error(f"No race results are available for {season}. Check the offline race_results_{season}.json cache or the Jolpica connection.")
        st.stop()
    all_drivers = build_driver_catalog(season, races)
    if len(all_drivers) < 2:
        st.error("At least two drivers are required in the selected season.")
        st.stop()
    options = list(range(len(all_drivers)))

    def label_for(index: int) -> str:
        item = all_drivers[index]
        return f"{item['first_name']} {item['last_name']}  ·  {item['team_name']}"

    # Default match-up: the season's top two in the drivers' championship (not the first two alphabetically).
    def _default_pair() -> tuple[int, int]:
        rank = {}
        for row in load_driver_standings(season) or []:
            did = str((row.get("Driver") or {}).get("driverId") or "")
            pos = safe_int(row.get("position"))
            if did and pos is not None:
                rank[did] = pos
        if not rank:  # no standings snapshot: rank by race points instead
            totals = Counter()
            for race in races:
                for res in race.get("Results", []):
                    totals[driver_id_from_result(res)] += safe_float(res.get("points")) or 0.0
            rank = {did: i for i, (did, _) in enumerate(totals.most_common(), start=1)}
        ordered = sorted(options, key=lambda i: rank.get(all_drivers[i]["driver_id"], 999))
        return (ordered[0], ordered[1]) if len(ordered) > 1 else (0, 0)

    default_a, default_b = _default_pair()
    previous_a = st.session_state.get(f"compare_driver_a_{season}", default_a)
    previous_b = st.session_state.get(f"compare_driver_b_{season}", default_b)
    try:
        previous_a = int(previous_a)
    except (ValueError, TypeError):
        previous_a = 0
    previous_a = previous_a if previous_a in options else 0
    if f"compare_driver_a_{season}" in st.session_state and st.session_state[f"compare_driver_a_{season}"] not in options:
        st.session_state[f"compare_driver_a_{season}"] = previous_a
    with filter_cols[1]:
        index_a = st.selectbox("DRIVER A", options, index=previous_a, format_func=label_for, key=f"compare_driver_a_{season}")
    candidate_b = [i for i in options if i != index_a]
    try:
        previous_b = int(previous_b)
    except (ValueError, TypeError):
        previous_b = candidate_b[0]
    if previous_b not in candidate_b:
        previous_b = candidate_b[0]
    if f"compare_driver_b_{season}" in st.session_state and st.session_state[f"compare_driver_b_{season}"] not in candidate_b:
        st.session_state[f"compare_driver_b_{season}"] = previous_b
    with filter_cols[2]:
        index_b = st.selectbox("DRIVER B", candidate_b, index=candidate_b.index(previous_b), format_func=label_for, key=f"compare_driver_b_{season}")

    driver_a, driver_b = all_drivers[index_a], all_drivers[index_b]

# Pull reusable season snapshots once.
with st.spinner("Preparing comparison statistics and charts..."):
    qualifying_races = load_qualifying_results(season)
    standings = load_driver_standings(season)

records_by_id = {d["driver_id"]: get_driver_records(races, d["driver_id"]) for d in all_drivers}
qframes = {d["driver_id"]: build_qualifying_frame(qualifying_races, d["driver_id"]) for d in all_drivers}
standings_map = driver_standings_lookup(standings)
summary_a = summary_for_driver(driver_a, records_by_id[driver_a["driver_id"]], standings_map, qframes[driver_a["driver_id"]])
summary_b = summary_for_driver(driver_b, records_by_id[driver_b["driver_id"]], standings_map, qframes[driver_b["driver_id"]])

# When both drivers share a constructor, keep the team identity but separate the traces.
# Era-correct constructor colours (same palette as the other pages); roster colour only as a fallback.
base_a = clean_hex(F.team_colour_for(driver_a["team_name"], [driver_a], season))
base_b = clean_hex(F.team_colour_for(driver_b["team_name"], [driver_b], season))
same_team = driver_a["team_name"].casefold() == driver_b["team_name"].casefold()
color_a = base_a
color_b = dim(base_a, .5) if same_team else base_b  # teammates: same colour, lower opacity

# The season comparison remains intact in Tab 1. Tab 2 reuses the same season
# and driver selections but analyses one event/session from the local Silver data.
tab_season, tab_circuit = st.tabs(["Season Head-to-Head", "Circuit Performance"])

with tab_season:
    render_season_h2h(season, races, all_drivers, driver_a, driver_b, records_by_id, qframes, qualifying_races,
                      summary_a, summary_b, color_a, color_b, same_team)


with tab_circuit:
    with st.container(key="circuit_performance_shell"):
        render_circuit_performance_tab(season, driver_a, driver_b, color_a, color_b)
