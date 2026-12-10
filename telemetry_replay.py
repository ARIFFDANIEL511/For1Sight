"""Interactive Plotly circuit replay for For1Sight (V3.0).

The replay aligns two drivers by normalised lap progress. It is a spatial
comparison, not a session-clock-accurate race replay.

V3.0 layout redesign (driver positions first):
- neutral grey track; the rainbow separation dots are removed (separation is
  shown as a live number and is still available on hover along the track);
- larger car markers: Driver A is a solid team-colour "A", Driver B a white "B"
  with a coloured ring, so teammates sharing one colour stay distinguishable;
- short fading trail behind each car shows direction of travel;
- name tags on leader lines (A above, B below) so labels never overlap;
- live status strip on top: lap progress, faster car here, GPS separation, speed delta;
- right-hand telemetry panel with paired bars (speed, throttle, gear, RPM, brake);
- no GPS axes, colour bar or multi-item legend; Play/Pause and slider under the map.

Data handling (cleaning, interpolation, discrete channels) is unchanged from V2.4.6.
V3.0 units fix: Silver GPS x/y are stored in decimetres and are converted to
metres (divided by 10) before plotting, so GPS separation is reported in true
metres. Coordinates are not otherwise shifted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

REPLAY_CHANNELS = ("x", "y", "speed_kmh", "throttle_pct", "brake", "gear", "rpm")
DISCRETE_CHANNELS = frozenset({"brake", "gear", "drs"})
# Silver x/y positions are stored in decimetres (1/10 m): the x/y path length of a lap is
# ~10x the telemetry distance_m. Positions are divided by this factor so map units,
# padding and GPS separation are reported in true metres.
GPS_UNITS_PER_METRE = 10.0

# -----------------------------------------------------------------------------
# Replay layout controls — adjust these values to resize the visualisation.
# -----------------------------------------------------------------------------
REPLAY_HEIGHT = 660                  # Figure height in pixels (fits a 768 px laptop viewport).
MAP_X_DOMAIN = [0.0, 0.66]           # Left part of the canvas: the circuit map.
PANEL_X_DOMAIN = [0.765, 0.975]      # Right part of the canvas: the live telemetry bars.
PANEL_BOX_X = (0.695, 1.0)           # Background box behind the telemetry panel (paper units).
PLOT_Y_DOMAIN = [0.13, 0.84]         # Vertical band shared by the map and the panel.
TAIL_FRAMES = 8                      # Length of the fading trail behind each car, in frames.
TRACK_PADDING_RATIO = 0.035          # Lower = less empty space around the GPS trace.
TRACK_PADDING_MIN_METRES = 30.0      # Minimum GPS viewport padding, in metres.
TRACK_DOMAIN_FACTOR = 0.59           # Kept for _axis_viewport (domain is now fixed by MAP_X_DOMAIN).
TRACK_DOMAIN_MIN = 0.30
TRACK_DOMAIN_MAX = 0.92

TRACK_COLOUR = "#3A4456"             # Neutral "asphalt" band.
TRACK_CENTRE_COLOUR = "#66728A"      # Thin dotted centre line on top of the band.
MUTED_TEXT = "#8EA0B5"
BRIGHT_TEXT = "#F4F6FA"
DRIVER_B_FILL = "#F4F6FA"            # Driver B is always a white marker with a coloured ring.
TEAMMATE_B_ACCENT = "#DCE3ED"        # Bar/trail colour for Driver B when both share a team colour.
BRAKE_ON_COLOUR = "#FF5369"


def _last_valid_value(values: pd.Series) -> float:
    """Return the last recorded non-null state for duplicate progress values."""
    valid = values.dropna()
    return float(valid.iloc[-1]) if not valid.empty else np.nan


def _clean_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and aggregate a lap profile without averaging discrete states."""
    required = {"progress_pct", "x", "y"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Replay data is missing required fields: " + ", ".join(missing))

    columns = [c for c in ("progress_pct", *REPLAY_CHANNELS) if c in frame.columns]
    profile = frame[columns].copy()
    for column in columns:
        profile[column] = pd.to_numeric(profile[column], errors="coerce")
    profile = profile.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["progress_pct", "x", "y"]
    )
    if profile.empty:
        raise ValueError("No valid GPS positions are available for the selected driver.")

    aggregate_columns = [c for c in REPLAY_CHANNELS if c in profile.columns]
    # Stable sort retains original sample order when progress values tie.
    profile = profile.sort_values("progress_pct", kind="mergesort")
    aggregations = {
        column: (_last_valid_value if column in DISCRETE_CHANNELS else "mean")
        for column in aggregate_columns
    }
    profile = (
        profile.groupby("progress_pct", as_index=False, sort=True)
        .agg(aggregations)
        .sort_values("progress_pct")
        .reset_index(drop=True)
    )
    if len(profile) < 10 or profile["progress_pct"].nunique() < 10:
        raise ValueError("At least 10 distinct GPS positions are required for a replay.")

    # These are discrete source channels; do not expose fractional states.
    if "gear" in profile.columns:
        profile["gear"] = profile["gear"].round()
    if "brake" in profile.columns:
        profile["brake"] = profile["brake"].round()
    return profile


def _interpolate_continuous(profile: pd.DataFrame, column: str, grid: np.ndarray) -> np.ndarray:
    """Linearly interpolate continuous channels inside the recorded range."""
    if column not in profile.columns:
        return np.full(len(grid), np.nan, dtype=float)
    valid = profile[["progress_pct", column]].dropna().sort_values("progress_pct")
    if len(valid) < 2:
        return np.full(len(grid), np.nan, dtype=float)
    xp = valid["progress_pct"].to_numpy(dtype=float)
    fp = valid[column].to_numpy(dtype=float)
    unique = np.concatenate(([True], np.diff(xp) > 1e-9))
    xp, fp = xp[unique], fp[unique]
    if len(xp) < 2:
        return np.full(len(grid), np.nan, dtype=float)
    result = np.interp(grid, xp, fp)
    result[(grid < xp.min()) | (grid > xp.max())] = np.nan
    return result


def _interpolate_stepwise(profile: pd.DataFrame, column: str, grid: np.ndarray) -> np.ndarray:
    """Use sample-and-hold interpolation for gear, brake and other states."""
    if column not in profile.columns:
        return np.full(len(grid), np.nan, dtype=float)
    valid = profile[["progress_pct", column]].dropna().sort_values("progress_pct")
    if len(valid) < 2:
        return np.full(len(grid), np.nan, dtype=float)
    xp = valid["progress_pct"].to_numpy(dtype=float)
    fp = valid[column].to_numpy(dtype=float)
    unique = np.concatenate(([True], np.diff(xp) > 1e-9))
    xp, fp = xp[unique], fp[unique]
    if len(xp) < 2:
        return np.full(len(grid), np.nan, dtype=float)

    # Use the most recent recorded state at or before each replay position.
    indices = np.searchsorted(xp, grid, side="right") - 1
    indices = np.clip(indices, 0, len(fp) - 1)
    result = fp[indices].astype(float, copy=True)
    result[(grid < xp.min()) | (grid > xp.max())] = np.nan
    return result


def _interpolate(profile: pd.DataFrame, column: str, grid: np.ndarray) -> np.ndarray:
    """Dispatch each channel to a suitable interpolation method."""
    if column in DISCRETE_CHANNELS:
        return _interpolate_stepwise(profile, column, grid)
    return _interpolate_continuous(profile, column, grid)


def _safe_value(values: np.ndarray, index: int):
    value = float(values[index])
    return value if np.isfinite(value) else None


def _axis_viewport(x: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Return tight axis ranges and a centred X-domain sized for the larger map."""
    xmin, xmax = float(np.nanmin(x)), float(np.nanmax(x))
    ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
    xspan = max(xmax - xmin, 1.0)
    yspan = max(ymax - ymin, 1.0)
    # A smaller pad makes the actual circuit occupy more of the replay canvas.
    # Coordinates remain untouched; this changes only the viewing window.
    xpad = max(xspan * TRACK_PADDING_RATIO, TRACK_PADDING_MIN_METRES)
    ypad = max(yspan * TRACK_PADDING_RATIO, TRACK_PADDING_MIN_METRES)
    x_range = [xmin - xpad, xmax + xpad]
    y_range = [ymin - ypad, ymax + ypad]

    # Match the map domain to the enlarged vertical plotting area. This makes
    # the circuit use more physical pixels without stretching its geometry.
    # The factor is tuned for the V2.4 1600px canvas and its wider Streamlit page.
    data_aspect = xspan / yspan
    domain_width = float(np.clip(
        data_aspect * TRACK_DOMAIN_FACTOR, TRACK_DOMAIN_MIN, TRACK_DOMAIN_MAX
    ))
    x_domain = [(1.0 - domain_width) / 2.0, (1.0 + domain_width) / 2.0]
    return x_range, y_range, x_domain


def _hex_rgb(color: str) -> tuple[int, int, int]:
    raw = str(color).strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    try:
        return tuple(int(raw[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except (ValueError, IndexError):
        return (200, 200, 200)


def _rgba(color: str, alpha: float) -> str:
    red, green, blue = _hex_rgb(color)
    return f"rgba({red},{green},{blue},{alpha})"


def _readable_text(color: str) -> str:
    """Dark text on light team colours, white text on dark ones."""
    red, green, blue = _hex_rgb(color)
    return "#0B0F16" if (0.2126 * red + 0.7152 * green + 0.0722 * blue) > 140 else "#FFFFFF"


REPLAY_METRICS = (
    ("speed_kmh", "SPEED · KM/H"),
    ("throttle_pct", "THROTTLE"),
    ("gear", "GEAR"),
    ("rpm", "ENGINE RPM"),
    ("brake", "BRAKE"),
)


def build_interactive_track_replay(
    profile_a: pd.DataFrame,
    profile_b: pd.DataFrame,
    *,
    code_a: str,
    code_b: str,
    name_a: str,
    name_b: str,
    color_a: str,
    color_b: str,
    playback_speed: float = 1.0,
    frame_count: int = 120,
    compact: bool = False,
    same_team: bool = False,
) -> go.Figure:
    """Build an animated two-driver GPS replay focused on where the cars are.

    Both traces are interpolated only within their overlapping normalised
    lap-progress interval. Continuous channels use linear interpolation;
    gear and brake use sample-and-hold interpolation. Euclidean separation is
    not a lateral offset or time gap. ``compact`` is accepted for backward
    compatibility; the V3 layout is the same at every width.
    """
    if playback_speed not in (0.5, 1.0, 2.0):
        raise ValueError("Playback speed must be 0.5x, 1x or 2x.")

    a = _clean_profile(profile_a)
    b = _clean_profile(profile_b)
    lower = max(float(a["progress_pct"].min()), float(b["progress_pct"].min()))
    upper = min(float(a["progress_pct"].max()), float(b["progress_pct"].max()))
    if upper <= lower:
        raise ValueError("The two drivers do not have an overlapping lap-progress range.")

    count = max(40, min(int(frame_count), 180))
    grid = np.linspace(lower, upper, count)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for code, profile in ((code_a, a), (code_b, b)):
        arrays[code] = {column: _interpolate(profile, column, grid) for column in REPLAY_CHANNELS}
        if not np.isfinite(arrays[code]["x"]).all() or not np.isfinite(arrays[code]["y"]).all():
            raise ValueError(f"{code} has missing GPS coordinates inside the replay interval.")
        arrays[code]["x"] = arrays[code]["x"] / GPS_UNITS_PER_METRE
        arrays[code]["y"] = arrays[code]["y"] / GPS_UNITS_PER_METRE

    ax, ay = arrays[code_a]["x"], arrays[code_a]["y"]
    bx, by = arrays[code_b]["x"], arrays[code_b]["y"]
    separation = np.hypot(ax - bx, ay - by)  # metres
    speed_gap = arrays[code_a]["speed_kmh"] - arrays[code_b]["speed_kmh"]  # positive = A faster

    # Driver identity: A is a solid team-colour marker, B a white marker with a
    # coloured ring. Teammates therefore stay distinguishable even when they
    # share one constructor colour.
    accent_a = color_a
    ring_b = color_a if same_team else color_b
    accent_b = TEAMMATE_B_ACCENT if same_team else color_b
    letter_a = _readable_text(accent_a)

    midpoint_x = (ax + bx) / 2.0
    midpoint_y = (ay + by) / 2.0
    midpoint_custom = np.column_stack([grid, separation, speed_gap])

    # Bar scales are fixed for the whole lap so bar lengths are comparable over time.
    def _channel_max(key: str, floor: float) -> float:
        stacked = np.concatenate([arrays[code_a][key], arrays[code_b][key]])
        finite = stacked[np.isfinite(stacked)]
        return max(float(finite.max()) if finite.size else floor, floor)

    scales = {
        "speed_kmh": _channel_max("speed_kmh", 1.0),
        "throttle_pct": 100.0,
        "gear": _channel_max("gear", 8.0),
        "rpm": _channel_max("rpm", 1.0),
    }
    n_metrics = len(REPLAY_METRICS)
    centres = [float(n_metrics - 1 - i) for i in range(n_metrics)]
    bar_offset = 0.19
    ys_a = [c + bar_offset for c in centres]
    ys_b = [c - bar_offset for c in centres]

    def bar_trace(code: str, idx: int, accent: str, ys: list[float]) -> go.Bar:
        values = arrays[code]
        lengths, labels, colours = [], [], []
        for key, _label in REPLAY_METRICS:
            value = _safe_value(values[key], idx)
            if key == "brake":
                active = value is not None and value >= 0.5
                lengths.append(1.0 if active else 0.0)
                labels.append("ON" if active else "OFF")
                colours.append(BRAKE_ON_COLOUR if active else accent)
                continue
            if value is None:
                lengths.append(0.0)
                labels.append("—")
            else:
                lengths.append(float(np.clip(value / scales[key], 0.0, 1.0)))
                labels.append(f"{value:,.0f}" if key == "rpm" else
                              f"{value:.0f}%" if key == "throttle_pct" else f"{value:.0f}")
            colours.append(accent)
        return go.Bar(
            x=lengths, y=ys, orientation="h", xaxis="x2", yaxis="y2", width=0.3,
            marker=dict(color=colours, line=dict(width=0)),
            text=labels, textposition="outside", cliponaxis=False,
            textfont=dict(color=BRIGHT_TEXT, size=12, family="Titillium Web, sans-serif"),
            hoverinfo="skip", showlegend=False, name=f"{code} telemetry",
        )

    def car_trace(code: str, name: str, idx: int, *, fill: str, ring: str, ring_width: float,
                  letter: str, letter_colour: str, size: int = 24) -> go.Scatter:
        values = arrays[code]
        other = code_b if code == code_a else code_a
        custom = [[
            float(grid[idx]),
            _safe_value(values["speed_kmh"], idx),
            _safe_value(values["throttle_pct"], idx),
            _safe_value(values["brake"], idx),
            _safe_value(values["gear"], idx),
            _safe_value(values["rpm"], idx),
            _safe_value(arrays[other]["speed_kmh"], idx),
            _safe_value(speed_gap, idx),
            float(separation[idx]),
        ]]
        return go.Scatter(
            x=[float(values["x"][idx])], y=[float(values["y"][idx])],
            mode="markers+text", text=[letter], textposition="middle center",
            textfont=dict(color=letter_colour, size=12, family="Titillium Web, sans-serif"),
            marker=dict(symbol="circle", size=size, color=fill, line=dict(color=ring, width=ring_width)),
            cliponaxis=False, showlegend=False, name=f"{code} live position",
            customdata=custom,
            hovertemplate=(
                f"<b>{name} ({code})</b><br>Lap progress: %{{customdata[0]:.1f}}%"
                "<br>Speed: %{customdata[1]:.1f} km/h"
                "<br>Throttle: %{customdata[2]:.1f}%"
                "<br>Brake state: %{customdata[3]:.0f}"
                "<br>Gear: %{customdata[4]:.0f}"
                "<br>RPM: %{customdata[5]:,.0f}"
                "<br>Other driver speed: %{customdata[6]:.1f} km/h"
                "<br>Speed gap (A − B): %{customdata[7]:+.1f} km/h"
                "<br>GPS position separation: %{customdata[8]:.1f} m<extra></extra>"
            ),
        )

    def tail_trace(code: str, idx: int, colour: str, dash: str) -> go.Scatter:
        start = max(0, idx - TAIL_FRAMES)
        return go.Scatter(
            x=arrays[code]["x"][start:idx + 1].tolist(), y=arrays[code]["y"][start:idx + 1].tolist(),
            mode="lines", line=dict(color=_rgba(colour, 0.65), width=6, dash=dash),
            hoverinfo="skip", showlegend=False,
        )

    def dynamic_traces(idx: int) -> list:
        # Order must match FRAME_TRACE_INDICES below.
        return [
            tail_trace(code_a, idx, accent_a, "solid"),
            tail_trace(code_b, idx, accent_b if not same_team else ring_b, "dot"),
            car_trace(code_b, name_b, idx, fill=DRIVER_B_FILL, ring=ring_b, ring_width=4,
                      letter="B", letter_colour="#0B0F16", size=30),
            car_trace(code_a, name_a, idx, fill=accent_a, ring="#FFFFFF", ring_width=2,
                      letter="A", letter_colour=letter_a, size=22),
            bar_trace(code_a, idx, accent_a, ys_a),
            bar_trace(code_b, idx, accent_b, ys_b),
        ]

    def chip(x: float, label: str, value: str, value_colour: str = BRIGHT_TEXT) -> dict:
        return dict(
            text=(f"<span style='font-size:10px;color:{MUTED_TEXT}'>{label}</span><br>"
                  f"<span style='font-size:19px;color:{value_colour}'><b>{value}</b></span>"),
            x=x, y=0.995, xref="paper", yref="paper", xanchor="center", yanchor="top",
            showarrow=False, align="center", width=190, height=52,
            bgcolor="rgba(255,255,255,0.045)", bordercolor="rgba(255,255,255,0.12)",
            borderwidth=1, borderpad=4, font=dict(family="Titillium Web, sans-serif", size=14),
        )

    def driver_tag(code: str, idx: int, *, above: bool, bg: str, border: str, text_colour: str) -> dict:
        return dict(
            text=f"<b>{code}</b>", x=float(arrays[code]["x"][idx]), y=float(arrays[code]["y"][idx]),
            xref="x", yref="y", showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=border,
            ax=0, ay=-42 if above else 42, standoff=16,
            bgcolor=bg, bordercolor=border, borderwidth=1.5, borderpad=3,
            font=dict(family="Titillium Web, sans-serif", size=13, color=text_colour),
        )

    static_annotations: list[dict] = [dict(
        text=(f"<span style='color:{MUTED_TEXT}'>LIVE TELEMETRY</span>    "
              f"<span style='color:{accent_a}'>●</span> {code_a}    "
              f"<span style='color:{ring_b}'>○</span> {code_b}"),
        x=PANEL_BOX_X[0] + 0.015, y=PLOT_Y_DOMAIN[1] - 0.005, xref="paper", yref="paper",
        xanchor="left", yanchor="bottom", showarrow=False,
        font=dict(family="Titillium Web, sans-serif", size=12, color=BRIGHT_TEXT),
    ), dict(
        text="Cars compared at the same lap progress, not the same moment in time",
        x=PANEL_BOX_X[1], y=0.045, xref="paper", yref="paper", xanchor="right", yanchor="middle",
        showarrow=False, font=dict(family="Titillium Web, sans-serif", size=10, color=MUTED_TEXT),
    ), dict(
        text="START", x=float(midpoint_x[0]), y=float(midpoint_y[0]), xref="x", yref="y",
        showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=MUTED_TEXT, ax=-62, ay=26,
        font=dict(family="Titillium Web, sans-serif", size=10, color=MUTED_TEXT),
    )]
    for centre, (_key, label) in zip(centres, REPLAY_METRICS):
        static_annotations.append(dict(
            text=label, x=0.0, y=centre + 0.36, xref="x2", yref="y2", xanchor="left", yanchor="bottom",
            showarrow=False, font=dict(family="Titillium Web, sans-serif", size=10, color=MUTED_TEXT),
        ))

    def frame_annotations(idx: int) -> list[dict]:
        gap = _safe_value(speed_gap, idx)
        if gap is None:
            faster, faster_colour, gap_text = "—", BRIGHT_TEXT, "—"
        elif abs(gap) < 1.0:
            faster, faster_colour, gap_text = "Level", BRIGHT_TEXT, f"{gap:+.0f} km/h"
        else:
            faster = code_a if gap > 0 else code_b
            faster_colour = accent_a if gap > 0 else ring_b
            gap_text = f"{gap:+.0f} km/h"
        return static_annotations + [
            chip(0.12, "LAP PROGRESS", f"{max(float(grid[idx]), 0.0):.0f}%"),
            chip(0.37, "FASTER HERE", faster, faster_colour),
            chip(0.62, "GPS SEPARATION", f"{separation[idx]:.0f} m"),
            chip(0.87, f"SPEED Δ ({code_a} − {code_b})", gap_text),
            driver_tag(code_b, idx, above=False, bg=DRIVER_B_FILL, border=ring_b, text_colour="#0B0F16"),
            driver_tag(code_a, idx, above=True, bg=accent_a, border="#FFFFFF", text_colour=letter_a),
        ]

    x_range, y_range, _unused_domain = _axis_viewport(np.concatenate([ax, bx]), np.concatenate([ay, by]))

    static_traces = [
        # Neutral GPS-derived reference path (midpoint of both cars at matched
        # lap progress). It is a visual reference, not a surveyed circuit map.
        go.Scatter(x=midpoint_x, y=midpoint_y, mode="lines", line=dict(color=TRACK_COLOUR, width=13),
                   hoverinfo="skip", showlegend=False, name="Track"),
        go.Scatter(x=midpoint_x, y=midpoint_y, mode="lines",
                   line=dict(color=TRACK_CENTRE_COLOUR, width=1.2, dash="dot"),
                   hoverinfo="skip", showlegend=False, name="Track centre"),
        # Invisible hover points keep the per-position separation available on hover.
        go.Scatter(
            x=midpoint_x, y=midpoint_y, mode="markers", marker=dict(size=10, opacity=0),
            customdata=midpoint_custom, showlegend=False, name="Track position",
            hovertemplate=("Lap progress: %{customdata[0]:.1f}%"
                           "<br>GPS position separation: %{customdata[1]:.1f} m"
                           "<br>Speed gap (A − B): %{customdata[2]:+.1f} km/h<extra></extra>"),
        ),
        go.Scatter(x=[float(midpoint_x[0])], y=[float(midpoint_y[0])], mode="markers",
                   marker=dict(symbol="square", size=9, color="#FFFFFF"),
                   hovertext=["First valid GPS sample of the lap"], hoverinfo="text",
                   showlegend=False, name="Start"),
    ]
    frame_trace_indices = list(range(len(static_traces), len(static_traces) + 6))

    fig = go.Figure(data=static_traces + dynamic_traces(0))

    frames, frame_names = [], []
    for idx in range(count):
        frame_name = f"progress_{idx:03d}"
        frame_names.append(frame_name)
        frames.append(go.Frame(
            name=frame_name, data=dynamic_traces(idx), traces=frame_trace_indices,
            layout=go.Layout(annotations=frame_annotations(idx)),
        ))
    fig.frames = frames

    step_stride = max(1, count // 20)
    step_indices = list(range(0, count, step_stride))
    if step_indices[-1] != count - 1:
        step_indices.append(count - 1)
    slider_steps = [dict(
        method="animate", label=f"{max(float(grid[idx]), 0.0):.0f}%",
        args=[[frame_names[idx]], {"mode": "immediate", "frame": {"duration": 0, "redraw": True},
                                   "transition": {"duration": 0}}],
    ) for idx in step_indices]

    frame_duration = max(30, int(80 / playback_speed))
    fig.update_layout(
        annotations=frame_annotations(0),
        shapes=[dict(
            type="rect", xref="paper", yref="paper",
            x0=PANEL_BOX_X[0], x1=PANEL_BOX_X[1], y0=PLOT_Y_DOMAIN[0] - 0.02, y1=PLOT_Y_DOMAIN[1] + 0.035,
            fillcolor="rgba(255,255,255,0.035)", line=dict(color="rgba(255,255,255,0.10)", width=1),
            layer="below",
        )],
        height=REPLAY_HEIGHT, autosize=True,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Titillium Web, sans-serif", color="#E8EDF5", size=11),
        margin=dict(l=10, r=10, t=8, b=8),
        hovermode="closest", dragmode="pan", showlegend=False, bargap=0,
        uirevision=f"{code_a}_{code_b}_track_replay_v3",
        xaxis=dict(domain=MAP_X_DOMAIN, range=x_range, visible=False, constrain="domain"),
        yaxis=dict(domain=PLOT_Y_DOMAIN, range=y_range, visible=False, constrain="domain",
                   scaleanchor="x", scaleratio=1),
        xaxis2=dict(domain=PANEL_X_DOMAIN, range=[0, 1.45], visible=False, fixedrange=True, anchor="y2"),
        yaxis2=dict(
            domain=[PLOT_Y_DOMAIN[0], PLOT_Y_DOMAIN[1] - 0.03], range=[-0.55, n_metrics - 0.35],
            anchor="x2", fixedrange=True, showgrid=False, zeroline=False, showline=False,
            tickvals=ys_a + ys_b, ticktext=[code_a] * n_metrics + [code_b] * n_metrics,
            tickfont=dict(size=10, color="#C4CEDB"), ticks="",
        ),
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False,
            x=0.0, y=0.085, xanchor="left", yanchor="middle",
            bgcolor="#1C2330", bordercolor="rgba(255,255,255,0.18)", font=dict(color="#FFFFFF", size=12),
            pad=dict(l=0, r=6, t=0, b=0),
            buttons=[
                dict(label="▶ Play", method="animate", args=[None, {
                    "fromcurrent": True, "mode": "immediate",
                    "frame": {"duration": frame_duration, "redraw": True}, "transition": {"duration": 0}}]),
                dict(label="❚❚ Pause", method="animate", args=[[None], {
                    "mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]),
            ],
        )],
        sliders=[dict(
            active=0, x=0.135, y=0.125, len=MAP_X_DOMAIN[1] - 0.135, yanchor="top",
            currentvalue=dict(visible=False), pad=dict(t=0, b=0), steps=slider_steps,
            bgcolor="#2A3344", activebgcolor="#E10600", bordercolor="rgba(255,255,255,0.15)",
            tickcolor="#9AA7B9", font=dict(color="#DCE3ED", size=9),
        )],
    )
    return fig
