"""
For1Sight - landing page (first screen of the app).

Shown by dashboard.py once per browser session, before the Overview:
  1. Lights-out intro: five start lights come on, go out, a car streaks across and the title appears (pure CSS).
  2. Live counters: numbers read from the project's own warehouse and model metadata, animated on screen.
  3. Project story: the research objectives and the CRISP-DM pipeline from raw data to this dashboard.
  4. Page cards: one card per dashboard page, each opening that page.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
WAREHOUSE = ROOT / "for1sight_warehouse"
LANDING_FLAG = "fs_landing_seen"

PAGES = [
    ("dashboard.py", "Overview", ":material/space_dashboard:", "01",
     "Race control for the season: next Grand Prix on a live circuit map, countdown, latest podium, championship and title fight.",
     ["Live Jolpica data", "Title maths", "Model report"]),
    ("pages/1_Historical_Performance.py", "Historical Performance", ":material/history:", "02",
     "Relive any 2024–2026 race: circuit and weather, podium, key moments, race story, tyre strategy and full classification.",
     ["64 races", "Tyre strategy", "Weather"]),
    ("pages/2_Drives_&_Teams.py", "Drivers & Teams", ":material/groups:", "03",
     "Season profiles for every team and driver: points race, results grid, team-mate duel and where the points came from.",
     ["Team pages", "Driver form", "Team-mate duel"]),
    ("pages/3_Driver_Comparison.py", "Driver Comparison", ":material/compare_arrows:", "04",
     "Head-to-head across a season, plus lap telemetry: speed, throttle, braking and a live two-car circuit replay.",
     ["Season H2H", "Telemetry", "Circuit replay"]),
    ("pages/4_Prediction_Analysis.py", "Prediction Analysis", ":material/insights:", "05",
     "Build a 2027 starting grid and let three machine-learning models predict the finishing order, podium and win chances.",
     ["3 ML models", "Win chances", "Grid → finish"]),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,600;0,800;0,900;1,800;1,900&family=Titillium+Web:wght@400;600;700&display=swap');
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"],header[data-testid="stHeader"]{display:none !important;}
.stApp{background:radial-gradient(ellipse at 50% -10%,rgba(225,6,0,.28),transparent 45%),
  radial-gradient(ellipse at 100% 100%,rgba(85,184,242,.07),transparent 40%),linear-gradient(180deg,#040406 0%,#0A0C12 60%,#120407 100%) !important;}
.block-container{max-width:1280px !important;padding-top:1.2rem !important;padding-bottom:3rem !important;}
.lp,.lp *{box-sizing:border-box;}
.lp{font-family:'Titillium Web',sans-serif;color:#EEF2F8;}

/* ---------- hero ---------- */
.lp-hero{position:relative;overflow:hidden;border-radius:22px;border:1px solid #26303f;height:440px;
  background:radial-gradient(ellipse at 50% 120%,rgba(225,6,0,.35),transparent 55%),linear-gradient(180deg,#0b0e15,#07080c);}
.lp-hero::before{content:"";position:absolute;inset:0;background:repeating-linear-gradient(90deg,transparent 0 78px,rgba(255,255,255,.025) 78px 80px);}
.lp-track{position:absolute;left:0;right:0;bottom:92px;height:3px;background:linear-gradient(90deg,transparent,rgba(255,255,255,.18),transparent);}
.lp-kerb{position:absolute;left:0;right:0;bottom:80px;height:8px;opacity:.55;
  background:repeating-linear-gradient(90deg,#E10600 0 26px,#f2f2f2 26px 52px);mask-image:linear-gradient(90deg,transparent,#000 15%,#000 85%,transparent);}
.lp-gantry{position:absolute;top:34px;left:50%;transform:translateX(-50%);display:flex;gap:14px;padding:14px 20px;border-radius:14px;
  background:#0d0f14;border:1px solid #2b3445;box-shadow:0 10px 30px rgba(0,0,0,.6);}
.lp-gantry i{width:34px;height:34px;border-radius:50%;background:#2a0505;box-shadow:inset 0 0 8px rgba(0,0,0,.8);
  animation:lp-light 4.2s forwards;}
.lp-gantry i:nth-child(1){animation-delay:.3s}.lp-gantry i:nth-child(2){animation-delay:.9s}.lp-gantry i:nth-child(3){animation-delay:1.5s}
.lp-gantry i:nth-child(4){animation-delay:2.1s}.lp-gantry i:nth-child(5){animation-delay:2.7s}
@keyframes lp-light{0%{background:#2a0505}2%{background:#ff1e10;box-shadow:0 0 18px #ff1e10,0 0 40px rgba(255,30,16,.6)}
  100%{background:#ff1e10;box-shadow:0 0 18px #ff1e10,0 0 40px rgba(255,30,16,.6)}}
.lp-gantry{animation:lp-out 0s 3.6s forwards;}
@keyframes lp-out{to{filter:brightness(.18) saturate(.2)}}
.lp-car{position:absolute;bottom:58px;left:-46%;width:42%;max-width:520px;mix-blend-mode:lighten;
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 25%);mask-image:linear-gradient(90deg,transparent,#000 25%);
  animation:lp-drive 1.5s cubic-bezier(.55,.05,.35,1) 3.7s forwards;}
@keyframes lp-drive{0%{left:-46%}55%{left:52%}100%{left:56%}}
.lp-streak{position:absolute;bottom:96px;left:-60%;width:60%;height:2px;background:linear-gradient(90deg,transparent,#ff3b30);
  animation:lp-streak 1.1s ease-out 3.7s forwards;opacity:0;}
@keyframes lp-streak{0%{left:-60%;opacity:1}100%{left:110%;opacity:0}}
.lp-title{position:absolute;left:56px;top:150px;opacity:0;transform:translateY(14px);animation:lp-in .9s ease-out 3.9s forwards;max-width:640px;}
@keyframes lp-in{to{opacity:1;transform:none}}
.lp-title .k{font-size:.72rem;letter-spacing:.32em;color:#ff5a52;font-weight:900;}
.lp-title h1{margin:.3rem 0 .4rem;padding:0;font-family:'Exo 2',sans-serif;font-size:4.2rem;font-weight:900;font-style:italic;line-height:.95;
  text-transform:uppercase;color:#fff;letter-spacing:.02em;}
.lp-title h1 span{color:#E10600;}
.lp-title p{margin:0;color:#B9C4D4;font-size:1.02rem;line-height:1.5;}
.lp-hint{position:absolute;right:26px;top:110px;font-size:.66rem;letter-spacing:.22em;color:#6f7c90;font-weight:800;
  animation:lp-fade .6s ease-out 3.6s forwards;}
@keyframes lp-fade{to{opacity:0}}

/* ---------- sections ---------- */
.lp-sec{display:flex;align-items:center;gap:.7rem;margin:2.2rem 0 .9rem;}
.lp-sec b{font-family:'Exo 2',sans-serif;font-size:1.35rem;font-weight:900;font-style:italic;text-transform:uppercase;color:#fff;letter-spacing:.04em;}
.lp-sec span{width:28px;height:4px;background:#E10600;border-radius:2px;}
.lp-sec small{color:#93A1B5;font-size:.86rem;}
.lp-sec em{flex:1;height:1px;background:linear-gradient(90deg,rgba(148,163,184,.25),transparent);}
.lp-story{display:grid;grid-template-columns:1.05fr 1fr;gap:1rem;}
.lp-card{background:rgba(16,20,29,.88);border:1px solid rgba(148,163,184,.16);border-radius:16px;padding:1.1rem 1.25rem;}
.lp-card h4{margin:0 0 .45rem;padding:0;font-family:'Exo 2',sans-serif;font-weight:800;font-size:1.05rem;color:#fff;}
.lp-card p{margin:0;color:#AEB9C9;font-size:.93rem;line-height:1.6;}
.lp-obj{display:flex;flex-direction:column;gap:.6rem;}
.lp-obj div{display:flex;gap:.8rem;align-items:flex-start;padding:.7rem .85rem;border-radius:12px;background:rgba(24,30,42,.9);
  border:1px solid rgba(148,163,184,.14);transition:transform .2s,border-color .2s;}
.lp-obj div:hover{transform:translateX(4px);border-color:rgba(225,6,0,.5);}
.lp-obj b{flex:0 0 auto;width:30px;height:30px;border-radius:9px;display:grid;place-items:center;font-family:'Exo 2',sans-serif;font-weight:900;
  color:#fff;background:linear-gradient(135deg,#E10600,#8f0400);}
.lp-obj span{color:#CDD6E3;font-size:.9rem;line-height:1.45;}
.lp-pipe{display:flex;align-items:stretch;gap:.4rem;flex-wrap:wrap;margin-top:.9rem;}
.lp-pipe div{flex:1 1 120px;padding:.6rem .7rem;border-radius:12px;background:rgba(24,30,42,.9);border:1px solid rgba(148,163,184,.16);
  position:relative;overflow:hidden;}
.lp-pipe div::after{content:"";position:absolute;left:-60%;top:0;bottom:0;width:50%;
  background:linear-gradient(90deg,transparent,rgba(225,6,0,.18),transparent);animation:lp-flow 3.2s linear infinite;}
.lp-pipe div:nth-child(2)::after{animation-delay:.4s}.lp-pipe div:nth-child(3)::after{animation-delay:.8s}
.lp-pipe div:nth-child(4)::after{animation-delay:1.2s}.lp-pipe div:nth-child(5)::after{animation-delay:1.6s}.lp-pipe div:nth-child(6)::after{animation-delay:2s}
@keyframes lp-flow{to{left:130%}}
.lp-pipe small{display:block;font-size:.58rem;letter-spacing:.16em;color:#ff6a62;font-weight:900;text-transform:uppercase;}
.lp-pipe b{display:block;font-size:.88rem;color:#fff;margin-top:.15rem;}
.lp-pipe span{display:block;font-size:.72rem;color:#93A1B5;line-height:1.35;margin-top:.15rem;}

/* ---------- page cards (keyed Streamlit containers so the page links stay native) ---------- */
[class*="st-key-lpcard_"]{position:relative;overflow:hidden;background:linear-gradient(160deg,rgba(26,32,45,.95),rgba(12,15,22,.95));
  border:1px solid rgba(148,163,184,.16);border-radius:16px;padding:1rem 1rem .8rem;gap:.55rem;
  transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;}
[class*="st-key-lpcard_"]:hover{transform:translateY(-6px);border-color:rgba(225,6,0,.6);box-shadow:0 14px 34px rgba(225,6,0,.18);}
[class*="st-key-lpcard_"]::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:linear-gradient(90deg,#E10600,transparent);}
.lp-pc .num{font-family:'Exo 2',sans-serif;font-size:2.4rem;font-weight:900;font-style:italic;color:rgba(255,255,255,.07);
  position:absolute;right:12px;top:2px;line-height:1;}
.lp-pc h5{margin:.1rem 0 .35rem;padding:0;font-family:'Exo 2',sans-serif;font-weight:900;font-size:1.02rem;color:#fff;text-transform:uppercase;font-style:italic;}
.lp-pc p{margin:0;color:#AEB9C9;font-size:.8rem;line-height:1.5;min-height:6em;}
.lp-pc .tags{display:flex;flex-wrap:wrap;gap:.25rem;margin-top:.5rem;}
.lp-pc .tags em{font-style:normal;font-size:.64rem;font-weight:800;padding:.12rem .45rem;border-radius:6px;color:#ffc9c6;
  background:rgba(225,6,0,.12);border:1px solid rgba(225,6,0,.35);}
[class*="st-key-lpcard_"] [data-testid="stPageLink"] a{border:1px solid rgba(225,6,0,.45);border-radius:10px;background:rgba(225,6,0,.12);}
[class*="st-key-lpcard_"] [data-testid="stPageLink"] p{font-weight:800;color:#fff;}
.st-key-lp_enter button{height:3.1rem;border-radius:12px;font-family:'Exo 2',sans-serif;font-weight:900;font-size:1.05rem;letter-spacing:.06em;
  text-transform:uppercase;background:linear-gradient(90deg,#E10600,#b30500) !important;border:none !important;box-shadow:0 8px 24px rgba(225,6,0,.35);}
.st-key-lp_enter button:hover{filter:brightness(1.12);}
.lp-foot{text-align:center;color:#6f7c90;font-size:.76rem;margin-top:2.2rem;}
@media (max-width:900px){.lp-story{grid-template-columns:1fr}.lp-title{left:22px;top:140px}.lp-title h1{font-size:2.8rem}}
</style>
"""


@st.cache_data(ttl=3600, show_spinner=False)
def _project_numbers() -> dict:
    """Headline numbers read from the project's own data (each one is skipped if its source is missing)."""
    out = {}
    try:
        df = pd.read_parquet(WAREHOUSE / "prediction_training_v2_8_prerace.parquet")
        out["races"] = int(df["event_id"].nunique())
        out["results"] = int(len(df))
        out["drivers"] = int(df["driver_code_norm"].nunique())
        out["seasons"] = int(df["year"].nunique())
    except Exception:
        pass
    try:
        import pyarrow.parquet as pq
        files = list((WAREHOUSE / "hf_laptimes.parquet").rglob("*.parquet"))
        if files:
            out["laps"] = int(sum(pq.ParquetFile(f).metadata.num_rows for f in files))
    except Exception:
        pass
    try:
        meta = json.loads((ROOT / "models" / "v3" / "model_metadata_v3.json").read_text(encoding="utf-8"))
        out["features"] = len(meta.get("features", []))
        out["models"] = len(meta.get("params", {})) or 3
    except Exception:
        pass
    return out


def _counters(nums: dict) -> None:
    items = [(nums.get("seasons"), "Seasons", "2024 – 2026"), (nums.get("races"), "Grands Prix", "in the warehouse"),
             (nums.get("laps"), "Lap records", "practice, qualifying & race"), (nums.get("results"), "Driver results", "driver-race rows"),
             (nums.get("drivers"), "Drivers", "across three seasons"), (nums.get("models"), "ML models", f"{nums.get('features', '–')} pre-race features")]
    items = [i for i in items if i[0]]
    tiles = "".join(
        f"<div class='t'><b data-n='{v}'>0</b><small>{html.escape(l)}</small><span>{html.escape(s)}</span></div>" for v, l, s in items)
    components.html("""
<link href="https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@1,900&family=Titillium+Web:wght@600;700&display=swap" rel="stylesheet">
<style>
body{margin:0;font-family:'Titillium Web',sans-serif;background:transparent;}
.row{display:grid;grid-template-columns:repeat(""" + str(max(len(items), 1)) + """,minmax(0,1fr));gap:12px;}
.t{position:relative;overflow:hidden;padding:16px 14px 14px;border-radius:16px;background:linear-gradient(160deg,rgba(26,32,45,.95),rgba(12,15,22,.95));
   border:1px solid rgba(148,163,184,.16);}
.t::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:#E10600;}
.t b{display:block;font-family:'Exo 2',sans-serif;font-style:italic;font-weight:900;font-size:34px;color:#fff;line-height:1;}
.t small{display:block;margin-top:8px;font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#C9D3E1;font-weight:700;}
.t span{display:block;font-size:12px;color:#7F8EA3;margin-top:2px;}
</style>
<div class="row">""" + tiles + """</div>
<script>
const els=[...document.querySelectorAll('b[data-n]')];
const start=performance.now(), dur=1800;
function step(t){const k=Math.min(1,(t-start)/dur), e=1-Math.pow(1-k,3);
  els.forEach(el=>{el.textContent=Math.round(+el.dataset.n*e).toLocaleString('en-US');});
  if(k<1) requestAnimationFrame(step);}
requestAnimationFrame(step);
</script>""", height=118)


def _car_uri() -> str:
    try:
        import for1sight_shared as fs
        return fs.image_uri(ROOT / "assets" / "cars" / "mercedescarright.jpg", 900)
    except Exception:
        return ""


def render_landing() -> None:
    """Draw the landing page and stop the script; the Enter button marks it as seen and opens the Overview."""
    st.session_state[LANDING_FLAG] = True
    st.markdown(CSS, unsafe_allow_html=True)
    car = _car_uri()
    st.markdown(
        "<div class='lp'><div class='lp-hero'>"
        "<div class='lp-gantry'><i></i><i></i><i></i><i></i><i></i></div>"
        "<div class='lp-hint'>LIGHTS OUT…</div>"
        "<div class='lp-track'></div><div class='lp-kerb'></div><div class='lp-streak'></div>"
        + (f"<img class='lp-car' src='{car}' alt=''>" if car else "")
        + "<div class='lp-title'><div class='k'>BIG DATA · MACHINE LEARNING · FORMULA 1</div>"
        "<h1>For<span>1</span>Sight</h1>"
        "<p>A Big Data-driven interactive dashboard for Formula 1 analysis and predictive insights: three seasons of "
        "race, lap and telemetry data turned into stories you can explore, and a race predictor you can play with.</p></div>"
        "</div></div>", unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1.2, 1, 1.6])
    with b1:
        if st.button("Enter dashboard  →", key="lp_enter", type="primary", use_container_width=True):
            st.rerun()
    with b2:
        try:
            st.page_link("pages/4_Prediction_Analysis.py", label="Try the race predictor", icon=":material/insights:",
                         use_container_width=True)
        except Exception:
            pass

    nums = _project_numbers()
    st.markdown("<div class='lp lp-sec'><span></span><b>By the numbers</b><small>read live from the project warehouse</small><em></em></div>",
                unsafe_allow_html=True)
    _counters(nums)

    st.markdown(
        "<div class='lp lp-sec'><span></span><b>The project</b><small>why For1Sight exists and how it was built</small><em></em></div>"
        "<div class='lp lp-story'>"
        "<div class='lp-card'><h4>Making Formula 1 data accessible</h4>"
        "<p>Professional teams analyse terabytes of data with proprietary tools. For1Sight brings a slice of that to independent "
        "analysts, students, researchers and fans: it extracts, cleans and joins fragmented Formula 1 datasets into one warehouse, "
        "explains past races with interactive charts and lets you test machine-learning race predictions on grids you design.</p>"
        "<div class='lp-pipe'>"
        "<div><small>1 · Data</small><b>Acquisition</b><span>TracingInsights laps &amp; telemetry, Jolpica results</span></div>"
        "<div><small>2 · ETL</small><b>PySpark</b><span>cleaning, transformation</span></div>"
        "<div><small>3 · Store</small><b>Parquet + HDFS</b><span>offline warehouse</span></div>"
        "<div><small>4 · Features</small><b>Pre-race only</b><span>no future data leaks</span></div>"
        "<div><small>5 · Models</small><b>GB · RF · LR</b><span>tested on unseen 2026</span></div>"
        "<div><small>6 · Deploy</small><b>Streamlit</b><span>this dashboard</span></div>"
        "</div></div>"
        "<div class='lp-card'><h4>Research objectives</h4><div class='lp-obj'>"
        "<div><b>1</b><span>Extract, clean and consolidate multifaceted Formula 1 datasets.</span></div>"
        "<div><b>2</b><span>Design and develop a Big Data-driven interactive dashboard for descriptive analysis and predictive "
        "visualisation of driver performance and race outcomes.</span></div>"
        "<div><b>3</b><span>Evaluate the accuracy of the machine-learning models and the usability of the dashboard "
        "(accuracy metrics and the System Usability Scale).</span></div>"
        "</div></div></div>", unsafe_allow_html=True)

    st.markdown("<div class='lp lp-sec'><span></span><b>Explore the dashboard</b><small>five pages · pick one to jump straight in</small><em></em></div>",
                unsafe_allow_html=True)
    cols = st.columns(len(PAGES), gap="small")
    for col, (path, label, icon, num, desc, tags) in zip(cols, PAGES):
        with col:
            with st.container(key=f"lpcard_{num}"):
                st.markdown(f"<div class='lp lp-pc'><span class='num'>{num}</span><h5>{html.escape(label)}</h5>"
                            f"<p>{html.escape(desc)}</p><div class='tags'>"
                            + "".join(f"<em>{html.escape(t)}</em>" for t in tags) + "</div></div>", unsafe_allow_html=True)
                try:
                    st.page_link(path, label="Open page", icon=icon, use_container_width=True)
                except Exception:
                    pass

    st.markdown("<div class='lp lp-foot'>For1Sight · Final Year Project · Big Data Analytics · "
                "Data: TracingInsights, Jolpica, OpenF1, FastF1</div>", unsafe_allow_html=True)
    st.stop()


def show_landing_if_first_visit() -> None:
    """Call right after st.set_page_config() on the Overview page."""
    if not st.session_state.get(LANDING_FLAG):
        render_landing()
