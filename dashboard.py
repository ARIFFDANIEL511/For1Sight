"""
For1Sight - Main Overview Dashboard (v2: race-control style)

Sections
  1. Compact hero + data-source status
  2. Race weekend : next Grand Prix on an interactive Mapbox circuit map, live countdown with the session timeline,
                    latest race as a podium standing with race insights (pole, fastest lap, biggest climber)
  3. Season at a glance : championship-leader card (title maths), constructors' leader with car, season stats
  4. Tabs
       - Championship : driver / constructor leaderboards, title fight (points or gap to leader) + recent form
       - Model Report : V3 2026 final-test results (models vs. grid-order baseline)
       - Project      : deployed model card, page navigation, pipeline
Everything fails soft: if an API or a local file is missing, that block shows a friendly note instead of crashing.
"""

import base64
import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="For1Sight | Overview",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)
try:
    from for1sight_landing import show_landing_if_first_visit
    show_landing_if_first_visit()           # first screen of each visit; stops here until "Enter dashboard"
except ImportError:
    pass
try:
    from for1sight_shared import apply_sidebar_width
    apply_sidebar_width()
except ImportError:
    pass
try:
    import for1sight_shared as fs
except Exception:          # the page still works without the shared helpers (no headshots / logos / cars)
    fs = None

ROOT = Path(__file__).resolve().parent
API = "https://api.jolpi.ca/ergast/f1"
DISPLAY_TZ = ZoneInfo("UTC")  # change to e.g. ZoneInfo("Asia/Kuala_Lumpur") for local times
TZ_LABEL = "UTC"
GEOJSON = ROOT / "for1sight_warehouse" / "f1_circuits.geojson"
GEOJSON_URL = "https://raw.githubusercontent.com/bacinger/f1-circuits/master/f1-circuits.geojson"
RACE_PTS, SPRINT_PTS = 25, 8      # points for a Grand Prix / sprint win (current regulations, no fastest-lap point)

# ======================================================================
# 1. THEME
# ======================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,600;0,700;0,800;0,900;1,800;1,900&family=Titillium+Web:ital,wght@0,400;0,600;0,700;0,900;1,700&display=swap');
:root{--red:#E10600;--blue:#55B8F2;--gold:#FFD166;--green:#2ECC71;--panel:rgba(16,20,29,.88);--panel2:rgba(24,30,42,.92);
  --line:rgba(148,163,184,.16);--muted:#93A1B5;--text:#EEF2F8;}
html, body, [class*="css"], .stMarkdown, .stTabs{font-family:'Titillium Web',sans-serif;}
.stApp{background:radial-gradient(ellipse at 0% 0%,rgba(225,6,0,.20),transparent 36%),radial-gradient(ellipse at 100% 0%,rgba(85,184,242,.08),transparent 34%),
  linear-gradient(160deg,#050507 0%,#0A0C12 55%,#130508 100%);background-attachment:fixed;}
[data-testid="stHeader"]{background:transparent !important;}
.block-container{max-width:1500px;padding-top:1.1rem;padding-bottom:2.5rem;}
div[data-testid="stVerticalBlock"]{gap:.85rem;}

/* hero */
.ov-hero{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:12px 20px;border:1px solid #263043;border-left:4px solid var(--red);
  border-radius:14px;background:linear-gradient(105deg,rgba(225,6,0,.20),rgba(15,20,31,.95) 50%);}
.ov-hero .brand{display:flex;align-items:center;gap:.9rem;}
.ov-hero .logo{height:22px;filter:brightness(0) invert(1);}
.ov-hero h1{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-size:1.75rem;font-weight:900;font-style:italic;color:#fff;text-transform:uppercase;line-height:1;}
.ov-hero h1 span{color:var(--red);}
.ov-hero .k{color:#ff6a62;font-size:.62rem;font-weight:900;letter-spacing:.22em;margin-bottom:.2rem;}
.ov-chips{display:flex;flex-wrap:wrap;gap:.35rem;justify-content:flex-end;align-items:center;}
.ov-chips span{display:inline-flex;align-items:center;gap:.35rem;padding:.22rem .62rem;border-radius:999px;font-size:.7rem;font-weight:800;
  letter-spacing:.05em;color:#DDE4EE;border:1px solid rgba(148,163,184,.22);background:rgba(255,255,255,.04);}
.ov-chips span b{font-family:'Exo 2',sans-serif;color:#fff;font-size:.8rem;}
.dot{width:7px;height:7px;border-radius:50%;display:inline-block;}
.dot.ok{background:var(--green);box-shadow:0 0 8px var(--green);} .dot.bad{background:#F36C79;}

/* section heading */
.ov-sec{display:flex;align-items:center;gap:.6rem;margin:1.15rem 0 .1rem;}
.ov-sec .ic{width:26px;height:26px;border-radius:8px;display:grid;place-items:center;color:#fff;flex:0 0 auto;
  background:linear-gradient(135deg,#E10600,#8f0400);box-shadow:0 3px 10px rgba(225,6,0,.3);}
.ov-sec .ic svg{width:15px;height:15px;}
.ov-sec h3{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-size:1.08rem;font-weight:800;font-style:italic;color:#fff;text-transform:uppercase;letter-spacing:.06em;}
.ov-sec small{color:var(--muted);font-size:.8rem;}
.ov-sec .rule{flex:1;height:1px;background:linear-gradient(90deg,rgba(148,163,184,.25),transparent);}

/* framed cards */
[class*="st-key-ovcard_"]{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:12px 14px 10px;gap:.5rem;}
[class*="st-key-ovcard_"] [data-testid="stPlotlyChart"]{background:transparent !important;border:none !important;}
[class*="st-key-ovcard_"]{scrollbar-width:thin;scrollbar-color:#2b3445 transparent;}
.ov-ct{display:flex;align-items:baseline;gap:.55rem;white-space:nowrap;overflow:hidden;min-height:20px;}
.ov-ct b{font-size:.7rem;letter-spacing:.16em;text-transform:uppercase;color:#C9D3E1;font-weight:800;}
.ov-ct span{font-size:.76rem;color:#7F8EA3;overflow:hidden;text-overflow:ellipsis;}
.ov-ct .tag{margin-left:auto;font-size:.62rem;font-weight:900;letter-spacing:.12em;color:#fff;background:var(--red);padding:.1rem .45rem;border-radius:5px;}

/* next GP */
.gp-head{display:flex;align-items:center;gap:.75rem;}
.gp-rnd{flex:0 0 auto;width:52px;height:52px;border-radius:12px;display:flex;flex-direction:column;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#E10600,#7a0300);box-shadow:0 4px 14px rgba(225,6,0,.35);}
.gp-rnd small{font-size:.52rem;letter-spacing:.16em;color:#ffd6d3;font-weight:800;}
.gp-rnd b{font-family:'Exo 2',sans-serif;font-size:1.35rem;font-weight:900;color:#fff;line-height:1;}
.gp-name{font-family:'Exo 2',sans-serif;font-size:1.45rem;font-weight:900;font-style:italic;line-height:1.05;color:#fff;text-transform:uppercase;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.gp-meta{color:var(--muted);font-size:.84rem;margin-top:.15rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.gp-strip{display:grid;grid-template-columns:1.3fr 1fr 1.15fr .9fr;gap:.45rem;}
.gp-strip div{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:.45rem .7rem;display:flex;flex-direction:column;min-width:0;}
.gp-strip small{font-size:.58rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:800;white-space:nowrap;}
.gp-strip b{font-family:'Exo 2',sans-serif;font-size:1.12rem;color:#fff;font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}

/* schedule */
.tl{position:relative;margin-top:.2rem;}
.tl-row{display:flex;align-items:center;gap:.6rem;padding:.48rem .55rem;border-radius:9px;font-size:.9rem;}
.tl{display:flex;flex-direction:column;gap:.15rem;}
.tl-row .st{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;flex:0 0 auto;font-size:.66rem;font-weight:900;
  border:2px solid #3a4558;color:#3a4558;background:#0d1118;}
.tl-row b{color:#fff;font-weight:600;flex:1;} .tl-row span{color:var(--muted);font-variant-numeric:tabular-nums;}
.tl-row.done b,.tl-row.done span{color:#6c788b;} .tl-row.done .st{border-color:#2ECC71;color:#2ECC71;}
.tl-row.next{background:rgba(225,6,0,.12);border:1px solid rgba(225,6,0,.45);} .tl-row.next .st{border-color:#E10600;background:#E10600;color:#fff;}
.tl-row.race{background:rgba(255,209,102,.08);border:1px solid rgba(255,209,102,.38);} .tl-row.race b,.tl-row.race span{color:var(--gold);font-weight:800;}
.tl-row.race .st{border-color:var(--gold);color:var(--gold);}
.prog{display:flex;align-items:center;gap:.6rem;margin-top:.45rem;}
.prog .bar{flex:1;height:7px;border-radius:6px;background:rgba(255,255,255,.07);overflow:hidden;}
.prog .bar div{height:100%;background:linear-gradient(90deg,var(--red),#ff7b6e);}
.prog small{color:var(--muted);font-size:.74rem;white-space:nowrap;}
.stake{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.4rem;margin-top:.15rem;}
.stake div{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:.42rem .6rem;}
.stake small{display:block;font-size:.56rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:800;line-height:1.25;min-height:1.4em;}
.stake b{font-family:'Exo 2',sans-serif;font-size:1.25rem;font-weight:900;color:#fff;}
.empty-note{color:var(--muted);font-size:.9rem;margin-top:.4rem;}

/* podium standing */
.podium{display:flex;align-items:flex-end;gap:.5rem;margin-top:.3rem;}
.pd{flex:1 1 0;min-width:0;display:flex;flex-direction:column;align-items:center;text-align:center;}
.pd img.face{width:96px;height:96px;border-radius:50%;object-fit:cover;object-position:top center;border:3px solid var(--tc);
  background:radial-gradient(circle,color-mix(in srgb,var(--tc) 35%,#111) 0%,#0e121a 70%);box-shadow:0 0 18px color-mix(in srgb,var(--tc) 40%,transparent);}
.pd.p1 img.face{width:116px;height:116px;}
.pd .nm{font-family:'Exo 2',sans-serif;font-weight:900;font-size:1.2rem;color:#fff;margin-top:.3rem;line-height:1;}
.pd .fam{font-size:.78rem;color:#DDE4EE;font-weight:700;margin-top:.1rem;line-height:1.15;}
.pd .tm{display:flex;align-items:center;justify-content:center;gap:.25rem;font-size:.68rem;color:var(--muted);margin-top:.1rem;max-width:100%;line-height:1.2;}
.pd .tm img{height:12px;}
.pd .tt{font-size:.7rem;color:#cfd8e6;font-variant-numeric:tabular-nums;margin:.15rem 0 .3rem;}
.pd .blk{width:100%;border-radius:10px 10px 4px 4px;display:flex;align-items:flex-start;justify-content:center;padding-top:.3rem;position:relative;overflow:hidden;
  background:linear-gradient(180deg,var(--mc),color-mix(in srgb,var(--mc) 35%,#0b0e14));border-top:4px solid var(--tc);}
.pd .blk b{font-family:'Exo 2',sans-serif;font-size:2.2rem;font-weight:900;font-style:italic;color:rgba(11,13,20,.85);line-height:1;}
.insights{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.4rem;margin-top:.55rem;}
.insights div{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:.45rem .6rem;min-width:0;}
.insights small{display:block;font-size:.55rem;letter-spacing:.1em;line-height:1.25;text-transform:uppercase;color:var(--muted);font-weight:800;}
.insights b{display:block;font-size:.92rem;margin-top:.1rem;color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.insights span{display:block;font-size:.7rem;color:#9fb0c4;}

/* season at a glance */
.lead-card,.team-card{position:relative;overflow:hidden;border-radius:14px;padding:14px 16px;height:262px;box-sizing:border-box;
  border:1px solid color-mix(in srgb,var(--tc) 40%,rgba(148,163,184,.16));
  background:radial-gradient(ellipse at 85% 30%,color-mix(in srgb,var(--tc) 30%,transparent),transparent 60%),linear-gradient(135deg,rgba(24,30,42,.96),rgba(12,15,22,.96));}
.lead-card .face{position:absolute;right:-6px;bottom:0;height:236px;width:auto;filter:drop-shadow(0 6px 18px rgba(0,0,0,.6));}
.lc-k{font-size:.62rem;letter-spacing:.2em;text-transform:uppercase;color:#C9D3E1;font-weight:900;display:flex;align-items:center;gap:.4rem;}
.lc-k i{width:8px;height:8px;border-radius:2px;background:var(--tc);display:inline-block;}
.lc-given{color:#cfd8e6;font-size:.9rem;margin-top:.35rem;}
.lc-family{font-family:'Exo 2',sans-serif;font-size:2rem;font-weight:900;font-style:italic;text-transform:uppercase;color:#fff;line-height:.95;}
.lc-team{display:flex;align-items:center;gap:.35rem;font-size:.78rem;color:#cfd8e6;margin-top:.3rem;}
.lc-team img{height:15px;}
.lc-stats{display:flex;gap:1.1rem;margin-top:.7rem;}
.lc-stats div small{display:block;font-size:.56rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:800;}
.lc-stats div b{font-family:'Exo 2',sans-serif;font-size:1.45rem;font-weight:900;color:#fff;line-height:1.05;}
.lc-title{position:absolute;left:16px;bottom:14px;width:46%;}
.lc-title .pill{display:inline-block;font-size:.62rem;font-weight:900;letter-spacing:.1em;text-transform:uppercase;padding:.16rem .5rem;border-radius:6px;}
.pill.won{background:rgba(46,204,113,.18);color:#7CF0AE;border:1px solid rgba(46,204,113,.45);}
.pill.open{background:rgba(255,209,102,.14);color:#FFD873;border:1px solid rgba(255,209,102,.45);}
.lc-title .txt{font-size:.72rem;color:#AEB9C9;margin-top:.3rem;line-height:1.35;}
.lc-title .gbar{height:6px;border-radius:5px;background:rgba(255,255,255,.08);overflow:hidden;margin-top:.35rem;}
.lc-title .gbar div{height:100%;background:var(--tc);}
.team-card .car{position:absolute;right:-10px;bottom:6px;width:68%;max-height:140px;object-fit:contain;mix-blend-mode:lighten;
  -webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 22%);mask-image:linear-gradient(90deg,transparent 0%,#000 22%);}
.team-card .tlogo{height:34px;width:auto;margin-top:.5rem;filter:drop-shadow(0 0 6px rgba(0,0,0,.5));}
.team-card .tname{font-family:'Exo 2',sans-serif;font-size:1.7rem;font-weight:900;font-style:italic;text-transform:uppercase;color:#fff;line-height:1;margin-top:.35rem;}
.mini-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem;height:262px;}
.mini{position:relative;border-radius:12px;padding:.65rem .8rem;background:var(--panel2);border:1px solid var(--line);overflow:hidden;display:flex;flex-direction:column;}
.mini::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--ac);}
.mini small{font-size:.58rem;letter-spacing:.15em;text-transform:uppercase;color:#AEB9C9;font-weight:800;}
.mini b{font-family:'Exo 2',sans-serif;font-size:1.5rem;font-weight:900;color:#fff;line-height:1.1;margin-top:.1rem;}
.mini span{font-size:.7rem;color:#8EA0B5;line-height:1.3;}
.mini .ring{position:absolute;right:.7rem;top:50%;transform:translateY(-50%);width:54px;height:54px;border-radius:50%;
  background:conic-gradient(var(--ac) calc(var(--p)*1%),rgba(255,255,255,.08) 0);display:grid;place-items:center;}
.mini .ring::after{content:attr(data-l);width:40px;height:40px;border-radius:50%;background:#141a25;display:grid;place-items:center;
  font-family:'Exo 2',sans-serif;font-weight:800;font-size:.72rem;color:#fff;}
.mini .chips{display:flex;flex-wrap:wrap;gap:.2rem;margin-top:auto;}
.mini .chips em{font-style:normal;font-size:.62rem;font-weight:800;padding:.05rem .35rem;border-radius:5px;color:#0b0e14;}

/* leaderboards */
.lb{display:flex;flex-direction:column;gap:.28rem;margin-top:.2rem;}
.lb-row{display:grid;grid-template-columns:26px 34px minmax(0,1.3fr) minmax(0,1fr) 52px 48px;align-items:center;gap:.55rem;padding:.3rem .45rem;border-radius:9px;
  background:linear-gradient(90deg,color-mix(in srgb,var(--tc) 10%,transparent),rgba(24,30,42,.55) 40%);border:1px solid rgba(148,163,184,.08);}
.lb-row.t{padding:.36rem .45rem;grid-template-columns:26px 34px minmax(0,1.2fr) minmax(0,1fr) 52px 44px;}
.lb-pos{font-family:'Exo 2',sans-serif;font-weight:900;font-size:.9rem;color:#9fb0c4;text-align:center;}
.lb-pos.g1{color:#FFD166;} .lb-pos.g2{color:#D8DEE7;} .lb-pos.g3{color:#D08A52;}
.lb-row img.hs{width:30px;height:30px;border-radius:50%;object-fit:cover;object-position:top center;border:2px solid var(--tc);background:#121722;}
.lb-row img.lg{width:30px;height:22px;object-fit:contain;}
.lb-nm{min-width:0;line-height:1.1;}
.lb-nm b{display:block;font-size:.86rem;color:#fff;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.lb-nm span{font-size:.66rem;color:var(--muted);white-space:nowrap;}
.lb-bar{height:8px;border-radius:5px;background:rgba(255,255,255,.06);overflow:hidden;}
.lb-bar div{height:100%;border-radius:5px;background:linear-gradient(90deg,color-mix(in srgb,var(--tc) 55%,transparent),var(--tc));}
.lb-pts{font-family:'Exo 2',sans-serif;font-weight:900;font-size:1rem;color:#fff;text-align:right;}
.lb-gap{font-size:.7rem;color:#8EA0B5;text-align:right;font-variant-numeric:tabular-nums;}
.lb-gap em{font-style:normal;font-size:.6rem;font-weight:900;color:#0b0e14;background:#FFD166;padding:.05rem .3rem;border-radius:4px;}
.share{display:flex;height:12px;border-radius:6px;overflow:hidden;gap:2px;margin:.1rem 0 .35rem;}
.share span{display:block;height:100%;}

/* form panel */
.form-row{display:grid;grid-template-columns:52px 1fr 36px;align-items:center;gap:.5rem;padding:.62rem .2rem;border-bottom:1px dashed rgba(148,163,184,.12);}
.form-row:last-child{border-bottom:none;}
.form-row .cd{font-family:'Exo 2',sans-serif;font-weight:900;color:#fff;border-left:3px solid var(--tc);padding-left:.4rem;white-space:nowrap;}
.form-row .res{display:flex;gap:.22rem;}
.form-row .res i{font-style:normal;width:26px;height:22px;border-radius:5px;display:grid;place-items:center;font-size:.66rem;font-weight:900;
  background:#1c2331;color:#cfd8e6;}
.form-row .res i.w{background:#FFD166;color:#0b0e14;} .form-row .res i.p{background:#C9D1DC;color:#0b0e14;} .form-row .res i.x{background:#3a1c22;color:#F36C79;}
.form-row b{font-family:'Exo 2',sans-serif;font-weight:900;color:#fff;text-align:right;}

/* misc */
.callout{border:1px solid var(--line);border-left:4px solid var(--gold);background:rgba(255,209,102,.07);border-radius:12px;padding:.75rem 1rem;color:#e6dcc2;font-size:.9rem;line-height:1.5;}
.callout b{color:#FFD873;}
.callout.info{border-left-color:var(--blue);background:rgba(85,184,242,.07);color:#cfe6f6;}
.callout.info b{color:#8FD0F7;}
.chip{display:inline-block;padding:.2rem .58rem;margin:.15rem .25rem .15rem 0;border-radius:8px;font-size:.76rem;background:rgba(85,184,242,.12);
  border:1px solid rgba(85,184,242,.30);color:#bfe3fa;font-family:monospace;}
.chip.alg{background:rgba(225,6,0,.12);border-color:rgba(225,6,0,.38);color:#ffc9c6;font-family:'Titillium Web',sans-serif;font-weight:700;}
.mc-label{font-size:.64rem;letter-spacing:.15em;text-transform:uppercase;color:#AEB9C9;font-weight:800;margin:.6rem 0 .2rem;}
.mc-note{font-size:.78rem;color:#8EA0B5;line-height:1.45;margin-top:.45rem;}
.ov-mini{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.55rem;}
.ov-kpi{position:relative;overflow:hidden;display:flex;flex-direction:column;gap:.25rem;padding:.7rem .9rem;border-radius:12px;min-height:96px;
  border:1px solid color-mix(in srgb,var(--ac) 35%,rgba(148,163,184,.16));background:linear-gradient(135deg,color-mix(in srgb,var(--ac) 15%,transparent),rgba(22,28,40,.96) 62%);}
.ov-kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--ac);}
.ov-kpi .kh{display:flex;align-items:center;gap:.45rem;}
.ov-kpi .kh i{width:24px;height:24px;border-radius:7px;display:grid;place-items:center;color:var(--ac);background:color-mix(in srgb,var(--ac) 18%,transparent);}
.ov-kpi .kh i svg{width:14px;height:14px;}
.ov-kpi .kh small{font-size:.6rem;letter-spacing:.14em;text-transform:uppercase;color:#AEB9C9;font-weight:800;}
.ov-kpi .kv{font-family:'Exo 2',sans-serif;font-size:1.4rem;font-weight:900;color:#fff;line-height:1.1;}
.ov-kpi .kf{font-size:.72rem;color:#8EA0B5;}
.st-key-ovcard_nav [data-testid="stPageLink"] a{border:1px solid var(--line);border-radius:11px;background:var(--panel2);padding:.5rem .75rem;}
.st-key-ovcard_nav [data-testid="stPageLink"] a:hover{border-color:rgba(225,6,0,.55);background:rgba(225,6,0,.10);}
.st-key-ovcard_nav [data-testid="stPageLink"] p{font-weight:700;color:#fff;}
.stTabs [data-baseweb="tab-list"]{gap:.35rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:42px;padding:0 1.05rem;border-radius:10px 10px 0 0;color:var(--muted);}
.stTabs [data-baseweb="tab"] p{font-family:'Exo 2',sans-serif;font-size:.9rem;font-weight:800;font-style:italic;text-transform:uppercase;letter-spacing:.05em;}
.stTabs [aria-selected="true"]{color:#fff !important;background:rgba(225,6,0,.14);}
.stTabs [data-baseweb="tab-highlight"]{background:var(--red) !important;}
.ov-foot{text-align:center;color:#6f7c90;font-size:.74rem;margin-top:1.6rem;}
@media (max-width:1200px){.gp-strip{grid-template-columns:repeat(2,minmax(0,1fr));}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ======================================================================
# 2. HELPERS
# ======================================================================
SVG = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
       'stroke-linecap="round" stroke-linejoin="round">{}</svg>')
ICONS = {
    "flag": '<path d="M5 21V4"/><path d="M5 4h11l-2 4 2 4H5"/>',
    "calendar": '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "trophy": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7"/>',
    "gauge": '<path d="M4 18a8 8 0 1 1 16 0"/><path d="M12 18l4-6"/>',
    "points": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "grid": '<rect x="3.5" y="4" width="17" height="16" rx="2"/><path d="M3.5 9.5h17M3.5 15h17M12 4v16"/>',
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "data": '<ellipse cx="12" cy="5.5" rx="7.5" ry="2.8"/><path d="M4.5 5.5v13c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-13M4.5 12c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8"/>',
    "compass": '<circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>',
}


def b64_image(path: Path) -> str:
    if path.exists():
        ext = path.suffix.lower().lstrip(".")
        mime = "image/svg+xml" if ext == "svg" else f"image/{ext}"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return ""


LOGO_SRC = b64_image(ROOT / "assets" / "icons" / "f1_logo.png") or \
    "https://upload.wikimedia.org/wikipedia/commons/3/33/F1_logo.svg"


def _team_color_basic(name: str) -> str:
    t = str(name).lower()
    for key, color in [("red bull", "#3671C6"), ("ferrari", "#E8002D"), ("mclaren", "#FF8000"), ("mercedes", "#27F4D2"),
                       ("aston", "#229971"), ("alpine", "#0093CC"), ("williams", "#64C4FF"), ("haas", "#B6BABD"),
                       ("cadillac", "#C9CED6"), ("audi", "#E6E6E6"), ("sauber", "#52E252"), ("racing bulls", "#6692FF"),
                       ("alphatauri", "#6692FF")]:
        if key in t:
            return color
    return "#6692FF" if re.search(r"\brb\b", t) else "#888888"


def team_color(name: str, season=None) -> str:
    if fs is not None:
        try:
            colour = fs.team_colour_for(name, season=season)
            if colour:
                return colour
        except Exception:
            pass
    return _team_color_basic(name)


def team_logo(name: str, width: int = 120) -> str:
    try:
        return fs.image_uri(fs.team_logo_file(name), width) if fs else ""
    except Exception:
        return ""


def team_car(name: str, season) -> str:
    try:
        return fs.image_uri(fs.find_car_image(name, int(season)), 560, as_jpeg=False) if fs else ""
    except Exception:
        return ""


def headshot(given: str, family: str, season, width: int = 240) -> str:
    try:
        return fs.driver_headshot_uri(given, family, int(season), width) if fs else ""
    except Exception:
        return ""


def short_team(name: str) -> str:
    try:
        return fs.team_short_name(name) if fs else str(name)
    except Exception:
        return str(name)


def esc(x) -> str:
    return html.escape(str(x))


def style_fig(fig, height=420, title=None):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#E8EDF5", family="Titillium Web, sans-serif"),
                      margin=dict(l=10, r=20, t=46 if title else 12, b=10),
                      hoverlabel=dict(bgcolor="#1B2230", bordercolor="#2B3342", font_color="#fff"),
                      legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"))
    if title:          # never pass title=None: Plotly would print "undefined"
        fig.update_layout(title=dict(text=title, font=dict(size=15, color="#fff"), x=0.01))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zeroline=False)
    return fig


def section(title: str, sub: str = "", icon: str = "points"):
    st.markdown(f"<div class='ov-sec'><span class='ic'>{SVG.format(ICONS.get(icon, ICONS['points']))}</span>"
                f"<h3>{esc(title)}</h3><small>{esc(sub)}</small><span class='rule'></span></div>", unsafe_allow_html=True)


def card_title(title: str, sub: str = "", tag: str = ""):
    tag_html = f"<span class='tag'>{esc(tag)}</span>" if tag else ""
    st.markdown(f"<div class='ov-ct'><b>{esc(title)}</b><span>{esc(sub)}</span>{tag_html}</div>", unsafe_allow_html=True)


def kpi(label, value, sub="", accent="#E10600", icon="points"):
    return (f"<div class='ov-kpi' style='--ac:{accent}'><div class='kh'><i>{SVG.format(ICONS.get(icon, ICONS['points']))}</i>"
            f"<small>{esc(label)}</small></div><div class='kv'>{esc(value)}</div><div class='kf'>{esc(sub)}</div></div>")


def parse_dt(date_str, time_str):
    if not date_str:
        return None
    t = (time_str or "00:00:00Z").replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(f"{date_str}T{t}")
    except ValueError:
        return None


def fmt_dt(dt):
    return dt.astimezone(DISPLAY_TZ).strftime("%a %d %b · %H:%M") if dt else "TBC"


def mapbox_token() -> str:
    try:
        token = st.secrets.get("MAPBOX_TOKEN", "") or ""
    except Exception:
        token = ""
    return str(token or os.environ.get("MAPBOX_TOKEN", "")).strip()


# ======================================================================
# 3. DATA LAYER (live API, cached) - all fail-soft
# ======================================================================
def _get(url, params=None):
    r = requests.get(url, params=params, timeout=12)
    r.raise_for_status()
    return r.json()["MRData"]


@st.cache_data(ttl=3600, show_spinner=False)
def get_schedule():
    try:
        return _get(f"{API}/current.json", {"limit": 100})["RaceTable"]["Races"]
    except Exception:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def get_driver_standings():
    try:
        return _get(f"{API}/current/driverStandings.json")["StandingsTable"]["StandingsLists"][0]["DriverStandings"]
    except Exception:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def get_constructor_standings():
    try:
        return _get(f"{API}/current/constructorStandings.json")["StandingsTable"]["StandingsLists"][0]["ConstructorStandings"]
    except Exception:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def get_last_race():
    try:
        races = _get(f"{API}/current/last/results.json")["RaceTable"]["Races"]
        return races[0] if races else None
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def season_results(season: int, rounds_done: int, live_ok: bool) -> list:
    """Season race results from the project's offline-first cache; refreshed when the live calendar is ahead of it."""
    if fs is None:
        return []
    try:
        races = fs.fetch_api_results(season) or []
        if live_ok and rounds_done and max((int(r.get("round", 0)) for r in races), default=0) < rounds_done:
            races = fs.fetch_api_results(season, refresh=True) or races
        return races
    except Exception:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def season_sprints(season: int) -> list:
    try:
        return fs.load_sprint_points(season) or [] if fs else []
    except Exception:
        return []


def points_by_round(races: list, sprints: list) -> pd.DataFrame:
    """Per driver and round: Grand Prix + sprint points, finishing position and team (all drivers)."""
    rows, fam_to_code = [], {}
    for race in races:
        for res in race.get("Results", []):
            drv = res.get("Driver", {})
            code = drv.get("code") or drv.get("familyName", "")[:3].upper()
            fam_to_code[drv.get("familyName", "")] = code
            pos_txt = str(res.get("positionText", ""))
            rows.append({"round": int(race["round"]), "race": race.get("raceName", ""), "code": code,
                         "team": res.get("Constructor", {}).get("name", ""), "pts": float(res.get("points") or 0),
                         "pos": int(res["position"]) if pos_txt.isdigit() else None})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for sp in sprints or []:
        code = fam_to_code.get(sp.get("driver"))
        hit = (df["round"] == int(sp.get("round", -1))) & (df["code"] == code)
        if code and hit.any():
            df.loc[hit, "pts"] += float(sp.get("points") or 0)
    df = df.sort_values(["code", "round"])
    df["cum"] = df.groupby("code")["pts"].cumsum()
    return df


@st.cache_data(show_spinner=False)
def circuit_outlines():
    data = None
    try:
        if GEOJSON.exists():
            data = json.loads(GEOJSON.read_text(encoding="utf-8"))
        else:
            res = requests.get(GEOJSON_URL, timeout=20)
            res.raise_for_status()
            data = res.json()
    except Exception:
        return []
    out = []
    for feat in (data or {}).get("features", []):
        geom = feat.get("geometry") or {}
        kind = geom.get("type")
        lines = [geom.get("coordinates") or []] if kind == "LineString" else (geom.get("coordinates") or [] if kind in ("MultiLineString", "Polygon") else [])
        pts = [p for line in lines for p in line if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) >= 5:
            out.append((lines, float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])), feat.get("properties") or {}))
    return out


def outline_for(lat, lon, max_km: float = 6.0):
    best, best_km = None, max_km
    for item in circuit_outlines():
        _, clon, clat, _ = item
        km = float(np.hypot((clat - lat) * 111.0, (clon - lon) * 111.0 * np.cos(np.radians(lat))))
        if km < best_km:
            best, best_km = item, km
    return best


def circuit_map(lat: float, lon: float, outline, name: str, height: int = 286):
    use_map = hasattr(go, "Scattermap")
    trace = go.Scattermap if use_map else go.Scattermapbox
    fig = go.Figure()
    if outline:
        lines = outline[0]
        for line in lines:
            xs, ys = [p[0] for p in line], [p[1] for p in line]
            fig.add_trace(trace(lon=xs, lat=ys, mode="lines", line=dict(width=11, color="rgba(225,6,0,.22)"), hoverinfo="skip", showlegend=False))
            fig.add_trace(trace(lon=xs, lat=ys, mode="lines", line=dict(width=3.5, color="#FF2A1F"), hoverinfo="skip", showlegend=False))
        all_x = [p[0] for line in lines for p in line]
        all_y = [p[1] for line in lines for p in line]
        centre = dict(lon=(min(all_x) + max(all_x)) / 2, lat=(min(all_y) + max(all_y)) / 2)
        span = max((max(all_x) - min(all_x)) * np.cos(np.radians(centre["lat"])), max(all_y) - min(all_y), 0.004)
        zoom = float(np.clip(np.log2(360 / span) - 1.35, 10.5, 16.5))
        sf = lines[0][0]
        fig.add_trace(trace(lon=[sf[0]], lat=[sf[1]], mode="markers", marker=dict(size=12, color="#FFFFFF"),
                            hovertemplate=f"<b>{esc(name)}</b><br>Start / finish line<extra></extra>", showlegend=False))
    else:
        centre, zoom = dict(lon=lon, lat=lat), 13.2
        fig.add_trace(trace(lon=[lon], lat=[lat], mode="markers", marker=dict(size=14, color="#FF2A1F"),
                            hovertemplate=f"<b>{esc(name)}</b><extra></extra>", showlegend=False))
    token = mapbox_token()
    if token:
        tiles = f"https://api.mapbox.com/styles/v1/mapbox/dark-v11/tiles/256/{{z}}/{{x}}/{{y}}@2x?access_token={token}"
        layout = dict(style="white-bg", center=centre, zoom=zoom,
                      layers=[dict(below="traces", sourcetype="raster", sourceattribution="© Mapbox © OpenStreetMap", source=[tiles])])
    else:
        layout = dict(style="carto-darkmatter", center=centre, zoom=zoom, layers=[])
    fig.update_layout(**({"map": layout} if use_map else {"mapbox": layout}))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(color="#EEF2F8")))
    st.plotly_chart(fig, use_container_width=True, key="ov_next_map", config={"displaylogo": False, "scrollZoom": True})


# ---------- local model artefacts (V3, the models used by the Prediction page) ----------
MODEL_META_PATH = ROOT / "models" / "v3" / "model_metadata_v3.json"


@st.cache_data(show_spinner=False)
def load_model_metadata(path_str: str, modified_ns: int):
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_model_report(meta: dict) -> dict:
    ev = meta.get("evaluation", {}) if meta else {}
    test = pd.DataFrame(ev.get("final_test_2026", []))
    if test.empty:
        return {"ok": False}
    return {"ok": True, "test": test, "validation": pd.DataFrame(ev.get("validation_2025", [])),
            "prob": pd.DataFrame(ev.get("probability_check_2026", [])), "races": pd.DataFrame(ev.get("final_test_2026_races", []))}


# ======================================================================
# 4. LOAD
# ======================================================================
with st.sidebar:
    if st.button("Refresh live data", icon=":material/refresh:", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    if st.button("Show intro", icon=":material/flag:", use_container_width=True):
        st.session_state["fs_landing_seen"] = False
        st.rerun()
    st.caption(f"Times in {TZ_LABEL} · live data from the Jolpica (Ergast-compatible) API, cached for 1 hour.")

schedule = get_schedule()
drivers_raw = get_driver_standings()
constructors_raw = get_constructor_standings()
last_race = get_last_race()
meta = (load_model_metadata(str(MODEL_META_PATH), MODEL_META_PATH.stat().st_mtime_ns) if MODEL_META_PATH.is_file() else {})
report = load_model_report(meta)

now = datetime.now(timezone.utc)
season = int(schedule[0]["season"]) if schedule else now.year

next_race, completed = None, 0
for race in schedule:
    dt = parse_dt(race.get("date"), race.get("time"))
    if dt and dt >= now:
        next_race = race
        break
    completed += 1
remaining = schedule[completed:] if schedule else []
max_left = RACE_PTS * len(remaining) + SPRINT_PTS * sum(1 for r in remaining if r.get("Sprint"))

df_d = pd.DataFrame([{
    "pos": int(d["position"]), "code": d["Driver"].get("code", ""),
    "given": d["Driver"]["givenName"], "family": d["Driver"]["familyName"],
    "name": f"{d['Driver']['givenName']} {d['Driver']['familyName']}",
    "team": d["Constructors"][-1]["name"] if d.get("Constructors") else "",
    "points": float(d["points"]), "wins": int(d["wins"]),
} for d in drivers_raw]) if drivers_raw else pd.DataFrame()

df_c = pd.DataFrame([{
    "pos": int(c["position"]), "team": c["Constructor"]["name"],
    "points": float(c["points"]), "wins": int(c["wins"]),
} for c in constructors_raw]) if constructors_raw else pd.DataFrame()

live_ok = bool(schedule and drivers_raw)
model_ok = report.get("ok", False)
races_done = season_results(season, completed, live_ok)
pts = points_by_round(races_done, season_sprints(season)) if races_done else pd.DataFrame()

LEAD = "Gradient Boosting"
BASE = "Baseline: grid order"
MODEL_ORDER = ["Gradient Boosting", "Random Forest", "Linear Regression"]

# ======================================================================
# 5. HERO (compact)
# ======================================================================
chips = [
    f"<span><i class='dot {'ok' if live_ok else 'bad'}'></i>Live API {'online' if live_ok else 'offline'}</span>",
    f"<span><i class='dot {'ok' if model_ok else 'bad'}'></i>Models {'loaded' if model_ok else 'missing'}</span>",
    f"<span>Model <b>{esc(meta.get('version', 'n/a'))}</b></span>",
    f"<span>Season <b>{season}</b></span>",
    f"<span>Round <b>{completed}/{len(schedule) or '—'}</b></span>",
]
st.markdown(
    "<div class='ov-hero'><div><div class='k'>BIG DATA ANALYTICS · RACE CONTROL OVERVIEW</div>"
    f"<div class='brand'><img class='logo' src='{LOGO_SRC}' alt=''><h1>For<span>1</span>Sight</h1></div></div>"
    f"<div class='ov-chips'>{''.join(chips)}</div></div>",
    unsafe_allow_html=True,
)

# ======================================================================
# 6. RACE WEEKEND: MAP + SCHEDULE + PODIUM
# ======================================================================
section("Race weekend", "where the championship goes next and how the last race finished", "flag")
left, mid, right = st.columns([1.5, 1, 1.25], gap="small")

SESSION_KEYS = [("FirstPractice", "Practice 1"), ("SecondPractice", "Practice 2"), ("ThirdPractice", "Practice 3"),
                ("SprintQualifying", "Sprint Qualifying"), ("Sprint", "Sprint"), ("Qualifying", "Qualifying")]
race_dt = parse_dt(next_race.get("date"), next_race.get("time")) if next_race else None

with left:
    with st.container(key="ovcard_next", height=492, border=False):
        if next_race:
            circuit = next_race["Circuit"]
            loc = circuit.get("Location", {})
            try:
                lat, lon = float(loc.get("lat")), float(loc.get("long"))
            except (TypeError, ValueError):
                lat = lon = None
            outline = outline_for(lat, lon) if lat is not None else None
            props = outline[3] if outline else {}
            length = props.get("length")
            length_txt = f"{float(length) / 1000:.3f} km" if length and float(length) > 100 else (f"{float(length):.3f} km" if length else "—")
            days_to_go = max(0, (race_dt - now).days) if race_dt else None
            card_title("Next Grand Prix", "interactive circuit map · scroll to zoom", "NEXT")
            st.markdown(
                f"<div class='gp-head'><div class='gp-rnd'><small>ROUND</small><b>{esc(next_race['round'])}</b></div>"
                f"<div style='min-width:0'><div class='gp-name'>{esc(next_race['raceName'])}</div>"
                f"<div class='gp-meta'>{esc(circuit.get('circuitName', ''))} · {esc(loc.get('locality', ''))}, {esc(loc.get('country', ''))}</div></div></div>",
                unsafe_allow_html=True)
            if lat is not None:
                circuit_map(lat, lon, outline, circuit.get("circuitName", ""), height=312)
            else:
                st.info("Circuit coordinates are not available for this Grand Prix.")
            st.markdown(
                "<div class='gp-strip'>"
                f"<div><small>Race day</small><b>{esc(race_dt.astimezone(DISPLAY_TZ).strftime('%a %d %b') if race_dt else 'TBC')}</b></div>"
                f"<div><small>Lights out</small><b>{esc(race_dt.astimezone(DISPLAY_TZ).strftime('%H:%M') if race_dt else 'TBC')}</b></div>"
                f"<div><small>Track length</small><b>{esc(length_txt)}</b></div>"
                f"<div><small>{'First GP' if props.get('firstgp') else 'Days to go'}</small>"
                f"<b>{esc(props.get('firstgp') or (days_to_go if days_to_go is not None else '—'))}</b></div></div>",
                unsafe_allow_html=True)
        else:
            card_title("Season status")
            st.markdown("<div class='gp-name' style='margin-top:1rem'>Season complete</div>"
                        "<div class='gp-meta'>All rounds have been run. Final standings are shown below.</div>",
                        unsafe_allow_html=True)

with mid:
    with st.container(key="ovcard_sched", height=492, border=False):
        card_title("Lights out in", f"weekend timeline · {TZ_LABEL}")
        if next_race:
            if race_dt:
                tiles = "".join(
                    "<div style='flex:1;background:linear-gradient(180deg,#1b2231,#121722);border:1px solid #2a3242;border-radius:11px;"
                    "padding:11px 0 8px;text-align:center'><div id='" + i + "' style=\"font-family:'Exo 2',sans-serif;"
                    "font-size:34px;font-weight:900;font-style:italic;color:#fff;line-height:1\">--</div>"
                    "<div style='font-size:9px;letter-spacing:.18em;color:#9AA8BA;margin-top:3px'>" + lab + "</div></div>"
                    for i, lab in [("d", "DAYS"), ("h", "HRS"), ("m", "MIN"), ("s", "SEC")])
                target_iso = race_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                components.html(
                    "<link href=\"https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@1,900&display=swap\" rel=\"stylesheet\">"
                    "<div style=\"font-family:'Titillium Web',Arial,sans-serif;display:flex;gap:7px\">" + tiles + "</div><script>"
                    "const target=new Date('" + target_iso + "').getTime();"
                    "function tick(){let diff=Math.max(0,target-Date.now())/1000;"
                    "const v={d:Math.floor(diff/86400),h:Math.floor(diff%86400/3600),m:Math.floor(diff%3600/60),s:Math.floor(diff%60)};"
                    "for(const k in v){document.getElementById(k).textContent=String(v[k]).padStart(2,'0');}}"
                    "tick();setInterval(tick,1000);</script>", height=84)
            sessions = []
            for key, label in SESSION_KEYS:
                s = next_race.get(key)
                if s:
                    sessions.append((label, parse_dt(s.get("date"), s.get("time"))))
            sessions.append(("Race", race_dt))
            next_idx = next((i for i, (_, d) in enumerate(sessions) if d and d >= now), None)
            rows = []
            for i, (label, d) in enumerate(sessions):
                state = "done" if (d and d < now) else ("next" if i == next_idx else "")
                if label == "Race" and state != "next":
                    state += " race"
                mark = "✓" if "done" in state else ("▶" if "next" in state else i + 1)
                rows.append(f"<div class='tl-row {state}'><span class='st'>{mark}</span><b>{label}</b><span>{fmt_dt(d)}</span></div>")
            st.markdown("<div class='tl'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='empty-note'>No upcoming race on the calendar.</div>", unsafe_allow_html=True)
        pct = 100 * completed / max(len(schedule), 1)
        st.markdown(f"<div class='prog'><small>Season</small><div class='bar'><div style='width:{pct:.0f}%'></div></div>"
                    f"<small>{completed}/{len(schedule) or '—'} rounds</small></div>", unsafe_allow_html=True)
        if not df_d.empty and len(df_d) > 1:
            _gap = df_d.iloc[0].points - df_d.iloc[1].points
            st.markdown(f"<div class='stake'><div><small>Points left</small><b>{max_left}</b></div>"
                        f"<div><small>Lead</small><b>{_gap:g}</b></div>"
                        f"<div><small>Leader</small><b>{esc(df_d.iloc[0]['code'])}</b></div></div>", unsafe_allow_html=True)

with right:
    with st.container(key="ovcard_last", height=492, border=False):
        if last_race and last_race.get("Results"):
            card_title("Latest result", f"{last_race['raceName']} · round {last_race.get('round', '')}")
            lr_season = last_race.get("season", season)
            res = last_race["Results"]
            top3 = {int(r["position"]): r for r in res[:3]}
            medal = {1: "#FFD166", 2: "#C9D1DC", 3: "#D08A52"}
            heights = {1: 118, 2: 92, 3: 72}
            cols_html = []
            for p in (2, 1, 3):
                r = top3.get(p)
                if not r:
                    continue
                drv, team = r["Driver"], r["Constructor"]["name"]
                tc = team_color(team, lr_season)
                face = headshot(drv["givenName"], drv["familyName"], lr_season)
                logo = team_logo(team, 60)
                t = r.get("Time", {}).get("time") or r.get("status", "")
                cols_html.append(
                    f"<div class='pd p{p}' style='--tc:{tc};--mc:{medal[p]}'>"
                    + (f"<img class='face' src='{face}' alt=''>" if face else "")
                    + f"<div class='nm'>{esc(drv.get('code') or drv['familyName'][:3].upper())}</div>"
                    f"<div class='fam'>{esc(drv['familyName'])}</div>"
                    f"<div class='tm'>{(f'<img src={chr(39)}{logo}{chr(39)} alt=>' if logo else '')}{esc(short_team(team))}</div>"
                    f"<div class='tt'>{esc(t)}</div>"
                    f"<div class='blk' style='height:{heights[p]}px'><b>{p}</b></div></div>")
            st.markdown(f"<div class='podium'>{''.join(cols_html)}</div>", unsafe_allow_html=True)

            # race insights: pole sitter, fastest lap, biggest climber
            pole = next((r for r in res if str(r.get("grid")) == "1"), None)
            fl = next((r for r in res if str(r.get("FastestLap", {}).get("rank")) == "1"), None)
            climbers = [(int(r["grid"]) - int(r["position"]), r) for r in res
                        if str(r.get("positionText", "")).isdigit() and str(r.get("grid", "0")).isdigit() and int(r.get("grid", 0)) > 0]
            climb = max(climbers, key=lambda x: x[0]) if climbers else None
            ins = [
                ("Pole position", pole["Driver"]["familyName"] if pole else "—",
                 f"finished P{pole['position']}" if pole else ""),
                ("Fastest lap", fl["Driver"]["familyName"] if fl else "—",
                 fl.get("FastestLap", {}).get("Time", {}).get("time", "") if fl else ""),
                ("Top climber", climb[1]["Driver"]["familyName"] if climb and climb[0] > 0 else "—",
                 f"P{climb[1]['grid']} → P{climb[1]['position']} (+{climb[0]})" if climb and climb[0] > 0 else ""),
            ]
            st.markdown("<div class='insights'>" + "".join(
                f"<div><small>{esc(k)}</small><b>{esc(v)}</b><span>{esc(s)}</span></div>" for k, v, s in ins) + "</div>",
                unsafe_allow_html=True)
        else:
            card_title("Latest result")
            st.markdown("<div class='empty-note'>Race results unavailable.</div>", unsafe_allow_html=True)

# ======================================================================
# 7. SEASON AT A GLANCE
# ======================================================================
section("Season at a glance", f"{season} championship leaders, title maths and season facts", "gauge")
g1, g2, g3 = st.columns([1.3, 1.3, 1.4], gap="small")

with g1:
    if not df_d.empty:
        lead = df_d.iloc[0]
        p2 = df_d.iloc[1] if len(df_d) > 1 else None
        gap = lead.points - (p2.points if p2 is not None else 0)
        tc = team_color(lead["team"], season)
        podiums = int((pts[(pts["code"] == lead["code"]) & pts["pos"].le(3)]["round"].nunique())) if not pts.empty else None
        face = headshot(lead["given"], lead["family"], season, 360)
        logo = team_logo(lead["team"], 80)
        decided = p2 is not None and gap > max_left
        if p2 is None:
            title_html = ""
        elif decided:
            title_html = (f"<span class='pill won'>{'Champion' if completed >= len(schedule) else 'Title decided'}</span>"
                          f"<div class='txt'>{gap:g} pts clear of {esc(p2['family'])} with {max_left} pts left to win.</div>")
        else:
            share = min(100, 100 * gap / max(max_left, 1))
            title_html = (f"<span class='pill open'>Title still open</span>"
                          f"<div class='txt'>Leads {esc(p2['family'])} by {gap:g} pts · {max_left} pts still available "
                          f"({RACE_PTS}/GP, {SPRINT_PTS}/sprint).</div><div class='gbar'><div style='width:{share:.0f}%'></div></div>")
        st.markdown(
            f"<div class='lead-card' style='--tc:{tc}'>" + (f"<img class='face' src='{face}' alt=''>" if face else "")
            + f"<div class='lc-k'><i></i>Championship leader</div>"
            f"<div class='lc-given'>{esc(lead['given'])}</div><div class='lc-family'>{esc(lead['family'])}</div>"
            f"<div class='lc-team'>{(f'<img src={chr(39)}{logo}{chr(39)} alt=>' if logo else '')}{esc(lead['team'])}</div>"
            f"<div class='lc-stats'><div><small>Points</small><b>{lead.points:g}</b></div><div><small>Wins</small><b>{int(lead.wins)}</b></div>"
            + (f"<div><small>Podiums</small><b>{podiums}</b></div>" if podiums is not None else "")
            + f"</div><div class='lc-title'>{title_html}</div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='lead-card' style='--tc:#555'><div class='lc-k'>Championship leader</div>"
                    "<div class='empty-note'>Standings unavailable.</div></div>", unsafe_allow_html=True)

with g2:
    if not df_c.empty:
        c0 = df_c.iloc[0]
        c1 = df_c.iloc[1] if len(df_c) > 1 else None
        tc = team_color(c0["team"], season)
        car = team_car(c0["team"], season)
        logo = team_logo(c0["team"], 140)
        st.markdown(
            f"<div class='team-card' style='--tc:{tc}'>" + (f"<img class='car' src='{car}' alt=''>" if car else "")
            + "<div class='lc-k'><i></i>Constructors' leader</div>"
            + (f"<img class='tlogo' src='{logo}' alt=''>" if logo else "")
            + f"<div class='tname'>{esc(short_team(c0['team']))}</div>"
            f"<div class='lc-stats'><div><small>Points</small><b>{c0.points:g}</b></div><div><small>Wins</small><b>{int(c0.wins)}</b></div>"
            + (f"<div><small>Lead</small><b>+{c0.points - c1.points:g}</b></div>" if c1 is not None else "")
            + "</div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='team-card' style='--tc:#555'><div class='lc-k'>Constructors' leader</div>"
                    "<div class='empty-note'>Standings unavailable.</div></div>", unsafe_allow_html=True)

with g3:
    minis = []
    total = len(schedule) or 0
    pct = 100 * completed / max(total, 1)
    minis.append(f"<div class='mini' style='--ac:#55B8F2'><small>Season progress</small><b>{completed}/{total or '—'}</b>"
                 f"<span>rounds completed</span><div class='ring' style='--p:{pct:.0f}' data-l='{pct:.0f}%'></div></div>")
    if not pts.empty:
        winners = pts[pts["pos"] == 1].groupby(["code", "team"]).size().reset_index(name="w").sort_values("w", ascending=False)
        chips_w = "".join(f"<em style='background:{team_color(t, season)}'>{esc(c)} {n}</em>" for c, t, n in winners.head(5).itertuples(index=False))
        minis.append(f"<div class='mini' style='--ac:#FFD166'><small>Different winners</small><b>{len(winners)}</b>"
                     f"<span>drivers have won a Grand Prix</span><div class='chips'>{chips_w}</div></div>")
        firsts = []
        for race in races_done:
            for r in race.get("Results", []):
                if str(r.get("position")) == "1":
                    firsts.append(str(r.get("grid")) == "1")
        conv = sum(firsts)
        minis.append(f"<div class='mini' style='--ac:#E10600'><small>Pole → win</small><b>{conv}/{len(firsts)}</b>"
                     f"<span>races won from pole position ({100 * conv / max(len(firsts), 1):.0f}%)</span></div>")
    else:
        minis.append("<div class='mini' style='--ac:#FFD166'><small>Different winners</small><b>—</b><span>results unavailable</span></div>")
        minis.append("<div class='mini' style='--ac:#E10600'><small>Pole → win</small><b>—</b><span>results unavailable</span></div>")
    if model_ok:
        test = report["test"]
        lead_row = test[test["method"] == LEAD].iloc[0]
        base_row = test[test["method"] == BASE]
        base_txt = f" · grid rule {base_row.iloc[0]['top1_pct']:.1f}%" if not base_row.empty else ""
        minis.append(f"<div class='mini' style='--ac:#2ECC71'><small>Model · winner picked</small><b>{lead_row['top1_pct']:.1f}%</b>"
                     f"<span>{LEAD}, {int(lead_row['races'])} unseen races{base_txt}</span></div>")
    else:
        minis.append("<div class='mini' style='--ac:#555'><small>Model · winner picked</small><b>—</b><span>model report not found</span></div>")
    st.markdown(f"<div class='mini-grid'>{''.join(minis)}</div>", unsafe_allow_html=True)

# ======================================================================
# 8. TABS
# ======================================================================
tab_champ, tab_model, tab_proj = st.tabs(["🏆 Championship", "🤖 Model Report", "🧭 Project"])

# ---------------------------------------------------------------- tab 1
with tab_champ:
    if df_d.empty and df_c.empty:
        st.info("Championship data is unavailable right now. Check your connection and use “Refresh live data”.")
    else:
        c1, c2 = st.columns([1.15, 1], gap="small")
        with c1:
            with st.container(key="ovcard_drivers", height=640, border=False):
                top_n = len(df_d)
                card_title("Drivers' championship", f"{season} · all {len(df_d)} drivers · scroll for more")
                if not df_d.empty:
                    lead_pts = max(df_d["points"].max(), 1)
                    rows = []
                    for d in df_d.head(top_n).itertuples(index=False):
                        tc = team_color(d.team, season)
                        face = headshot(d.given, d.family, season, 90)
                        gap_txt = "<em>LEADER</em>" if d.pos == 1 else f"−{lead_pts - d.points:g}"
                        wins_txt = f" · {d.wins} win{'s' if d.wins != 1 else ''}" if d.wins else ""
                        rows.append(
                            f"<div class='lb-row' style='--tc:{tc}'><div class='lb-pos {'g' + str(d.pos) if d.pos <= 3 else ''}'>{d.pos}</div>"
                            + (f"<img class='hs' src='{face}' alt=''>" if face else "<span></span>")
                            + f"<div class='lb-nm'><b>{esc(d.family)}</b><span>{esc(short_team(d.team))}{wins_txt}</span></div>"
                            f"<div class='lb-bar'><div style='width:{100 * d.points / lead_pts:.1f}%'></div></div>"
                            f"<div class='lb-pts'>{d.points:g}</div><div class='lb-gap'>{gap_txt}</div></div>")
                    st.markdown("<div class='lb'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
        with c2:
            with st.container(key="ovcard_teams", height=640, border=False):
                card_title("Constructors' championship", f"{len(df_c)} teams · share of all points")
                if not df_c.empty:
                    tot = max(df_c["points"].sum(), 1)
                    st.markdown("<div class='share'>" + "".join(
                        f"<span title='{esc(t.team)}' style='flex:{max(t.points, 0.5)} 1 0;background:{team_color(t.team, season)}'></span>"
                        for t in df_c.itertuples(index=False)) + "</div>", unsafe_allow_html=True)
                    lead_c = max(df_c["points"].max(), 1)
                    rows = []
                    for t in df_c.itertuples(index=False):
                        tc = team_color(t.team, season)
                        logo = team_logo(t.team, 70)
                        rows.append(
                            f"<div class='lb-row t' style='--tc:{tc}'><div class='lb-pos {'g' + str(t.pos) if t.pos <= 3 else ''}'>{t.pos}</div>"
                            + (f"<img class='lg' src='{logo}' alt=''>" if logo else "<span></span>")
                            + f"<div class='lb-nm'><b>{esc(short_team(t.team))}</b><span>{t.wins} win{'s' if t.wins != 1 else ''}</span></div>"
                            f"<div class='lb-bar'><div style='width:{100 * t.points / lead_c:.1f}%'></div></div>"
                            f"<div class='lb-pts'>{t.points:g}</div><div class='lb-gap'>{100 * t.points / tot:.0f}%</div></div>")
                    st.markdown("<div class='lb'>" + "".join(rows) + "</div>", unsafe_allow_html=True)

        if not df_d.empty:
            section("Title fight", "how the top five built their points, round by round", "trend")
            f1c, f2c = st.columns([2.4, 1], gap="small")
            codes = list(df_d.head(5)["code"])
            prog = pts[pts["code"].isin(codes)] if not pts.empty else pd.DataFrame()
            with f1c:
                with st.container(key="ovcard_fight", height=492, border=False):
                    hdr_l, hdr_r = st.columns([3, 2], vertical_alignment="center")
                    with hdr_l:
                        card_title("Points race", "Grand Prix + sprint points · team-mate drawn lighter")
                    with hdr_r:
                        view = st.segmented_control("View", ["Points", "Gap to leader"], default="Points",
                                                    key="ov_fight_view", label_visibility="collapsed") or "Points"
                    if prog.empty:
                        st.info("Points progression needs the season results cache from `for1sight_shared.fetch_api_results`.")
                    else:
                        leader_cum = pts.groupby("round")["cum"].max()        # championship leader's total after each round
                        fig = go.Figure()
                        if view == "Gap to leader":
                            fig.add_hline(y=0, line=dict(color="rgba(255,209,102,.6)", width=1.5, dash="dot"),
                                          annotation_text="leader", annotation_position="top left",
                                          annotation_font=dict(color="#FFD166", size=11))
                        seen, end_labels = set(), []
                        for code in [c for c in codes if c in set(prog["code"])]:
                            g = prog[prog["code"] == code].sort_values("round")
                            team = g["team"].iloc[-1]
                            mate = team in seen
                            seen.add(team)
                            col = team_color(team, season)
                            y = g["cum"] if view == "Points" else g["cum"] - g["round"].map(leader_cum)
                            fig.add_trace(go.Scatter(x=g["round"], y=y, mode="lines", line=dict(color=col, width=10, shape="spline"),
                                                     opacity=0.10, hoverinfo="skip", showlegend=False))
                            fig.add_trace(go.Scatter(
                                x=g["round"], y=y, mode="lines+markers", name=code, opacity=0.55 if mate else 1.0,
                                line=dict(color=col, width=3, shape="spline"), marker=dict(size=5),
                                customdata=np.stack([g["race"], g["pts"]], axis=1),
                                hovertemplate="<b>" + code + "</b> · %{customdata[0]}<br>" +
                                              ("total %{y:g} pts" if view == "Points" else "%{y:+g} pts to the leader") +
                                              " · +%{customdata[1]:g} this round<extra></extra>"))
                            end_labels.append([float(y.iloc[-1]), code, col, g["round"].iloc[-1]])
                        # end-of-line labels, pushed apart so close rivals stay readable
                        if end_labels:
                            all_y = (prog["cum"] if view == "Points" else prog["cum"] - prog["round"].map(leader_cum))
                            min_gap = 0.055 * max(float(all_y.max() - all_y.min()), 1.0)
                            placed, ys = sorted(end_labels, key=lambda e: -e[0]), []
                            for i, (v, _, _, _) in enumerate(placed):
                                ys.append(v if i == 0 else min(v, ys[-1] - min_gap))
                            for (v, code, col, xr), yl in zip(placed, ys):
                                fig.add_annotation(x=xr, y=yl, text=(f"<b>{code}</b> {v:g}" if view == "Points" else (f"<b>{code}</b> leader" if v == 0 else f"<b>{code}</b> {v:+g}")),
                                                   showarrow=False, xanchor="left", xshift=8, font=dict(color=col, size=12))
                        style_fig(fig, 376)
                        last_round = int(prog["round"].max())
                        fig.update_xaxes(title="Round", dtick=1, range=[0.5, last_round + 2.2])
                        fig.update_yaxes(title="Cumulative points" if view == "Points" else "Points behind the leader")
                        fig.update_layout(showlegend=False, hovermode="closest", margin=dict(l=10, r=10, t=10, b=10))
                        st.plotly_chart(fig, width="stretch", key="ov_fight_chart")
            with f2c:
                with st.container(key="ovcard_form", height=492, border=False):
                    card_title("Form · last 5 rounds", "finish positions · points")
                    if prog.empty:
                        st.info("Results unavailable.")
                    else:
                        last5 = sorted(prog["round"].unique())[-5:]
                        rows = []
                        for code in codes:
                            g = prog[(prog["code"] == code) & prog["round"].isin(last5)].sort_values("round")
                            if g.empty:
                                continue
                            cells = []
                            for p in g["pos"]:
                                if p is None or pd.isna(p):
                                    cells.append("<i class='x'>DNF</i>")
                                else:
                                    cls = "w" if p == 1 else ("p" if p <= 3 else "")
                                    cells.append(f"<i class='{cls}'>{int(p)}</i>")
                            rows.append(f"<div class='form-row' style='--tc:{team_color(g['team'].iloc[-1], season)}'>"
                                        f"<span class='cd'>{esc(code)}</span><div class='res'>{''.join(cells)}</div><b>{g['pts'].sum():g}</b></div>")
                        st.markdown("".join(rows), unsafe_allow_html=True)
                        recent = pts[pts["round"].isin(last5)]
                        hot = recent.groupby("code")["pts"].sum().sort_values(ascending=False)
                        wins5 = recent[recent["pos"] == 1]["code"].value_counts()
                        st.markdown(
                            "<div class='stake'>"
                            f"<div><small>In form</small><b>{esc(hot.index[0]) if len(hot) else '—'}</b></div>"
                            f"<div><small>Points · last 5</small><b>{f'{hot.iloc[0]:g}' if len(hot) else '—'}</b></div>"
                            f"<div><small>Winners · last 5</small><b>{len(wins5)}</b></div></div>", unsafe_allow_html=True)
                        st.caption(f"Rounds {last5[0]}–{last5[-1]} · gold = win, silver = podium, red = did not finish · "
                                   "right = points in those rounds (Grand Prix + sprint). 'In form' looks at the whole grid.")

# ---------------------------------------------------------------- tab 2
with tab_model:
    if not model_ok:
        st.warning("Model report not found. Expected `models/v3/model_metadata_v3.json` "
                   "(run `python train_v3_models.py`).")
    else:
        test, races, prob = report["test"], report["races"], report["prob"]
        split = meta.get("split", {})
        n_events = int(test["races"].iloc[0])
        base_row = test[test["method"] == BASE].iloc[0]
        mdl = test[test["method"] != BASE]
        lead_row = mdl[mdl["method"] == LEAD].iloc[0]

        section("2026 final test", f"{n_events} unseen races · models trained on 2024–2025", "check")

        # honest framing - generated from the numbers, not hard-coded
        d_top1 = lead_row["top1_pct"] - base_row["top1_pct"]
        d_pod = lead_row["podium_hits"] - base_row["podium_hits"]
        if d_top1 < 0:
            verdict = (f"the simple “finish in grid order” rule picked more winners ({base_row['top1_pct']:.1f}%) than "
                       f"{LEAD} ({lead_row['top1_pct']:.1f}%).")
        elif d_top1 == 0:
            verdict = (f"{LEAD} picked the winner as often as the simple “finish in grid order” rule "
                       f"({lead_row['top1_pct']:.1f}%).")
        else:
            verdict = (f"{LEAD} picked {d_top1:+.1f} percentage points more winners than the “finish in grid order” rule "
                       f"({lead_row['top1_pct']:.1f}% vs {base_row['top1_pct']:.1f}%).")
        st.markdown(
            f"<div class='callout'><b>Reading the results honestly:</b> {esc(verdict)} On the whole order it gets "
            f"{lead_row['podium_hits']:.2f} of 3 podium drivers right (grid rule {base_row['podium_hits']:.2f}), an order "
            f"correlation of {lead_row['spearman']:.2f} (grid rule {base_row['spearman']:.2f}) and an average position "
            f"error of {lead_row['mae']:.2f} places (grid rule {base_row['mae']:.2f}). With {n_events} test races these "
            f"differences are small and not statistically conclusive.</div>",
            unsafe_allow_html=True)

        names = [m for m in MODEL_ORDER if m in set(test["method"])] + [BASE]
        comp = test.set_index("method").loc[names].reset_index()
        labels = [n.replace("Baseline: ", "") for n in comp["method"]]
        m1, m2 = st.columns([1.1, 1], gap="medium")
        with m1:
            with st.container(key="ovcard_acc"):
                card_title("Winner-pick accuracy", "% of 2026 races · grid order = baseline")
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Winner correct", x=labels, y=comp["top1_pct"], marker_color="#E10600",
                                     text=comp["top1_pct"].round(1), textposition="outside", cliponaxis=False))
                fig.add_trace(go.Bar(name="Winner in predicted top 3", x=labels, y=comp["winner_in_top3_pct"],
                                     marker_color="#55B8F2", text=comp["winner_in_top3_pct"].round(1),
                                     textposition="outside", cliponaxis=False))
                style_fig(fig, 400)
                fig.update_layout(barmode="group", bargap=0.25)
                fig.update_yaxes(range=[0, 112], title="%")
                st.plotly_chart(fig, width="stretch")

        with m2:
            with st.container(key="ovcard_pwin"):
                card_title("Win chance given to the actual winner", "simulated · per 2026 race")
                prob_fig = go.Figure()
                palette = {"Linear Regression": "#9AA8BA", "Random Forest": "#FFD166", "Gradient Boosting": "#E10600"}
                if not races.empty:
                    for name in [m for m in MODEL_ORDER if m in set(races["method"])]:
                        df = races[races["method"] == name].sort_values("round")
                        short = df["event_name"].str.replace(" Grand Prix", "", regex=False)
                        prob_fig.add_trace(go.Scatter(
                            x=short, y=pd.to_numeric(df["p_win_actual_winner"], errors="coerce"), mode="lines+markers", name=name,
                            line=dict(color=palette.get(name, "#AAB5C5"), width=2.4), marker=dict(size=6),
                            customdata=df[["actual_winner"]].to_numpy(),
                            hovertemplate="<b>%{x}</b> · winner %{customdata[0]}<br>win chance %{y:.0%}<extra>" + name + "</extra>"))
                style_fig(prob_fig, 400)
                prob_fig.update_yaxes(tickformat=".0%", range=[0, 1])
                prob_fig.update_xaxes(tickangle=-45)
                st.plotly_chart(prob_fig, width="stretch")

        section("Race-by-race scorecard", "green = winner picked correctly · hover for the picks", "grid")
        with st.container(key="ovcard_score"):
            card_title("Winner picks per 2026 race", f"{len(names)} methods × {n_events} races")
            if races.empty:
                st.info("Race-by-race results are not in this metadata file yet. Re-run `python train_v3_models.py`.")
            else:
                order = races.drop_duplicates("event_id").sort_values("round")
                ev_ids, ev_names = order["event_id"].tolist(), [n.replace(" Grand Prix", "") for n in order["event_name"]]
                z, hover = [], []
                for name in names:
                    d = races[races["method"] == name].set_index("event_id")
                    z.append([1 if (e in d.index and bool(d.loc[e, "top1_correct"])) else 0 for e in ev_ids])
                    hover.append([
                        f"{name}<br>Predicted {d.loc[e, 'predicted_winner']} · Actual {d.loc[e, 'actual_winner']}"
                        f"<br>Podium drivers right: {int(d.loc[e, 'podium_hits'])}/3"
                        if e in d.index else "n/a" for e in ev_ids])
                fig = go.Figure(go.Heatmap(
                    z=z, x=ev_names, y=[n.replace("Baseline: ", "") for n in names],
                    colorscale=[[0, "#5A1620"], [1, "#1F8F55"]], showscale=False, xgap=3, ygap=3, zmin=0, zmax=1,
                    text=hover, hovertemplate="%{text}<extra></extra>"))
                style_fig(fig, 270)
                fig.update_xaxes(tickangle=-45, showgrid=False)
                fig.update_yaxes(showgrid=False, autorange="reversed")
                st.plotly_chart(fig, width="stretch")

        section("Prediction quality", "order accuracy and how trustworthy the win / podium chances are", "data")
        q1, q2 = st.columns(2, gap="medium")
        with q1:
            with st.container(key="ovcard_order", height=250, border=False):
                card_title("Full finishing order · 2026", "higher correlation, lower error = better")
                order_tbl = comp[["method", "podium_hits", "top10_hits", "spearman", "mae"]].copy()
                order_tbl.columns = ["Method", "Podium right (/3)", "Top-10 right (/10)", "Order correlation", "Avg. position error"]
                st.dataframe(order_tbl, hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in order_tbl.columns[1:]})
        with q2:
            with st.container(key="ovcard_prob", height=250, border=False):
                card_title("Win / podium chances · 2026", "Brier and log loss: lower = better")
                if prob.empty:
                    st.info("Probability check not found in the metadata.")
                else:
                    table = prob[["model", "brier_win", "brier_podium", "logloss_win", "mean_p_win_of_actual_winner"]].copy()
                    table.columns = ["Model", "Brier · win", "Brier · podium", "Log loss · win", "Avg. win chance to winner"]
                    st.dataframe(table, hide_index=True, width="stretch",
                                 column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in table.columns[1:]})
        st.caption(f"Validation: {split.get('validation', '—')} · Final test: {split.get('final_test', '—')} · "
                   f"Deployed models trained on {', '.join(map(str, split.get('deployment_training_seasons', [])))} · "
                   "the 2026 test season was not used to train or tune the tested models.")

# ---------------------------------------------------------------- tab 3
with tab_proj:
    section("About the project", "the deployed prediction model and where to go next", "compass")
    p1, p2 = st.columns([1.2, 1], gap="medium")
    with p1:
        with st.container(key="ovcard_model", height=470, border=False):
            card_title("Deployed model card", f"{meta.get('version', '')} · lead model {meta.get('lead_model', LEAD)}")
            if meta:
                td = meta.get("training_data", {})
                seasons = meta.get("split", {}).get("deployment_training_seasons", [])
                mini = [
                    kpi("Training races", td.get("races", "—"), f"{td.get('rows', '—')} driver rows", "#55B8F2", "flag"),
                    kpi("Features", len(meta.get("features", [])) or "—", "pre-race only", "#55B8F2", "data"),
                    kpi("Trained on", "–".join(str(s) for s in (seasons[0], seasons[-1])) if seasons else "—",
                        "deployment seasons", "#55B8F2", "calendar"),
                ]
                st.markdown(f"<div class='ov-mini'>{''.join(mini)}</div>", unsafe_allow_html=True)
                st.markdown("<div class='mc-label'>Input features</div>"
                            + "".join(f"<span class='chip'>{esc(f)}</span>" for f in meta.get("features", [])),
                            unsafe_allow_html=True)
                algs = [f"{m} (lead)" if m == meta.get("lead_model", LEAD) else
                        ("Linear Regression (Ridge)" if m == "Linear Regression" else m)
                        for m in [m for m in MODEL_ORDER if m in meta.get("params", {})] or MODEL_ORDER]
                st.markdown("<div class='mc-label'>Algorithms</div>"
                            + "".join(f"<span class='chip alg'>{esc(a)}</span>" for a in algs), unsafe_allow_html=True)
                st.markdown(
                    f"<div class='mc-note'>Target: {esc(meta.get('task', ''))}. Missing values: median imputation with "
                    "missing-value indicators (Linear Regression also standardises features). Win and podium chances come "
                    f"from {int(meta.get('simulation', {}).get('n_sims', 5000)):,} simulated races per prediction, using each "
                    f"model's own errors on unseen seasons. scikit-learn {esc(meta.get('sklearn_version', '?'))}.</div>",
                    unsafe_allow_html=True)
            else:
                st.info("`models/v3/model_metadata_v3.json` not found.")

    with p2:
        with st.container(key="ovcard_nav", height=470, border=False):
            card_title("Explore the app", "jump to a page")
            pages = [
                ("pages/1_Historical_Performance.py", "Historical Performance", "Past race results, strategy & weather", "🏁"),
                ("pages/2_Drives_&_Teams.py", "Drivers & Teams", "Season profiles, form and team analysis", "🧑‍✈️"),
                ("pages/3_Driver_Comparison.py", "Driver Comparison", "Head-to-head and telemetry", "⚔️"),
                ("pages/4_Prediction_Analysis.py", "Prediction Analysis", "2027 race prediction: podium, win & podium chances", "🔮"),
            ]
            for path, label, desc, icon in pages:
                try:
                    st.page_link(path, label=f"{label} — {desc}", icon=icon, use_container_width=True)
                except Exception:
                    st.markdown(f"{icon} **{label}** — {desc}")
            st.markdown("<div class='callout info' style='margin-top:.4rem'><b>Pipeline:</b> TracingInsights lap &amp; telemetry "
                        "data · Jolpica / OpenF1 / FastF1 → PySpark ETL → Parquet warehouse (HDFS) → pre-race feature engineering → "
                        "Gradient Boosting · Random Forest · Linear Regression → this dashboard.</div>",
                        unsafe_allow_html=True)



# ======================================================================
# 9. FOOTER
# ======================================================================
st.markdown(
    f"<div class='ov-foot'>For1Sight · Final Year Project · Data: TracingInsights, Jolpica, OpenF1, FastF1 · "
    f"Rendered {now.strftime('%d %b %Y %H:%M')} UTC</div>",
    unsafe_allow_html=True)
