"""For1Sight - Historical Performance.

Season overview (championship, calendar, results matrix, patterns) and a lap-by-lap
race explorer built from the offline warehouse:
  - race / qualifying / sprint results: for1sight_warehouse/*.json (Jolpica snapshots)
  - lap data: for1sight_warehouse/hf_laptimes.parquet (year=<season>/session_type=Race)
"""
import html
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Historical Performance | For1Sight", page_icon="🏁", layout="wide", initial_sidebar_state="expanded")

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "pages" else Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from for1sight_shared import (  # noqa: E402
    PROJECT_ROOT, country_code, driver_headshot_uri, fetch_api_results, find_car_image, image_uri,
    lighten_hex, load_qualifying_results, load_race_laps, load_scheduled_race_count, load_sprint_points,
    team_colour_for, team_logo_file, team_short_name,
)

try:
    from for1sight_shared import apply_sidebar_width  # noqa: E402
    apply_sidebar_width()
except ImportError:
    pass

SEASONS = [2026, 2025, 2024]
OVERVIEW, RACE_VIEW = "📊 Season overview", "🏁 Race explorer"
COMPOUND_COLOURS = {"SOFT": "#DA291C", "MEDIUM": "#FFD12E", "HARD": "#EDEDE8",
                    "INTERMEDIATE": "#43B02A", "WET": "#0067AD"}
RESULT_COLOURS = {"win": "#F5C542", "podium": "#20C997", "points": "#4F8FC9", "nopts": "#3A4354", "dnf": "#F05A67"}
SURFACE = "#0F131B"

# ======================================================================
# 1. THEME (matches the For1Sight overview dashboard)
# ======================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,600;0,700;0,800;0,900;1,700;1,800;1,900&family=Titillium+Web:ital,wght@0,400;0,600;0,700;0,900;1,700&display=swap');
:root{--red:#E10600;--blue:#55B8F2;--gold:#FFD166;--green:#2ECC71;--panel:rgba(18,22,31,.86);--panel2:rgba(26,32,45,.92);
  --line:rgba(148,163,184,.18);--muted:#9AA8BA;--text:#EEF2F8;}
html, body, [class*="css"], .stMarkdown, .stTabs { font-family:'Titillium Web',sans-serif; }
:root{--display:'Exo 2','Titillium Web',sans-serif;}
.hero-title,.rh-name,.sec h3,.mc-value,.pod-step .pn b,.pod-step .pp,.wx b,.champ-name,.kpi-value,table.cls td.p,.gf-pos{font-family:var(--display);}
.stApp{background:radial-gradient(ellipse at 0% 0%, rgba(225,6,0,.20), transparent 38%),
  radial-gradient(ellipse at 100% 8%, rgba(85,184,242,.08), transparent 34%),
  linear-gradient(160deg,#050507 0%,#0B0D14 55%,#150508 100%);background-attachment:fixed;}
[data-testid="stHeader"]{background:transparent !important;}
.block-container{max-width:1480px;padding-top:1.4rem;padding-bottom:3rem;}

.hero{display:flex;align-items:center;justify-content:space-between;gap:1.2rem;padding:1.1rem 1.5rem;border:1px solid var(--line);
  border-left:5px solid var(--red);border-radius:16px;background:linear-gradient(110deg,rgba(225,6,0,.16),rgba(18,22,31,.92) 55%);margin-bottom:.55rem;}
.hero-left{display:flex;align-items:center;gap:1.1rem;}
.hero-logo{height:34px;filter:brightness(0) invert(1);}
.hero-title{font-style:italic;font-weight:900;font-size:2.3rem;line-height:1;letter-spacing:2px;text-transform:uppercase;color:#fff;}
.hero-title span{color:var(--red);}
.hero-sub{color:var(--muted);font-size:.86rem;letter-spacing:.14em;text-transform:uppercase;margin-top:.3rem;}
.pills{display:flex;gap:.5rem;flex-wrap:wrap;justify-content:flex-end;}
.pill{display:inline-flex;align-items:center;gap:.4rem;padding:.28rem .7rem;border-radius:999px;font-size:.74rem;font-weight:700;
  letter-spacing:.06em;border:1px solid var(--line);color:#cfd8e6;background:rgba(255,255,255,.04);}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;background:var(--green);box-shadow:0 0 8px var(--green);}
.dot.warn{background:var(--gold);box-shadow:none;}
.season-progress{height:6px;border-radius:6px;background:rgba(255,255,255,.08);overflow:hidden;margin-top:.55rem;width:220px;}
.season-progress>div{height:100%;background:linear-gradient(90deg,var(--red),#ff6a5c);}

.sec{display:flex;align-items:center;gap:.7rem;margin:1.6rem 0 .6rem;}
.sec::before{content:"";width:4px;height:26px;background:var(--red);border-radius:2px;align-self:center;}
.sec-icon{width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;flex:0 0 auto;
  background:linear-gradient(135deg,rgba(225,6,0,.95),rgba(150,4,0,.95));box-shadow:0 3px 10px rgba(225,6,0,.3);}
.sec-icon svg{width:18px;height:18px;}
.sec h3{margin:0;font-size:1.3rem;font-weight:800;font-style:italic;color:#fff;text-transform:uppercase;letter-spacing:.05em;}
.sec small{color:var(--muted);font-size:.85rem;align-self:flex-end;padding-bottom:.2rem;}

.kpi{background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:.8rem 1rem;position:relative;overflow:hidden;
  height:100%;min-height:112px;display:flex;gap:.7rem;align-items:center;}
.kpi::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--accent,#E10600);}
.kpi img{width:56px;height:56px;border-radius:50%;object-fit:cover;object-position:top center;background:#1b2230;flex:0 0 auto;
  border:2px solid var(--accent,#E10600);}
.kpi-label{font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:700;}
.kpi-value{font-size:1.55rem;font-weight:900;color:#fff;line-height:1.1;margin-top:.1rem;}
.kpi-sub{font-size:.78rem;color:#b8c3d3;margin-top:.15rem;line-height:1.3;}

.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:1rem 1.2rem;}
.legend-row{display:flex;flex-wrap:wrap;gap:.3rem 1rem;font-size:.76rem;color:#c6d1e0;font-weight:700;margin:.1rem 0 .3rem;}
.legend-row i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:.35rem;vertical-align:-1px;}
.note{color:var(--muted);font-size:.8rem;margin-top:-.2rem;}

.rounds{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:.45rem;}
.rtile{background:var(--panel2);border:1px solid var(--line);border-top:3px solid var(--tc,#3a4354);border-radius:10px;padding:.4rem .55rem;}
.rtile .rt-top{display:flex;justify-content:space-between;font-size:.62rem;font-weight:800;letter-spacing:.08em;color:var(--muted);}
.rtile .rt-win{font-size:1.15rem;font-weight:900;color:var(--tc,#fff);line-height:1.15;margin-top:.1rem;}
.rtile .rt-name{font-size:.66rem;color:#b8c3d3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.rtile.upcoming{border-top-style:dashed;opacity:.6;}
.rtile.upcoming .rt-win{color:#8ea0b5;font-size:.8rem;letter-spacing:.08em;}

.race-head{display:grid;grid-template-columns:1.25fr 1fr;gap:1.2rem;align-items:center;padding:1.1rem 1.4rem;border:1px solid var(--line);
  border-left:5px solid var(--tc,#E10600);border-radius:16px;background:linear-gradient(110deg,color-mix(in srgb,var(--tc) 16%,transparent),rgba(18,22,31,.92) 60%);}
.rh-kicker{font-size:.72rem;font-weight:800;letter-spacing:.18em;color:var(--tc,#ff7772);text-transform:uppercase;}
.rh-name{font-size:2rem;font-weight:900;color:#fff;line-height:1.1;margin:.15rem 0 .2rem;}
.rh-meta{color:var(--muted);font-size:.95rem;}
.cc{display:inline-block;padding:.05rem .45rem;border-radius:6px;background:rgba(255,255,255,.08);color:#e8edf5;font-weight:800;font-size:.75rem;
  letter-spacing:.08em;margin-right:.35rem;}
.rh-chips{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.7rem;}
.rh-right{text-align:center;}
.rh-right img.car{width:100%;max-height:150px;object-fit:contain;mix-blend-mode:lighten;}
.rh-winner{display:flex;align-items:center;justify-content:center;gap:.6rem;color:#cfd8e6;font-size:.85rem;}
.rh-winner img{height:30px;max-width:92px;object-fit:contain;filter:drop-shadow(0 0 5px rgba(255,255,255,.28));}
.rh-winner b{color:#fff;}

.podium{position:relative;border-radius:14px;overflow:hidden;background:linear-gradient(180deg,color-mix(in srgb,var(--tc) 22%,transparent),var(--panel2));
  border:1px solid var(--line);border-top:4px solid var(--medal);padding:.8rem .9rem;display:flex;gap:.8rem;align-items:flex-end;}
.podium img{height:118px;width:auto;object-fit:contain;}
.podium .pp{position:absolute;top:.55rem;right:.75rem;font-size:2.2rem;font-weight:900;font-style:italic;color:var(--medal);line-height:1;}
.podium .pn span{display:block;font-size:.8rem;color:#cfd8e6;}
.podium .pn b{display:block;font-size:1.25rem;color:#fff;letter-spacing:.04em;text-transform:uppercase;line-height:1.1;}
.podium .pt{font-size:.78rem;color:var(--tc);font-weight:800;margin-top:.15rem;}
.podium .pm{font-size:.78rem;color:#b8c3d3;margin-top:.35rem;line-height:1.35;}

.stTabs [data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:42px;padding:0 1rem;border-radius:10px 10px 0 0;color:var(--muted);font-weight:700;}
.stTabs [aria-selected="true"]{color:#fff !important;background:rgba(225,6,0,.14);}
.stTabs [data-baseweb="tab-highlight"]{background:var(--red) !important;}
.st-key-hp_view button{font-weight:800;letter-spacing:.03em;}
.champ{background:linear-gradient(135deg,color-mix(in srgb,var(--tc) 18%,transparent),var(--panel) 55%);border:1px solid var(--line);
  border-top:4px solid var(--tc);border-radius:18px;padding:1.1rem 1.3rem;height:100%;min-height:420px;box-sizing:border-box;display:flex;flex-direction:column;gap:.85rem;justify-content:space-between;}
.champ-head{display:flex;gap:1rem;align-items:center;}
.champ-photo{width:118px;height:130px;object-fit:cover;object-position:top center;border-radius:14px;flex:0 0 auto;
  background:color-mix(in srgb,var(--tc) 28%,#111722);}
.champ-logo{width:112px;height:112px;border-radius:14px;background:rgba(255,255,255,.05);display:flex;align-items:center;justify-content:center;flex:0 0 auto;}
.champ-logo img{max-width:78%;max-height:78%;object-fit:contain;}
.champ-id{flex:1;min-width:0;}
.champ-kicker{font-size:.66rem;letter-spacing:.16em;text-transform:uppercase;font-weight:800;color:var(--tc);}
.champ-name{font-size:1.85rem;font-weight:900;color:#fff;line-height:1.05;text-transform:uppercase;letter-spacing:.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.champ-name.long{font-size:1.5rem;}
.champ-name.xlong{font-size:1.25rem;}
.champ-name span{display:block;font-size:.95rem;font-weight:600;text-transform:none;color:#cfd8e6;letter-spacing:0;}
.champ-team{display:flex;align-items:center;gap:.4rem;color:#cfd8e6;font-size:.85rem;font-weight:700;margin-top:.2rem;}
.champ-team .tdot{width:10px;height:10px;border-radius:50%;background:var(--tc);display:inline-block;}
.champ-pts{margin-top:.3rem;color:#cfd8e6;font-size:.9rem;}
.champ-pts b{font-size:1.6rem;color:#fff;font-weight:900;}
.champ-pts em{font-style:normal;color:#9AA8BA;margin-left:.3rem;font-size:.82rem;}
.champ-car{max-width:100%;max-height:62px;object-fit:contain;mix-blend-mode:lighten;margin-top:.35rem;display:block;}
.champ-donut{display:flex;align-items:center;gap:.7rem;flex:0 0 auto;}
.donut .d-big{fill:#fff;font-size:26px;font-weight:900;font-family:'Titillium Web',sans-serif;}
.donut .d-small{fill:#9AA8BA;font-size:11px;letter-spacing:.1em;text-transform:uppercase;font-family:'Titillium Web',sans-serif;}
.d-legend div{display:flex;align-items:center;gap:.4rem;font-size:.74rem;color:#cfd8e6;line-height:1.75;}
.d-legend i{width:9px;height:9px;border-radius:2px;flex:0 0 auto;}
.d-legend b{margin-left:auto;padding-left:.7rem;color:#fff;}
.champ-bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.6rem 1.1rem;}
.cbar-top{display:flex;justify-content:space-between;font-size:.74rem;color:#9AA8BA;font-weight:700;letter-spacing:.04em;}
.cbar-top b{color:#fff;}
.cbar-track{height:8px;border-radius:4px;background:rgba(255,255,255,.07);margin-top:.25rem;overflow:hidden;}
.cbar-track i{display:block;height:100%;border-radius:4px;}
.champ-facts{display:flex;flex-wrap:wrap;gap:.4rem;}
.champ-facts span{font-size:.76rem;color:#cfd8e6;background:rgba(255,255,255,.05);border:1px solid var(--line);border-radius:999px;padding:.2rem .65rem;}
.champ-facts b{color:#fff;}
.champ-sub{font-size:.64rem;letter-spacing:.14em;color:var(--muted);font-weight:800;text-transform:uppercase;margin-bottom:.3rem;}
.champ-form{display:flex;gap:3px;}
.champ-form i{flex:1;height:26px;border-radius:4px;display:flex;align-items:center;justify-content:center;font-style:normal;}
.champ-form i span{font-size:.66rem;font-weight:800;color:#0B0E14;}
.champ-form i.off{background:rgba(255,255,255,.05);}
.champ-cols{display:flex;gap:3px;height:44px;align-items:flex-end;border-bottom:1px solid var(--line);}
.champ-cols i{flex:1;height:100%;display:flex;align-items:flex-end;}
.champ-cols b{display:block;width:100%;border-radius:3px 3px 0 0;}
.champ-cols{position:relative;}
.champ-cols b.dnf{height:4px;background:#F05A67;border-radius:2px;}
.champ-cols .avg{position:absolute;left:0;right:0;border-top:1px dashed rgba(238,242,248,.55);pointer-events:none;}
.champ-cols .avg span{position:absolute;right:0;top:-1.05rem;font-size:.62rem;font-weight:800;color:#EEF2F8;
  background:rgba(11,14,20,.75);padding:0 .3rem;border-radius:4px;}
.cdrvs{display:flex;flex-direction:column;gap:.3rem;}
.cdrv{display:grid;grid-template-columns:10px 2.6rem minmax(0,1fr) 4.4rem 2.6rem 3.6rem 3.8rem;align-items:center;gap:.5rem;font-size:.8rem;
  color:#cfd8e6;background:rgba(255,255,255,.035);border-radius:8px;padding:.32rem .6rem;}
.cdrv i{width:10px;height:10px;border-radius:3px;}
.cdrv>b{color:#fff;}
.cdrv .cn{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.cdrv span b{color:#fff;}
.cdrv .bad{color:#F05A67;}
.blist{display:flex;flex-direction:column;gap:.45rem;margin-top:.4rem;}
.brow{display:flex;align-items:center;gap:.7rem;padding:.45rem .75rem;border-radius:12px;background:var(--panel2);border:1px solid var(--line);
  border-left:4px solid var(--tc);}
.bpos{width:1.4rem;font-size:1.15rem;font-weight:900;color:#fff;text-align:center;flex:0 0 auto;}
.bpic{width:48px;height:48px;border-radius:50%;object-fit:cover;object-position:top center;flex:0 0 auto;
  background:color-mix(in srgb,var(--tc) 30%,#151b26);}
.bpic.logo{display:flex;align-items:center;justify-content:center;}
.bpic.logo img{max-width:68%;max-height:68%;object-fit:contain;}
.bid{flex:1;min-width:0;}
.bid b{display:block;color:#fff;font-size:.95rem;text-transform:uppercase;letter-spacing:.04em;line-height:1.15;}
.bid small{display:block;color:#9AA8BA;font-size:.72rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bbar{height:4px;border-radius:2px;background:rgba(255,255,255,.07);margin-top:.3rem;overflow:hidden;}
.bbar i{display:block;height:100%;background:var(--tc);}
.blogo{width:52px;height:26px;object-fit:contain;flex:0 0 52px;display:block;}
.bpts{text-align:right;width:3.8rem;flex:0 0 3.8rem;}
.bpts b{display:block;font-size:1.15rem;color:#fff;font-weight:900;line-height:1.1;}
.bpts small{font-size:.7rem;color:#9AA8BA;}
[data-testid="stBaseButton-segmented_controlActive"], button[kind="segmented_controlActive"]{
  background:#E10600 !important;border-color:#E10600 !important;color:#fff !important;}
[data-testid="stBaseButton-segmented_controlActive"] *, button[kind="segmented_controlActive"] *{color:#fff !important;}
/* Leader cards: one full-width card per section; two inner columns that collapse based on
   the card's own width (container queries), so opening the sidebar never squeezes them. */
.champ-wrap{container-type:inline-size;}
.champ.champ-wide{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:1rem 2.2rem;
  min-height:0;height:auto;align-items:center;}
.champ-left,.champ-right{display:flex;flex-direction:column;gap:.9rem;min-width:0;container-type:inline-size;}
@container (max-width:1000px){.champ.champ-wide{grid-template-columns:minmax(0,1fr);}}
@container (max-width:520px){.champ-head{flex-wrap:wrap}.champ-donut{width:100%;justify-content:center}}
.card-title{font-size:.68rem;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);font-weight:800;margin-bottom:.55rem;}
.card-title span{letter-spacing:.02em;text-transform:none;font-weight:600;color:#6f7f93;margin-left:.4rem;}
.card{height:100%;box-sizing:border-box;}
.report p{margin:0;font-size:.98rem;line-height:1.65;color:#DCE4EF;}
.report b{color:#fff;}
.pod-row{display:flex;align-items:center;gap:.7rem;padding:.4rem .6rem;border-radius:10px;background:rgba(255,255,255,.035);
  border-left:4px solid var(--medal);margin-bottom:.4rem;}
.pod-row:last-child{margin-bottom:0;}
.pod-pos{font-size:1.15rem;font-weight:900;font-style:italic;color:var(--medal);width:2.1rem;}
.pod-row img{width:44px;height:44px;border-radius:50%;object-fit:cover;object-position:top center;background:color-mix(in srgb,var(--tc) 30%,#151b26);}
.pod-id{flex:1;min-width:0;}
.pod-id b{display:block;color:#fff;text-transform:uppercase;letter-spacing:.04em;}
.pod-id small{color:#9AA8BA;font-size:.74rem;}
.pod-gap{text-align:right;}
.pod-gap b{display:block;color:#fff;font-size:.9rem;}
.pod-gap small{color:#9AA8BA;font-size:.72rem;}
.insight{display:flex;gap:.55rem;align-items:flex-start;background:rgba(255,209,102,.07);border:1px solid rgba(255,209,102,.22);
  border-radius:10px;padding:.5rem .8rem;margin:.2rem 0 .45rem;font-size:.86rem;color:#E8E2D0;line-height:1.45;}
.insight b{color:#fff;}
.howto{font-size:.76rem;color:#8EA0B5;margin-top:-.35rem;line-height:1.4;}
.howto::before{content:"How to read · ";font-weight:800;color:#9AA8BA;}
.moments ul{list-style:none;margin:0;padding:0;max-height:178px;overflow-y:auto;}
.moments li{display:flex;gap:.5rem;font-size:.8rem;color:#cfd8e6;padding:.28rem 0;border-bottom:1px solid rgba(148,163,184,.08);}
.moments li span{width:1.2rem;flex:0 0 auto;text-align:center;}
.cls-scroll{overflow-x:auto;}
.card.cls-card{height:auto;}
table.cls{width:100%;border-collapse:collapse;font-size:.82rem;color:#cfd8e6;}
table.cls th{position:sticky;top:0;background:#141A24;text-align:left;font-size:.64rem;letter-spacing:.12em;text-transform:uppercase;
  color:#8EA0B5;padding:.45rem .5rem;font-weight:800;}
table.cls td{padding:.32rem .5rem;border-bottom:1px solid rgba(148,163,184,.08);}
table.cls td.p{font-weight:900;color:#fff;width:2.4rem;}
table.cls tr.dnf td{opacity:.55;}
table.cls .drv{display:flex;align-items:center;gap:.55rem;border-left:3px solid var(--tc);padding-left:.5rem;}
table.cls .drv img{width:30px;height:30px;border-radius:50%;object-fit:cover;object-position:top center;background:color-mix(in srgb,var(--tc) 30%,#151b26);}
table.cls .drv b{display:block;color:#fff;font-size:.82rem;line-height:1.1;}
table.cls .drv small{color:#8EA0B5;font-size:.7rem;}
table.cls .up{color:#2ECC71;font-weight:800;} table.cls .down{color:#F05A67;font-weight:800;} table.cls .eq{color:#8EA0B5;}
table.cls .purple{color:#C58BFF;font-weight:800;}
table.cls .ptsp{display:inline-block;min-width:1.8rem;text-align:center;padding:.05rem .4rem;border-radius:999px;background:rgba(255,255,255,.08);
  color:#fff;font-weight:800;}
.wx-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:.45rem;}
.wx{display:flex;gap:.5rem;align-items:center;background:rgba(255,255,255,.035);border-radius:10px;padding:.45rem .6rem;}
.wx>span{font-size:1.2rem;}
.wx small{display:block;font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;color:#8EA0B5;font-weight:800;}
.wx b{display:block;color:#fff;font-size:1.05rem;line-height:1.1;}
.wx em{font-style:normal;font-size:.7rem;color:#8EA0B5;}
.rings{display:flex;flex-wrap:wrap;gap:.3rem 1rem;font-size:.78rem;color:#cfd8e6;font-weight:700;margin:.1rem 0 .2rem;}
.rings i{display:inline-block;width:13px;height:13px;border-radius:50%;border:3px solid;box-sizing:border-box;margin-right:.35rem;vertical-align:-2px;}
.rings i.nodata{border-color:#5B6577;background:repeating-linear-gradient(45deg,#3A4354 0 2px,#8EA0B5 2px 3px);}
.rings .u{color:#8EA0B5;font-weight:600;}
.h2h{display:grid;grid-template-columns:1fr auto 1fr;gap:.8rem;align-items:center;margin:.3rem 0 .6rem;}
.h2h-vs{font-size:1.3rem;font-weight:900;font-style:italic;color:#E10600;}
.h2h-card{display:flex;align-items:center;gap:.8rem;flex-wrap:wrap;padding:.6rem .8rem;border-radius:14px;background:var(--panel2);
  border:1px solid var(--line);border-top:3px solid var(--tc);}
.h2h-card img{width:52px;height:52px;border-radius:50%;object-fit:cover;object-position:top center;background:color-mix(in srgb,var(--tc) 30%,#151b26);}
.h2h-card b{display:block;color:#fff;text-transform:uppercase;letter-spacing:.04em;font-size:1.05rem;}
.h2h-card small{color:#9AA8BA;font-size:.74rem;}
.h2h-stats{display:flex;gap:.9rem;margin-left:auto;flex-wrap:wrap;}
.h2h-stats span{display:flex;flex-direction:column;color:#fff;font-weight:800;font-size:.92rem;}
.h2h-stats em{font-style:normal;font-size:.6rem;letter-spacing:.12em;text-transform:uppercase;color:#8EA0B5;font-weight:800;}
.wx-row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem;margin:.65rem 0 .1rem;}
.wx-row .wx{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:.6rem .8rem;}
.wx-row .wx>span{font-size:1.45rem;}
.wx-row .wx b{font-size:1.2rem;}
@media (max-width:900px){.wx-row{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:900px){.race-head{grid-template-columns:1fr}.hero{flex-direction:column;align-items:flex-start}}
.wx-col{display:flex;flex-direction:column;gap:.5rem;height:470px;}
.wx-col .wx{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:.5rem .85rem;min-height:0;flex:1 1 0;}
.wx-col .wx.circ{border-left:3px solid var(--red);}
.wx-col .wx>span{font-size:1.45rem;width:2rem;text-align:center;}
.wx-col .wx>div{flex:1;min-width:0;}
.wx-col .wx b{font-size:1.18rem;}
.wx-col .wx em{font-style:normal;font-size:.7rem;color:#8EA0B5;white-space:nowrap;display:block;}
.wx-spark{margin-left:auto;text-align:right;display:flex;flex-direction:column;align-items:flex-end;gap:.1rem;}
.wx-spark svg{width:96px;height:30px;overflow:visible;}
.cfacts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.45rem;margin-top:.5rem;}
.cfact{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:.4rem .7rem;}
.cfact small{display:block;font-size:.6rem;letter-spacing:.13em;text-transform:uppercase;color:#8EA0B5;font-weight:800;}
.cfact b{color:#fff;font-size:1.02rem;}
@media (max-width:900px){.cfacts{grid-template-columns:repeat(2,minmax(0,1fr));}}
.mc-track.clean{background:linear-gradient(90deg,rgba(46,204,113,.55),rgba(46,204,113,.85));}
.podium-row{display:flex;align-items:flex-end;gap:.9rem;}
.pod-step{position:relative;flex:1 1 0;min-width:0;border-radius:14px 14px 10px 10px;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end;
  background:linear-gradient(180deg,color-mix(in srgb,var(--tc) 26%,transparent),var(--panel2) 78%);
  border:1px solid color-mix(in srgb,var(--tc) 45%,var(--line));border-bottom:4px solid var(--medal);}
.pod-step.empty{visibility:hidden;min-height:150px;}
.pod-logo{position:absolute;top:.75rem;left:.9rem;height:34px;max-width:104px;object-fit:contain;filter:drop-shadow(0 0 6px rgba(255,255,255,.28)) drop-shadow(0 1px 2px rgba(0,0,0,.6));}
.pod-step .pp{position:absolute;top:.5rem;right:.8rem;font-size:2.3rem;font-weight:900;font-style:italic;color:var(--medal);line-height:1;}
.pod-body{display:flex;align-items:flex-end;gap:.6rem;padding:0 .9rem .8rem;}
.pod-face{height:128px;width:auto;object-fit:contain;flex:0 0 auto;}
.pod-step .pn{min-width:0;padding-bottom:.1rem;}
.pod-step .pn span{display:block;font-size:.8rem;color:#cfd8e6;}
.pod-step .pn b{display:block;font-size:1.22rem;color:#fff;letter-spacing:.04em;text-transform:uppercase;line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pod-step .pt{font-size:.78rem;color:var(--tc);font-weight:800;margin-top:.15rem;filter:brightness(1.35);}
.pod-step .pm{font-size:.76rem;color:#b8c3d3;margin-top:.35rem;line-height:1.35;}
.gf-card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:.8rem .9rem;height:560px;
  box-sizing:border-box;display:flex;flex-direction:column;margin-top:.15rem;}
.gf-list{display:grid;grid-auto-flow:column;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:.55rem;row-gap:.28rem;flex:1;min-height:0;}
.gf-row{display:flex;align-items:center;gap:.4rem;background:var(--panel2);border-radius:8px;border-left:3px solid var(--tc);
  padding:0 .45rem;min-height:0;transition:opacity .15s;}
.gf-row.dim{opacity:.28;}
.gf-pos{width:1.35rem;text-align:center;font-weight:900;font-style:italic;color:#fff;font-size:.95rem;}
.gf-row img{width:26px;height:26px;border-radius:50%;object-fit:cover;object-position:top center;background:rgba(255,255,255,.06);flex:0 0 auto;}
.gf-name{display:flex;flex-direction:column;line-height:1.05;min-width:0;}
.gf-name b{color:#fff;font-size:.82rem;letter-spacing:.04em;}
.gf-name small{color:#8EA0B5;font-size:.62rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:5.5rem;}
.gf-move{margin-left:auto;font-size:.74rem;color:#cfd8e6;font-weight:700;white-space:nowrap;}
.gf-move i{font-style:normal;color:#6F7F94;margin:0 .2rem;}
.gf-d{width:2.3rem;text-align:right;font-size:.74rem;font-weight:800;}
.gf-d.up{color:#2ECC71;}.gf-d.down{color:#FF5A66;}.gf-d.eq{color:#6F7F94;}.gf-d.out{color:#FF5A66;font-size:.66rem;}
.mcards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.75rem;margin:.9rem 0 .2rem;}
.mcard{background:var(--panel2);border:1px solid var(--line);border-top:3px solid var(--ac);border-radius:14px;padding:.85rem 1rem;display:flex;flex-direction:column;gap:.45rem;}
.mc-head{display:flex;align-items:center;gap:.55rem;}
.mc-icon{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;color:var(--ac);background:color-mix(in srgb,var(--ac) 18%,transparent);flex:0 0 auto;}
.mc-icon svg{width:19px;height:19px;}
.mc-label{font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;color:#9AA8BA;font-weight:800;}
.mc-value{font-size:1.55rem;font-weight:900;color:#fff;line-height:1.05;}
.mc-sub{font-size:.76rem;color:#9AA8BA;line-height:1.4;}
.mc-sub b{color:#E6ECF5;}
.mc-who{display:flex;align-items:center;gap:.55rem;font-size:.76rem;color:#9AA8BA;line-height:1.35;}
.mc-who img{width:38px;height:38px;border-radius:50%;object-fit:cover;object-position:top center;background:rgba(255,255,255,.06);flex:0 0 auto;}
.mc-who b{display:block;color:#E6ECF5;}
.mc-move{display:flex;align-items:center;gap:.5rem;font-weight:800;color:#cfd8e6;}
.mc-move span{background:rgba(255,255,255,.06);border-radius:7px;padding:.12rem .45rem;font-size:.85rem;}
.mc-move span.to{background:color-mix(in srgb,var(--ac) 22%,transparent);color:#fff;}
.mc-move i{flex:1;height:2px;background:linear-gradient(90deg,rgba(255,255,255,.15),var(--ac));position:relative;}
.mc-move i:after{content:"";position:absolute;right:-1px;top:-4px;border-left:7px solid var(--ac);border-top:5px solid transparent;border-bottom:5px solid transparent;}
.mc-chips{display:flex;flex-wrap:wrap;gap:.3rem;}
.mc-chip{font-size:.72rem;font-weight:800;color:#fff;padding:.12rem .45rem;border-radius:6px;background:rgba(255,255,255,.05);border-left:3px solid var(--tc);cursor:help;}
.mc-track{position:relative;height:10px;border-radius:5px;background:rgba(255,255,255,.07);overflow:hidden;}
.mc-track i{position:absolute;top:0;bottom:0;border-radius:3px;}
.mc-track-scale{display:flex;justify-content:space-between;font-size:.62rem;color:#6F7F94;margin-top:-.2rem;}
.mc-key{display:inline-flex;align-items:center;gap:.25rem;margin-left:.4rem;}
.mc-key i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-left:.25rem;}
@media (max-width:1100px){.mcards{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:700px){.podium-row{flex-direction:column;align-items:stretch}.pod-step{min-height:0!important}.mcards{grid-template-columns:1fr;}}
</style>
""", unsafe_allow_html=True)


# ======================================================================
# 2. SMALL HELPERS
# ======================================================================
def esc(value):
    return html.escape(str(value), quote=True)


_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{}</svg>'
SECTION_ICONS = {
    "pin": '<path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.4"/>',
    "trophy": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M8.5 20h7M10 17h4"/>',
    "bolt": '<path d="M13 3L5 13.5h6L10 21l8-10.5h-6z"/>',
    "trend": '<path d="M3 17l5-5 4 3 8-8"/><path d="M3 21h18"/>',
    "tyre": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3.2"/><path d="M12 3v5.8M12 15.2V21M3 12h5.8M15.2 12H21"/>',
    "flag": '<path d="M5 21V4"/><path d="M5 4h13v9H5"/><path d="M9.3 4v9M13.6 4v9M5 8.5h13"/>',
    "battle": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "calendar": '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "grid": '<rect x="3.5" y="4" width="17" height="16" rx="2"/><path d="M3.5 9.5h17M3.5 15h17M9.5 4v16"/>',
    "medal": '<circle cx="12" cy="15" r="5"/><path d="M8.6 11.3 6 3h4l2 5 2-5h4l-2.6 8.3"/><path d="M12 13v4"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-4.5"/>',
}
SECTION_ICON_FOR = {"Circuit & conditions": "pin", "Podium": "trophy", "Key moments": "bolt", "Race story": "trend",
                    "Tyre strategy": "tyre", "Classification": "flag", "Championship battle": "battle",
                    "Season calendar": "calendar", "Season results matrix": "grid"}


def section(title, subtitle="", icon=None):
    key = icon or SECTION_ICON_FOR.get(title)
    badge = f'<span class="sec-icon">{_SVG.format(SECTION_ICONS[key])}</span>' if key in SECTION_ICONS else ""
    st.markdown(f'<div class="sec">{badge}<h3>{esc(title)}</h3><small>{esc(subtitle)}</small></div>', unsafe_allow_html=True)


def kpi(label, value, sub="", accent="#E10600", img=""):
    pic = f'<img src="{esc(img)}" alt="">' if img else ""
    st.markdown(f'<div class="kpi" style="--accent:{accent}">{pic}<div><div class="kpi-label">{esc(label)}</div>'
                f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div></div>', unsafe_allow_html=True)


def style_fig(fig, height, title=None, legend=True):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Titillium Web, sans-serif", color="#C9D3E1", size=12),
        margin=dict(l=8, r=8, t=46 if title else 12, b=8), showlegend=legend,
        hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(family="Titillium Web, sans-serif", color="#EEF2F8")),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0, y=0.98, font=dict(size=14, color="#EEF2F8")))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.09)", zeroline=False, linecolor="rgba(148,163,184,.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.09)", zeroline=False, linecolor="rgba(148,163,184,.25)")
    return fig


def show(fig, key=None, **kwargs):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, **kwargs)


def hex_rgba(hex_color, alpha):
    c = str(hex_color).lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def spread_labels(values, min_gap):
    """Nudge end-of-line label positions apart so close finishers stay readable (returns same order)."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    out = list(values)
    for a, b in zip(order, order[1:]):
        if out[a] - out[b] < min_gap:
            out[b] = out[a] - min_gap
    return out


def short_gp(name):
    return str(name).replace(" Grand Prix", " GP")


def fmt_laptime(seconds):
    if seconds is None or pd.isna(seconds):
        return "—"
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:06.3f}" if m else f"{s:.3f}"


def fmt_date(value):
    try:
        return datetime.strptime(str(value), "%Y-%m-%d").strftime("%a %d %b %Y")
    except ValueError:
        return str(value)


def _int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ======================================================================
# 3. SEASON DATA MODEL
# ======================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def build_season(season):
    """Flatten the season's race results into tidy tables (cached per season)."""
    races = sorted(fetch_api_results(season) or [], key=lambda r: _int(r.get("round"), 0))
    cal_rows, rows = [], []
    for race in races:
        rnd = _int(race.get("round"))
        if rnd is None:
            continue
        circ = race.get("Circuit", {})
        loc = circ.get("Location", {})
        cal_rows.append({
            "round": rnd, "race": race.get("raceName", f"Round {rnd}"), "circuit": circ.get("circuitName", ""),
            "locality": loc.get("locality", ""), "country": loc.get("country", ""), "cc": country_code(loc.get("country", "")),
            "lat": _float(loc.get("lat"), np.nan), "lon": _float(loc.get("long"), np.nan), "date": race.get("date", ""),
        })
        for res in race.get("Results", []) or []:
            drv, con = res.get("Driver", {}), res.get("Constructor", {})
            fl = res.get("FastestLap") or {}
            rows.append({
                "round": rnd, "race": race.get("raceName", ""), "driver_id": drv.get("driverId") or drv.get("code"),
                "code": (drv.get("code") or drv.get("familyName", "???")[:3]).upper(),
                "given": drv.get("givenName", ""), "family": drv.get("familyName", ""), "number": res.get("number", ""),
                "team": con.get("name", ""), "grid": _int(res.get("grid"), 0), "position": _int(res.get("position")),
                "classified": str(res.get("positionText", "")).isdigit(), "position_text": res.get("positionText", ""),
                "points": _float(res.get("points")), "status": res.get("status", ""), "laps": _int(res.get("laps"), 0),
                "time_ms": _int((res.get("Time") or {}).get("millis")), "time_text": (res.get("Time") or {}).get("time", ""),
                "fl_rank": _int(fl.get("rank")), "fl_lap": _int(fl.get("lap")), "fl_time": (fl.get("Time") or {}).get("time", ""),
            })
    cal = pd.DataFrame(cal_rows)
    res = pd.DataFrame(rows)
    if res.empty:
        return {"cal": cal, "res": res, "points": pd.DataFrame(), "team_points": pd.DataFrame(), "drivers": pd.DataFrame()}

    # sprint points by (round, family name) and (round, team)
    sprints = pd.DataFrame(load_sprint_points(season) or [], columns=["round", "team", "driver", "points"])
    sprint_by_driver = sprints.groupby(["round", "driver"])["points"].sum() if not sprints.empty else pd.Series(dtype=float)
    res["sprint_points"] = [float(sprint_by_driver.get((r, f), 0.0)) for r, f in zip(res["round"], res["family"])]
    res["round_points"] = res["points"] + res["sprint_points"]

    rounds = sorted(cal["round"])
    pts = res.pivot_table(index="round", columns="driver_id", values="round_points", aggfunc="sum").reindex(rounds).fillna(0).cumsum()
    team_pts = res.pivot_table(index="round", columns="team", values="round_points", aggfunc="sum").reindex(rounds).fillna(0).cumsum()

    # one row per driver: latest team, totals, colour, line style (teammate #2 is dashed)
    last = res.sort_values("round").groupby("driver_id").tail(1).set_index("driver_id")
    drivers = pd.DataFrame({
        "code": last["code"], "given": last["given"], "family": last["family"], "team": last["team"],
        "points": pts.iloc[-1].reindex(last.index).fillna(0),
        "wins": res[res["position"] == 1].groupby("driver_id").size().reindex(last.index).fillna(0).astype(int),
        "podiums": res[res["position"].le(3) & res["classified"]].groupby("driver_id").size().reindex(last.index).fillna(0).astype(int),
    })
    drivers["colour"] = [team_colour_for(t, season=season) for t in drivers["team"]]
    drivers = drivers.sort_values("points", ascending=False)
    drivers["rank"] = range(1, len(drivers) + 1)
    drivers["dash"] = "solid"
    for _, grp in drivers.groupby("team"):
        for idx in grp.index[1:]:
            drivers.loc[idx, "dash"] = "dot"
    return {"cal": cal, "res": res, "points": pts, "team_points": team_pts, "drivers": drivers}


@st.cache_data(ttl=3600, show_spinner=False)
def pole_by_round(season):
    poles = {}
    for race in load_qualifying_results(season) or []:
        rnd = _int(race.get("round"))
        q = sorted(race.get("QualifyingResults", []) or [], key=lambda x: _int(x.get("position"), 99))
        if rnd is not None and q:
            poles[rnd] = (q[0].get("Driver", {}).get("driverId"), q[0].get("Driver", {}).get("code"))
    return poles


@st.cache_data(ttl=3600, show_spinner=False)
def season_laps(season):
    return load_race_laps(season)


def lap_event_for(race_name, lap_events):
    """Match a results race name to the lap warehouse event name ('Bahrain Grand Prix in Malaysia' ~ 'Bahrain Grand Prix')."""
    if race_name in lap_events:
        return race_name
    for ev in lap_events:
        if ev and (ev in race_name or race_name in ev):
            return ev
    return None


def upcoming_races(season, done_dates):
    """Remaining calendar entries (from the OpenF1 sessions snapshot)."""
    import json
    path = PROJECT_ROOT / "for1sight_warehouse" / "tyre_stints" / f"sessions_{int(season)}.json"
    try:
        sessions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    last_done = max(done_dates) if done_dates else ""
    out = []
    for s in sessions:
        if s.get("session_name") != "Race" or s.get("is_cancelled"):
            continue
        day = str(s.get("date_start", ""))[:10]
        if day > last_done:
            out.append({"date": day, "location": s.get("location", ""), "cc": s.get("country_code", "")})
    return sorted(out, key=lambda x: x["date"])


# ======================================================================
# 4. SEASON OVERVIEW CHARTS
# ======================================================================
OUTCOMES = [("Wins", "#F5C542"), ("Other podiums", "#20C997"), ("Points finishes", "#4F8FC9"), ("No points", "#5A6475"), ("DNF / DSQ", "#F05A67")]


def svg_donut(segments, centre_big, centre_small, size=148, width=20):
    """Donut chart as inline SVG; each arc carries a hover tooltip. segments = [(label, value, colour)]."""
    import math
    total = sum(v for _, v, _ in segments) or 1
    r = (size - width) / 2
    circ = 2 * math.pi * r
    mid = size / 2
    shown = [s for s in segments if s[1] > 0]
    gap = 2.5 if len(shown) > 1 else 0
    arcs, offset = [], 0.0
    for label, value, colour in shown:
        length = value / total * circ
        arcs.append(
            f'<circle r="{r:.1f}" cx="{mid}" cy="{mid}" fill="none" stroke="{colour}" stroke-width="{width}" '
            f'stroke-dasharray="{max(length - gap, 0.1):.2f} {circ:.2f}" stroke-dashoffset="{-offset:.2f}" '
            f'transform="rotate(-90 {mid} {mid})"><title>{esc(label)}: {value:g} ({value / total:.0%})</title></circle>')
        offset += length
    return (f'<svg class="donut" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img">'
            f'<circle r="{r:.1f}" cx="{mid}" cy="{mid}" fill="none" stroke="rgba(255,255,255,.06)" stroke-width="{width}"/>'
            f'{"".join(arcs)}<text x="{mid}" y="{mid - 2}" text-anchor="middle" class="d-big">{esc(centre_big)}</text>'
            f'<text x="{mid}" y="{mid + 16}" text-anchor="middle" class="d-small">{esc(centre_small)}</text></svg>')


def donut_legend(segments, total_label=None):
    rows = "".join(f'<div><i style="background:{c}"></i><span>{esc(label)}</span><b>{v:g}</b></div>' for label, v, c in segments)
    return f'<div class="d-legend">{rows}</div>'


def stat_bar(label, value_text, fraction, colour):
    pct = max(0.0, min(1.0, fraction)) * 100
    return (f'<div class="cbar"><div class="cbar-top"><span>{esc(label)}</span><b>{value_text}</b></div>'
            f'<div class="cbar-track"><i style="width:{pct:.1f}%;background:{colour}"></i></div></div>')


def race_outcome(row):
    if not row["classified"]:
        return "DNF / DSQ"
    if row["position"] == 1:
        return "Wins"
    if row["position"] <= 3:
        return "Other podiums"
    if row["points"] > 0:
        return "Points finishes"
    return "No points"


def name_size_class(name):
    n = len(str(name))
    return "xlong" if n > 11 else ("long" if n > 8 else "")


def form_strip(mine, cal):
    """One cell per round: finishing position coloured by outcome (blank = did not take part)."""
    colours = dict(OUTCOMES)
    by_round = {int(r["round"]): r for _, r in mine.iterrows()}
    cells = []
    for _, race in cal.iterrows():
        r = by_round.get(int(race["round"]))
        if r is None:
            cells.append(f'<i class="off" title="R{race["round"]} {esc(short_gp(race["race"]))} · did not take part"></i>')
            continue
        kind = race_outcome(r)
        label = str(int(r["position"])) if r["classified"] else {"D": "DSQ", "W": "DNS"}.get(str(r["position_text"]), "DNF")
        tip = f"R{race['round']} {short_gp(race['race'])} · {('P' + label) if label.isdigit() else label} · {r['round_points']:g} pts"
        cells.append(f'<i style="background:{colours[kind]}" title="{esc(tip)}"><span>{label}</span></i>')
    return f'<div class="champ-sub">Season form</div><div class="champ-form">{"".join(cells)}</div>'


def points_strip(rows, cal, colour):
    """Mini column chart of points in each round, with an average line; a red tick marks a pointless retirement."""
    per_round = rows.groupby("round")["round_points"].sum()
    dnf_rounds = set(rows[~rows["classified"]]["round"])
    peak = max(per_round.max(), 1) if not per_round.empty else 1
    avg = per_round.sum() / max(len(cal), 1)
    cols = []
    for _, race in cal.iterrows():
        rnd = race["round"]
        v = float(per_round.get(rnd, 0))
        retired = rnd in dnf_rounds
        tip = f"R{rnd} {short_gp(race['race'])} · {v:g} pts" + (" · retirement" if retired else "")
        if v == 0 and retired:
            bar = '<b class="dnf"></b>'
        else:
            bar = f'<b style="height:{max(v / peak * 100, 3 if v else 0):.0f}%;background:{colour}"></b>'
        cols.append(f'<i title="{esc(tip)}">{bar}</i>')
    avg_line = (f'<div class="avg" style="bottom:{avg / peak * 100:.1f}%"><span>avg {avg:.1f}</span></div>' if avg > 0 else "")
    return (f'<div class="champ-sub">Points per round</div>'
            f'<div class="champ-cols">{"".join(cols)}{avg_line}</div>')


def champion_cards(season, data, complete, laps):
    res, drivers, cal = data["res"], data["drivers"], data["cal"]
    rounds_done = len(cal)
    scheduled = load_scheduled_race_count(season)
    stage = "" if complete else f" · after R{rounds_done}{' of ' + str(scheduled) if scheduled else ''}"
    stage_text = f"{season}{stage}"

    # ---------------- drivers' champion / leader ----------------
    did = drivers.index[0]
    d = drivers.loc[did]
    colour = d["colour"]
    mine = res[res["driver_id"] == did]
    starts = len(mine)
    counts = mine.apply(race_outcome, axis=1).value_counts()
    segs = [(label, int(counts.get(label, 0)), c) for label, c in OUTCOMES]
    second = drivers.iloc[1] if len(drivers) > 1 else None
    margin = f"+{d['points'] - second['points']:g} over {esc(second['code'])}" if second is not None else ""
    poles = sum(1 for v in pole_by_round(season).values() if v[0] == did)
    fastest = int((mine["fl_rank"] == 1).sum())
    leader_by_round = data["points"].idxmax(axis=1)
    led_rounds = int((leader_by_round == did).sum())
    podiums = int(counts.get("Wins", 0) + counts.get("Other podiums", 0))
    bars = [stat_bar("Win rate", f"{counts.get('Wins', 0)} / {starts}", counts.get("Wins", 0) / max(starts, 1), colour),
            stat_bar("Podium rate", f"{podiums} / {starts}", podiums / max(starts, 1), lighten_hex(colour, 0.35))]
    if not laps.empty:
        lead_laps = laps[laps["pos"] == 1]
        mine_led = int((lead_laps["driver"] == d["code"]).sum())
        bars.append(stat_bar("Laps led", f"{mine_led:,} / {len(lead_laps):,}", mine_led / max(len(lead_laps), 1), "#FFD166"))
    facts = [f"<b>{poles}×</b> fastest in qualifying", f"<b>{fastest}</b> fastest laps", f"Led the table <b>{led_rounds}/{rounds_done}</b> rounds",
             f"<b>{d['points'] / max(rounds_done, 1):.1f}</b> pts per round"]
    section("Drivers' champion" if complete else "Championship leader",
            f"{stage_text} · race record, season form and points per round", icon="medal")
    st.markdown(f"""<div class="champ-wrap"><div class="champ champ-wide" style="--tc:{colour}">
      <div class="champ-left">
        <div class="champ-head">
          <img class="champ-photo" src="{esc(driver_headshot_uri(d['given'], d['family'], season, 320))}" alt="">
          <div class="champ-id">
            <div class="champ-name {name_size_class(d['family'])}"><span>{esc(d['given'])}</span>{esc(d['family'])}</div>
            <div class="champ-team"><i class="tdot"></i>{esc(team_short_name(d['team']))}</div>
            <div class="champ-pts"><b>{d['points']:g}</b> pts <em>{margin}</em></div></div>
          <div class="champ-donut">{svg_donut(segs, str(starts), "races")}{donut_legend(segs)}</div>
        </div>
        <div class="champ-bars">{''.join(bars)}</div>
        <div class="champ-facts">{''.join(f'<span>{f}</span>' for f in facts)}</div>
      </div>
      <div class="champ-right">
        <div>{form_strip(mine, cal)}</div>
        <div>{points_strip(mine, cal, colour)}</div>
      </div>
    </div></div>""".replace("\n", " "), unsafe_allow_html=True)

    # ---------------- constructors' champion / leader ----------------
    tp = data["team_points"].iloc[-1].sort_values(ascending=False)
    team = tp.index[0]
    tcol = team_colour_for(team, season=season)
    tmargin = f"+{tp.iloc[0] - tp.iloc[1]:g} over {esc(team_short_name(tp.index[1]))}" if len(tp) > 1 else ""
    trows = res[res["team"] == team]
    per_driver = (trows.groupby(["driver_id", "code", "given", "family"])
                  .agg(points=("round_points", "sum"), wins=("position", lambda s: int((s == 1).sum())),
                       podiums=("position", lambda s: int(s.le(3).sum())), dnf=("classified", lambda s: int((~s).sum())),
                       starts=("round", "size"))
                  .reset_index().sort_values("points", ascending=False))
    # podiums must be classified finishes
    per_driver["podiums"] = [int(((trows["driver_id"] == i) & trows["classified"] & trows["position"].le(3)).sum()) for i in per_driver["driver_id"]]
    tints = [tcol, lighten_hex(tcol, 0.5)]
    seg_t, rows_html = [], []
    for i, (_, r) in enumerate(per_driver.iterrows()):
        c = tints[i] if i < 2 else "#5B6577"
        if r["points"] > 0 or i < 2:
            seg_t.append((r["code"], float(r["points"]), c))
        rows_html.append(
            f'<div class="cdrv"><i style="background:{c}"></i><b>{esc(r["code"])}</b><span class="cn">{esc(r["given"])} {esc(r["family"])}'
            f'{" · stand-in" if i >= 2 else ""}</span><span><b>{r["points"]:g}</b> pts</span><span>{r["wins"]} W</span>'
            f'<span>{r["podiums"]} Pod</span><span class="{"bad" if r["dnf"] else ""}">{r["dnf"]} DNF</span></div>')
    by_round = trows.groupby("round")
    both_points = sum(1 for _, g in by_round if (g["classified"] & (g["points"] > 0)).sum() >= 2)
    one_two = sum(1 for _, g in by_round if set(g[g["classified"]]["position"]) >= {1, 2})
    double_dnf = sum(1 for _, g in by_round if (~g["classified"]).sum() >= 2)
    team_wins = int((trows["position"] == 1).sum())
    tbars = [stat_bar("Both cars in the points", f"{both_points} / {rounds_done}", both_points / max(rounds_done, 1), tcol),
             stat_bar("Races won", f"{team_wins} / {rounds_done}", team_wins / max(rounds_done, 1), lighten_hex(tcol, 0.35))]
    tfacts = [f"<b>{one_two}</b> one-two finishes", f"<b>{double_dnf}</b> double DNFs",
              f"<b>{tp.iloc[0] / max(rounds_done, 1):.1f}</b> pts per round"]
    tlogo = image_uri(team_logo_file(team), 200)
    car_path = find_car_image(team, season)
    car = image_uri(car_path, 700, as_jpeg=str(car_path).lower().endswith((".jpg", ".jpeg"))) if car_path else ""
    section("Constructors' champion" if complete else "Constructors' leader",
            f"{stage_text} · team points, driver split and points per round", icon="shield")
    st.markdown(f"""<div class="champ-wrap"><div class="champ champ-wide" style="--tc:{tcol}">
      <div class="champ-left">
        <div class="champ-head">
          <div class="champ-logo">{f'<img src="{esc(tlogo)}" alt="">' if tlogo else ''}</div>
          <div class="champ-id">
            <div class="champ-name {name_size_class(team_short_name(team))}">{esc(team_short_name(team))}</div>
            <div class="champ-pts"><b>{tp.iloc[0]:g}</b> pts <em>{tmargin}</em></div>
            {f'<img class="champ-car" src="{esc(car)}" alt="">' if car else ''}</div>
          <div class="champ-donut">{svg_donut(seg_t, f"{tp.iloc[0]:g}", "points")}{donut_legend(seg_t)}</div>
        </div>
        <div class="cdrvs">{''.join(rows_html)}</div>
      </div>
      <div class="champ-right">
        <div>{points_strip(trows, cal, tcol)}</div>
        <div class="champ-bars">{''.join(tbars)}</div>
        <div class="champ-facts">{''.join(f'<span>{f}</span>' for f in tfacts)}</div>
      </div>
    </div></div>""".replace("\n", " "), unsafe_allow_html=True)


def winners_by_round(data, season):
    res = data["res"]
    win = res[res["position"] == 1].set_index("round")
    return {rnd: (row["code"], row["given"], row["family"], row["team"], team_colour_for(row["team"], season=season))
            for rnd, row in win.iterrows()}


def calendar_map(season, data, wins, view_key):
    cal = data["cal"].dropna(subset=["lat", "lon"])
    if cal.empty:
        st.info("No circuit locations available for this season.")
        return
    colours = [wins.get(r, ("", "", "", "", "#8ea0b5"))[4] for r in cal["round"]]
    hover = [f"<b>R{r} · {esc(n)}</b><br>{esc(c)}, {esc(loc)}<br>{fmt_date(d)}<br>Winner: <b>{esc(wins[r][1] + ' ' + wins[r][2]) if r in wins else '—'}</b>"
             f"{' (' + esc(team_short_name(wins[r][3])) + ')' if r in wins else ''}"
             for r, n, c, loc, d in zip(cal["round"], cal["race"], cal["circuit"], cal["locality"], cal["date"])]
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(lon=cal["lon"], lat=cal["lat"], mode="lines", hoverinfo="skip",
                                line=dict(width=1, color="rgba(225,6,0,.35)"), showlegend=False))
    fig.add_trace(go.Scattergeo(
        lon=cal["lon"], lat=cal["lat"], mode="markers+text", text=[str(r) for r in cal["round"]],
        textposition="top center", textfont=dict(size=10, color="#C9D3E1"),
        marker=dict(size=13, color=colours, line=dict(width=2, color=SURFACE)),
        customdata=cal["round"], hovertext=hover, hoverinfo="text", showlegend=False))
    fig.update_geos(projection_type="natural earth", showland=True, landcolor="#1A2130", showocean=True, oceancolor="#0B0E14",
                    showcountries=True, countrycolor="rgba(148,163,184,.18)", coastlinecolor="rgba(148,163,184,.25)",
                    showframe=False, bgcolor="rgba(0,0,0,0)", lataxis_range=[-50, 72])
    style_fig(fig, 430, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))

    def _open_race():
        event = st.session_state.get("hp_map")
        points = (event or {}).get("selection", {}).get("points", []) if hasattr(event, "get") else []
        for p in points:
            rnd = p.get("customdata")
            if isinstance(rnd, (list, tuple)):
                rnd = rnd[0]
            if rnd is None and p.get("curve_number") == 1:
                rnd = int(cal["round"].iloc[p.get("point_index", p.get("point_number", 0))])
            if rnd is not None:
                st.session_state.hp_round = int(rnd)
                st.session_state[view_key] = RACE_VIEW
                return

    try:
        show(fig, key="hp_map", on_select=_open_race, selection_mode="points")
    except TypeError:  # older Streamlit without chart selections
        show(fig, key="hp_map")
    st.markdown('<div class="note">Dots are coloured by the winning team. Click a circuit to open that race in the Race explorer.</div>',
                unsafe_allow_html=True)


def round_strip(season, data, wins):
    tiles = []
    for _, r in data["cal"].iterrows():
        w = wins.get(r["round"])
        tc = w[4] if w else "#3a4354"
        tip = f"R{r['round']} · {r['race']} · {fmt_date(r['date'])}" + (f" · Winner {w[1]} {w[2]} ({team_short_name(w[3])})" if w else "")
        tiles.append(f'<div class="rtile" style="--tc:{tc}" title="{esc(tip)}"><div class="rt-top"><span>R{r["round"]}</span>'
                     f'<span>{esc(r["cc"])}</span></div><div class="rt-win">{esc(w[0]) if w else "—"}</div>'
                     f'<div class="rt-name">{esc(short_gp(r["race"]))}</div></div>')
    n = len(tiles)
    for i, u in enumerate(upcoming_races(season, list(data["cal"]["date"]))):
        tiles.append(f'<div class="rtile upcoming" title="{esc(u["location"])} · {esc(u["date"])}"><div class="rt-top"><span>R{n + i + 1}</span>'
                     f'<span>{esc(u["cc"])}</span></div><div class="rt-win">UPCOMING</div>'
                     f'<div class="rt-name">{esc(u["location"])} · {esc(u["date"][5:])}</div></div>')
    st.markdown(f'<div class="rounds">{"".join(tiles)}</div>', unsafe_allow_html=True)



def results_matrix(season, data):
    res, drivers, cal = data["res"], data["drivers"], data["cal"].set_index("round")
    rounds = list(cal.index)
    order = list(drivers.index)
    cat = {"win": 1, "podium": 2, "points": 3, "nopts": 4, "dnf": 5}
    z = np.full((len(order), len(rounds)), np.nan)
    text = [["" for _ in rounds] for _ in order]
    hover = [["Did not take part" for _ in rounds] for _ in order]
    row_of = {d: i for i, d in enumerate(order)}
    col_of = {r: j for j, r in enumerate(rounds)}
    for _, r in res.iterrows():
        i, j = row_of.get(r["driver_id"]), col_of.get(r["round"])
        if i is None or j is None:
            continue
        if not r["classified"]:
            kind, label = "dnf", {"D": "DSQ", "W": "DNS"}.get(str(r["position_text"]), "DNF")
        elif r["position"] == 1:
            kind, label = "win", "1"
        elif r["position"] <= 3:
            kind, label = "podium", str(r["position"])
        elif r["points"] > 0:
            kind, label = "points", str(r["position"])
        else:
            kind, label = "nopts", str(r["position"])
        z[i, j] = cat[kind]
        text[i][j] = label
        hover[i][j] = (f"<b>{esc(r['code'])}</b> · R{r['round']} {esc(short_gp(r['race']))}<br>"
                       f"{'P' + label if label.isdigit() else label} from grid {r['grid'] or 'pit lane'} · {r['round_points']:g} pts<br>{esc(r['status'])}")
    colours = [RESULT_COLOURS[k] for k in ("win", "podium", "points", "nopts", "dnf")]
    scale = []
    for k, c in enumerate(colours):
        scale += [[k / 5, c], [(k + 1) / 5, c]]
    fig = go.Figure(go.Heatmap(
        z=z, x=rounds, y=[drivers.loc[d, "code"] for d in order], text=text, texttemplate="%{text}",
        textfont=dict(size=10, color="#0B0E14"), customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        colorscale=scale, zmin=0.5, zmax=5.5, showscale=False, xgap=2, ygap=2))
    fig.update_traces(textfont_color="#0B0E14")
    style_fig(fig, max(380, 22 * len(order) + 70), legend=False)
    fig.update_xaxes(side="top", tickfont=dict(size=10), showgrid=False, tickmode="array",
                     tickvals=rounds, ticktext=[cal.loc[r, "cc"] for r in rounds])
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11), showgrid=False)
    legend = "".join(f'<span><i style="background:{RESULT_COLOURS[k]}"></i>{lab}</span>'
                     for k, lab in (("win", "Win"), ("podium", "Podium"), ("points", "Points"), ("nopts", "No points"), ("dnf", "DNF / DSQ")))
    st.markdown(f'<div class="legend-row">{legend}</div>', unsafe_allow_html=True)
    show(fig, key="hp_matrix")
    st.markdown('<div class="note">Rows are ordered by championship position; columns are rounds in calendar order (country code). '
                'Numbers are finishing positions. Hover a cell for grid slot, points and status.</div>', unsafe_allow_html=True)


def _round_names(data):
    cal = data["cal"].set_index("round")
    return [short_gp(cal.loc[r, "race"]) for r in data["points"].index]


def battle_list_drivers(season, data, n=6):
    drv = data["drivers"].head(n)
    lead = drv["points"].iloc[0] or 1
    rows = []
    for pos, (did, d) in enumerate(drv.iterrows(), start=1):
        logo = image_uri(team_logo_file(d["team"]), 80)
        gap = "Leader" if pos == 1 else f"−{drv['points'].iloc[0] - d['points']:g}"
        rows.append(
            f'<div class="brow" style="--tc:{d["colour"]}"><span class="bpos">{pos}</span>'
            f'<img class="bpic" src="{esc(driver_headshot_uri(d["given"], d["family"], season, 120))}" alt="">'
            f'<div class="bid"><b>{esc(d["family"])}</b><small>{esc(team_short_name(d["team"]))} · {int(d["wins"])} win{"s" if d["wins"] != 1 else ""}</small>'
            f'<div class="bbar"><i style="width:{d["points"] / lead * 100:.1f}%"></i></div></div>'
            f'{f"<img class=blogo src={chr(34)}{esc(logo)}{chr(34)} alt={chr(34)}{chr(34)}>" if logo else "<span class=blogo></span>"}'
            f'<div class="bpts"><b>{d["points"]:g}</b><small>{gap}</small></div></div>')
    st.markdown(f'<div class="blist">{"".join(rows)}</div>', unsafe_allow_html=True)


def battle_list_constructors(season, data, n=5):
    tp = data["team_points"].iloc[-1].sort_values(ascending=False).head(n)
    res = data["res"]
    lead = tp.iloc[0] or 1
    rows = []
    for pos, (team, pts) in enumerate(tp.items(), start=1):
        colour = team_colour_for(team, season=season)
        logo = image_uri(team_logo_file(team), 120)
        pair = (res[res["team"] == team].groupby("code")["round_points"].sum().sort_values(ascending=False).head(2))
        gap = "Leader" if pos == 1 else f"−{tp.iloc[0] - pts:g}"
        rows.append(
            f'<div class="brow" style="--tc:{colour}"><span class="bpos">{pos}</span>'
            f'<div class="bpic logo">{f"<img src={chr(34)}{esc(logo)}{chr(34)} alt={chr(34)}{chr(34)}>" if logo else ""}</div>'
            f'<div class="bid"><b>{esc(team_short_name(team))}</b><small>{" · ".join(f"{esc(c)} {p:g}" for c, p in pair.items())}</small>'
            f'<div class="bbar"><i style="width:{pts / lead * 100:.1f}%"></i></div></div>'
            f'<div class="bpts"><b>{pts:g}</b><small>{gap}</small></div></div>')
    st.markdown(f'<div class="blist">{"".join(rows)}</div>', unsafe_allow_html=True)


def _end_images(fig, rounds, ys, images, labels, span):
    """Place a small headshot / logo plus a label at the end of each line (labels pre-spread)."""
    x_img = rounds[-1] + 0.25
    for y, img, label in zip(ys, images, labels):
        if img:
            fig.add_layout_image(dict(source=img, xref="x", yref="y", x=x_img, y=y, sizex=1.1, sizey=span * 0.085,
                                      xanchor="left", yanchor="middle", sizing="contain", layer="above"))
        fig.add_annotation(x=x_img + (1.25 if img else 0), y=y, text=label, xanchor="left", showarrow=False,
                           font=dict(size=11, color="#EEF2F8"))


def _round_axis(fig, rounds, extra=3.6):
    fig.update_xaxes(title="Round", tickmode="array", tickvals=rounds, ticktext=[str(r) for r in rounds],
                     range=[rounds[0] - 0.4, rounds[-1] + extra], showgrid=False)


def drivers_points_chart(season, data, n=6):
    rounds, names = list(data["points"].index), _round_names(data)
    drv = data["drivers"].head(n)
    fig = go.Figure()
    for did, d in drv.iterrows():
        fig.add_trace(go.Scatter(x=rounds, y=data["points"][did], mode="lines", name=d["code"],
                                 line=dict(color=d["colour"], width=3 if d["rank"] == 1 else 2.4, dash=d["dash"]),
                                 customdata=names, hovertemplate="%{customdata}<br>%{y:g} pts<extra>" + esc(d["code"]) + "</extra>"))
    finals = [data["points"][did].iloc[-1] for did in drv.index]
    span = max(max(finals), 1)
    ys = spread_labels(finals, span * 0.065)
    _end_images(fig, rounds, ys, [driver_headshot_uri(d["given"], d["family"], season, 90) for _, d in drv.iterrows()],
                [f"{d['code']} {f:g}" for (_, d), f in zip(drv.iterrows(), finals)], span)
    style_fig(fig, 470, legend=False)
    fig.update_yaxes(title="Points", rangemode="tozero")
    _round_axis(fig, rounds)
    show(fig, key="hp_battle_drivers")


def constructors_chart(season, data, top=5):
    rounds, names = list(data["team_points"].index), _round_names(data)
    tp = data["team_points"]
    order = list(tp.iloc[-1].sort_values(ascending=False).index)
    fig = go.Figure()
    for i, team in enumerate(reversed(order)):  # draw the leaders last so they sit on top
        rank = len(order) - i
        on = rank <= top
        fig.add_trace(go.Scatter(x=rounds, y=tp[team], mode="lines", name=team_short_name(team),
                                 line=dict(color=team_colour_for(team, season=season), width=2.8 if on else 1.4),
                                 opacity=1 if on else 0.32, customdata=names,
                                 hovertemplate="%{customdata}<br>%{y:g} pts<extra>" + esc(team_short_name(team)) + "</extra>"))
    leaders = order[:top]
    finals = [tp[t].iloc[-1] for t in leaders]
    span = max(max(finals), 1)
    ys = spread_labels(finals, span * 0.065)
    _end_images(fig, rounds, ys, [image_uri(team_logo_file(t), 90) for t in leaders],
                [f"{team_short_name(t)} {f:g}" for t, f in zip(leaders, finals)], span)
    style_fig(fig, 470, legend=False)
    fig.update_yaxes(title="Points", rangemode="tozero")
    _round_axis(fig, rounds, extra=4.6)
    show(fig, key="hp_battle_teams")
    st.markdown(f'<div class="note">Top {top} teams are highlighted; hover the faded lines for the rest of the field.</div>',
                unsafe_allow_html=True)


def gap_to_leader_chart(season, data, n=6):
    pts = data["points"]
    rounds, names = list(pts.index), _round_names(data)
    leader_pts = pts.max(axis=1)
    leader_id = pts.idxmax(axis=1)
    codes = data["drivers"]["code"]
    drv = data["drivers"].head(n)
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color="rgba(238,242,248,.28)", width=1, dash="dash"))
    gaps_end = []
    for did, d in drv.iterrows():
        gap = pts[did] - leader_pts
        gaps_end.append(gap.iloc[-1])
        fig.add_trace(go.Scatter(
            x=rounds, y=gap, mode="lines+markers", name=d["code"], line=dict(color=d["colour"], width=2.6, dash=d["dash"]),
            marker=dict(size=[0 if g == 0 else 8 for g in gap], color=d["colour"], line=dict(width=2, color=SURFACE)),
            customdata=[[n_, codes.get(l, "?"), -g] for n_, l, g in zip(names, leader_id, gap)],
            hovertemplate="%{customdata[0]}<br>%{customdata[2]:g} pts behind %{customdata[1]}<extra>" + esc(d["code"]) + "</extra>"))
    span = max(abs(min(gaps_end)), 10)
    lowest = float(min((pts[did] - leader_pts).min() for did in drv.index))
    ys = spread_labels(gaps_end, max(abs(lowest), 10) * 0.075)
    _end_images(fig, rounds, ys, [driver_headshot_uri(d["given"], d["family"], season, 90) for _, d in drv.iterrows()],
                [f"{d['code']} · leader" if g == 0 else f"{d['code']} {g:g}" for (_, d), g in zip(drv.iterrows(), gaps_end)], max(abs(lowest), 10))
    style_fig(fig, 470, legend=False)
    fig.update_yaxes(title="Points behind the leader (0 = leader)", range=[lowest * 1.08 - 5, max(abs(lowest) * 0.08, 8)])
    _round_axis(fig, rounds)
    show(fig, key="hp_battle_gap")
    st.markdown('<div class="note">Each line shows how far a driver was from whoever led the championship after that round; '
                'a point on the dashed line means that driver was leading.</div>', unsafe_allow_html=True)


def replay_chart(season, data, n=10):
    pts = data["points"]
    rounds, names = list(pts.index), _round_names(data)
    drv = data["drivers"].head(n)
    top = max(float(pts[list(drv.index)].values.max()), 1)

    def frame_bars(r):
        row = pts.loc[r, list(drv.index)].sort_values(ascending=False)
        ids = list(row.index)
        return go.Bar(
            x=list(row.values), y=list(range(1, len(ids) + 1)), orientation="h", ids=[drv.loc[i, "code"] for i in ids],
            marker=dict(color=[drv.loc[i, "colour"] for i in ids], line=dict(width=0)),
            text=[f"{drv.loc[i, 'code']}  {v:g}" for i, v in zip(ids, row.values)], textposition="outside",
            textfont=dict(color="#EEF2F8", size=12), hovertemplate="%{text}<extra></extra>")

    frames = [go.Frame(data=[frame_bars(r)], name=str(r),
                       layout=go.Layout(title=dict(text=f"After round {r} · {esc(n_)}")))
              for r, n_ in zip(rounds, names)]
    fig = go.Figure(data=[frame_bars(rounds[0])], frames=frames)
    style_fig(fig, 520, f"After round {rounds[0]} · {names[0]}", legend=False)
    fig.update_layout(
        margin=dict(l=8, r=8, t=46, b=8),
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=1, xanchor="right", y=1.12, yanchor="bottom",
                          bgcolor="#1C2330", bordercolor="#465064", font=dict(color="#EEF2F8"),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=700, redraw=True), transition=dict(duration=350),
                                                         fromcurrent=True)]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                           transition=dict(duration=0))])])],
        sliders=[dict(active=0, x=0, len=1, y=-0.02, yanchor="top", pad=dict(t=30), bgcolor="#1C2330",
                      currentvalue=dict(prefix="Round ", font=dict(color="#EEF2F8")), font=dict(color="#9AA8BA"),
                      steps=[dict(label=str(r), method="animate",
                                  args=[[str(r)], dict(frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))])
                             for r in rounds])])
    fig.update_xaxes(range=[0, top * 1.15], title="Cumulative points (incl. sprints)")
    fig.update_yaxes(autorange=False, range=[n + 0.6, 0.4], tickmode="array", tickvals=list(range(1, n + 1)),
                     ticktext=[f"P{i}" for i in range(1, n + 1)], showgrid=False)
    show(fig, key="hp_battle_replay")
    st.markdown('<div class="note">Press ▶ Play to replay how the top 10 of the final standings built their points, round by round, '
                'or drag the slider to jump to a round.</div>', unsafe_allow_html=True)


def championship_battle(season, data):
    section("Championship battle", "points include sprint races")
    c_view, c_replay, _ = st.columns([1.35, 1, 2.2], vertical_alignment="center")
    with c_view:
        view = st.segmented_control("Championship view", ["Drivers", "Constructors", "Gap to leader"], default="Drivers",
                                    key="hp_battle_view", label_visibility="collapsed") or "Drivers"
    replay = False
    if view == "Drivers":
        with c_replay:
            replay = st.toggle("▶ Replay season", key="hp_replay", help="Animated race of the top 10 drivers' points, round by round.")
    left, right = st.columns([1, 2.3], gap="small")
    with left:
        if view == "Constructors":
            battle_list_constructors(season, data)
        else:
            battle_list_drivers(season, data)
    with right:
        if view == "Constructors":
            constructors_chart(season, data)
        elif view == "Gap to leader":
            gap_to_leader_chart(season, data)
        elif replay:
            replay_chart(season, data)
        else:
            drivers_points_chart(season, data)


def render_overview(season, data, complete, view_key, laps):
    champion_cards(season, data, complete, laps)
    wins = winners_by_round(data, season)

    section("Season calendar", "where the championship travelled and who won each round")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        calendar_map(season, data, wins, view_key)
    with right:
        round_strip(season, data, wins)

    championship_battle(season, data)

    section("Season results matrix", "every driver, every round")
    results_matrix(season, data)


# ======================================================================
# 5. RACE EXPLORER
# ======================================================================
def neutralised_ranges(rl):
    """Contiguous lap ranges run under SC / VSC / red flag (a lap counts when most cars report it)."""
    if rl.empty:
        return []
    share = rl.groupby("lap")[["sc", "vsc", "red"]].mean()
    out = []
    for kind, label in (("red", "RED FLAG"), ("sc", "SC"), ("vsc", "VSC")):
        laps = [int(l) for l, v in share[kind].items() if v >= 0.5]
        if kind == "vsc":
            taken = {l for _, a, b in out for l in range(a, b + 1)}
            laps = [l for l in laps if l not in taken]
        start = prev = None
        for lap in laps + [None]:
            if lap is not None and prev is not None and lap == prev + 1:
                prev = lap
                continue
            if start is not None:
                out.append((label, start, prev))
            start = prev = lap
    return out


def shade_neutralised(fig, ranges, label_y=1.0):
    fills = {"SC": "rgba(255,209,102,.13)", "VSC": "rgba(85,184,242,.11)", "RED FLAG": "rgba(240,90,103,.16)"}
    for label, a, b in ranges:
        fig.add_vrect(x0=a - 0.5, x1=b + 0.5, fillcolor=fills[label], line_width=0, layer="below")
        fig.add_annotation(x=(a + b) / 2, y=label_y, yref="paper", text=label, showarrow=False,
                           font=dict(size=10, color="#E6DCC2"), yanchor="bottom")


GAIN_GREEN, LOSS_RED, NEUTRAL = "#2ECC71", "#F05A67", "#5B6577"


def sanitize_weather(rl):
    """Treat impossible sensor readings (e.g. a 0 °C track temperature) as missing values."""
    rl = rl.copy()
    rl.loc[~rl["track"].between(5, 70), "track"] = np.nan
    rl.loc[~rl["air"].between(0, 50), "air"] = np.nan
    rl.loc[~rl["humidity"].between(1, 100), "humidity"] = np.nan
    rl.loc[~rl["wind"].between(0, 40), "wind"] = np.nan
    return rl


def leaders_by_lap(rl):
    return rl[rl["pos"] == 1].sort_values("lap").drop_duplicates("lap").set_index("lap")["driver"]


def key_moments(rr, rl, ranges):
    """Chronological race events: start, lead changes, neutralisations, pit waves, retirements, fastest lap, finish."""
    ev = []
    if rl.empty:
        return ev
    last = int(rl["lap"].max())
    leaders = leaders_by_lap(rl)
    if not leaders.empty:
        ev.append(dict(lap=0, kind="start", text=f"Lights out · {leaders.iloc[0]} leads lap 1"))
        prev = leaders.iloc[0]
        for lap, drv in leaders.items():
            if drv != prev:
                ev.append(dict(lap=int(lap), kind="lead", text=f"Lap {lap}: {drv} takes the lead from {prev}"))
                prev = drv
    for label, a, b in ranges:
        name = {"SC": "Safety car", "VSC": "Virtual safety car", "RED FLAG": "Red flag"}[label]
        ev.append(dict(lap=a, kind=label, text=f"Laps {a}–{b}: {name}" if b > a else f"Lap {a}: {name}"))
    stops = rl[rl["pit_in"] & (rl["lap"] < last)].groupby("lap")["driver"].apply(list)
    for lap, drivers in stops.items():
        if len(drivers) >= 4:
            ev.append(dict(lap=int(lap), kind="pits", text=f"Lap {lap}: pit wave · {len(drivers)} cars stop ({', '.join(drivers[:6])}{'…' if len(drivers) > 6 else ''})",
                           size=len(drivers)))
    for _, r in rr[~rr["classified"]].iterrows():
        lap = int(r["laps"]) + 1 if r["laps"] else 1
        ev.append(dict(lap=min(lap, last), kind="out", text=f"Lap {min(lap, last)}: {r['code']} out · {r['status']}"))
    fl = rr[rr["fl_rank"] == 1]
    if not fl.empty and pd.notna(fl.iloc[0]["fl_lap"]):
        f = fl.iloc[0]
        ev.append(dict(lap=int(f["fl_lap"]), kind="fastest", text=f"Lap {int(f['fl_lap'])}: fastest lap · {f['code']} {f['fl_time']}"))
    win = rr.iloc[0]
    ev.append(dict(lap=last, kind="finish", text=f"Chequered flag · {win['code']} wins"))
    return sorted(ev, key=lambda e: (e["lap"], e["kind"] != "start"))


def key_moments_chart(season, rr, rl, ranges, events):
    """Lap timeline: who led (ribbon), neutralisations, pit waves, retirements, fastest lap."""
    last = int(rl["lap"].max())
    lane_kind = {"Pit waves": "pits", "Retirements": "out", "Fastest lap": "fastest"}
    lanes = ["Leader"] + [lane for lane, kind in lane_kind.items() if any(e["kind"] == kind for e in events)]
    fig = go.Figure()
    leaders = leaders_by_lap(rl)
    team_of = dict(zip(rr["code"], rr["team"]))
    seg_start, prev = None, None
    segs = []
    for lap, drv in list(leaders.items()) + [(None, None)]:
        if drv != prev:
            if prev is not None:
                segs.append((prev, seg_start, last_lap))
            seg_start, prev = lap, drv
        last_lap = lap
    for drv, a, b in segs:
        colour = team_colour_for(team_of.get(drv, ""), season=season)
        fig.add_trace(go.Bar(y=["Leader"], x=[b - a + 1], base=[a - 0.5], orientation="h", showlegend=False,
                             marker=dict(color=colour, line=dict(width=2, color=SURFACE)),
                             text=[drv if b - a >= 3 else ""], textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="#0B0E14", size=11),
                             hovertemplate=f"<b>{esc(drv)}</b> led laps {a}–{b}<extra></extra>"))
    style = {"pits": ("Pit waves", "circle", "#55B8F2"), "out": ("Retirements", "x", LOSS_RED), "fastest": ("Fastest lap", "star", "#B36BFF")}
    for kind, (lane, symbol, colour) in style.items():
        items = [e for e in events if e["kind"] == kind]
        if not items:
            continue
        fig.add_trace(go.Scatter(
            x=[e["lap"] for e in items], y=[lane] * len(items), mode="markers", showlegend=False,
            marker=dict(symbol=symbol, size=[min(10 + e.get("size", 0) * 1.5, 26) if kind == "pits" else 13 for e in items],
                        color=colour, line=dict(width=2, color=SURFACE)),
            hovertext=[e["text"] for e in items], hoverinfo="text"))
    shade_neutralised(fig, ranges)
    style_fig(fig, 110 + 30 * len(lanes), legend=False)
    fig.update_layout(barmode="overlay", bargap=0.35, margin=dict(l=8, r=8, t=26, b=8))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(lanes)), showgrid=False, tickfont=dict(size=11))
    fig.update_xaxes(title=None, range=[-0.5, last + 0.8], dtick=5)
    show(fig, key="hp_moments")


def moments_list(events):
    icons = {"start": "🚦", "lead": "🔁", "SC": "🚨", "VSC": "🟡", "RED FLAG": "🟥", "pits": "🔧", "out": "❌", "fastest": "⚡", "finish": "🏁"}
    items = "".join(f'<li><span>{icons.get(e["kind"], "•")}</span>{esc(e["text"])}</li>' for e in events)
    st.markdown(f'<div class="card moments"><div class="card-title">Lap by lap</div><ul>{items}</ul></div>', unsafe_allow_html=True)


def gap_text(r, max_laps):
    """Gap shown in tables: lapped cars read '+1 Lap' (the API's time for them is not a gap to the winner)."""
    down = max_laps - int(r["laps"]) if r["classified"] else 0
    if down > 0:
        return f"+{down} Lap{'s' if down > 1 else ''}"
    return r["time_text"] or r["status"]


def classification_html(season, rr):
    rows = []
    max_laps = int(rr["laps"].max()) if not rr.empty else 0
    for _, r in rr.iterrows():
        colour = team_colour_for(r["team"], season=season)
        pos = str(int(r["position"])) if r["classified"] else {"D": "DSQ", "W": "DNS"}.get(str(r["position_text"]), "DNF")
        moved = int(r["grid"] - r["position"]) if r["classified"] and r["grid"] else None
        mv = "" if moved is None else (f'<span class="up">▲{moved}</span>' if moved > 0 else (f'<span class="down">▼{-moved}</span>' if moved < 0 else '<span class="eq">–</span>'))
        fl = f'<span class="{"purple" if r["fl_rank"] == 1 else ""}">{esc(r["fl_time"])}</span>' if r["fl_time"] else ""
        pts = f'<span class="ptsp">{r["points"]:g}</span>' if r["points"] else ""
        cls = "" if r["classified"] else ' class="dnf"'
        rows.append(f'<tr{cls}><td class="p">{pos}</td><td><div class="drv" style="--tc:{colour}">'
                    f'<img src="{esc(driver_headshot_uri(r["given"], r["family"], season, 80))}" alt=""><div><b>{esc(r["family"])}</b>'
                    f'<small>{esc(team_short_name(r["team"]))}</small></div></div></td>'
                    f'<td>{r["grid"] if r["grid"] else "PL"}</td><td>{mv}</td><td>{int(r["laps"])}</td>'
                    f'<td>{esc(gap_text(r, max_laps))}</td><td>{fl}</td><td>{pts}</td></tr>')
    section("Classification", "official result · lapped cars shown as laps down")
    st.markdown('<div class="card cls-card"><div class="cls-scroll"><table class="cls">'
                '<thead><tr><th>Pos</th><th>Driver</th><th>Grid</th><th>+/−</th><th>Laps</th><th>Time / gap</th><th>Fastest lap</th><th>Pts</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div></div>', unsafe_allow_html=True)


def race_header(season, race, rr, rl, ranges):
    win = rr.iloc[0]
    colour = team_colour_for(win["team"], season=season)
    car_path = find_car_image(win["team"], season)
    car = image_uri(car_path, 900, as_jpeg=str(car_path).lower().endswith((".jpg", ".jpeg"))) if car_path else ""
    logo = image_uri(team_logo_file(win["team"]), 160)
    chips = [f'<span class="pill">🏁 {int(rr["laps"].max())} laps</span>']
    if win["time_text"]:
        chips.append(f'<span class="pill">⏱ Winner time {esc(win["time_text"])}</span>')
    if not rl.empty:
        sc = sum(b - a + 1 for k, a, b in ranges if k == "SC")
        vsc = sum(b - a + 1 for k, a, b in ranges if k == "VSC")
        chips.append(f'<span class="pill">🚨 SC {sc} laps · VSC {vsc} laps</span>' if sc or vsc
                     else '<span class="pill">🟢 Green flag all race</span>')
    car_html = f'<img class="car" src="{esc(car)}" alt="">' if car else ""
    logo_html = f'<img src="{esc(logo)}" alt="">' if logo else ""
    st.markdown(f"""<div class="race-head" style="--tc:{colour}">
      <div><div class="rh-kicker">Round {race['round']} · {season}</div><div class="rh-name">{esc(race['race'])}</div>
        <div class="rh-meta"><span class="cc">{esc(race['cc'])}</span>{esc(race['circuit'])} · {esc(race['locality'])} · {fmt_date(race['date'])}</div>
        <div class="rh-chips">{''.join(chips)}</div></div>
      <div class="rh-right">{car_html}<div class="rh-winner">{logo_html}<span>Winner <b>{esc(win['given'])} {esc(win['family'])}</b>
        · {esc(team_short_name(win['team']))}</span></div></div></div>""".replace("\n", " "), unsafe_allow_html=True)


def tyre_strategy_chart(season, rr, rl, height=None):
    order = [c for c in rr["code"] if c in set(rl["driver"])]
    bars = {}
    for code in order:
        d = rl[rl["driver"] == code].sort_values("lap")
        if d["stint"].notna().any():
            key = d["stint"].ffill().bfill()
        else:
            key = (d["compound"] != d["compound"].shift()).cumsum()
        for _, s in d.groupby(key, sort=True):
            comp = s["compound"].dropna().mode()
            comp = comp.iloc[0] if not comp.empty else "UNKNOWN"
            a, b = int(s["lap"].min()), int(s["lap"].max())
            age = s["life"].dropna()
            used = (not bool(s["fresh"].iloc[0])) or (not age.empty and age.iloc[0] > 2)
            bars.setdefault(comp, []).append((code, a, b, used, int(age.iloc[0]) if not age.empty else None))
    fig = go.Figure()
    for comp in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]:
        items = bars.get(comp)
        if not items:
            continue
        unknown = comp not in COMPOUND_COLOURS
        colour = "#3A4354" if unknown else COMPOUND_COLOURS[comp]
        fig.add_trace(go.Bar(
            y=[i[0] for i in items], x=[i[2] - i[1] + 1 for i in items], base=[i[1] - 1 for i in items], orientation="h",
            name="No data" if unknown else comp.title(),
            marker=dict(color=colour, line=dict(width=2, color=SURFACE),
                        pattern=dict(shape="/", fgcolor="#8EA0B5", size=6) if unknown else None),
            text=[("" if unknown else f"{comp[0]}{' (used)' if i[3] and i[2] - i[1] >= 12 else ''}") if i[2] - i[1] >= 3 else "" for i in items],
            textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color="#0B0E14", size=11),
            customdata=[[i[1], i[2], i[2] - i[1] + 1, "used" if i[3] else "new", i[4] if i[4] is not None else "—"] for i in items],
            hovertemplate="<b>%{y}</b> · " + ("No compound data" if unknown else comp.title()) + "<br>Laps %{customdata[0]}–%{customdata[1]} (%{customdata[2]} laps)"
                          "<br>Tyre %{customdata[3]} · age at start %{customdata[4]}<extra></extra>"))
    style_fig(fig, height or max(360, 24 * len(order) + 60), legend=False)
    fig.update_layout(barmode="overlay", bargap=0.25)
    fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Lap", range=[0, int(rl["lap"].max()) + 1])
    show(fig, key="hp_tyres")


CIRCUITS_GEOJSON_URL = "https://raw.githubusercontent.com/bacinger/f1-circuits/master/f1-circuits.geojson"
CIRCUITS_GEOJSON_FILE = "f1_circuits.geojson"  # cached copy in for1sight_warehouse (MIT licence, (c) Tomislav Bacinger)


def mapbox_token():
    """Mapbox access token from .streamlit/secrets.toml (MAPBOX_TOKEN) or the MAPBOX_TOKEN environment variable."""
    import os
    token = ""
    try:
        token = st.secrets.get("MAPBOX_TOKEN", "") or ""
    except Exception:  # no secrets.toml at all
        token = ""
    return str(token or os.environ.get("MAPBOX_TOKEN", "")).strip()


@st.cache_data(ttl=86400, show_spinner=False)
def load_circuit_outlines():
    """Circuit outlines [(name, [line coords], centre_lon, centre_lat, props)] from the cached open-source GeoJSON.

    Downloaded once from GitHub into the warehouse; afterwards it works offline. Returns [] when unavailable.
    """
    import json
    import requests
    path = PROJECT_ROOT / "for1sight_warehouse" / CIRCUITS_GEOJSON_FILE
    data = None
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
    if data is None:
        try:
            res = requests.get(CIRCUITS_GEOJSON_URL, timeout=20)
            res.raise_for_status()
            data = res.json()
            path.write_text(json.dumps(data), encoding="utf-8")
        except (requests.RequestException, ValueError, OSError):
            return []
    out = []
    for feat in (data or {}).get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") == "LineString":
            lines = [geom.get("coordinates") or []]
        elif geom.get("type") == "MultiLineString":
            lines = geom.get("coordinates") or []
        elif geom.get("type") == "Polygon":
            lines = geom.get("coordinates") or []
        else:
            continue
        pts = [p for line in lines for p in line if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 5:
            continue
        props = feat.get("properties") or {}
        name = props.get("Name") or props.get("name") or props.get("Location") or ""
        out.append((name, lines, float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])), props))
    return out


def circuit_outline_for(lat, lon, max_km=6.0):
    """Nearest circuit outline to the results' circuit coordinates (None if nothing within max_km)."""
    if pd.isna(lat) or pd.isna(lon):
        return None
    best, best_km = None, max_km
    for item in load_circuit_outlines():
        _, _, clon, clat, _ = item
        dy = (clat - lat) * 111.0
        dx = (clon - lon) * 111.0 * np.cos(np.radians(lat))
        km = float(np.hypot(dx, dy))
        if km < best_km:
            best, best_km = item, km
    return best


def circuit_map(season, race, rr):
    lat, lon = race.get("lat"), race.get("lon")
    if pd.isna(lat) or pd.isna(lon):
        st.info("No coordinates available for this circuit.")
        return
    token = mapbox_token()
    outline = circuit_outline_for(lat, lon)
    win = rr.iloc[0] if not rr.empty else None
    use_map = hasattr(go, "Scattermap")  # Plotly >= 5.24 (MapLibre); older versions use Scattermapbox
    trace_cls = go.Scattermap if use_map else go.Scattermapbox
    fig = go.Figure()
    if outline:
        name, lines, clon, clat, props = outline
        for i, line in enumerate(lines):
            xs = [p[0] for p in line]
            ys = [p[1] for p in line]
            fig.add_trace(trace_cls(lon=xs, lat=ys, mode="lines", line=dict(width=9, color="rgba(225,6,0,.28)"),
                                    hoverinfo="skip", showlegend=False))
            fig.add_trace(trace_cls(lon=xs, lat=ys, mode="lines", line=dict(width=3.5, color="#FF2A1F"),
                                    hoverinfo="skip", showlegend=False))
        all_x = [p[0] for line in lines for p in line]
        all_y = [p[1] for line in lines for p in line]
        centre = dict(lon=(min(all_x) + max(all_x)) / 2, lat=(min(all_y) + max(all_y)) / 2)
        span = max((max(all_x) - min(all_x)) * np.cos(np.radians(centre["lat"])), max(all_y) - min(all_y), 0.004)
        zoom = float(np.clip(np.log2(360 / span) - 1.15, 11, 16.5))
    else:
        centre, zoom = dict(lon=lon, lat=lat), 13.6
    extra = ""
    if outline:
        length = outline[4].get("length")
        if length:
            extra = f"<br>Track length {float(length) / 1000:.3f} km" if float(length) > 100 else f"<br>Track length {length} km"
    hover = (f"<b>{esc(race['circuit'])}</b><br>{esc(race['locality'])}, {esc(race['country'])}<br>{fmt_date(race['date'])}"
             + (f"<br>Winner: {esc(win['given'])} {esc(win['family'])}" if win is not None else "") + extra + "<extra></extra>")
    if outline:  # bacinger/f1-circuits lines start at the start/finish line
        sf = outline[1][0][0]
        fig.add_trace(trace_cls(lon=[sf[0]], lat=[sf[1]], mode="markers", marker=dict(size=19, color="#0B0E14"),
                                hoverinfo="skip", showlegend=False))
        fig.add_trace(trace_cls(lon=[sf[0]], lat=[sf[1]], mode="markers", marker=dict(size=13, color="#FFFFFF"),
                                hovertemplate=hover.replace("<extra></extra>", "<br><i>Start / finish line</i><extra></extra>"),
                                showlegend=False))
    else:
        fig.add_trace(trace_cls(lon=[lon], lat=[lat], mode="markers", marker=dict(size=14, color="#FFD166"),
                                hovertemplate=hover, showlegend=False))
    if token:
        tiles = (f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/tiles/256/{{z}}/{{x}}/{{y}}@2x"
                 f"?access_token={token}")
        layers = [dict(below="traces", sourcetype="raster", sourceattribution="© Mapbox © OpenStreetMap © Maxar", source=[tiles])]
        style = "white-bg"
    else:
        layers, style = [], "carto-darkmatter"
    map_layout = dict(style=style, center=centre, zoom=zoom, layers=layers)
    if use_map:
        fig.update_layout(map=map_layout)
    else:
        fig.update_layout(mapbox=map_layout)
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      hoverlabel=dict(bgcolor="#141A24", bordercolor="#2B3342", font=dict(family="Titillium Web, sans-serif", color="#EEF2F8")))
    st.plotly_chart(fig, width="stretch", key="hp_circuit_map", config={"displaylogo": False, "scrollZoom": True})


def circuit_note(race):
    lat, lon = race.get("lat"), race.get("lon")
    outline = circuit_outline_for(lat, lon) if not (pd.isna(lat) or pd.isna(lon)) else None
    source = "Mapbox satellite" if mapbox_token() else "dark street map (add a MAPBOX_TOKEN for satellite imagery)"
    outline_note = ("white dot = start / finish · outline: bacinger/f1-circuits (MIT)" if outline
                    else "outline not available for this venue")
    st.markdown(f'<div class="note">{source} · {outline_note} · scroll to zoom, drag to pan</div>', unsafe_allow_html=True)


def circuit_facts_column(race, rr):
    """Circuit KPIs stacked as tiles (same height as the map)."""
    lat, lon = race.get("lat"), race.get("lon")
    outline = circuit_outline_for(lat, lon) if not (pd.isna(lat) or pd.isna(lon)) else None
    props = outline[4] if outline else {}
    laps = int(rr["laps"].max()) if not rr.empty else 0
    length_km = None
    if props.get("length"):
        length_km = float(props["length"]) / 1000 if float(props["length"]) > 100 else float(props["length"])
    tiles = [("📏", "Track length", f"{length_km:.3f} km" if length_km else "—", "one lap"),
             ("🔄", "Race laps", f"{laps}" if laps else "—", "winner's laps"),
             ("🏁", "Race distance", f"≈ {laps * length_km:.1f} km" if laps and length_km else "—", "laps × length"),
             ("📅", "First Grand Prix", f"{props['firstgp']}" if props.get("firstgp") else "—",
              f"opened {props['opened']}" if props.get("opened") else "")]
    st.markdown('<div class="wx-col">' + "".join(
        f'<div class="wx circ"><span>{i}</span><div><small>{l}</small><b>{v}</b></div><div class="wx-spark"><em>{sub}</em></div></div>'
        for i, l, v, sub in tiles) + '</div>', unsafe_allow_html=True)


def sparkline(values, colour, fill=False):
    """Tiny inline SVG trend line (lap 1 → last lap)."""
    v = pd.Series(values).astype(float).interpolate().bfill().ffill().dropna()
    v = v.rolling(5, center=True, min_periods=1).mean()  # smooth sensor noise
    if len(v) < 2:
        return ""
    if len(v) > 60:
        v = v.groupby(np.arange(len(v)) * 60 // len(v)).mean()
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or 1.0
    w, h = 96.0, 30.0
    pts = [(i / (len(v) - 1) * w, h - 3 - (val - lo) / span * (h - 6)) for i, val in enumerate(v)]
    if hi - lo < 1e-9:
        pts = [(x, h / 2) for x, _ in pts]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f'<polygon points="0,{h} {path} {w},{h}" fill="{colour}" opacity=".18"/>' if fill else ""
    return (f'<svg viewBox="0 0 {w:.0f} {h:.0f}" preserveAspectRatio="none">{area}'
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="1.8" stroke-linejoin="round" '
            f'stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>')


def weather_tiles_column(rl):
    """The five condition tiles stacked beside the circuit map, each with a lap-by-lap trend line."""
    if rl.empty:
        st.markdown('<div class="card"><div class="card-title">Conditions</div><p class="note">No lap data stored for this race, '
                    'so weather readings are unavailable.</p></div>', unsafe_allow_html=True)
        return
    per_lap = rl.groupby("lap").agg(air=("air", "median"), track=("track", "median"), rain=("rain", "mean"),
                                    humidity=("humidity", "median"), wind=("wind", "median")).sort_index()

    def rng(s, unit):
        s = s.dropna()
        if s.empty:
            return "—", ""
        return f"{s.median():.0f}{unit}", (f"range {s.min():.0f}–{s.max():.0f}{unit}" if s.max() - s.min() >= 1 else "steady")

    wet = int((per_lap["rain"] >= 0.5).sum())
    tiles = [("🌡", "Air temperature", *rng(per_lap["air"], "°C"), "air", "#FFB86B", False),
             ("🛣", "Track temperature", *rng(per_lap["track"], "°C"), "track", "#FF7A59", False),
             ("💧", "Humidity", *rng(per_lap["humidity"], "%"), "humidity", "#55B8F2", False),
             ("🍃", "Wind", f"{per_lap['wind'].median():.1f} m/s" if per_lap["wind"].notna().any() else "—", "median", "wind", "#8FE3B0", False),
             ("🌧" if wet else "☀", "Rain", f"{wet} laps" if wet else "None", "wet laps" if wet else "dry race", "rain", "#55B8F2", True)]
    last = int(per_lap.index.max())
    html_tiles = []
    for icon, label, value, sub, col, colour, fill in tiles:
        spark = sparkline(per_lap[col], colour, fill) if col == "rain" and wet and per_lap[col].notna().sum() >= 2 else ""
        html_tiles.append(f'<div class="wx" title="{label}: lap 1 → lap {last}"><span>{icon}</span><div><small>{label}</small><b>{value}</b></div>'
                          f'<div class="wx-spark">{spark}<em>{sub}</em></div></div>')
    st.markdown('<div class="wx-col">' + "".join(html_tiles) + '</div>', unsafe_allow_html=True)


ICONS = {
    "stopwatch": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                 '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5M9 2h6M12 2v3"/></svg>',
    "arrow_up": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/></svg>',
    "cross": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">'
             '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/></svg>',
    "check": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
             '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.8"/></svg>',
    "flag": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M5 21V4M5 4h11l-2 4 2 4H5"/></svg>',
    "warning": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
               '<path d="M12 3l9.5 16.5h-19z"/><path d="M12 10v4M12 17.5h.01"/></svg>',
}


def podium_cards(season, rr):
    """Equal-width podium blocks on one baseline: P1 tallest, then P2, then P3."""
    top = rr[rr["classified"]].head(3)
    medals = {1: "#F5C542", 2: "#C9D1DC", 3: "#D08A52"}
    heights = {1: 250, 2: 222, 3: 196}
    blocks = []
    for pos in (2, 1, 3):
        row = top[top["position"] == pos]
        if row.empty:
            blocks.append('<div class="pod-step empty"></div>')
            continue
        r = row.iloc[0]
        colour = team_colour_for(r["team"], season=season)
        gap = r["time_text"] if pos == 1 else gap_text(r, int(rr["laps"].max()))
        moved = int(r["grid"] - r["position"]) if r["grid"] else None
        start = (f"Started P{r['grid']}" + (f" ({moved:+d})" if moved else "")) if r["grid"] else "Started from pit lane"
        logo = image_uri(team_logo_file(r["team"]), 160)
        logo_html = f'<img class="pod-logo" src="{esc(logo)}" alt="">' if logo else ""
        blocks.append(
            f'<div class="pod-step" style="--tc:{colour};--medal:{medals[pos]};min-height:{heights[pos]}px">'
            f'{logo_html}<div class="pp">P{pos}</div>'
            f'<div class="pod-body"><img class="pod-face" src="{esc(driver_headshot_uri(r["given"], r["family"], season, 260))}" alt="">'
            f'<div class="pn"><span>{esc(r["given"])}</span><b>{esc(r["family"])}</b>'
            f'<div class="pt">{esc(team_short_name(r["team"]))}</div>'
            f'<div class="pm">{esc(gap)}<br>{start} · {r["points"]:g} pts</div></div></div></div>')
    st.markdown(f'<div class="podium-row">{"".join(blocks)}</div>', unsafe_allow_html=True)


def metric_cards(season, rr, rl, ranges):
    """Four explained race metrics: fastest lap, biggest gainer, retirements, safety cars."""
    cards = []
    # fastest lap
    fl = rr[rr["fl_rank"] == 1]
    if not fl.empty:
        f = fl.iloc[0]
        face = driver_headshot_uri(f["given"], f["family"], season, 90)
        cards.append(("stopwatch", "#B36BFF", "Fastest lap", esc(f["fl_time"]),
                      f'<div class="mc-who"><img src="{esc(face)}" alt=""><span><b>{esc(f["given"])} {esc(f["family"])}</b>'
                      f'set the quickest lap of the race on lap {_int(f["fl_lap"], "?")}</span></div>'))
    elif not rl.empty and rl["time"].notna().any() and rl["clean"].any():
        f = rl.loc[rl[rl["clean"]]["time"].idxmin()]
        cards.append(("stopwatch", "#B36BFF", "Fastest lap", fmt_laptime(f["time"]),
                      f'<div class="mc-sub"><b>{esc(f["driver"])}</b> set the quickest timed lap on lap {_int(f["lap"], "?")} '
                      f'(from lap data)</div>'))
    else:
        cards.append(("stopwatch", "#B36BFF", "Fastest lap", "—", '<div class="mc-sub">Not recorded for this race</div>'))
    # biggest gainer
    cls = rr[rr["classified"] & (rr["grid"] > 0)].copy()
    cls["gain"] = cls["grid"] - cls["position"]
    if not cls.empty and cls["gain"].max() > 0:
        g = cls.sort_values(["gain", "position"], ascending=[False, True]).iloc[0]
        cards.append(("arrow_up", GAIN_GREEN, "Biggest gainer", f"+{int(g['gain'])} places",
                      f'<div class="mc-move"><span>P{int(g["grid"])}</span><i></i><span class="to">P{int(g["position"])}</span></div>'
                      f'<div class="mc-sub"><b>{esc(g["given"])} {esc(g["family"])}</b> started P{int(g["grid"])} and finished P{int(g["position"])}</div>'))
    else:
        cards.append(("arrow_up", GAIN_GREEN, "Biggest gainer", "—", '<div class="mc-sub">Nobody gained places from the grid</div>'))
    # retirements
    dnf = rr[~rr["classified"]]
    if len(dnf):
        chips = "".join(f'<span class="mc-chip" title="{esc(r["status"])} · completed {int(r["laps"])} laps" '
                        f'style="--tc:{team_colour_for(r["team"], season=season)}">{esc(r["code"])}</span>' for _, r in dnf.iterrows())
        cards.append(("cross", LOSS_RED, "Retirements", f"{len(dnf)} car{'s' if len(dnf) != 1 else ''}",
                      f'<div class="mc-chips">{chips}</div><div class="mc-sub">did not reach the chequered flag · hover a driver for the reason</div>'))
    else:
        cards.append(("check", GAIN_GREEN, "Retirements", "None",
                      f'<div class="mc-sub">All {len(rr)} starters reached the chequered flag</div>'))
    # safety cars
    sc = sum(1 for k, *_ in ranges if k == "SC")
    vsc = sum(1 for k, *_ in ranges if k == "VSC")
    red = sum(1 for k, *_ in ranges if k == "RED FLAG")
    if not rl.empty:
        last = int(rl["lap"].max())
        colours = {"SC": "#FFD166", "VSC": "#55B8F2", "RED FLAG": LOSS_RED}
        segs = "".join(f'<i style="left:{(a - 1) / last * 100:.2f}%;width:{max((b - a + 1) / last * 100, 1.2):.2f}%;background:{colours[k]}" '
                       f'title="{k} · lap{"s" if b > a else ""} {a}{"–" + str(b) if b > a else ""}"></i>' for k, a, b in ranges)
        n_laps = sum(b - a + 1 for k, a, b in ranges)
        value = f"{sc} SC · {vsc} VSC" + (f" · {red} red" if red else "")
        body = (f'<div class="mc-track">{segs}</div><div class="mc-track-scale"><span>Lap 1</span><span>Lap {last}</span></div>'
                f'<div class="mc-sub">{"Race neutralised for " + str(n_laps) + " laps" if n_laps else "A clean race with no safety cars"}'
                f'<span class="mc-key"><i style="background:#FFD166"></i>SC <i style="background:#55B8F2"></i>VSC</span></div>')
    else:
        value, body = "—", '<div class="mc-sub">No lap data for this race</div>'
    if not rl.empty and not ranges:
        cards.append(("flag", GAIN_GREEN, "Safety cars", "Green flag",
                      f'<div class="mc-track clean"></div><div class="mc-track-scale"><span>Lap 1</span><span>Lap {last}</span></div>'
                      '<div class="mc-sub">No safety car, VSC or red flag: racing was never neutralised</div>'))
    else:
        cards.append(("warning", "#FFD166", "Safety cars", value, body))

    html_cards = "".join(
        f'<div class="mcard" style="--ac:{colour}"><div class="mc-head"><span class="mc-icon">{ICONS[icon]}</span>'
        f'<span class="mc-label">{label}</span></div><div class="mc-value">{value}</div>{body}</div>'
        for icon, colour, label, value, body in cards)
    st.markdown(f'<div class="mcards">{html_cards}</div>', unsafe_allow_html=True)


def race_story_chart(season, rr, rl, ranges, focus=None):
    """Every driver in team colour; a red ✕ marks where a retired car's race ended. Legend click hides / isolates drivers."""
    fig = go.Figure()
    last_lap = int(rl["lap"].max())
    n_cars = len(rr)
    teams_seen = {}
    for _, r in rr.iterrows():
        d = rl[rl["driver"] == r["code"]].dropna(subset=["pos"]).sort_values("lap")
        if d.empty:
            continue
        colour = team_colour_for(r["team"], season=season)
        dash = "dot" if teams_seen.get(r["team"]) else "solid"
        teams_seen[r["team"]] = True
        on = focus is None or team_short_name(r["team"]) == focus
        x = [0] + d["lap"].tolist()
        y = [r["grid"] if r["grid"] else n_cars] + d["pos"].tolist()
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=r["code"], opacity=1 if on else 0.13,
            line=dict(color=colour, width=(3.2 if focus else 2.2) if on else 1.4, dash=dash),
            customdata=[["Grid", ""]] + [[c or "—", fmt_laptime(t)] for c, t in zip(d["compound"], d["time"])],
            hovertemplate=f"<b>{esc(r['code'])}</b> · lap %{{x}}<br>P%{{y}} · %{{customdata[0]}} · %{{customdata[1]}}<extra></extra>"))
        if r["classified"]:
            fig.add_annotation(x=x[-1], y=y[-1], text=r["code"], xanchor="left", xshift=6, showarrow=False,
                               font=dict(size=10, color="#EEF2F8" if on else "#4A5566"))
        else:
            fig.add_trace(go.Scatter(
                x=[x[-1]], y=[y[-1]], mode="markers+text", showlegend=False, opacity=1 if on else 0.2,
                marker=dict(symbol="x", size=13, color=LOSS_RED, line=dict(width=2, color="#FFFFFF")),
                text=[r["code"]], textposition="middle right", textfont=dict(size=10, color="#FFB3B9"),
                hovertemplate=f"<b>{esc(r['code'])}</b> retired<br>Last lap completed: {int(x[-1])} · P{int(y[-1])}<br>{esc(r['status'])}<extra></extra>"))
    shade_neutralised(fig, ranges)
    style_fig(fig, 560, legend=False)
    fig.update_layout(margin=dict(l=8, r=8, t=30, b=8))
    fig.update_yaxes(autorange=False, range=[n_cars + 0.5, 0.5], dtick=1, title="Position")
    fig.update_xaxes(title="Lap (0 = starting grid)", range=[-0.5, last_lap + 3])
    show(fig, key="hp_story")


def grid_finish_list(season, rr, focus=None):
    """Compact two-column list (finishing order): grid slot → final position, with places gained or lost."""
    max_laps = int(rr["laps"].max()) if not rr.empty else 0
    rows = []
    for _, r in rr.iterrows():
        colour = team_colour_for(r["team"], season=season)
        dim = " dim" if focus and team_short_name(r["team"]) != focus else ""
        grid = f"P{int(r['grid'])}" if r["grid"] else "PL"
        if r["classified"]:
            pos_txt, fin = str(int(r["position"])), f"P{int(r['position'])}"
            moved = int(r["grid"] - r["position"]) if r["grid"] else None
            delta = ('<span class="gf-d eq">–</span>' if not moved else
                     f'<span class="gf-d up">▲{moved}</span>' if moved > 0 else f'<span class="gf-d down">▼{-moved}</span>')
            tip = f"{r['given']} {r['family']} · started {grid}, finished {fin}"
            if int(r["laps"]) < max_laps:
                tip += f" ({max_laps - int(r['laps'])} lap down)"
        else:
            pos_txt, fin = "✕", f"L{int(r['laps'])}"
            delta = '<span class="gf-d out">DNF</span>'
            tip = f"{r['given']} {r['family']} · started {grid}, retired on lap {int(r['laps'])} · {r['status']}"
        face = driver_headshot_uri(r["given"], r["family"], season, 70)
        rows.append(f'<div class="gf-row{dim}" style="--tc:{colour}" title="{esc(tip)}"><span class="gf-pos">{pos_txt}</span>'
                    f'<img src="{esc(face)}" alt=""><span class="gf-name"><b>{esc(r["code"])}</b><small>{esc(team_short_name(r["team"]))}</small></span>'
                    f'<span class="gf-move">{grid}<i>→</i>{fin}</span>{delta}</div>')
    per_col = (len(rows) + 1) // 2
    st.markdown(f'<div class="gf-card"><div class="card-title">Grid → finish</div>'
                f'<div class="gf-list" style="grid-template-rows:repeat({per_col},minmax(0,1fr))">{"".join(rows)}</div></div>',
                unsafe_allow_html=True)


def compound_laps(rl):
    """Laps driven on each compound (unknown compounds grouped as 'No data')."""
    comp = rl["compound"].where(rl["compound"].isin(list(COMPOUND_COLOURS)), "NO DATA")
    return rl.assign(comp=comp)


def tyre_usage_donut(rl):
    d = compound_laps(rl)
    counts = d["comp"].value_counts()
    order = [c for c in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "NO DATA"] if c in counts.index]
    fig = go.Figure(go.Pie(
        labels=[c.title() for c in order], values=[int(counts[c]) for c in order], hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=[COMPOUND_COLOURS.get(c, "#3A4354") for c in order], line=dict(color=SURFACE, width=2)),
        textinfo="percent", textposition=["inside" if counts[c] / counts.sum() >= 0.06 else "outside" for c in order],
        insidetextfont=dict(size=12, color="#0B0E14"), outsidetextfont=dict(size=11, color="#EEF2F8"),
        insidetextorientation="horizontal",
        hovertemplate="%{label}: %{value} laps (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{len(d):,}</b><br>laps", x=0.5, y=0.5, showarrow=False, font=dict(size=15, color="#EEF2F8"))
    style_fig(fig, 250)
    fig.update_layout(margin=dict(l=4, r=4, t=8, b=4),
                      legend=dict(orientation="v", x=1.0, y=0.5, xanchor="left", yanchor="middle", font=dict(size=11)))
    show(fig, key="hp_tyre_donut")


def team_compound_bars(season, rr, rl):
    d = compound_laps(rl)
    team_of = dict(zip(rr["code"], rr["team"]))
    d = d.assign(team=d["driver"].map(team_of)).dropna(subset=["team"])
    if d.empty:
        return
    share = d.groupby(["team", "comp"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0)
    order = list(dict.fromkeys(rr["team"]))  # best-placed team first
    order = [t for t in order if t in share.index]
    labels = [team_short_name(t) for t in order]
    fig = go.Figure()
    for comp in ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "NO DATA"]:
        if comp not in share.columns:
            continue
        vals = [float(share.loc[t, comp]) for t in order]
        fig.add_trace(go.Bar(
            y=labels, x=vals, orientation="h", name=comp.title(),
            marker=dict(color=COMPOUND_COLOURS.get(comp, "#3A4354"), line=dict(width=1.5, color=SURFACE)),
            text=[f"{v:.0%}" if v >= 0.12 else "" for v in vals], textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(size=10, color="#0B0E14"), showlegend=False,
            hovertemplate="%{y} · " + comp.title() + ": %{x:.0%} of laps<extra></extra>"))
    for i, t in enumerate(order):  # team logo at the end of each bar
        logo = image_uri(team_logo_file(t), 120)
        if not logo:
            continue
        fig.add_layout_image(dict(source=logo, xref="paper", yref="y", x=1.075, y=i, sizex=0.105, sizey=0.62,
                                  xanchor="center", yanchor="middle", sizing="contain", layer="above"))
    style_fig(fig, max(250, 27 * len(order) + 50), legend=False)
    fig.update_layout(barmode="stack", bargap=0.3, margin=dict(l=8, r=62, t=8, b=8))
    fig.update_xaxes(tickformat=".0%", range=[0, 1.0001], tickmode="array", tickvals=[0, 0.25, 0.5, 0.75, 1], title=None)
    fig.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    show(fig, key="hp_team_tyres")


def render_race_explorer(season, data, laps):
    cal = data["cal"]
    rounds = list(cal["round"])
    if not rounds:
        st.info("No races in this season yet.")
        return
    if st.session_state.get("hp_round") not in rounds:
        st.session_state.hp_round = rounds[-1]
    names = dict(zip(cal["round"], cal["race"]))

    def _step(delta):
        i = rounds.index(st.session_state.hp_round) + delta
        st.session_state.hp_round = rounds[max(0, min(len(rounds) - 1, i))]

    c_prev, c_sel, c_next = st.columns([1, 6, 1], vertical_alignment="bottom")
    c_prev.button("◀ Previous", on_click=_step, args=(-1,), width="stretch", disabled=st.session_state.hp_round == rounds[0])
    c_sel.selectbox("Grand Prix", rounds, key="hp_round", format_func=lambda r: f"Round {r} · {names[r]}")
    c_next.button("Next ▶", on_click=_step, args=(1,), width="stretch", disabled=st.session_state.hp_round == rounds[-1])

    rnd = st.session_state.hp_round
    race = cal.set_index("round").loc[rnd].to_dict() | {"round": rnd}
    rr = data["res"][data["res"]["round"] == rnd].sort_values("position").reset_index(drop=True)
    event = lap_event_for(race["race"], set(laps["event"])) if not laps.empty else None
    rl = sanitize_weather(laps[laps["event"] == event]) if event else pd.DataFrame(columns=laps.columns if not laps.empty else [])
    ranges = neutralised_ranges(rl) if not rl.empty else []

    race_header(season, race, rr, rl, ranges)
    section("Circuit & conditions", "satellite view of the venue · circuit facts · weather = median of all cars across the race")
    c_map, c_info, c_wx = st.columns([1.5, 0.8, 0.95], gap="small")
    with c_map:
        circuit_map(season, race, rr)
    with c_info:
        circuit_facts_column(race, rr)
    with c_wx:
        weather_tiles_column(rl)
    circuit_note(race)

    section("Podium")
    podium_cards(season, rr)
    events = key_moments(rr, rl, ranges) if not rl.empty else []
    if events:
        section("Key moments", "who led each lap, safety cars, pit waves, retirements · hover for details")
        k_chart, k_list = st.columns([1.75, 1], gap="medium")
        with k_chart:
            key_moments_chart(season, rr, rl, ranges, events)
        with k_list:
            moments_list(events)
    metric_cards(season, rr, rl, ranges)

    if rl.empty:
        st.info("Lap-by-lap data for this race is not in the Parquet warehouse yet, so the race story and tyre charts "
                "are hidden. Results-based sections are still shown below.")
    else:
        section("Race story", "position of every car, lap by lap · ✕ = where a car retired · shaded = safety car / VSC")
        teams = ["All teams"] + list(dict.fromkeys(team_short_name(t) for t in rr["team"]))
        if st.session_state.get("hp_story_focus") not in teams:
            st.session_state.hp_story_focus = "All teams"
        focus = st.segmented_control("Focus on a team", teams, key="hp_story_focus", label_visibility="collapsed")
        focus = None if focus in (None, "All teams") else focus
        s_chart, s_list = st.columns([1.75, 1], gap="medium")
        with s_chart:
            race_story_chart(season, rr, rl, ranges, focus)
        with s_list:
            grid_finish_list(season, rr, focus)

        section("Tyre strategy", "stints by compound in finishing order · right: share of laps on each compound")
        t_left, t_right = st.columns([1.6, 1], gap="medium")
        with t_left:
            n_teams = rr["team"].nunique()
            tyre_strategy_chart(season, rr, rl, height=250 + max(250, 27 * n_teams + 50) + 92)
        with t_right:
            st.markdown('<div class="card-title" style="margin-bottom:.2rem">All cars · share of laps</div>', unsafe_allow_html=True)
            tyre_usage_donut(rl)
            st.markdown('<div class="card-title" style="margin:.4rem 0 .2rem">By team</div>', unsafe_allow_html=True)
            team_compound_bars(season, rr, rl)

    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    classification_html(season, rr)


# ======================================================================
# 6. PAGE
# ======================================================================
if "hp_season" not in st.session_state:
    gs = st.session_state.get("global_season")
    st.session_state.hp_season = gs if gs in SEASONS else 2025
if "hp_view" not in st.session_state:
    st.session_state.hp_view = OVERVIEW


def _season_changed():
    st.session_state.global_season = st.session_state.hp_season
    st.session_state.pop("hp_round", None)


def _view_changed():
    if st.session_state.hp_view is None:
        st.session_state.hp_view = st.session_state.get("_hp_last_view", OVERVIEW)
    st.session_state._hp_last_view = st.session_state.hp_view


season = st.session_state.hp_season
with st.spinner("Loading season data…"):
    data = build_season(season)
    laps = season_laps(season)
done = len(data["cal"])
scheduled = load_scheduled_race_count(season)
complete = (scheduled is not None and done >= scheduled) or (scheduled is None and season < date.today().year)
logo = image_uri(PROJECT_ROOT / "assets" / "icons" / "f1_logo.png", 200)
progress = f'<div class="season-progress"><div style="width:{min(done / scheduled, 1) * 100 if scheduled else 100:.0f}%"></div></div>'
lap_pill = (f'<span class="pill"><span class="dot"></span>Lap data · {laps["event"].nunique()} races</span>' if not laps.empty
            else '<span class="pill"><span class="dot warn"></span>No lap data</span>')
st.markdown(f"""<div class="hero"><div class="hero-left">{f'<img class="hero-logo" src="{logo}" alt="">' if logo else ''}
  <div><div class="hero-title">Season <span>Review</span></div>
  <div class="hero-sub">Historical performance · results, championship and lap-by-lap race analysis</div></div></div>
  <div><div class="pills"><span class="pill">{season} season</span>
  <span class="pill">{'<span class="dot"></span>Complete' if complete else '<span class="dot warn"></span>In progress'} · {done}{'/' + str(scheduled) if scheduled else ''} rounds</span>
  {lap_pill}</div>{progress}</div></div>""".replace("\n", " "), unsafe_allow_html=True)

c_view, c_season, c_refresh = st.columns([3, 1.2, 1.1], vertical_alignment="center")
with c_view:
    st.segmented_control("View", [OVERVIEW, RACE_VIEW], key="hp_view", on_change=_view_changed, label_visibility="collapsed")
with c_season:
    st.selectbox("Season", SEASONS, key="hp_season", on_change=_season_changed, label_visibility="collapsed",
                 format_func=lambda y: f"{y} season")
with c_refresh:
    if st.button("↻ Refresh season data", width="stretch", help="Re-download race, qualifying and sprint results from the Jolpica API."):
        with st.spinner("Updating results…"):
            for fn in (fetch_api_results, load_qualifying_results, load_sprint_points):
                fn.clear()
            fetch_api_results(season, refresh=True)
            load_qualifying_results(season, refresh=True)
            load_sprint_points(season, refresh=True)
            for fn in (fetch_api_results, load_qualifying_results, load_sprint_points, build_season, pole_by_round):
                fn.clear()
        st.rerun()

if data["res"].empty:
    st.error(f"No race results are available for {season}. Try ↻ Refresh season data.")
    st.stop()

if (st.session_state.hp_view or OVERVIEW) == OVERVIEW:
    render_overview(season, data, complete, "hp_view", laps)
else:
    render_race_explorer(season, data, laps)

st.markdown('<div class="note" style="margin-top:1.5rem">Sources: race, qualifying and sprint results from the Jolpica (Ergast-compatible) API, '
            'cached in for1sight_warehouse; lap timing, tyres, track status and weather from the For1Sight Parquet warehouse '
            '(hf_laptimes.parquet, Race sessions).</div>', unsafe_allow_html=True)
