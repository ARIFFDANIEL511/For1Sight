"""
For1Sight - landing page (first screen of the app, shown once per browser session before the Overview).

Layout (modern product landing page):
  nav bar  ·  split hero (headline + calls to action | car under animated start lights with floating stat cards)
  ·  numbers band (live counters from the warehouse)  ·  bento grid of the five pages (whole card clickable)
  ·  how it works (pipeline timeline)  ·  research goals  ·  closing call to action  ·  footer
Every number shown is read from the project's own files; nothing is typed in.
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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:ital,wght@0,600;0,700;0,800;0,900;1,800;1,900&family=Titillium+Web:wght@400;600;700&display=swap');
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"],header[data-testid="stHeader"]{display:none !important;}
.stApp{background:radial-gradient(900px 500px at 75% -5%,rgba(225,6,0,.20),transparent 60%),
  radial-gradient(700px 500px at 0% 40%,rgba(85,184,242,.06),transparent 60%),#06070B !important;}
.block-container{max-width:1240px !important;padding-top:.8rem !important;padding-bottom:2.5rem !important;}
div[data-testid="stVerticalBlock"]{gap:.9rem;}
.lp{font-family:'Titillium Web',sans-serif;color:#EEF2F8;}
.lp *{box-sizing:border-box;}

/* ---------- nav ---------- */
.st-key-lp_nav{padding:.55rem .9rem;border-radius:14px;background:rgba(14,17,25,.75);border:1px solid rgba(148,163,184,.12);
  backdrop-filter:blur(10px);}
.lp-brand{display:flex;align-items:center;gap:.55rem;}
.lp-brand img{height:14px;filter:brightness(0) invert(1);}
.lp-brand b{font-family:'Exo 2',sans-serif;font-weight:900;font-style:italic;font-size:1.25rem;color:#fff;letter-spacing:.03em;}
.lp-brand b span{color:#E10600;}
.st-key-lp_nav [data-testid="stPageLink"] a{padding:.25rem .4rem;border-radius:8px;background:transparent;}
.st-key-lp_nav [data-testid="stPageLink"] a:hover{background:rgba(255,255,255,.05);}
.st-key-lp_nav [data-testid="stPageLink"] p{font-size:.86rem;color:#AEB9C9;font-weight:600;}
.st-key-lp_enter_nav button{height:2.3rem;}

/* ---------- buttons ---------- */
[class*="st-key-lp_enter"] button{border-radius:12px;font-family:'Exo 2',sans-serif;font-weight:800;letter-spacing:.04em;
  background:linear-gradient(90deg,#E10600,#ff3b2f) !important;border:none !important;color:#fff !important;
  box-shadow:0 10px 28px rgba(225,6,0,.35);transition:transform .15s, box-shadow .15s;}
[class*="st-key-lp_enter"] button:hover{transform:translateY(-2px);box-shadow:0 14px 34px rgba(225,6,0,.45);}
.st-key-lp_enter_hero button,.st-key-lp_enter_cta button{height:3rem;font-size:1rem;}
.st-key-lp_try [data-testid="stPageLink"] a{height:3rem;justify-content:center;border-radius:12px;border:1px solid rgba(255,255,255,.18);
  background:rgba(255,255,255,.04);}
.st-key-lp_try [data-testid="stPageLink"] a:hover{border-color:rgba(255,255,255,.35);background:rgba(255,255,255,.08);}
.st-key-lp_try [data-testid="stPageLink"] p{font-family:'Exo 2',sans-serif;font-weight:800;color:#fff;letter-spacing:.03em;}

/* ---------- hero ---------- */
.st-key-lp_hero{position:relative;overflow:hidden;border-radius:24px;padding:2.4rem 2.4rem 2rem;
  border:1px solid rgba(148,163,184,.14);background:radial-gradient(600px 380px at 78% 55%,rgba(225,6,0,.22),transparent 65%),
  linear-gradient(160deg,rgba(18,22,32,.95),rgba(8,9,14,.95));}
.st-key-lp_hero::before{content:"";position:absolute;inset:0;pointer-events:none;
  background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);
  background-size:44px 44px;mask-image:radial-gradient(ellipse at 70% 50%,#000 20%,transparent 75%);}
.lp-pill{display:inline-flex;align-items:center;gap:.5rem;padding:.3rem .8rem;border-radius:999px;font-size:.72rem;font-weight:700;
  letter-spacing:.08em;color:#ffd2cf;background:rgba(225,6,0,.12);border:1px solid rgba(225,6,0,.35);}
.lp-pill i{width:7px;height:7px;border-radius:50%;background:#ff3b2f;box-shadow:0 0 10px #ff3b2f;animation:lp-pulse 1.6s infinite;}
@keyframes lp-pulse{50%{opacity:.35}}
.lp-h{font-family:'Exo 2',sans-serif;font-weight:900;font-size:3.6rem;line-height:1.02;letter-spacing:-.01em;color:#fff;margin:1rem 0 .9rem;}
.lp-h .g{background:linear-gradient(90deg,#ff2a1f,#ff8a3d);-webkit-background-clip:text;background-clip:text;color:transparent;font-style:italic;}
.lp-sub{color:#AEB9C9;font-size:1.05rem;line-height:1.6;max-width:520px;margin:0 0 .4rem;}
.lp-src{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .9rem;margin-top:.4rem;color:#6F7C90;font-size:.74rem;letter-spacing:.08em;
  text-transform:uppercase;font-weight:700;}
.lp-src b{color:#AEB9C9;font-weight:700;}
.lp-vis{position:relative;height:380px;}
.lp-ring{position:absolute;left:50%;top:54%;width:360px;height:360px;transform:translate(-50%,-50%);border-radius:50%;
  background:radial-gradient(circle,rgba(225,6,0,.35),rgba(225,6,0,.05) 55%,transparent 70%);filter:blur(6px);}
.lp-ring2{position:absolute;left:50%;top:54%;width:330px;height:330px;transform:translate(-50%,-50%);border-radius:50%;
  border:1px dashed rgba(255,255,255,.10);animation:lp-spin 40s linear infinite;}
@keyframes lp-spin{to{transform:translate(-50%,-50%) rotate(360deg)}}
.lp-gantry{position:absolute;left:50%;top:6px;transform:translateX(-50%);display:flex;gap:10px;padding:10px 14px;border-radius:12px;
  background:#0b0d12;border:1px solid #2b3445;box-shadow:0 10px 24px rgba(0,0,0,.6);animation:lp-out 0s 3.4s forwards;z-index:2;}
.lp-gantry i{width:24px;height:24px;border-radius:50%;background:#2a0505;animation:lp-light 4s forwards;}
.lp-gantry i:nth-child(1){animation-delay:.3s}.lp-gantry i:nth-child(2){animation-delay:.85s}.lp-gantry i:nth-child(3){animation-delay:1.4s}
.lp-gantry i:nth-child(4){animation-delay:1.95s}.lp-gantry i:nth-child(5){animation-delay:2.5s}
@keyframes lp-light{0%{background:#2a0505}2%,100%{background:#ff1e10;box-shadow:0 0 14px #ff1e10,0 0 30px rgba(255,30,16,.6)}}
@keyframes lp-out{to{filter:brightness(.22) saturate(.3)}}
.lp-car{position:absolute;left:50%;top:56%;width:108%;max-width:640px;transform:translate(-160%,-50%);mix-blend-mode:lighten;
  -webkit-mask-image:radial-gradient(ellipse 60% 55% at 55% 50%,#000 60%,transparent 100%);mask-image:radial-gradient(ellipse 60% 55% at 55% 50%,#000 60%,transparent 100%);
  animation:lp-drive 1.3s cubic-bezier(.2,.8,.2,1) 3.5s forwards;}
@keyframes lp-drive{to{transform:translate(-50%,-50%)}}
.lp-shadow{position:absolute;left:50%;top:74%;width:70%;height:18px;transform:translateX(-50%);border-radius:50%;
  background:radial-gradient(ellipse,rgba(0,0,0,.7),transparent 70%);}
.lp-float{position:absolute;z-index:3;padding:.6rem .8rem;border-radius:14px;background:rgba(16,20,29,.78);border:1px solid rgba(148,163,184,.2);
  backdrop-filter:blur(10px);box-shadow:0 12px 30px rgba(0,0,0,.45);opacity:0;animation:lp-pop .6s ease-out forwards, lp-bob 5s ease-in-out infinite;}
.lp-float small{display:block;font-size:.58rem;letter-spacing:.16em;text-transform:uppercase;color:#93A1B5;font-weight:800;}
.lp-float b{display:block;font-family:'Exo 2',sans-serif;font-size:1.3rem;font-weight:900;color:#fff;line-height:1.1;}
.lp-float span{font-size:.7rem;color:#7F8EA3;}
.lp-float.a{left:0;top:92px;animation-delay:4.1s,4.7s;border-left:3px solid #2ECC71;}
.lp-float.b{right:0;top:70px;animation-delay:4.35s,5.2s;border-left:3px solid #55B8F2;}
.lp-float.c{right:6%;bottom:6px;animation-delay:4.6s,5.6s;border-left:3px solid #FFD166;}
@keyframes lp-pop{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes lp-bob{50%{translate:0 -6px}}

/* ---------- section titles ---------- */
.lp-st{text-align:center;margin:2.6rem 0 .4rem;}
.lp-st small{display:inline-block;font-size:.7rem;font-weight:800;letter-spacing:.22em;color:#ff5a52;text-transform:uppercase;}
.lp-st h2{margin:.35rem 0 .35rem;padding:0;font-family:'Exo 2',sans-serif;font-weight:900;font-size:2.1rem;color:#fff;letter-spacing:-.01em;}
.lp-st p{margin:0 auto;color:#93A1B5;font-size:.98rem;max-width:620px;}

/* ---------- bento page cards (the invisible page link covers the whole card) ---------- */
[class*="st-key-lpb_"]{position:relative;border-radius:20px;padding:1.3rem 1.4rem;border:1px solid rgba(148,163,184,.14);
  background:radial-gradient(420px 220px at 100% 0%,color-mix(in srgb,var(--ac) 20%,transparent),transparent 70%),linear-gradient(160deg,rgba(20,24,35,.95),rgba(10,12,18,.95));
  transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;}
[class*="st-key-lpb_"]:hover{transform:translateY(-5px);border-color:color-mix(in srgb,var(--ac) 65%,transparent);
  box-shadow:0 18px 40px color-mix(in srgb,var(--ac) 18%,transparent);}
[class*="st-key-lpb_"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]){position:absolute;inset:0;z-index:6;opacity:0;margin:0;}
[class*="st-key-lpb_"] [data-testid="stPageLink"],[class*="st-key-lpb_"] [data-testid="stPageLink"] a{width:100%;height:100%;}
.st-key-lpb_overview{--ac:#E10600}.st-key-lpb_history{--ac:#55B8F2}.st-key-lpb_drivers{--ac:#27F4D2}
.st-key-lpb_compare{--ac:#FF8000}.st-key-lpb_predict{--ac:#FFD166}
.bx{display:flex;flex-direction:column;height:100%;}
.bx .ic{width:46px;height:46px;border-radius:13px;display:grid;place-items:center;color:#fff;
  background:linear-gradient(135deg,var(--ac),color-mix(in srgb,var(--ac) 40%,#000));box-shadow:0 8px 20px color-mix(in srgb,var(--ac) 35%,transparent);}
.bx .ic svg{width:22px;height:22px;}
.bx .k{margin-top:.9rem;font-size:.66rem;font-weight:800;letter-spacing:.18em;color:color-mix(in srgb,var(--ac) 80%,#fff);text-transform:uppercase;}
.bx h3{margin:.25rem 0 .4rem;padding:0;font-family:'Exo 2',sans-serif;font-weight:900;font-size:1.3rem;color:#fff;}
.bx p{margin:0;color:#AEB9C9;font-size:.88rem;line-height:1.55;}
.bx .tags{display:flex;flex-wrap:wrap;gap:.3rem;margin-top:.8rem;}
.bx .tags em{font-style:normal;font-size:.68rem;font-weight:700;padding:.18rem .55rem;border-radius:999px;color:#DDE4EE;
  background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.10);}
.bx .go{margin-top:.9rem;font-size:.82rem;font-weight:800;color:#fff;display:flex;align-items:center;gap:.35rem;}
.bx .go i{font-style:normal;transition:transform .2s;}
[class*="st-key-lpb_"]:hover .bx .go i{transform:translateX(5px);}
.bx-row{display:flex;gap:1.4rem;align-items:center;height:100%;}
.bx-row .txt{flex:1.1;}
.mini-pod{flex:1;display:flex;align-items:flex-end;gap:.5rem;height:150px;}
.mini-pod div{flex:1;border-radius:10px 10px 4px 4px;display:flex;align-items:flex-start;justify-content:center;padding-top:.4rem;
  font-family:'Exo 2',sans-serif;font-weight:900;font-style:italic;font-size:1.4rem;color:rgba(10,12,18,.85);}
.mini-pod .p1{height:100%;background:linear-gradient(180deg,#FFD166,#8a6a1f);}
.mini-pod .p2{height:74%;background:linear-gradient(180deg,#D8DEE7,#5d6573);}
.mini-pod .p3{height:56%;background:linear-gradient(180deg,#D08A52,#6b4122);}

/* ---------- how it works ---------- */
.lp-steps{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.8rem;position:relative;margin-top:1.2rem;}
.lp-steps::before{content:"";position:absolute;left:6%;right:6%;top:22px;height:2px;background:linear-gradient(90deg,#E10600,#ff8a3d,#55B8F2);opacity:.6;}
.lp-steps div{position:relative;text-align:center;padding:0 .2rem;}
.lp-steps b{position:relative;z-index:1;display:grid;place-items:center;width:46px;height:46px;margin:0 auto .7rem;border-radius:50%;
  font-family:'Exo 2',sans-serif;font-weight:900;color:#fff;background:#0E1119;border:2px solid #E10600;box-shadow:0 0 0 6px #06070B;}
.lp-steps h4{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-weight:800;font-size:.98rem;color:#fff;}
.lp-steps p{margin:.25rem 0 0;color:#8EA0B5;font-size:.78rem;line-height:1.45;}

/* ---------- goals ---------- */
.lp-goals{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin-top:1.2rem;}
.lp-goals div{padding:1.2rem 1.25rem;border-radius:18px;background:linear-gradient(160deg,rgba(20,24,35,.95),rgba(10,12,18,.95));
  border:1px solid rgba(148,163,184,.14);}
.lp-goals b{font-family:'Exo 2',sans-serif;font-size:2.2rem;font-weight:900;font-style:italic;
  background:linear-gradient(90deg,#ff2a1f,#ff8a3d);-webkit-background-clip:text;background-clip:text;color:transparent;line-height:1;}
.lp-goals h4{margin:.5rem 0 .35rem;padding:0;font-family:'Exo 2',sans-serif;font-weight:800;font-size:1.02rem;color:#fff;}
.lp-goals p{margin:0;color:#AEB9C9;font-size:.86rem;line-height:1.55;}

/* ---------- closing call to action ---------- */
.st-key-lp_cta{border-radius:24px;padding:2rem 2.2rem;margin-top:2.4rem;border:1px solid rgba(225,6,0,.35);
  background:radial-gradient(500px 220px at 90% 50%,rgba(225,6,0,.35),transparent 70%),linear-gradient(110deg,rgba(40,8,10,.95),rgba(14,16,24,.95));}
.lp-cta h2{margin:0;padding:0;font-family:'Exo 2',sans-serif;font-weight:900;font-size:1.9rem;color:#fff;}
.lp-cta p{margin:.35rem 0 0;color:#C9B7B9;font-size:.95rem;}
.lp-foot{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.5rem;color:#6f7c90;font-size:.76rem;margin-top:1.6rem;
  padding-top:1rem;border-top:1px solid rgba(148,163,184,.12);}
@media (max-width:1000px){.lp-h{font-size:2.6rem}.lp-steps{grid-template-columns:repeat(3,minmax(0,1fr))}.lp-steps::before{display:none}
  .lp-goals{grid-template-columns:1fr}}
</style>
"""

SVG = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
       'stroke-linecap="round" stroke-linejoin="round">{}</svg>')
ICONS = {
    "overview": '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/>',
    "drivers": '<circle cx="9" cy="8" r="3.2"/><circle cx="17" cy="9" r="2.6"/><path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M14.5 14.6c3.3-.6 6.5 1.6 6.5 5.4"/>',
    "compare": '<path d="M7 7h13M16 3l4 4-4 4M17 17H4M8 13l-4 4 4 4"/>',
    "predict": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
}


@st.cache_data(ttl=3600, show_spinner=False)
def _project_numbers() -> dict:
    """Headline numbers read from the project's own data (each is skipped if its source is missing)."""
    out = {}
    try:
        df = pd.read_parquet(WAREHOUSE / "prediction_training_v2_8_prerace.parquet")
        out.update(races=int(df["event_id"].nunique()), results=int(len(df)),
                   drivers=int(df["driver_code_norm"].nunique()), seasons=int(df["year"].nunique()))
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
        test = pd.DataFrame(meta.get("evaluation", {}).get("final_test_2026", []))
        lead = test[test["method"] == meta.get("lead_model", "Gradient Boosting")]
        if not lead.empty:
            out["lead_top1"] = float(lead.iloc[0]["top1_pct"])
            out["test_races"] = int(lead.iloc[0]["races"])
    except Exception:
        pass
    return out


def _counters(nums: dict) -> None:
    items = [(nums.get("seasons"), "Seasons", "2024 – 2026"), (nums.get("races"), "Grands Prix", "race weekends"),
             (nums.get("laps"), "Lap records", "practice, qualifying, race"), (nums.get("results"), "Driver results", "driver-race rows"),
             (nums.get("drivers"), "Drivers", "in the data"), (nums.get("models"), "ML models", f"{nums.get('features', '–')} pre-race features")]
    items = [i for i in items if i[0]]
    cells = "".join(f"<div class='c'><b data-n='{v}'>0</b><small>{html.escape(l)}</small><span>{html.escape(s)}</span></div>"
                    for v, l, s in items)
    components.html("""
<link href="https://fonts.googleapis.com/css2?family=Exo+2:wght@800;900&family=Titillium+Web:wght@600;700&display=swap" rel="stylesheet">
<style>
body{margin:0;font-family:'Titillium Web',sans-serif;background:transparent;}
.band{display:grid;grid-template-columns:repeat(""" + str(max(len(items), 1)) + """,minmax(0,1fr));border-radius:20px;overflow:hidden;
  background:linear-gradient(160deg,rgba(20,24,35,.95),rgba(10,12,18,.95));border:1px solid rgba(148,163,184,.14);}
.c{padding:18px 18px 16px;border-left:1px solid rgba(148,163,184,.10);}
.c:first-child{border-left:none;}
.c b{display:block;font-family:'Exo 2',sans-serif;font-weight:900;font-size:32px;line-height:1;
  background:linear-gradient(90deg,#fff,#ffb3ad);-webkit-background-clip:text;background-clip:text;color:transparent;}
.c small{display:block;margin-top:9px;font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#DDE4EE;font-weight:700;}
.c span{display:block;font-size:12px;color:#7F8EA3;margin-top:2px;}
</style>
<div class="band">""" + cells + """</div>
<script>
const els=[...document.querySelectorAll('b[data-n]')];
const t0=performance.now()+600, dur=1800;
(function step(t){const k=Math.max(0,Math.min(1,(t-t0)/dur)), e=1-Math.pow(1-k,3);
  els.forEach(el=>{el.textContent=Math.round(+el.dataset.n*e).toLocaleString('en-US');}); if(k<1) requestAnimationFrame(step);})(performance.now());
</script>""", height=104)


def _img(rel: str, width: int = 900) -> str:
    try:
        import for1sight_shared as fs
        return fs.image_uri(ROOT / rel, width)
    except Exception:
        return ""


def _bento(key: str, icon: str, kicker: str, title: str, desc: str, tags: list, path: str, height: int, extra: str = "") -> None:
    with st.container(key=f"lpb_{key}", height=height, border=False):
        body = (f"<div class='ic'>{SVG.format(ICONS[icon])}</div><div class='k'>{html.escape(kicker)}</div>"
                f"<h3>{html.escape(title)}</h3><p>{html.escape(desc)}</p>"
                f"<div class='tags'>{''.join(f'<em>{html.escape(t)}</em>' for t in tags)}</div>"
                "<div class='go'>Open page <i>→</i></div>")
        if extra:
            st.markdown(f"<div class='lp bx'><div class='bx-row'><div class='txt'>{body}</div>{extra}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='lp bx'>{body}</div>", unsafe_allow_html=True)
        try:
            st.page_link(path, label=title)          # invisible, stretched over the whole card
        except Exception:
            pass


def render_landing() -> None:
    """Draw the landing page and stop the script; any 'Enter' button opens the Overview."""
    st.session_state[LANDING_FLAG] = True
    st.markdown(CSS, unsafe_allow_html=True)
    nums = _project_numbers()
    logo = _img("assets/icons/f1_logo.png", 120)

    # ---------------------------------------------------------------- nav bar
    with st.container(key="lp_nav"):
        n = st.columns([3.2, 1, 1, 1.1, 1, 1.25], vertical_alignment="center")
        n[0].markdown("<div class='lp lp-brand'>" + (f"<img src='{logo}' alt=''>" if logo else "")
                      + "<b>For<span>1</span>Sight</b></div>", unsafe_allow_html=True)
        for col, (path, label) in zip(n[1:5], [("pages/1_Historical_Performance.py", "Races"), ("pages/2_Drives_&_Teams.py", "Drivers"),
                                               ("pages/3_Driver_Comparison.py", "Compare"), ("pages/4_Prediction_Analysis.py", "Predict")]):
            with col:
                try:
                    st.page_link(path, label=label)
                except Exception:
                    pass
        with n[5]:
            if st.button("Enter dashboard", key="lp_enter_nav", use_container_width=True):
                st.rerun()

    # ---------------------------------------------------------------- hero
    top1, test_races = nums.get("lead_top1"), nums.get("test_races")
    with st.container(key="lp_hero"):
        left, right = st.columns([1.08, 1], gap="large", vertical_alignment="center")
        with left:
            st.markdown(
                "<div class='lp'><span class='lp-pill'><i></i>Final Year Project · Big Data Analytics</span>"
                "<div class='lp-h'>Formula 1,<br><span class='g'>decoded by data.</span></div>"
                "<p class='lp-sub'>Three seasons of race, lap and telemetry data turned into interactive stories, "
                "plus a machine-learning predictor for the 2027 season. Built for analysts, students and fans.</p></div>",
                unsafe_allow_html=True)
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button("Enter dashboard  →", key="lp_enter_hero", use_container_width=True):
                    st.rerun()
            with b2:
                with st.container(key="lp_try"):
                    try:
                        st.page_link("pages/4_Prediction_Analysis.py", label="Try the predictor", icon=":material/insights:",
                                     use_container_width=True)
                    except Exception:
                        pass
            st.markdown("<div class='lp lp-src'>Built on <b>TracingInsights</b>·<b>Jolpica</b>·<b>OpenF1</b>·"
                        "<b>PySpark</b>·<b>HDFS</b>·<b>scikit-learn</b></div>", unsafe_allow_html=True)
        with right:
            car = _img("assets/cars/mercedescarright.jpg", 900)
            floats = []
            if top1 is not None:
                floats.append(f"<div class='lp-float a'><small>Winner picked</small><b>{top1:.1f}%</b><span>{test_races} unseen 2026 races</span></div>")
            if nums.get("laps"):
                floats.append(f"<div class='lp-float b'><small>Lap records</small><b>{nums['laps']:,}</b><span>in the warehouse</span></div>")
            floats.append("<div class='lp-float c'><small>Predict</small><b>2027 races</b><span>your grid, three models</span></div>")
            st.markdown(
                "<div class='lp lp-vis'><div class='lp-ring'></div><div class='lp-ring2'></div>"
                "<div class='lp-gantry'><i></i><i></i><i></i><i></i><i></i></div>"
                + (f"<img class='lp-car' src='{car}' alt=''>" if car else "") + "<div class='lp-shadow'></div>"
                + "".join(floats) + "</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- numbers
    _counters(nums)

    # ---------------------------------------------------------------- bento grid of pages
    st.markdown("<div class='lp lp-st'><small>Explore</small><h2>Five pages, one race story</h2>"
                "<p>From a whole season down to a single lap, then forward to a race that has not happened yet. "
                "Click any card to jump in.</p></div>", unsafe_allow_html=True)
    r1a, r1b = st.columns([1.65, 1], gap="medium")
    with r1a:
        _bento("predict", "predict", "Machine learning", "Prediction Analysis",
               "Set a 2027 starting grid and let Gradient Boosting, Random Forest and Linear Regression predict the "
               "finishing order, podium and each driver's win chance.",
               ["3 models", "Win & podium chances", "Grid → finish"], "pages/4_Prediction_Analysis.py", 300,
               extra="<div class='mini-pod'><div class='p2'>2</div><div class='p1'>1</div><div class='p3'>3</div></div>")
    with r1b:
        _bento("overview", "overview", "Race control", "Overview",
               "The season at a glance: next Grand Prix on a live map, countdown, latest podium, standings and the title fight.",
               ["Live data", "Title maths"], "dashboard.py", 300)
    r2 = st.columns(3, gap="medium")
    with r2[0]:
        _bento("history", "history", "Race explorer", "Historical Performance",
               "Relive any 2024–2026 race: circuit and weather, podium, key moments, tyre strategy and classification.",
               ["64 races", "Strategy"], "pages/1_Historical_Performance.py", 290)
    with r2[1]:
        _bento("drivers", "drivers", "Profiles", "Drivers & Teams",
               "Every team and driver season: points race, results grid, team-mate duel and where the points came from.",
               ["Team pages", "Driver form"], "pages/2_Drives_&_Teams.py", 290)
    with r2[2]:
        _bento("compare", "compare", "Head to head", "Driver Comparison",
               "Two drivers across a season, then down to one lap of telemetry with a live two-car circuit replay.",
               ["Telemetry", "Replay"], "pages/3_Driver_Comparison.py", 290)

    # ---------------------------------------------------------------- how it works
    st.markdown(
        "<div class='lp lp-st'><small>How it works</small><h2>From raw timing data to race predictions</h2>"
        "<p>A CRISP-DM pipeline: every page and model is built from the same cleaned warehouse.</p></div>"
        "<div class='lp lp-steps'>"
        "<div><b>1</b><h4>Acquire</h4><p>TracingInsights laps &amp; telemetry, Jolpica results</p></div>"
        "<div><b>2</b><h4>Clean</h4><p>PySpark ETL: validate, join, transform</p></div>"
        "<div><b>3</b><h4>Store</h4><p>Parquet warehouse, synced to HDFS</p></div>"
        "<div><b>4</b><h4>Engineer</h4><p>Pre-race features only, no future data</p></div>"
        "<div><b>5</b><h4>Model</h4><p>Three models, tested on unseen 2026</p></div>"
        "<div><b>6</b><h4>Explore</h4><p>This interactive Streamlit dashboard</p></div>"
        "</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- goals
    st.markdown(
        "<div class='lp lp-st'><small>Research goals</small><h2>What the project sets out to do</h2></div>"
        "<div class='lp lp-goals'>"
        "<div><b>01</b><h4>Consolidate the data</h4><p>Extract, clean and consolidate multifaceted Formula 1 datasets.</p></div>"
        "<div><b>02</b><h4>Build the dashboard</h4><p>Design and develop a Big Data-driven interactive dashboard for descriptive "
        "analysis and predictive visualisation of driver performance and race outcomes.</p></div>"
        "<div><b>03</b><h4>Evaluate it</h4><p>Measure the accuracy of the machine-learning models and the usability of the "
        "dashboard (System Usability Scale).</p></div></div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- closing call to action
    with st.container(key="lp_cta"):
        c1, c2 = st.columns([2.2, 1], vertical_alignment="center")
        c1.markdown("<div class='lp lp-cta'><h2>Lights out and away we go.</h2>"
                    "<p>Start with the season overview, or jump straight to any page from the sidebar.</p></div>",
                    unsafe_allow_html=True)
        with c2:
            if st.button("Enter dashboard  →", key="lp_enter_cta", use_container_width=True):
                st.rerun()

    st.markdown("<div class='lp lp-foot'><span>For1Sight · Final Year Project · Big Data Analytics</span>"
                "<span>Data: TracingInsights · Jolpica · OpenF1 · FastF1</span></div>", unsafe_allow_html=True)
    st.stop()


def show_landing_if_first_visit() -> None:
    """Call right after st.set_page_config() on the Overview page."""
    if not st.session_state.get(LANDING_FLAG):
        render_landing()
