"""
Concrete Compressive Strength Predictor
A Streamlit web app around a Random Forest regression model.

Run locally:  streamlit run app.py
"""

import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------- page
st.set_page_config(
    page_title="Concrete Strength Predictor",
    page_icon="🧱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_bundle():
    """Load the saved {model, Scaler} bundle once and reuse it."""
    bundle = joblib.load("concrete_project_rf.pkl")
    return bundle["model"], bundle["Scaler"]

model, scaler = load_bundle()
FEATURE_ORDER = list(model.feature_names_in_)   # exact order the model expects

# ----------------------------------------------------------------------------- model facts (from notebook evaluation on the hold-out test set)
R2_SCORE = 0.884
MAE      = 3.75    # MPa
RMSE     = 5.69    # MPa
N_TRAIN  = 753
N_TEST   = 252

# ----------------------------------------------------------------------------- feature catalogue
# key, label, unit, min, max, default, help
FEATURES = [
    # --- Cementitious binders -------------------------------------------------
    ("cement", "Cement", "kg/m³", 100.0, 600.0, 281.0,
     "Portland cement — the primary binder. More cement generally raises strength."),
    ("blast_furnace_slag", "Blast furnace slag", "kg/m³", 0.0, 400.0, 74.0,
     "Ground granulated slag used to partly replace cement. Improves long-term "
     "strength and durability. Leave at 0 if your mix doesn't use it."),
    ("fly_ash", "Fly ash", "kg/m³", 0.0, 250.0, 54.0,
     "A fine coal by-product that partly replaces cement and improves workability "
     "and long-term strength. Leave at 0 if unused."),
    # --- Water & admixture ----------------------------------------------------
    ("water", "Water", "kg/m³", 100.0, 260.0, 182.0,
     "Mixing water. Too much water lowers strength — the water-to-binder ratio is "
     "the single biggest driver of concrete strength."),
    ("superplasticizer", "Superplasticizer", "kg/m³", 0.0, 40.0, 6.2,
     "A chemical admixture that keeps the mix workable while using less water, "
     "which raises strength. Leave at 0 if unused."),
    # --- Aggregates & curing --------------------------------------------------
    ("coarse_aggregate", "Coarse aggregate", "kg/m³", 750.0, 1200.0, 973.0,
     "Crushed stone or gravel — the structural skeleton of the concrete."),
    ("fine_aggregate ", "Fine aggregate", "kg/m³", 550.0, 1050.0, 773.0,
     "Sand that fills the gaps between the coarse aggregate."),
    ("age", "Curing age", "days", 1.0, 365.0, 28.0,
     "How long the concrete has cured. Strength keeps building over time; "
     "28 days is the standard testing age."),
]

# Observed ranges in the training data (for the 'typical range' captions)
OBSERVED = {
    "cement": (102, 540), "blast_furnace_slag": (0, 359), "fly_ash": (0, 200),
    "water": (122, 247), "superplasticizer": (0, 32), "coarse_aggregate": (801, 1145),
    "fine_aggregate ": (594, 993), "age": (1, 365),
}

GAUGE_MAX = 90.0  # MPa — covers the full dataset target range (≈2–83 MPa) with headroom

# Strength classes: (upper_bound, name, colour, what it's used for)
CLASSES = [
    (20,  "Low strength",        "#3f6fae",
     "Non-structural / lean concrete — fill, blinding, or kerbs. Not for load-bearing elements."),
    (40,  "Standard strength",   "#38a3a5",
     "General structural concrete — footings, ground slabs, and typical building elements."),
    (60,  "High strength",       "#f5b942",
     "High-strength concrete — columns, beams, bridge decks, and high-rise frames."),
    (80,  "Very high strength",  "#ef8f3c",
     "Very high-strength concrete — heavily loaded columns and precast / prestressed members."),
    (999, "Ultra-high strength", "#e0653f",
     "Ultra-high-strength concrete — specialised structural and precast applications."),
]

def classify(mpa: float):
    for upper, name, colour, use in CLASSES:
        if mpa < upper:
            return name, colour, use
    return CLASSES[-1][1], CLASSES[-1][2], CLASSES[-1][3]

# ----------------------------------------------------------------------------- gauge (signature element)
def polar(cx, cy, r, deg):
    rad = math.radians(deg)
    return cx + r * math.cos(rad), cy - r * math.sin(rad)

def arc_path(cx, cy, r, a0, a1):
    x0, y0 = polar(cx, cy, r, a0)
    x1, y1 = polar(cx, cy, r, a1)
    large = 1 if abs(a1 - a0) > 180 else 0
    sweep = 0 if a1 > a0 else 1
    return f"M {x0:.2f} {y0:.2f} A {r:.2f} {r:.2f} 0 {large} {sweep} {x1:.2f} {y1:.2f}"

def gauge_svg(value: float) -> str:
    """Semicircular instrument gauge. 180° (left, 0 MPa) → 0° (right, GAUGE_MAX)."""
    cx, cy, r = 175, 165, 132
    v = max(0.0, min(value, GAUGE_MAX))

    # value -> angle (180° on the left for 0, 0° on the right for max)
    def ang(mpa):
        return 180 - 180 * (min(mpa, GAUGE_MAX) / GAUGE_MAX)

    # coloured class bands
    bands = ""
    lo = 0
    for upper, _name, colour, _use in CLASSES:
        hi = min(upper, GAUGE_MAX)
        if hi <= lo:
            continue
        bands += (f'<path d="{arc_path(cx, cy, r, ang(lo), ang(hi))}" '
                  f'stroke="{colour}" stroke-width="20" fill="none" '
                  f'stroke-linecap="butt" opacity="0.92"/>')
        lo = hi
        if lo >= GAUGE_MAX:
            break

    # needle
    nx, ny = polar(cx, cy, r - 30, ang(v))
    name, colour, _use = classify(value)

    # min / max tick labels
    lx, ly = polar(cx, cy, r + 16, 180)
    rx, ry = polar(cx, cy, r + 16, 0)

    return f"""
<svg viewBox="0 0 350 210" width="100%" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Predicted strength gauge">
  <path d="{arc_path(cx, cy, r, 180, 0)}" stroke="rgba(255,255,255,0.06)"
        stroke-width="22" fill="none"/>
  {bands}
  <line x1="{cx}" y1="{cy}" x2="{nx:.2f}" y2="{ny:.2f}" stroke="#eef2f7"
        stroke-width="4" stroke-linecap="round"/>
  <circle cx="{cx}" cy="{cy}" r="9" fill="#eef2f7"/>
  <circle cx="{cx}" cy="{cy}" r="4" fill="{colour}"/>
  <text x="{lx:.0f}" y="{ly:.0f}" fill="#7f8a99" font-size="12"
        font-family="'JetBrains Mono',monospace" text-anchor="middle">0</text>
  <text x="{rx:.0f}" y="{ry:.0f}" fill="#7f8a99" font-size="12"
        font-family="'JetBrains Mono',monospace" text-anchor="middle">{int(GAUGE_MAX)}</text>
</svg>"""

# ----------------------------------------------------------------------------- composition bar
def composition_bar(vals: dict) -> str:
    parts = [
        ("Cement",            vals["cement"],             "#f5b942"),
        ("Slag",              vals["blast_furnace_slag"], "#e0973a"),
        ("Fly ash",           vals["fly_ash"],            "#c8852f"),
        ("Water",             vals["water"],              "#5ea9d6"),
        ("Superplasticizer",  vals["superplasticizer"],   "#9fd3ea"),
        ("Coarse aggregate",  vals["coarse_aggregate"],   "#6b7585"),
        ("Fine aggregate",    vals["fine_aggregate "],     "#8d97a6"),
    ]
    total = sum(p[1] for p in parts) or 1
    segs, legend = "", ""
    for name, val, colour in parts:
        pct = 100 * val / total
        if pct > 0:
            segs += f'<div style="width:{pct:.2f}%;background:{colour};" title="{name}: {val:.0f} kg/m³"></div>'
        legend += (f'<span class="legend-item"><span class="dot" style="background:{colour}"></span>'
                   f'{name}</span>')
    return f"""
<div class="comp-wrap">
  <div class="comp-bar">{segs}</div>
  <div class="legend">{legend}</div>
</div>"""

# ----------------------------------------------------------------------------- styles
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');
:root{
  --bg-0:#0b0e13; --bg-1:#12161d;
  --ink:#eef2f7; --ink-dim:#9aa6b5; --ink-faint:#7f8a99;
  --amber:#f7b955; --amber-deep:#e8932e; --steel:#5ea9d6;
  --border:rgba(255,255,255,0.09); --surface:rgba(255,255,255,0.035);
}

/* page background: deep graphite + faint blueprint grid */
[data-testid="stAppViewContainer"]{
  background:
    linear-gradient(180deg, rgba(247,185,85,0.05), transparent 240px),
    linear-gradient(rgba(255,255,255,0.018) 1px, transparent 1px) 0 0/28px 28px,
    linear-gradient(90deg, rgba(255,255,255,0.018) 1px, transparent 1px) 0 0/28px 28px,
    radial-gradient(1100px 520px at 80% -10%, #1a2230 0%, var(--bg-0) 60%);
  color:var(--ink);
}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stToolbar"]{visibility:hidden;}
.block-container{max-width:1240px; padding-top:2.2rem; padding-bottom:3rem;}

/* base type + force visible text everywhere */
html, body, [data-testid="stAppViewContainer"], p, span, label, div{
  font-family:'Inter',system-ui,sans-serif; color:var(--ink);
}
[data-testid="stMarkdownContainer"] p{color:var(--ink);}

/* ---------- hero ---------- */
.eyebrow{
  font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.28em;
  color:var(--amber); text-transform:uppercase; margin-bottom:.6rem;
}
.title{
  font-family:'Space Grotesk',sans-serif; font-weight:700; line-height:1.02;
  font-size:clamp(2.1rem,4.6vw,3.4rem); color:var(--ink); margin:0 0 .7rem;
  letter-spacing:-.02em;
}
.title .accent{color:var(--amber);}
.lede{font-size:1.04rem; color:var(--ink-dim); max-width:60ch; line-height:1.55; margin:0;}

.modelchips{display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.3rem;}
.chip{
  display:inline-flex; align-items:center; gap:.5rem; padding:.42rem .8rem;
  background:var(--surface); border:1px solid var(--border); border-radius:999px;
  font-size:.82rem; color:var(--ink-dim);
}
.chip b{font-family:'JetBrains Mono',monospace; color:var(--ink); font-weight:700;}
.chip .led{width:7px;height:7px;border-radius:50%;background:var(--amber);box-shadow:0 0 8px var(--amber);}

.rule{height:1px;background:var(--border);margin:2rem 0 1.6rem;}

/* ---------- section headers in the input column ---------- */
.sec{
  font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:1.02rem;
  color:var(--ink); margin:1.5rem 0 .4rem; display:flex; align-items:center; gap:.6rem;
}
.sec .num{
  font-family:'JetBrains Mono',monospace; font-size:.74rem; color:var(--bg-0);
  background:var(--amber); border-radius:5px; padding:.12rem .4rem; font-weight:700;
}
.sec-note{color:var(--ink-faint); font-size:.84rem; margin:.1rem 0 .2rem;}

/* ---------- number inputs ---------- */
[data-testid="stNumberInput"] label{
  min-height:2.5rem; align-items:flex-start;
}
[data-testid="stNumberInput"] label p{
  color:var(--ink) !important; font-weight:600 !important; font-size:.92rem !important;
  line-height:1.2;
}
[data-testid="stNumberInput"] input{
  background : white !important; color:black !important; caret-color:black !important;
  border:1px solid var(--border) !important; border-radius:9px !important;
  font-family:'JetBrains Mono',monospace !important; font-size:1rem !important;
}
[data-testid="stNumberInput"] input:focus{
  border-color:var(--amber) !important; box-shadow:0 0 0 2px rgba(247,185,85,0.22) !important;
}
[data-testid="stNumberInput"] button{
  background:rgba(255,255,255,0.04) !important; border-color:var(--border) !important;
  color:var(--ink-dim) !important;
}
[data-testid="stNumberInput"] button:hover{color:var(--amber) !important;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{
  color:var(--ink-faint) !important; font-family:'JetBrains Mono',monospace; font-size:.74rem;
}

/* ---------- predict button ---------- */
.stButton{margin-top:1.6rem;}
.stButton > button{
  width:100%; background:linear-gradient(135deg,var(--amber),var(--amber-deep));
  color:#1a130a; border:0; border-radius:11px; padding:.85rem 1rem;
  font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.02rem;
  letter-spacing:.01em; transition:transform .12s ease, box-shadow .12s ease;
  box-shadow:0 8px 26px rgba(247,185,85,0.24);
}
.stButton > button:hover{transform:translateY(-1px); box-shadow:0 12px 32px rgba(247,185,85,0.34);}
.stButton > button:active{transform:translateY(0);}

/* ---------- panels ---------- */
.panel{
  background:var(--surface); border:1px solid var(--border); border-radius:18px;
  padding:1.5rem 1.5rem 1.6rem; backdrop-filter:blur(8px);
}
.panel-title{
  font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.2em;
  text-transform:uppercase; color:var(--ink-faint); margin-bottom:.2rem;
}

/* result readout */
.readout{text-align:center; margin:-.3rem 0 .2rem;}
.readout .value{
  font-family:'JetBrains Mono',monospace; font-weight:700; color:var(--ink);
  font-size:3.4rem; line-height:1;
}
.readout .unit{font-family:'JetBrains Mono',monospace; color:var(--ink-dim); font-size:1.1rem; margin-left:.25rem;}
.classpill{
  display:inline-flex; align-items:center; gap:.5rem; margin-top:.7rem;
  padding:.4rem .9rem; border-radius:999px; font-weight:600; font-size:.92rem;
}
.use-note{color:var(--ink-dim); font-size:.92rem; line-height:1.5; margin-top:1rem; text-align:center;}

/* derived metric tiles */
.tiles{display:grid; grid-template-columns:1fr 1fr; gap:.7rem; margin-top:1.2rem;}
.tile{background:rgba(255,255,255,0.03); border:1px solid var(--border); border-radius:12px; padding:.85rem .9rem;}
.tile .k{font-size:.74rem; color:var(--ink-faint); text-transform:uppercase; letter-spacing:.08em;}
.tile .v{font-family:'JetBrains Mono',monospace; font-weight:700; color:var(--ink); font-size:1.35rem; margin-top:.15rem;}
.tile .s{font-size:.74rem; color:var(--ink-faint); margin-top:.1rem;}

/* composition bar */
.comp-wrap{margin-top:1.2rem;}
.comp-bar{display:flex; height:16px; border-radius:8px; overflow:hidden; border:1px solid var(--border);}
.comp-bar > div{height:100%;}
.legend{display:flex; flex-wrap:wrap; gap:.35rem .9rem; margin-top:.7rem;}
.legend-item{display:inline-flex; align-items:center; gap:.4rem; font-size:.76rem; color:var(--ink-dim);}
.legend-item .dot{width:9px;height:9px;border-radius:3px;display:inline-block;}

/* awaiting state */
.await{
  text-align:center; padding:2.4rem 1rem; color:var(--ink-faint);
}
.await .big{font-size:2.4rem; margin-bottom:.6rem;}
.await .t{font-family:'Space Grotesk',sans-serif; color:var(--ink-dim); font-size:1.05rem; font-weight:600;}

/* footer */
.foot{margin-top:2.4rem; padding-top:1.4rem; border-top:1px solid var(--border);
  color:var(--ink-faint); font-size:.82rem; line-height:1.6;}
.foot b{color:var(--ink-dim);}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- hero
st.markdown(f"""
<div class="eyebrow">Materials Lab · Regression Model</div>
<h1 class="title">Concrete Compressive<br><span class="accent">Strength</span> Predictor</h1>
<p class="lede">Enter a concrete mix design — the ingredients (in kilograms per cubic metre)
and how long it has cured — and get the predicted <b style="color:var(--ink)">compressive
strength in&nbsp;MPa</b>, the metric structural engineers use to rate concrete.</p>
<div class="modelchips">
  <span class="chip"><span class="led"></span>Random Forest Regressor</span>
  <span class="chip">Accuracy&nbsp;<b>R²&nbsp;{R2_SCORE:.2f}</b></span>
  <span class="chip">Typical error&nbsp;<b>±{MAE:.1f}&nbsp;MPa</b></span>
  <span class="chip">Trained on&nbsp;<b>{N_TRAIN}</b>&nbsp;mixes</span>
</div>
<div class="rule"></div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- layout
left, right = st.columns([1.12, 0.88], gap="large")

vals = {}
with left:
    st.markdown('<div class="panel-title">Mix design inputs</div>', unsafe_allow_html=True)

    groups = [
        ("1", "Cementitious binders", "The powders that react with water and harden.",
         ["cement", "blast_furnace_slag", "fly_ash"]),
        ("2", "Water & admixture", "Water content and the chemical that improves workability.",
         ["water", "superplasticizer"]),
        ("3", "Aggregates & curing", "Stone and sand by mass, plus curing time in days.",
         ["coarse_aggregate", "fine_aggregate ", "age"]),
    ]

    feat_by_key = {f[0]: f for f in FEATURES}
    for num, gtitle, gnote, keys in groups:
        st.markdown(f'<div class="sec"><span class="num">{num}</span>{gtitle}</div>'
                    f'<div class="sec-note">{gnote}</div>', unsafe_allow_html=True)
        cols = st.columns(len(keys), gap="medium")
        for col, key in zip(cols, keys):
            _, label, unit, vmin, vmax, vdef, helptxt = feat_by_key[key]
            with col:
                step = 1.0 if key == "age" else (0.1 if vmax <= 40 else 1.0)
                vals[key] = st.number_input(
                    label,
                    min_value=vmin, max_value=vmax, value=vdef, step=step,
                    help=helptxt, key=f"in_{key}",
                )
                olo, ohi = OBSERVED[key]
                st.caption(f"{unit}&nbsp;·&nbsp;typical {olo}–{ohi}")

    predict = st.button("Predict strength  →", type="primary")

# remember that a prediction has been requested at least once
if predict:
    st.session_state["has_pred"] = True

# ----------------------------------------------------------------------------- prediction + result
with right:
    if st.session_state.get("has_pred"):
        # assemble features in the exact order the model was trained on
        row = pd.DataFrame([[vals[k] for k in FEATURE_ORDER]], columns=FEATURE_ORDER)
        scaled = scaler.transform(row)
        strength = max(0.0, float(model.predict(scaled)[0]))   # strength can't be negative

        name, colour, use = classify(strength)
        binder = vals["cement"] + vals["blast_furnace_slag"] + vals["fly_ash"]
        wb = vals["water"] / binder if binder > 0 else 0.0

        # the whole result card is rendered in ONE markdown call so the panel
        # border wraps every element (Streamlit isolates each st.markdown block)
        st.markdown(f"""
<div class="panel">
  <div class="panel-title">Predicted result</div>
  {gauge_svg(strength)}
  <div class="readout">
    <span class="value">{strength:.1f}</span><span class="unit">MPa</span>
  </div>
  <div style="text-align:center;">
    <span class="classpill" style="background:{colour}22;color:{colour};
      border:1px solid {colour}55;">● {name}</span>
  </div>
  <div class="use-note">{use}</div>
  <div class="tiles">
    <div class="tile">
      <div class="k">Water / binder ratio</div>
      <div class="v">{wb:.2f}</div>
      <div class="s">lower → stronger</div>
    </div>
    <div class="tile">
      <div class="k">Total binder</div>
      <div class="v">{binder:.0f}</div>
      <div class="s">kg/m³ cementitious</div>
    </div>
  </div>
  <div class="panel-title" style="margin-top:1.5rem;">Mix composition by mass</div>
  {composition_bar(vals)}
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="panel">
  <div class="panel-title">Predicted result</div>
  <div class="await">
    <div class="big">🧱</div>
    <div class="t">Set your mix on the left,<br>then press <b>Predict strength</b>.</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- footer
st.markdown(f"""
<div class="foot">
<b>How to read this:</b> compressive strength is reported in megapascals (MPa). Higher MPa means the
concrete can carry more load before crushing. The model predicts the 28-day-equivalent strength for the
mix you enter; the colour band tells you which structural class it falls into.<br><br>
<b>Model:</b> Random Forest Regressor trained on the UCI Concrete Compressive Strength dataset
({N_TRAIN} training mixes, {N_TEST} held out for testing). Test-set accuracy: R² {R2_SCORE:.3f},
mean absolute error ±{MAE:.2f} MPa, RMSE {RMSE:.2f} MPa. Predictions are most reliable inside the
typical input ranges shown under each field.
</div>
""", unsafe_allow_html=True)
