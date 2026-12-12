"""
Data Analysis Dashboard
-----------------------
Upload any CSV (or use the bundled sample) and explore it with filters,
KPIs, trends, forecasts, breakdowns, distributions, correlations,
auto-generated insights and a data-quality check.

Run with:  streamlit run app.py
"""
import html
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Data Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_PATH = Path(__file__).parent / "sample_sales.csv"

# ---------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------
C = dict(
    bg="#0E1424", panel="#151C2E", panel2="#1B2540", line="#26314A",
    text="#E6EAF2", muted="#8D98B0", accent="#6C8CFF", teal="#2EC4B6",
    amber="#F4B860", rose="#F26D85", violet="#B58CFF", sky="#5BC0F8",
    pos="#3DD68C", neg="#FF6B6B",
)
COLORWAY = [C["accent"], C["teal"], C["amber"], C["rose"], C["violet"], C["sky"], "#A3D86B", "#FF9F6B"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#0E1424;--panel:#151C2E;--panel-2:#1B2540;--line:#26314A;--text:#E6EAF2;--muted:#8D98B0;
--accent:#6C8CFF;--pos:#3DD68C;--neg:#FF6B6B;--warn:#F4B860;}

.stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not(code):not(pre){
  font-family:'Manrope',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stAppDeployButton"], .stDeployButton{display:none !important;}
.block-container{padding-top:2.4rem;padding-bottom:4rem;max-width:1500px;}

/* sidebar */
[data-testid="stSidebar"]{background:#0A101D;border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"]{padding-top:1.4rem;}
.brand{display:flex;align-items:center;gap:.65rem;margin-bottom:1.2rem;}
.brand-mark{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;font-size:1.05rem;
  background:linear-gradient(135deg,#6C8CFF,#2EC4B6);}
.brand-name{font-weight:800;font-size:1.05rem;letter-spacing:-.01em;line-height:1.1;}
.brand-sub{font-size:.74rem;color:var(--muted);}
.side-h{font-weight:700;font-size:.8rem;color:var(--muted);margin:1.3rem 0 .4rem;}

/* hero */
.hero{display:flex;justify-content:space-between;align-items:flex-end;gap:1.5rem;flex-wrap:wrap;margin-bottom:1.4rem;}
.hero h1{font-size:2.05rem;font-weight:800;letter-spacing:-.025em;margin:0;padding:0;line-height:1.15;}
.hero p{color:var(--muted);margin:.35rem 0 0;font-size:.95rem;}
.chips{display:flex;gap:.5rem;flex-wrap:wrap;}
.chip{background:var(--panel);border:1px solid var(--line);color:var(--muted);border-radius:999px;
  padding:.32rem .8rem;font-size:.78rem;font-weight:600;}
.chip b{color:var(--text);font-weight:700;}

/* kpis */
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:.9rem;margin-bottom:1.5rem;}
.kpi{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:1rem 1.15rem 1.05rem;overflow:hidden;min-height:128px;}
.kpi-label{color:var(--muted);font-size:.82rem;font-weight:600;}
.kpi-value{font-size:1.95rem;font-weight:800;letter-spacing:-.025em;margin:.2rem 0 .45rem;
  font-variant-numeric:tabular-nums;line-height:1.15;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.kpi-meta{display:flex;align-items:center;gap:.5rem;font-size:.76rem;color:var(--muted);}
.chip-d{border-radius:6px;padding:.12rem .45rem;font-weight:700;font-size:.74rem;}
.chip-d.up{background:rgba(61,214,140,.14);color:var(--pos);}
.chip-d.down{background:rgba(255,107,107,.14);color:var(--neg);}
.chip-d.flat{background:rgba(141,152,176,.14);color:var(--muted);}
.spark{position:absolute;right:14px;top:16px;opacity:.95;}

/* cards (st.container with key "card*") */
[class*="st-key-card"]{background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:1.1rem 1.3rem .9rem;margin-bottom:.3rem;}
.card-title{font-weight:700;font-size:1.02rem;letter-spacing:-.01em;}
.card-sub{color:var(--muted);font-size:.8rem;margin:.1rem 0 .6rem;}

/* stat tiles */
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:.6rem;margin:.2rem 0 .8rem;}
.tile{background:var(--panel-2);border-radius:12px;padding:.65rem .85rem;}
.tile-v{font-weight:800;font-size:1.15rem;font-variant-numeric:tabular-nums;}
.tile-l{color:var(--muted);font-size:.74rem;font-weight:600;}

/* insights */
.insights{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:.9rem;}
.insight{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--accent);
  border-radius:14px;padding:.9rem 1.1rem;}
.insight.good{border-left-color:var(--pos);} .insight.warn{border-left-color:var(--warn);}
.insight.bad{border-left-color:var(--neg);}
.insight-t{font-weight:700;margin-bottom:.2rem;}
.insight-b{color:#B9C2D6;font-size:.9rem;line-height:1.5;}

/* tabs */
[data-baseweb="tab-list"]{gap:.25rem;border-bottom:1px solid var(--line);}
button[data-baseweb="tab"]{padding:.7rem 1rem;color:var(--muted);background:transparent;}
button[data-baseweb="tab"] p{font-weight:600;font-size:.93rem;}
button[data-baseweb="tab"][aria-selected="true"] p{color:var(--text);}
[data-baseweb="tab-highlight"]{background:var(--accent);height:3px;border-radius:3px;}
[data-baseweb="tab-border"]{display:none;}

/* widgets */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"],
[data-testid="stDateInput"] > div > div{background:var(--panel);border-color:var(--line);border-radius:10px;}
[data-baseweb="tag"]{background:rgba(108,140,255,.16);border-radius:6px;}
[data-baseweb="tag"] span{color:#C9D4FF;}
.stButton > button, .stDownloadButton > button{background:var(--panel-2);border:1px solid var(--line);
  border-radius:10px;color:var(--text);font-weight:600;}
.stButton > button:hover, .stDownloadButton > button:hover{border-color:var(--accent);color:#fff;}
[data-testid="stFileUploaderDropzone"]{background:var(--panel);border:1px dashed #3A4868;border-radius:12px;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--panel);}
[data-testid="stExpander"] summary{font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;}
hr{border-color:var(--line);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------
HOW = {"Sum": "sum", "Average": "mean", "Median": "median", "Max": "max", "Min": "min", "Count": "count"}
GRAINS = {"Auto": None, "Day": "D", "Week": "W", "Month": "MS", "Quarter": "QS", "Year": "YS"}
PRESETS = ["All time", "Last 30 days", "Last 90 days", "Last 6 months", "Last 12 months", "Year to date", "Custom"]
PREFER = ("sales", "revenue", "amount", "total", "profit", "income", "price", "cost", "value")
DATE_HINTS = ("date", "time", "day", "month", "period", "created", "updated")
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def esc(x):
    """Escape text for HTML and stop Streamlit treating $ as LaTeX."""
    return html.escape(str(x)).replace("$", "&#36;")


def nice(name):
    return str(name).replace("_", " ")


def fmt_num(v):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "–"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:,.2f}M"
    if float(v).is_integer() or a >= 1000:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def pct_delta(cur, prev):
    if prev is None or cur is None or pd.isna(prev) or pd.isna(cur) or prev == 0:
        return None
    return (cur - prev) / abs(prev) * 100


def period_label(ts, freq):
    if freq == "D":
        return f"{ts:%d %b %Y}"
    if freq == "W":
        return f"week ending {ts:%d %b %Y}"
    if freq == "MS":
        return f"{ts:%b %Y}"
    if freq == "QS":
        return f"Q{(ts.month - 1) // 3 + 1} {ts.year}"
    return f"{ts:%Y}"


def sparkline(vals, color, w=104, h=36):
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return ""
    if len(v) > 60:
        v = v[np.linspace(0, len(v) - 1, 60).astype(int)]
    lo, hi = v.min(), v.max()
    rng = (hi - lo) or 1.0
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 4 - (v - lo) / rng * (h - 10)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{h} {pts} {w - 2},{h}"
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<polygon points="{area}" fill="{color}" opacity="0.15"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-linejoin="round" stroke-linecap="round"/></svg>')


def kpi_card(label, value, delta=None, spark=None, sub="", color=None, unit="%"):
    chip = ""
    if delta is not None:
        cls = "up" if delta > 0.05 else "down" if delta < -0.05 else "flat"
        arrow = {"up": "▲", "down": "▼", "flat": "▬"}[cls]
        chip = f'<span class="chip-d {cls}">{arrow} {abs(delta):.1f}{unit}</span>'
    sp = sparkline(spark, color or C["accent"]) if spark is not None else ""
    return (f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>{sp}'
            f'<div class="kpi-value">{esc(value)}</div>'
            f'<div class="kpi-meta">{chip}<span>{esc(sub)}</span></div></div>')


def stat_tiles(items):
    cells = "".join(f'<div class="tile"><div class="tile-v">{esc(v)}</div><div class="tile-l">{esc(l)}</div></div>'
                    for l, v in items)
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


_card_n = 0


def card(title, sub=""):
    """A styled panel. Use as: with card('Title'): ..."""
    global _card_n
    _card_n += 1
    box = st.container(key=f"card{_card_n}")
    with box:
        head = f'<div class="card-title">{esc(title)}</div>'
        if sub:
            head += f'<div class="card-sub">{esc(sub)}</div>'
        st.markdown(head, unsafe_allow_html=True)
    return box


def style(fig, h=360, legend=True, time=False):
    fig.update_layout(
        height=h, margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, system-ui, sans-serif", color=C["muted"], size=12),
        colorway=COLORWAY, separators=".,",
        hoverlabel=dict(bgcolor=C["panel2"], bordercolor=C["line"], font=dict(color=C["text"])),
        legend=dict(orientation="h", y=1.1, x=0, title=None, bgcolor="rgba(0,0,0,0)"),
        showlegend=legend,
        hovermode="x unified" if time else "closest",
    )
    fig.update_xaxes(gridcolor="rgba(141,152,176,.10)", zeroline=False, linecolor=C["line"], title=None)
    fig.update_yaxes(gridcolor="rgba(141,152,176,.14)", zeroline=False, linecolor=C["line"], title=None)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def group_value(frame, dim, metric, how):
    out = frame.groupby(dim, observed=True)[metric].agg(how).rename("_value").reset_index()
    return out.sort_values("_value", ascending=False)


def period_series(frame, dcol, col, how, freq):
    s = frame.dropna(subset=[dcol]).set_index(dcol)[col].resample(freq).agg(how)
    return s


def linear_forecast(s, n, freq, window=24):
    """Linear-trend forecast with a 95% prediction band (indicative only)."""
    s = s.dropna()
    k = min(len(s), window)
    if k < 5:
        return None
    y = s.values[-k:].astype(float)
    x = np.arange(k, dtype=float)
    m, b = np.polyfit(x, y, 1)
    resid = y - (m * x + b)
    sd = np.sqrt((resid ** 2).sum() / (k - 2))
    fx = np.arange(k, k + n, dtype=float)
    fy = m * fx + b
    sxx = ((x - x.mean()) ** 2).sum()
    se = sd * np.sqrt(1 + 1 / k + (fx - x.mean()) ** 2 / sxx)
    lo, hi = fy - 1.96 * se, fy + 1.96 * se
    if y.min() >= 0:
        fy, lo = np.clip(fy, 0, None), np.clip(lo, 0, None)
    idx = pd.date_range(s.index[-1], periods=n + 1, freq=freq)[1:]
    return pd.DataFrame({"forecast": fy, "lo": lo, "hi": hi}, index=idx)


# ---------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------
def _try_dates(s, hinted):
    sample = s.dropna().astype(str).head(200)
    if sample.empty or sample.str.contains(r"\d").mean() < 0.9:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok = pd.to_datetime(sample, errors="coerce").notna().mean()
        if ok < (0.8 if hinted else 0.95):
            return None
        return pd.to_datetime(s, errors="coerce")


@st.cache_data(show_spinner="Reading file…")
def load_data(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    if df.shape[1] == 1:  # maybe a ; or tab separated file
        try:
            alt = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding_errors="replace")
            if alt.shape[1] > 1:
                df = alt
        except Exception:
            pass
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            df[col] = s.astype(str)
        elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            parsed = _try_dates(s, any(h in col.lower() for h in DATE_HINTS))
            if parsed is not None:
                df[col] = parsed
    return df


# ---------------------------------------------------------------
# SIDEBAR: DATA SOURCE
# ---------------------------------------------------------------
if "reset_n" not in st.session_state:
    st.session_state.reset_n = 0

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">📊</div><div>'
        '<div class="brand-name">Data Analysis</div><div class="brand-sub">Explore any CSV in seconds</div>'
        '</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="side-h">Data source</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload a CSV file", type="csv", label_visibility="collapsed")

if uploaded is not None:
    df = load_data(uploaded.getvalue())
    source_name = uploaded.name
    fid_base = f"{uploaded.name}:{uploaded.size}"
else:
    if not SAMPLE_PATH.exists():
        st.error("sample_sales.csv was not found next to app.py. Upload a CSV file to get started.")
        st.stop()
    df = load_data(SAMPLE_PATH.read_bytes())
    source_name = "Sample sales data"
    fid_base = "sample"
    with st.sidebar:
        st.caption("No file uploaded, so the sample sales data is shown. Upload any CSV, for example from Kaggle.")

if df.empty:
    st.error("This file has no rows. Try another CSV.")
    st.stop()

fid = f"{fid_base}:{st.session_state.reset_n}"


def K(name):
    return f"{fid}|{name}"


# column roles
num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().any()]
cat_cols = [c for c in df.columns
            if c not in num_cols and c not in date_cols and 2 <= df[c].nunique() <= 30]

# ---------------------------------------------------------------
# SIDEBAR: PERIOD, FILTERS, ANALYSIS
# ---------------------------------------------------------------
dcol = None
start = end = None
preset = "All time"
with st.sidebar:
    if date_cols:
        st.markdown('<div class="side-h">Period</div>', unsafe_allow_html=True)
        dcol = date_cols[0]
        if len(date_cols) > 1:
            dcol = st.selectbox("Date column", date_cols, key=K("dcol"))
        dmin, dmax = df[dcol].min().normalize(), df[dcol].max().normalize()
        preset = st.selectbox("Time range", PRESETS, key=K("preset"), label_visibility="collapsed")
        if preset == "All time":
            start, end = dmin, dmax
        elif preset == "Custom":
            picked = st.date_input("Custom range", (dmin.date(), dmax.date()), min_value=dmin.date(),
                                   max_value=dmax.date(), key=K("custom"))
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
            else:
                start, end = dmin, dmax
        else:
            end = dmax
            start = {
                "Last 30 days": dmax - pd.Timedelta(days=29),
                "Last 90 days": dmax - pd.Timedelta(days=89),
                "Last 6 months": dmax - pd.DateOffset(months=6) + pd.Timedelta(days=1),
                "Last 12 months": dmax - pd.DateOffset(months=12) + pd.Timedelta(days=1),
                "Year to date": pd.Timestamp(year=dmax.year, month=1, day=1),
            }[preset]
            start = max(start, dmin)

    st.markdown('<div class="side-h">Analyse</div>', unsafe_allow_html=True)
    metric = None
    how_name = "Sum"
    if num_cols:
        default = next((c for k in PREFER for c in num_cols if k in c.lower()), num_cols[0])
        metric = st.selectbox("Main number", num_cols, index=num_cols.index(default), key=K("metric"),
                              format_func=nice)
        how_name = st.selectbox("Combine values by", list(HOW), key=K("how"))
    grain_name = "Auto"
    if dcol:
        grain_name = st.selectbox("Time grain", list(GRAINS), key=K("grain"))

    filters = {}
    if cat_cols or metric:
        st.markdown('<div class="side-h">Filters</div>', unsafe_allow_html=True)
    for col in cat_cols[:6]:
        opts = sorted(df[col].dropna().unique().tolist(), key=str)
        picked = st.multiselect(nice(col), opts, key=K(f"f_{col}"), placeholder="All")
        if picked:
            filters[col] = picked
    num_range = None
    if metric and df[metric].nunique() > 1:
        lo_v, hi_v = float(df[metric].min()), float(df[metric].max())
        step = (hi_v - lo_v) / 200 or 1.0
        rng = st.slider(f"{nice(metric)} range", lo_v, hi_v, (lo_v, hi_v), step=step, key=K("range"))
        if rng != (lo_v, hi_v):
            num_range = rng

    def _reset():
        st.session_state.reset_n += 1

    st.button("Reset all filters", on_click=_reset, width="stretch")

how = HOW[how_name]
metric_label = nice(metric) if metric else ""
total_label = f"Total {metric_label}" if how == "sum" else f"{how_name} {metric_label}"

# ---------------------------------------------------------------
# APPLY FILTERS
# ---------------------------------------------------------------
base = df
for col, vals in filters.items():
    base = base[base[col].isin(vals)]
if num_range:
    base = base[(base[metric] >= num_range[0]) & (base[metric] <= num_range[1])]

cur, prev = base, None
if dcol and preset != "All time":
    in_cur = (base[dcol] >= start) & (base[dcol] < end + pd.Timedelta(days=1))
    cur = base[in_cur]
    length = (end - start) + pd.Timedelta(days=1)
    p_start, p_end = start - length, start
    prev = base[(base[dcol] >= p_start) & (base[dcol] < p_end)]
    if prev.empty:
        prev = None

if cur.empty:
    st.warning("No rows match the current filters. Widen the time range or clear a filter in the sidebar.")
    st.stop()

# time grain
freq = None
if dcol:
    freq = GRAINS[grain_name]
    if freq is None:
        valid = cur[dcol].dropna()
        span = (valid.max() - valid.min()).days if len(valid) else 0
        freq = "D" if span <= 45 else "W" if span <= 400 else "MS" if span <= 2200 else "QS"

series = None
if dcol and metric:
    series = period_series(cur, dcol, metric, how, freq)
    if how in ("sum", "count"):
        series = series.fillna(0)

n_filters = len(filters) + (1 if num_range else 0)

# ---------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------
chips = [f"<b>{len(cur):,}</b> of {len(df):,} rows"]
if dcol:
    v = cur[dcol].dropna()
    if len(v):
        chips.append(f"<b>{v.min():%d %b %Y}</b> to <b>{v.max():%d %b %Y}</b>")
chips.append(f"<b>{n_filters}</b> filter{'s' if n_filters != 1 else ''} active")
st.markdown(
    f'<div class="hero"><div><h1>Data Analysis Dashboard</h1>'
    f'<p>{esc(source_name)} · {df.shape[1]} columns · {len(num_cols)} numeric · '
    f'{len(cat_cols)} categorical{" · " + str(len(date_cols)) + " date" if date_cols else ""}</p></div>'
    f'<div class="chips">{"".join(f"<span class=chip>{c}</span>" for c in chips)}</div></div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------
# KPI STRIP
# ---------------------------------------------------------------
cards = []
if metric:
    cur_total = cur[metric].agg(how)
    prev_total = prev[metric].agg(how) if prev is not None else None
    sp_total = series.values if series is not None else None
    cards.append(kpi_card(total_label, fmt_num(cur_total), pct_delta(cur_total, prev_total), sp_total,
                          "vs previous period" if prev is not None else "selected period"))
    cur_avg = cur[metric].mean()
    prev_avg = prev[metric].mean() if prev is not None else None
    sp_avg = period_series(cur, dcol, metric, "mean", freq).values if dcol else None
    cards.append(kpi_card(f"Average {metric_label} per row", fmt_num(cur_avg), pct_delta(cur_avg, prev_avg),
                          sp_avg, "vs previous period" if prev is not None else "per record", color=C["teal"]))
    if cat_cols:
        dim0 = cat_cols[0]
        g0 = group_value(cur, dim0, metric, how)
        if len(g0) and g0["_value"].sum() != 0:
            top_name, top_val = g0.iloc[0][dim0], g0.iloc[0]["_value"]
            share = f"{top_val / g0['_value'].sum():.0%} of the total" if how in ("sum", "count") else fmt_num(top_val)
            cards.append(kpi_card(f"Top {nice(dim0)}", str(top_name), None, None, share))
    rev_col = next((c for c in num_cols if any(k in c.lower() for k in ("sales", "revenue")) and "profit" not in c.lower()), None)
    prof_col = next((c for c in num_cols if "profit" in c.lower()), None)
    if rev_col and prof_col:
        def margin(f):
            r = f[rev_col].sum()
            return f[prof_col].sum() / r * 100 if r else None
        m_cur = margin(cur)
        m_prev = margin(prev) if prev is not None else None
        sp_m = None
        if dcol:
            gp = cur.dropna(subset=[dcol]).set_index(dcol)[[rev_col, prof_col]].resample(freq).sum()
            sp_m = (gp[prof_col] / gp[rev_col].replace(0, np.nan) * 100).values
        cards.append(kpi_card("Profit margin", f"{m_cur:.1f}%" if m_cur is not None else "–",
                              (m_cur - m_prev) if (m_cur is not None and m_prev is not None) else None,
                              sp_m, "vs previous period" if prev is not None else "profit ÷ sales",
                              color=C["amber"], unit=" pp"))
sp_rows = cur.dropna(subset=[dcol]).set_index(dcol).resample(freq).size().values if dcol else None
cards.append(kpi_card("Records", f"{len(cur):,}", pct_delta(len(cur), len(prev)) if prev is not None else None,
                      sp_rows, "vs previous period" if prev is not None else "in selection", color=C["violet"]))
if not metric:
    missing_pct = cur.isna().sum().sum() / cur.size * 100
    cards.append(kpi_card("Columns", f"{df.shape[1]}", None, None, "in this file"))
    cards.append(kpi_card("Missing cells", f"{missing_pct:.1f}%", None, None, "of all values"))
st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------
# INSIGHT ENGINE
# ---------------------------------------------------------------
def build_insights():
    out = []  # (tone, title, body)
    m = metric_label
    if series is not None and len(series.dropna()) >= 6:
        v = series.dropna()
        k = max(len(v) // 3, 1)
        a, b = v.values[:k].mean(), v.values[-k:].mean()
        if a:
            ch = (b - a) / abs(a) * 100
            if abs(ch) < 3:
                out.append(("info", "Steady trend", f"{m} is broadly flat: the last third of the period is within {abs(ch):.1f}% of the first third."))
            else:
                word = "up" if ch > 0 else "down"
                out.append(("good" if ch > 0 else "bad", f"{m} is trending {word}",
                            f"The last third of the period is {abs(ch):.0f}% {'higher' if ch > 0 else 'lower'} than the first third."))
        pk, lw = v.idxmax(), v.idxmin()
        out.append(("info", "Best and weakest periods",
                    f"Peak was {period_label(pk, freq)} ({fmt_num(v.max())}). Lowest was {period_label(lw, freq)} ({fmt_num(v.min())})."))
        if v.mean():
            cv = v.std() / abs(v.mean()) * 100
            tone = "warn" if cv > 40 else "info"
            out.append((tone, "How volatile is it?",
                        f"Period-to-period variation is {cv:.0f}% of the average, which is {'high' if cv > 40 else 'moderate' if cv > 20 else 'low'}."))
    if metric:
        for dim in cat_cols[:2]:
            g = group_value(cur, dim, metric, how)
            tot = g["_value"].sum()
            if len(g) >= 2 and tot:
                top, low = g.iloc[0], g.iloc[-1]
                if how in ("sum", "count"):
                    sh = top["_value"] / tot * 100
                    two = g["_value"].head(2).sum() / tot * 100
                    out.append(("warn" if sh > 50 else "info", f"{nice(dim)} concentration",
                                f"{top[dim]} leads with {sh:.0f}% of {m}; the top two together make up {two:.0f}%. Weakest is {low[dim]} ({fmt_num(low['_value'])})."))
                else:
                    out.append(("info", f"{nice(dim)} comparison",
                                f"{top[dim]} is highest ({fmt_num(top['_value'])}) and {low[dim]} is lowest ({fmt_num(low['_value'])})."))
        s = cur[metric].dropna()
        if len(s) > 10:
            q1, q3 = s.quantile(.25), s.quantile(.75)
            iqr = q3 - q1
            n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            if n_out:
                out.append(("warn", "Unusual values",
                            f"{n_out} record{'s' if n_out != 1 else ''} ({n_out / len(s):.1%}) sit far outside the normal range of {m}. The largest is {fmt_num(s.max())}."))
        rev = next((c for c in num_cols if any(k in c.lower() for k in ("sales", "revenue")) and "profit" not in c.lower()), None)
        prof = next((c for c in num_cols if "profit" in c.lower()), None)
        if rev and prof and cat_cols:
            dim = cat_cols[1] if len(cat_cols) > 1 else cat_cols[0]
            gm = cur.groupby(dim, observed=True)[[rev, prof]].sum()
            gm = (gm[prof] / gm[rev].replace(0, np.nan) * 100).dropna().sort_values(ascending=False)
            if len(gm) >= 2:
                out.append(("good", f"Margin by {nice(dim)}",
                            f"{gm.index[0]} earns the best margin ({gm.iloc[0]:.1f}%). {gm.index[-1]} earns the lowest ({gm.iloc[-1]:.1f}%)."))
    if len(num_cols) >= 2:
        cm = cur[num_cols].corr().abs()
        pairs = [(cm.iloc[i, j], num_cols[i], num_cols[j]) for i in range(len(num_cols)) for j in range(i + 1, len(num_cols))]
        pairs = [p for p in pairs if not np.isnan(p[0])]
        if pairs:
            r, a_, b_ = max(pairs)
            real = cur[a_].corr(cur[b_])
            out.append(("info", "Strongest relationship",
                        f"{nice(a_)} and {nice(b_)} move {'together' if real > 0 else 'in opposite directions'} (correlation {real:.2f})."))
    miss = cur.isna().sum().sum() / cur.size * 100
    dup = int(cur.duplicated().sum())
    out.append(("good" if miss < 1 and dup == 0 else "warn", "Data quality",
                f"{miss:.1f}% of cells are empty and {dup} row{'s are' if dup != 1 else ' is'} duplicated."))
    return out


# ---------------------------------------------------------------
# TABS
# ---------------------------------------------------------------
tab_ov, tab_tr, tab_br, tab_di, tab_re, tab_in, tab_da = st.tabs(
    ["Overview", "Trends", "Breakdown", "Distribution", "Relationships", "Insights", "Data"])


def need_metric():
    if metric is None:
        st.info("This file has no numeric columns, so there is nothing to chart. See the Data tab.")
        return False
    return True


# ===== OVERVIEW =================================================
with tab_ov:
    if need_metric():
        left, right = st.columns([2, 1])
        with left:
            with card(f"{total_label} over time" if series is not None else f"Distribution of {metric_label}",
                      f"{how_name} by { {'D': 'day', 'W': 'week', 'MS': 'month', 'QS': 'quarter', 'YS': 'year'}[freq]}" if series is not None else ""):
                if series is not None:
                    fig = go.Figure()
                    fig.add_scatter(x=series.index, y=series.values, name=metric_label, mode="lines",
                                    line=dict(color=C["accent"], width=2.4), fill="tozeroy",
                                    fillcolor="rgba(108,140,255,.12)")
                    if len(series) >= 6:
                        roll = series.rolling(3, min_periods=1).mean()
                        fig.add_scatter(x=roll.index, y=roll.values, name="3-period average", mode="lines",
                                        line=dict(color=C["amber"], width=1.8, dash="dot"))
                    show(style(fig, 340, time=True))
                else:
                    show(style(px.histogram(cur, x=metric, nbins=30, color_discrete_sequence=[C["accent"]]), 340, legend=False))
        with right:
            if cat_cols:
                dim = cat_cols[0]
                g = group_value(cur, dim, metric, how)
                g = g[g["_value"] > 0]
                with card(f"{total_label} by {nice(dim)}", "Share of the selection"):
                    if g.empty:
                        st.info("Shares need positive values.")
                    else:
                        fig = px.pie(g, names=dim, values="_value", hole=0.64)
                        fig.update_traces(textinfo="none", marker=dict(line=dict(color=C["panel"], width=3)),
                                          hovertemplate="%{label}<br>%{value:,.2f} (%{percent})<extra></extra>")
                        fig.add_annotation(text=f"<b>{fmt_num(g['_value'].sum())}</b>", showarrow=False,
                                           font=dict(size=22, color=C["text"]))
                        fig.update_layout(legend=dict(orientation="h", y=-0.05))
                        show(style(fig, 340))
            else:
                with card("Summary statistics", metric_label):
                    s = cur[metric]
                    stat_tiles([("Mean", fmt_num(s.mean())), ("Median", fmt_num(s.median())),
                                ("Std dev", fmt_num(s.std())), ("Max", fmt_num(s.max()))])

        if cat_cols:
            dims = cat_cols[1:3] if len(cat_cols) > 1 else cat_cols[:1]
            cols = st.columns(len(dims))
            for c_, dim in zip(cols, dims):
                with c_:
                    g = group_value(cur, dim, metric, how).head(10).sort_values("_value")
                    with card(f"{total_label} by {nice(dim)}", "Ranked, top 10"):
                        fig = px.bar(g, x="_value", y=dim, orientation="h", text=g["_value"].map(fmt_num))
                        fig.update_traces(marker_color=C["accent"], textposition="outside", cliponaxis=False,
                                          hovertemplate="%{y}: %{x:,.2f}<extra></extra>")
                        fig.update_yaxes(type="category")
                        show(style(fig, 300, legend=False))

        a, b = st.columns([1.3, 1])
        with a:
            with card(f"Top 5 records by {metric_label}", "Largest single rows in the selection"):
                st.dataframe(cur.nlargest(5, metric), hide_index=True, width="stretch",
                             column_config={c: st.column_config.DatetimeColumn(c, format="YYYY-MM-DD") for c in date_cols})
        with b:
            with card("Quick insights", "More in the Insights tab"):
                for tone, title, body in build_insights()[:3]:
                    st.markdown(f'<div class="insight {tone}" style="margin-bottom:.6rem"><div class="insight-t">{esc(title)}</div>'
                                f'<div class="insight-b">{esc(body)}</div></div>', unsafe_allow_html=True)

# ===== TRENDS ===================================================
with tab_tr:
    if need_metric():
        if not dcol:
            st.info("No date column was detected in this file, so trend charts are not available.")
        else:
            with card(f"{total_label} over time", "Add a moving average, split by a category, or project the trend forward"):
                c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
                kind = c1.segmented_control("Chart type", ["Line", "Area", "Bar"], default="Line", key=K("kind"))
                split = c2.selectbox("Split by", ["None"] + cat_cols, key=K("split"), format_func=nice)
                roll_n = c3.slider("Moving average (periods)", 1, 12, 3, key=K("roll"))
                horizon = c4.slider("Forecast (periods)", 0, 24, 0, key=K("horizon"))
                kind = kind or "Line"
                fig = go.Figure()
                if split == "None":
                    if kind == "Bar":
                        fig.add_bar(x=series.index, y=series.values, name=metric_label, marker_color=C["accent"])
                    else:
                        fig.add_scatter(x=series.index, y=series.values, name=metric_label, mode="lines+markers" if len(series) < 40 else "lines",
                                        line=dict(color=C["accent"], width=2.4),
                                        fill="tozeroy" if kind == "Area" else None, fillcolor="rgba(108,140,255,.14)")
                    if roll_n > 1:
                        roll = series.rolling(roll_n, min_periods=1).mean()
                        fig.add_scatter(x=roll.index, y=roll.values, name=f"{roll_n}-period average", mode="lines",
                                        line=dict(color=C["amber"], width=2, dash="dot"))
                    if horizon:
                        fc = linear_forecast(series, horizon, freq)
                        if fc is None:
                            st.caption("Not enough periods to forecast. At least 5 are needed.")
                        else:
                            fig.add_scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc["hi"]) + list(fc["lo"][::-1]),
                                            fill="toself", fillcolor="rgba(46,196,182,.14)", line=dict(width=0),
                                            hoverinfo="skip", name="95% range")
                            fig.add_scatter(x=fc.index, y=fc["forecast"], name="Forecast", mode="lines",
                                            line=dict(color=C["teal"], width=2.4, dash="dash"))
                else:
                    gs = (cur.dropna(subset=[dcol]).groupby([pd.Grouper(key=dcol, freq=freq), split], observed=True)[metric]
                          .agg(how).reset_index())
                    if kind == "Bar":
                        fig = px.bar(gs, x=dcol, y=metric, color=split, barmode="stack")
                    elif kind == "Area":
                        fig = px.area(gs, x=dcol, y=metric, color=split)
                    else:
                        fig = px.line(gs, x=dcol, y=metric, color=split)
                    if horizon or roll_n > 1:
                        st.caption("Moving average and forecast are shown when the chart is not split.")
                show(style(fig, 400, time=True))
                if horizon and split == "None":
                    st.caption("The forecast extends a straight-line trend fitted to the most recent periods. "
                               "Use it as a rough guide, not a prediction.")

            a, b = st.columns(2)
            with a:
                with card("Growth vs the previous period", "Percentage change from one period to the next"):
                    gr = series.pct_change().replace([np.inf, -np.inf], np.nan) * 100
                    gr = gr.dropna()
                    if gr.empty:
                        st.info("Not enough periods to calculate growth.")
                    else:
                        fig = go.Figure(go.Bar(x=gr.index, y=gr.values,
                                               marker_color=[C["pos"] if x >= 0 else C["neg"] for x in gr.values],
                                               hovertemplate="%{x|%d %b %Y}: %{y:+.1f}%<extra></extra>"))
                        fig.update_yaxes(ticksuffix="%")
                        show(style(fig, 300, legend=False))
            with b:
                with card("Cumulative total", "Running total across the period"):
                    if how in ("sum", "count"):
                        cum = series.cumsum()
                        fig = go.Figure(go.Scatter(x=cum.index, y=cum.values, mode="lines", line=dict(color=C["teal"], width=2.4),
                                                   fill="tozeroy", fillcolor="rgba(46,196,182,.12)"))
                        show(style(fig, 300, legend=False, time=True))
                    else:
                        st.info("A running total only makes sense when values are combined by Sum or Count.")

            a, b = st.columns(2)
            valid = cur.dropna(subset=[dcol])
            with a:
                with card("By day of the week", f"{how_name} of {metric_label}"):
                    if valid[dcol].dt.normalize().nunique() >= 7:
                        wd = valid.groupby(valid[dcol].dt.day_name())[metric].agg(how).reindex(WEEKDAYS)
                        fig = go.Figure(go.Bar(x=wd.index, y=wd.values, marker_color=C["violet"]))
                        show(style(fig, 280, legend=False))
                    else:
                        st.info("At least a week of data is needed.")
            with b:
                with card("By month of the year", f"{how_name} of {metric_label}"):
                    if valid[dcol].dt.to_period("M").nunique() >= 2:
                        mo = valid.groupby(valid[dcol].dt.month_name())[metric].agg(how).reindex(MONTHS).dropna()
                        fig = go.Figure(go.Bar(x=mo.index, y=mo.values, marker_color=C["sky"]))
                        show(style(fig, 280, legend=False))
                    else:
                        st.info("At least two months of data are needed.")

            if cat_cols:
                with card("Heatmap: category by month", "Spot which segments are strong in which months"):
                    hm_dim = st.selectbox("Category", cat_cols, key=K("hm_dim"), format_func=nice)
                    t = valid.assign(_m=valid[dcol].dt.to_period("M").dt.to_timestamp())
                    pv = t.pivot_table(index=hm_dim, columns="_m", values=metric, aggfunc=how)
                    if pv.shape[1] >= 2:
                        fig = px.imshow(pv.values, x=[f"{d:%b %Y}" for d in pv.columns], y=[str(i) for i in pv.index],
                                        aspect="auto", color_continuous_scale=[[0, C["panel2"]], [1, C["accent"]]])
                        fig.update_layout(coloraxis_colorbar=dict(title=None, thickness=10))
                        show(style(fig, 260 + 18 * len(pv), legend=False))
                    else:
                        st.info("At least two months of data are needed.")

# ===== BREAKDOWN ================================================
with tab_br:
    if need_metric():
        if not cat_cols:
            st.info("No category columns were found. A category column has between 2 and 30 distinct values.")
        else:
            with card("Compare segments", "Choose how to slice the data"):
                c1, c2, c3 = st.columns(3)
                dim = c1.selectbox("Group by", cat_cols, key=K("br_dim"), format_func=nice)
                others = [c for c in cat_cols if c != dim]
                dim2 = c2.selectbox("Then by (optional)", ["None"] + others, key=K("br_dim2"), format_func=nice)
                top_n = c3.slider("Show top", 3, 20, 10, key=K("br_top"))
            g = group_value(cur, dim, metric, how)
            gpos = g[g["_value"] > 0]

            a, b = st.columns(2)
            with a:
                with card("Pareto: who drives the total?", "Bars show each segment; the line shows the running share"):
                    if how in ("sum", "count") and len(gpos) >= 2:
                        p = gpos.head(top_n).copy()
                        p["_cum"] = p["_value"].cumsum() / gpos["_value"].sum() * 100
                        fig = make_subplots(specs=[[{"secondary_y": True}]])
                        fig.add_bar(x=p[dim].astype(str), y=p["_value"], marker_color=C["accent"], name=metric_label)
                        fig.add_scatter(x=p[dim].astype(str), y=p["_cum"], mode="lines+markers", name="Cumulative share",
                                        line=dict(color=C["amber"], width=2.2), secondary_y=True)
                        fig.update_yaxes(range=[0, 105], ticksuffix="%", secondary_y=True, showgrid=False)
                        show(style(fig, 340))
                    else:
                        st.info("Pareto charts need Sum or Count with at least two segments.")
            with b:
                with card("Treemap", "Area is proportional to value"):
                    gt = cur.groupby([dim] + ([dim2] if dim2 != "None" else []), observed=True)[metric].agg(how).reset_index()
                    gt = gt[gt[metric] > 0]
                    if gt.empty:
                        st.info("A treemap needs positive values.")
                    else:
                        fig = px.treemap(gt, path=[dim] + ([dim2] if dim2 != "None" else []), values=metric,
                                         color_discrete_sequence=COLORWAY)
                        fig.update_traces(marker=dict(line=dict(color=C["panel"], width=2)), textfont=dict(color="#fff"))
                        show(style(fig, 340, legend=False))

            if dcol:
                with card(f"{nice(dim)} over time", "How each segment contributes period by period"):
                    keep = g.head(top_n)[dim].tolist()
                    gs = (cur[cur[dim].isin(keep)].dropna(subset=[dcol])
                          .groupby([pd.Grouper(key=dcol, freq=freq), dim], observed=True)[metric].agg(how).reset_index())
                    mode = st.segmented_control("Show as", ["Stacked", "Share of total", "Lines"], default="Stacked", key=K("br_mode")) or "Stacked"
                    if mode == "Lines":
                        fig = px.line(gs, x=dcol, y=metric, color=dim)
                    else:
                        fig = px.bar(gs, x=dcol, y=metric, color=dim, barmode="stack")
                        if mode == "Share of total":
                            fig.update_layout(barnorm="percent")
                            fig.update_yaxes(ticksuffix="%")
                    show(style(fig, 360, time=True))

            with card(f"Leaderboard by {nice(dim)}", "Sortable summary of every segment"):
                lb = cur.groupby(dim, observed=True)[metric].agg(["count", "sum", "mean", "median", "max"]).reset_index()
                val = g.set_index(dim)["_value"]
                lb["relative_share"] = lb[dim].map(val) / val.abs().sum() * 100
                lb = lb.sort_values("relative_share", ascending=False)
                lb.columns = [dim, "Rows", "Total", "Average", "Median", "Max", "Share of selection"]
                st.dataframe(lb, hide_index=True, width="stretch", column_config={
                    "Share of selection": st.column_config.ProgressColumn(
                        "Share of selection", format="%.1f%%", min_value=0, max_value=100),
                    "Total": st.column_config.NumberColumn(format="%,.2f"),
                    "Average": st.column_config.NumberColumn(format="%,.2f"),
                    "Median": st.column_config.NumberColumn(format="%,.2f"),
                    "Max": st.column_config.NumberColumn(format="%,.2f"),
                })

# ===== DISTRIBUTION =============================================
with tab_di:
    if need_metric():
        with card("Distribution", "How values are spread, and where the unusual ones are"):
            c1, c2, c3 = st.columns(3)
            dcol_n = c1.selectbox("Column", num_cols, index=num_cols.index(metric), key=K("di_col"), format_func=nice)
            di_split = c2.selectbox("Colour by", ["None"] + cat_cols, key=K("di_split"), format_func=nice)
            bins = c3.slider("Bins", 5, 80, 30, key=K("di_bins"))
            s = cur[dcol_n].dropna()
            q1, q3 = s.quantile(.25), s.quantile(.75)
            iqr = q3 - q1
            n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            stat_tiles([("Mean", fmt_num(s.mean())), ("Median", fmt_num(s.median())), ("Std dev", fmt_num(s.std())),
                        ("Min", fmt_num(s.min())), ("95th percentile", fmt_num(s.quantile(.95))), ("Max", fmt_num(s.max())),
                        ("Skew", f"{s.skew():.2f}"), ("Outliers", f"{n_out:,}")])
            fig = px.histogram(cur, x=dcol_n, nbins=bins, marginal="box",
                               color=None if di_split == "None" else di_split, barmode="overlay", opacity=0.8,
                               color_discrete_sequence=COLORWAY)
            fig.update_traces(marker_line_width=0, selector=dict(type="histogram"))
            show(style(fig, 420))
        if cat_cols:
            with card(f"{nice(dcol_n)} by category", "Box plots show the median, the middle 50% and outliers"):
                bx = st.selectbox("Category", cat_cols, key=K("di_box"), format_func=nice)
                fig = px.box(cur, x=bx, y=dcol_n, color=bx, color_discrete_sequence=COLORWAY, points="outliers")
                show(style(fig, 380, legend=False))

# ===== RELATIONSHIPS ============================================
with tab_re:
    if len(num_cols) < 2:
        st.info("At least two numeric columns are needed to compare relationships.")
    else:
        with card("Scatter plot", "Does one number move with another?"):
            c1, c2, c3, c4 = st.columns(4)
            x_col = c1.selectbox("X axis", num_cols, index=0, key=K("sc_x"), format_func=nice)
            y_default = 1 if len(num_cols) > 1 else 0
            if metric in num_cols and metric != x_col:
                y_default = num_cols.index(metric)
            y_col = c2.selectbox("Y axis", num_cols, index=y_default, key=K("sc_y"), format_func=nice)
            colour = c3.selectbox("Colour by", ["None"] + cat_cols, key=K("sc_c"), format_func=nice)
            size = c4.selectbox("Size by", ["None"] + num_cols, key=K("sc_s"), format_func=nice)
            pts = cur.dropna(subset=[x_col, y_col])
            if size != "None":
                pts = pts[pts[size].fillna(0) > 0]
            shown = pts.sample(4000, random_state=0) if len(pts) > 4000 else pts
            fig = px.scatter(shown, x=x_col, y=y_col, color=None if colour == "None" else colour,
                             size=None if size == "None" else size, opacity=0.72, color_discrete_sequence=COLORWAY)
            if len(pts) > 2 and pts[x_col].nunique() > 1:
                m_, b_ = np.polyfit(pts[x_col], pts[y_col], 1)
                xs = np.array([pts[x_col].min(), pts[x_col].max()])
                fig.add_scatter(x=xs, y=m_ * xs + b_, mode="lines", name="Trend line",
                                line=dict(color=C["amber"], width=2, dash="dash"))
                r = pts[x_col].corr(pts[y_col])
                st.caption(f"Correlation {r:.2f} · R² {r * r:.2f}"
                           + (f" · showing a random sample of 4,000 of {len(pts):,} points" if len(pts) > 4000 else ""))
            show(style(fig, 420))

        a, b = st.columns([1.2, 1])
        with a:
            with card("Correlation matrix", "Closer to +1: rise together. Closer to -1: one rises as the other falls"):
                method = st.segmented_control("Method", ["pearson", "spearman"], default="pearson", key=K("corr_m")) or "pearson"
                corr = cur[num_cols].corr(method=method)
                fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                                color_continuous_scale=[[0, C["rose"]], [0.5, C["panel2"]], [1, C["accent"]]])
                fig.update_xaxes(tickangle=-30)
                fig.update_layout(coloraxis_colorbar=dict(title=None, thickness=10))
                show(style(fig, 380, legend=False))
        with b:
            with card("Strongest pairs", "Sorted by how closely two columns move together"):
                rows = [(nice(num_cols[i]), nice(num_cols[j]), corr.iloc[i, j])
                        for i in range(len(num_cols)) for j in range(i + 1, len(num_cols)) if not np.isnan(corr.iloc[i, j])]
                pr = pd.DataFrame(rows, columns=["Column A", "Column B", "Correlation"])
                pr = pr.reindex(pr["Correlation"].abs().sort_values(ascending=False).index).head(10)
                st.dataframe(pr, hide_index=True, width="stretch",
                             column_config={"Correlation": st.column_config.NumberColumn(format="%.2f")})

# ===== INSIGHTS =================================================
with tab_in:
    ins = build_insights()
    st.markdown('<div class="card-title" style="margin-bottom:.2rem">What stands out in this selection</div>'
                '<div class="card-sub" style="margin-bottom:.9rem">Generated automatically from the filtered data. '
                'Change the filters and these update.</div>', unsafe_allow_html=True)
    st.markdown('<div class="insights">' + "".join(
        f'<div class="insight {t}"><div class="insight-t">{esc(ti)}</div><div class="insight-b">{esc(bo)}</div></div>'
        for t, ti, bo in ins) + '</div>', unsafe_allow_html=True)
    report = f"# Data report: {source_name}\n\n" + f"Rows analysed: {len(cur):,} of {len(df):,}\n\n" + "\n".join(
        f"- **{ti}.** {bo}" for _, ti, bo in ins)
    st.download_button("Download insights (Markdown)", report.encode("utf-8"), file_name="insights.md",
                       mime="text/markdown", key=K("dl_ins"))

# ===== DATA =====================================================
with tab_da:
    with card("Explore the rows", "Search, choose columns and export what you see"):
        c1, c2 = st.columns([1, 1.4])
        q = c1.text_input("Search", placeholder="Type to search every column", key=K("q"))
        pick = c2.multiselect("Columns", list(cur.columns), placeholder="All columns", key=K("cols"), format_func=nice)
        view = cur
        if q:
            mask = np.zeros(len(view), dtype=bool)
            for c in view.columns:
                mask |= view[c].astype(str).str.contains(q, case=False, regex=False, na=False).to_numpy()
            view = view[mask]
        if pick:
            view = view[pick]
        st.caption(f"{len(view):,} rows shown")
        st.dataframe(view, hide_index=True, width="stretch", height=430,
                     column_config={c: st.column_config.DatetimeColumn(c, format="YYYY-MM-DD") for c in date_cols if c in view.columns})
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"), file_name="filtered_data.csv",
                           mime="text/csv", key=K("dl_csv"), width="stretch")
        d2.download_button("Download JSON", view.to_json(orient="records", date_format="iso", indent=1).encode("utf-8"),
                           file_name="filtered_data.json", mime="application/json", key=K("dl_json"), width="stretch")

    with card("Data quality", "Check types, gaps and duplicates before you trust the numbers"):
        dup = int(df.duplicated().sum())
        miss_total = int(df.isna().sum().sum())
        stat_tiles([("Rows", f"{len(df):,}"), ("Columns", f"{df.shape[1]}"),
                    ("Missing cells", f"{miss_total:,}"), ("Duplicate rows", f"{dup:,}")])
        dq = pd.DataFrame({
            "Column": df.columns,
            "Type": ["date" if c in date_cols else "number" if c in num_cols else "category" if c in cat_cols else "text"
                     for c in df.columns],
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).values,
            "Unique values": df.nunique().values,
        })
        st.dataframe(dq, hide_index=True, width="stretch", column_config={
            "Missing %": st.column_config.ProgressColumn("Missing %", format="%.1f%%", min_value=0, max_value=100)})
        if num_cols:
            st.markdown('<div class="card-sub" style="margin-top:.8rem">Summary statistics for numeric columns</div>',
                        unsafe_allow_html=True)
            st.dataframe(cur[num_cols].describe().T, width="stretch")
