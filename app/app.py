import base64
import importlib.util
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Load config.py directly from the project root
ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.py"
spec = importlib.util.spec_from_file_location("aeroguard_config", CONFIG_PATH)
cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfg)

COL_NAMES = cfg.COL_NAMES
MODEL_CFG = cfg.MODEL_CFG
PATHS = cfg.PATHS

st.set_page_config(page_title="AeroGuard AI — Predict RUL", page_icon="✈️", layout="wide")

# ---------------------------------------------------------------------------
# Display-only metadata (NASA C-MAPSS signal names). Model inputs are untouched.
# ---------------------------------------------------------------------------
SENSOR_INFO = {
    "sensor_1": ("T2", "Total temperature at fan inlet (°R)"),
    "sensor_2": ("T24", "Total temperature at LPC outlet (°R)"),
    "sensor_3": ("T30", "Total temperature at HPC outlet (°R)"),
    "sensor_4": ("T50", "Total temperature at LPT outlet (°R)"),
    "sensor_5": ("P2", "Pressure at fan inlet (psia)"),
    "sensor_6": ("P15", "Total pressure in bypass duct (psia)"),
    "sensor_7": ("P30", "Total pressure at HPC outlet (psia)"),
    "sensor_8": ("Nf", "Physical fan speed (rpm)"),
    "sensor_9": ("Nc", "Physical core speed (rpm)"),
    "sensor_10": ("epr", "Engine pressure ratio"),
    "sensor_11": ("Ps30", "Static pressure at HPC outlet (psia)"),
    "sensor_12": ("phi", "Ratio of fuel flow to Ps30"),
    "sensor_13": ("NRf", "Corrected fan speed (rpm)"),
    "sensor_14": ("NRc", "Corrected core speed (rpm)"),
    "sensor_15": ("BPR", "Bypass ratio"),
    "sensor_16": ("farB", "Burner fuel-air ratio"),
    "sensor_17": ("htBleed", "Bleed enthalpy"),
    "sensor_18": ("Nf_dmd", "Demanded fan speed (rpm)"),
    "sensor_19": ("PCNfR_dmd", "Demanded corrected fan speed (rpm)"),
    "sensor_20": ("W31", "HPT coolant bleed (lbm/s)"),
    "sensor_21": ("W32", "LPT coolant bleed (lbm/s)"),
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@600;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 80% -10%, rgba(11,61,145,.45), transparent 55%),
        linear-gradient(rgba(56,189,248,.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56,189,248,.045) 1px, transparent 1px),
        #060a13;
    background-size: auto, 42px 42px, 42px 42px, auto;
    color: #e6edf7;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1250px; padding-top: 3.5rem; }

.hero {
    display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap;
    padding: 30px 34px; border-radius: 18px; border: 1px solid #1d2c4a;
    border-top: 3px solid #fc3d21;
    background: linear-gradient(120deg, #0b1630 0%, #0b2a63 100%);
}
.hero-text { flex: 1 1 420px; }
.hero-tag { font-family: 'JetBrains Mono', monospace; font-size: .75rem; letter-spacing: .22em; color: #67e8f9; }
.hero-title { font-family: 'Orbitron', sans-serif; font-weight: 800; font-size: 2.5rem; color: #fff; margin: 8px 0; }
.hero-sub { color: #b6c6e3; font-size: 1rem; line-height: 1.6; }
.hero img { width: 340px; max-width: 100%; }

.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 16px 0 22px; }
.stat { background: rgba(15,23,42,.8); border: 1px solid #1d2c4a; border-radius: 12px; padding: 14px 18px; }
.stat-label { font-size: .7rem; letter-spacing: .16em; color: #7c8db0; text-transform: uppercase; }
.stat-value { font-family: 'JetBrains Mono', monospace; font-size: 1.35rem; font-weight: 700; color: #e6edf7; margin-top: 4px; }

.section { font-family: 'Orbitron', sans-serif; font-size: .9rem; letter-spacing: .14em; color: #67e8f9;
    border-left: 3px solid #fc3d21; padding-left: 10px; margin: 18px 0 10px; }

.stTabs [role="tablist"] { gap: 8px; }
.stTabs [role="tab"] { padding: 8px 18px; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { background: #0d1526; border: 1px solid #1d2c4a; border-radius: 10px; padding: 8px 20px; }
.stTabs [aria-selected="true"] { background: #0b3d91; border-color: #38bdf8; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

[data-testid="stForm"] { background: rgba(13,21,38,.85); border: 1px solid #1d2c4a; border-radius: 16px; padding: 22px; }
[data-testid="stNumberInput"] input { font-family: 'JetBrains Mono', monospace; }
[data-testid="stFileUploader"] section { background: #0d1526; border: 1px dashed #38bdf8; border-radius: 14px; }

.stButton button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #0b3d91, #1d6fd1); color: #fff; border: 1px solid #38bdf8;
    border-radius: 10px; font-weight: 600; padding: .6rem 1.4rem;
}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
    border-color: #fff; color: #fff; box-shadow: 0 0 18px rgba(56,189,248,.45);
}

.result { border-radius: 16px; padding: 22px 26px; margin: 16px 0; background: #0d1526; border: 1px solid var(--c); }
.result-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }
.result-badge { font-family: 'Orbitron', sans-serif; color: var(--c); font-size: 1.05rem; letter-spacing: .1em; }
.result-msg { color: #b6c6e3; margin-top: 6px; }
.result-num { font-family: 'JetBrains Mono', monospace; font-size: 3rem; font-weight: 700; color: var(--c); }
.result-num span { font-size: .9rem; color: #7c8db0; margin-left: 8px; }
.bar { height: 10px; border-radius: 6px; background: #1a2540; margin-top: 16px; overflow: hidden; }
.bar div { height: 100%; background: var(--c); }
.scale { display: flex; justify-content: space-between; font-size: .72rem; color: #7c8db0; margin-top: 6px; }
.footer { text-align: center; color: #5d6c8c; font-size: .78rem; margin-top: 40px; }
</style>
"""


def engine_svg() -> str:
    """Original schematic of a turbofan engine, returned as an <img> tag."""
    fan = "".join(
        f'<line x1="62" y1="80" x2="62" y2="{y}" stroke="#67e8f9" stroke-width="2"/>' for y in (22, 138)
    )
    stages = "".join(
        f'<line x1="{x}" y1="{80 - h}" x2="{x}" y2="{80 + h}" stroke="#38bdf8" stroke-width="3"/>'
        for x, h in [(96, 34), (110, 31), (124, 28), (138, 25), (152, 22), (214, 24), (228, 29), (242, 34)]
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 160">'
        '<path d="M45 18 Q150 4 265 34 L265 46 Q150 26 62 34 Z" fill="#12306b" stroke="#67e8f9"/>'
        '<path d="M45 142 Q150 156 265 126 L265 114 Q150 134 62 126 Z" fill="#12306b" stroke="#67e8f9"/>'
        + fan + stages +
        '<ellipse cx="183" cy="80" rx="20" ry="24" fill="#fc3d21" opacity=".8"/>'
        '<path d="M30 80 Q45 66 62 68 L270 74 L312 80 L270 86 L62 92 Q45 94 30 80 Z" fill="#c7d6f2"/>'
        '<path d="M268 52 L325 66 M268 108 L325 94" stroke="#67e8f9" stroke-width="2"/>'
        "</svg>"
    )
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" alt="Turbofan engine schematic">'


def section(title: str):
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def stat_row(items):
    cards = "".join(
        f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="stats">{cards}</div>', unsafe_allow_html=True)


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="hero-text">'
    '<div class="hero-tag">NASA C-MAPSS · FD004 · PREDICTIVE MAINTENANCE</div>'
    '<div class="hero-title">AeroGuard AI</div>'
    '<div class="hero-sub">Turbofan engine Remaining Useful Life (RUL) prediction. '
    "Choose how to provide engine data and get an instant health assessment.</div>"
    f"</div>{engine_svg()}</div>",
    unsafe_allow_html=True,
)
stat_row([
    ("Dataset", "FD004"),
    ("Operating conditions", "6"),
    ("Fault modes", "2"),
    ("Sensor channels", "21"),
])


@st.cache_resource
def load_bundle(bundle_file: str):
    return joblib.load(bundle_file)


def predict_rul_for_df(raw_df: pd.DataFrame, bundle) -> pd.DataFrame:
    model = bundle["model"]
    scaler_op = bundle["scaler_op"]
    kmeans = bundle["kmeans"]
    regime_stats = bundle["regime_stats"]
    windows = tuple(bundle.get("windows", MODEL_CFG.rolling_windows))
    feature_cols = bundle["feature_cols"]
    rul_clip = bundle.get("rul_clip", MODEL_CFG.rul_clip)

    df = raw_df.sort_values(["unit_id", "cycle"]).copy()
    op_cols = list(MODEL_CFG.op_cols)
    df["regime"] = kmeans.predict(scaler_op.transform(df[op_cols]))

    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    df[sensor_cols] = df[sensor_cols].astype("float64")

    # Automatic normalization based on the shape of regime_stats (dict, DataFrame or tuple)
    if isinstance(regime_stats, dict) and all(isinstance(k, (int, np.integer)) for k in regime_stats.keys()):
        for r, stats in regime_stats.items():
            mask = df["regime"] == r
            if mask.any():
                m = np.asarray(stats["mean"], dtype="float64")
                s = np.where(np.asarray(stats["std"], dtype="float64") == 0, 1.0, np.asarray(stats["std"], dtype="float64"))
                df.loc[mask, sensor_cols] = (df.loc[mask, sensor_cols].to_numpy() - m) / s
    elif isinstance(regime_stats, (tuple, list)) and len(regime_stats) == 2:
        means_df, stds_df = regime_stats
        for r in means_df.index:
            mask = df["regime"] == r
            if mask.any():
                m = means_df.loc[r, sensor_cols].to_numpy(dtype="float64")
                s = np.where(stds_df.loc[r, sensor_cols].to_numpy(dtype="float64") == 0, 1.0, stds_df.loc[r, sensor_cols].to_numpy(dtype="float64"))
                df.loc[mask, sensor_cols] = (df.loc[mask, sensor_cols].to_numpy() - m) / s
    elif isinstance(regime_stats, pd.DataFrame) and isinstance(regime_stats.columns, pd.MultiIndex):
        lvl0 = set(regime_stats.columns.get_level_values(0))
        lvl1 = set(regime_stats.columns.get_level_values(1))
        for r in regime_stats.index:
            mask = df["regime"] == r
            if not mask.any():
                continue
            for col in sensor_cols:
                if {"mean", "std"}.issubset(lvl1) and col in lvl0:
                    m, s = float(regime_stats.loc[r, (col, "mean")]), float(regime_stats.loc[r, (col, "std")])
                elif {"mean", "std"}.issubset(lvl0) and col in lvl1:
                    m, s = float(regime_stats.loc[r, ("mean", col)]), float(regime_stats.loc[r, ("std", col)])
                else:
                    continue
                df.loc[mask, col] = (df.loc[mask, col].to_numpy() - m) / (1.0 if s == 0 else s)

    # Rolling features
    new_cols = {}
    grouped = df.groupby("unit_id", sort=False)
    for w in windows:
        for col in sensor_cols:
            roll = grouped[col].rolling(window=w, min_periods=1)
            new_cols[f"{col}_roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True).astype("float32")
            new_cols[f"{col}_roll_std_{w}"] = roll.std().fillna(0.0).reset_index(level=0, drop=True).astype("float32")
    df_roll = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    df_roll["pred_rul"] = np.clip(model.predict(df_roll[feature_cols]), 0.0, rul_clip)
    return df_roll


def show_status_card(pred_val: float, threshold: float = 30.0):
    if pred_val < threshold:
        color, badge, msg = "#ff4d4f", "CRITICAL", "Immediate maintenance required."
    elif pred_val < threshold * 2:
        color, badge, msg = "#fbbf24", "WARNING", "Monitor this engine closely."
    else:
        color, badge, msg = "#34d399", "HEALTHY", "Engine is in good condition."

    max_rul = float(bundle.get("rul_clip", MODEL_CFG.rul_clip))
    pct = min(max(pred_val / max_rul * 100, 0), 100)
    st.markdown(
        f'<div class="result" style="--c:{color}"><div class="result-head">'
        f'<div><div class="result-badge">● {badge}</div><div class="result-msg">{msg}</div></div>'
        f'<div class="result-num">{pred_val:.1f}<span>cycles remaining</span></div></div>'
        f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
        f'<div class="scale"><span>0</span><span>{max_rul:.0f} cycles (model cap)</span></div></div>',
        unsafe_allow_html=True,
    )


def rul_chart(res_df: pd.DataFrame, threshold: float):
    data = res_df[["cycle", "pred_rul"]]
    line = alt.Chart(data).mark_line(color="#38bdf8", strokeWidth=2.5).encode(
        x=alt.X("cycle:Q", title="Flight cycle"),
        y=alt.Y("pred_rul:Q", title="Predicted RUL (cycles)"),
        tooltip=["cycle", alt.Tooltip("pred_rul:Q", format=".1f")],
    )
    limits = pd.DataFrame({"y": [threshold, threshold * 2], "level": ["Critical", "Warning"]})
    rules = alt.Chart(limits).mark_rule(strokeDash=[6, 4], strokeWidth=1.5).encode(
        y="y:Q",
        color=alt.Color(
            "level:N",
            title="Limit",
            scale=alt.Scale(domain=["Critical", "Warning"], range=["#ff4d4f", "#fbbf24"]),
        ),
    )
    st.altair_chart((line + rules).properties(height=340), use_container_width=True)


# Load the model
if not PATHS.bundle_path.exists():
    st.error(f"Model bundle not found at: `{PATHS.bundle_path}`")
    st.stop()

bundle = load_bundle(str(PATHS.bundle_path))

# Three input modes
tab_manual, tab_upload, tab_sample = st.tabs([
    "✍️ Manual Input",
    "📤 Upload Readings (CSV / TXT)",
    "🧪 Demo from test_FD004",
])

with tab_manual:
    st.info("Enter the operating settings and sensor values for a single reading, or keep the defaults and run it.")

    # Load one real row as default values
    default_row = {}
    if PATHS.test_file.exists():
        sample_df = pd.read_csv(PATHS.test_file, sep=r"\s+", header=None, names=COL_NAMES, nrows=1)
        default_row = sample_df.iloc[0].to_dict()

    with st.form("manual_form"):
        section("FLIGHT CONDITIONS")
        c1, c2, c3, c4 = st.columns(4)
        op1 = c1.number_input("op_setting_1 · Altitude", value=float(default_row.get("op_setting_1", 0.0)))
        op2 = c2.number_input("op_setting_2 · Mach", value=float(default_row.get("op_setting_2", 0.0)))
        op3 = c3.number_input("op_setting_3 · Throttle (TRA)", value=float(default_row.get("op_setting_3", 100.0)))
        cycle = c4.number_input("cycle", min_value=1, value=int(default_row.get("cycle", 50)))

        section("SENSOR TELEMETRY")
        sensor_vals = {}
        cols = st.columns(3)
        for i in range(1, 22):
            name = f"sensor_{i}"
            symbol, description = SENSOR_INFO[name]
            with cols[(i - 1) % 3]:
                sensor_vals[name] = st.number_input(
                    f"{name} · {symbol}",
                    value=float(default_row.get(name, 0.0)),
                    format="%.4f",
                    help=description,
                )

        submitted = st.form_submit_button("🚀 Predict Remaining Useful Life", use_container_width=True)

    if submitted:
        row_data = {"unit_id": 1, "cycle": cycle, "op_setting_1": op1, "op_setting_2": op2, "op_setting_3": op3}
        row_data.update(sensor_vals)
        one_df = pd.DataFrame([row_data])
        res_df = predict_rul_for_df(one_df, bundle)
        pred_val = float(res_df["pred_rul"].iloc[-1])
        show_status_card(pred_val, MODEL_CFG.critical_rul_threshold)

with tab_upload:
    section("UPLOAD ENGINE DATA")
    uploaded = st.file_uploader(
        "TXT without header (C-MAPSS format) or CSV with the same column names", type=["txt", "csv"]
    )
    if uploaded is not None:
        if uploaded.name.endswith(".txt"):
            up_df = pd.read_csv(uploaded, sep=r"\s+", header=None, names=COL_NAMES)
        else:
            up_df = pd.read_csv(uploaded)
            if "unit_id" not in up_df.columns:
                up_df.columns = COL_NAMES[: len(up_df.columns)]

        res_df = predict_rul_for_df(up_df, bundle)
        last_df = res_df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1)
        st.success(f"Predictions ready for **{len(last_df)}** engine(s).")

        limit = MODEL_CFG.critical_rul_threshold
        critical = int((last_df["pred_rul"] < limit).sum())
        healthy = int((last_df["pred_rul"] >= limit * 2).sum())
        stat_row([
            ("Engines", len(last_df)),
            ("🔴 Critical", critical),
            ("🟡 Warning", len(last_df) - critical - healthy),
            ("🟢 Healthy", healthy),
        ])

        st.dataframe(
            last_df[["unit_id", "cycle", "pred_rul"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "unit_id": "Engine",
                "cycle": "Last cycle",
                "pred_rul": st.column_config.ProgressColumn(
                    "Predicted RUL",
                    format="%.1f",
                    min_value=0.0,
                    max_value=float(bundle.get("rul_clip", MODEL_CFG.rul_clip)),
                ),
            },
        )

        st.download_button(
            "⬇️ Download Results CSV",
            last_df[["unit_id", "cycle", "pred_rul"]].to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

with tab_sample:
    section("TRY A REAL ENGINE FROM THE DATASET")
    if PATHS.test_file.exists():
        test_df = pd.read_csv(PATHS.test_file, sep=r"\s+", header=None, names=COL_NAMES)
        unit_id = st.selectbox("Select engine (unit_id)", test_df["unit_id"].unique())
        if st.button("Run Prediction"):
            u_df = test_df[test_df["unit_id"] == unit_id]
            res_df = predict_rul_for_df(u_df, bundle)
            last_pred = float(res_df.sort_values("cycle")["pred_rul"].iloc[-1])
            show_status_card(last_pred, MODEL_CFG.critical_rul_threshold)
            section("RUL TREND")
            rul_chart(res_df, MODEL_CFG.critical_rul_threshold)
    else:
        st.warning("test_FD004.txt was not found.")

st.markdown(
    '<div class="footer">AeroGuard AI · Built on the NASA C-MAPSS turbofan degradation dataset</div>',
    unsafe_allow_html=True,
)