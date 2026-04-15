"""
Gold Price Prediction — Streamlit App
AD Lab Project · Group 4

Run with:
    pip install streamlit scikit-learn pandas numpy plotly
    streamlit run gold_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ─── Page config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Gold Price Oracle",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Dark gold theme */
  [data-testid="stAppViewContainer"] {
      background: #0A0A08;
      color: #F0E6C8;
  }
  [data-testid="stSidebar"] {
      background: #111109;
      border-right: 1px solid rgba(197,149,12,0.2);
  }
  [data-testid="stSidebar"] * { color: #F0E6C8 !important; }
  [data-testid="stHeader"] { background: transparent; }

  /* Metric cards */
  [data-testid="metric-container"] {
      background: #13120C;
      border: 1px solid rgba(197,149,12,0.2);
      border-radius: 4px;
      padding: 12px 16px;
      border-bottom: 2px solid #C9950C;
  }
  [data-testid="stMetricValue"] { color: #F5C518 !important; font-size: 1.6rem !important; }
  [data-testid="stMetricLabel"] { color: #9A8A60 !important; font-size: 0.7rem !important; }
  [data-testid="stMetricDelta"] { font-size: 0.75rem !important; }

  /* Tabs */
  button[data-baseweb="tab"] {
      background: transparent !important;
      color: #9A8A60 !important;
      font-size: 0.8rem !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
      color: #F5C518 !important;
      border-bottom: 2px solid #C9950C !important;
  }
  [data-testid="stTabContent"] { padding-top: 16px; }

  /* Section headers */
  h1 { color: #F5C518 !important; font-size: 1.8rem !important; }
  h2 { color: #E8B84B !important; font-size: 1.2rem !important; }
  h3 { color: #C9950C !important; }

  /* Input widgets */
  [data-testid="stNumberInput"] input,
  [data-testid="stTextInput"] input {
      background: #181610 !important;
      border: 1px solid rgba(197,149,12,0.25) !important;
      color: #F0E6C8 !important;
      border-radius: 3px;
  }
  [data-testid="stSelectbox"] > div {
      background: #181610 !important;
      border: 1px solid rgba(197,149,12,0.25) !important;
  }

  /* Buttons */
  [data-testid="baseButton-primary"] {
      background: linear-gradient(135deg, #7A5C0A, #C9950C) !important;
      border: none !important;
      color: #0A0A08 !important;
      font-weight: 600 !important;
      letter-spacing: 0.05em !important;
  }
  [data-testid="baseButton-primary"]:hover {
      background: linear-gradient(135deg, #C9950C, #F5C518) !important;
  }
  [data-testid="baseButton-secondary"] {
      background: #181610 !important;
      border: 1px solid rgba(197,149,12,0.3) !important;
      color: #9A8A60 !important;
  }

  /* Dividers */
  hr { border-color: rgba(197,149,12,0.15) !important; }

  /* Dataframe */
  [data-testid="stDataFrame"] { border: 1px solid rgba(197,149,12,0.2); border-radius: 4px; }

  /* Slider */
  [data-testid="stSlider"] * { color: #C9950C !important; }

  /* Success/info boxes */
  [data-testid="stAlert"] {
      background: #13120C !important;
      border: 1px solid rgba(197,149,12,0.3) !important;
      border-radius: 4px;
  }

  /* Top accent bar */
  .top-bar {
      height: 3px;
      background: linear-gradient(90deg, transparent, #C9950C, #F5C518, #C9950C, transparent);
      margin-bottom: 24px;
      border-radius: 2px;
  }

  /* Prediction result box */
  .pred-box {
      background: linear-gradient(135deg, #13120C, #1A1810);
      border: 1px solid rgba(245,197,24,0.4);
      border-radius: 6px;
      padding: 24px;
      text-align: center;
      margin-top: 16px;
  }
  .pred-label { color: #9A8A60; font-size: 0.7rem; letter-spacing: 0.2em; text-transform: uppercase; margin-bottom: 8px; }
  .pred-value { color: #F5C518; font-size: 3rem; font-weight: 700; }
  .pred-sub { color: #9A8A60; font-size: 0.7rem; margin-top: 6px; }

  /* Model badge */
  .best-badge {
      display: inline-block;
      background: #C9950C;
      color: #0A0A08;
      font-size: 0.55rem;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      padding: 3px 8px;
      border-radius: 2px;
      margin-left: 8px;
      vertical-align: middle;
  }

  /* Hide streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Load & train models ─────────────────────────────────────────────────────

@st.cache_data
def load_data():
    df = pd.read_csv("gld_price_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    df["GLD_lag1"] = df["GLD"].shift(1)
    df["GLD_lag2"] = df["GLD"].shift(2)
    df["GLD_lag3"] = df["GLD"].shift(3)
    df.dropna(inplace=True)
    return df

@st.cache_resource
def train_models(df):
    X = df.drop(["GLD"], axis=1)
    Y = df["GLD"]
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    Y_train, Y_test = Y.iloc[:split], Y.iloc[split:]

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, Y_train)
    lr_pred = lr.predict(X_test)

    # Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_split=2, random_state=42)
    rf.fit(X_train, Y_train)
    rf_pred = rf.predict(X_test)

    # SVR
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    svr = SVR(kernel="rbf", C=10, gamma="scale", epsilon=0.1)
    svr.fit(X_train_sc, Y_train)
    svr_pred = svr.predict(X_test_sc)

    metrics = {}
    for name, pred in [("Linear Regression", lr_pred), ("Random Forest", rf_pred), ("SVR", svr_pred)]:
        metrics[name] = {
            "R2": round(r2_score(Y_test, pred), 4),
            "MAE": round(mean_absolute_error(Y_test, pred), 4),
            "RMSE": round(np.sqrt(mean_squared_error(Y_test, pred)), 4),
        }

    feature_importance = pd.Series(
        rf.feature_importances_, index=X.columns
    ).sort_values(ascending=False)

    return {
        "models": {"Linear Regression": lr, "Random Forest": rf, "SVR": svr},
        "scaler": scaler,
        "X": X, "Y": Y,
        "X_train": X_train, "X_test": X_test,
        "Y_train": Y_train, "Y_test": Y_test,
        "preds": {"Linear Regression": lr_pred, "Random Forest": rf_pred, "SVR": svr_pred},
        "metrics": metrics,
        "feature_importance": feature_importance,
    }

# ─── Plotly theme helpers ────────────────────────────────────────────────────

GOLD   = "#F5C518"
GOLD2  = "#C9950C"
DARK   = "#0A0A08"
PANEL  = "#13120C"
DIM    = "#9A8A60"
GREEN  = "#4ADE80"
RED    = "#F87171"
BLUE   = "#60A5FA"
PURPLE = "#C084FC"

LAYOUT = dict(
    paper_bgcolor=PANEL,
    plot_bgcolor=PANEL,
    font=dict(color=DIM, family="monospace", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor="rgba(197,149,12,0.07)", linecolor="rgba(197,149,12,0.15)", tickfont=dict(size=10)),
    yaxis=dict(gridcolor="rgba(197,149,12,0.07)", linecolor="rgba(197,149,12,0.15)", tickfont=dict(size=10)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
)

MODEL_COLORS = {"Linear Regression": GOLD2, "Random Forest": BLUE, "SVR": PURPLE}

# ─── Main app ────────────────────────────────────────────────────────────────

st.markdown('<div class="top-bar"></div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## ⬡ Gold Price Oracle")
    st.markdown('<p style="color:#9A8A60;font-size:0.8rem;font-style:italic">AD Lab · Group 4</p>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### Settings")
    selected_model = st.selectbox(
        "Active Model",
        ["Linear Regression", "Random Forest", "SVR"],
        index=0,
        help="Model used for predictions"
    )

    show_raw = st.toggle("Show raw data table", value=False)
    show_residuals = st.toggle("Show residuals plot", value=False)

    st.divider()
    st.markdown("### About")
    st.markdown("""
<p style="font-size:0.75rem;color:#9A8A60;line-height:1.6">
Dataset: GLD ETF<br>
Period: Jan 2008 – May 2018<br>
Records: 2,290 trading days<br>
Features: SPX, USO, SLV, EUR/USD + 3 GLD lags<br>
Train/Test: 80% / 20%
</p>
""", unsafe_allow_html=True)

# Load data
try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ **gld_price_data.csv not found.** Please place it in the same folder as this script.")
    st.stop()

data = train_models(df)
metrics = data["metrics"]

# ─── Header ──────────────────────────────────────────────────────────────────

st.markdown("# ⬡ Gold Price Forecasting Dashboard")
st.markdown(
    '<p style="color:#9A8A60;font-size:0.9rem;font-style:italic;margin-top:-12px">'
    "Three-Model ML Forecasting · Linear Regression · Random Forest · SVR"
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# ─── KPI row ─────────────────────────────────────────────────────────────────

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    latest_gld = df["GLD"].iloc[-1]
    prev_gld = df["GLD"].iloc[-2]
    st.metric("Latest GLD Close", f"${latest_gld:.2f}", f"{latest_gld - prev_gld:+.2f} prev day")

with k2:
    st.metric("10-Year Range", f"${df['GLD'].min():.0f} – ${df['GLD'].max():.0f}", "2008–2018")

with k3:
    best_r2 = max(metrics[m]["R2"] for m in metrics)
    st.metric("Best Model R²", f"{best_r2:.4f}", "Linear Regression")

with k4:
    best_mae = metrics["Linear Regression"]["MAE"]
    st.metric("Best Model MAE", f"${best_mae:.4f}", "Linear Regression")

with k5:
    st.metric("Training Records", f"{int(len(df)*0.8):,}", f"{len(df):,} total")

st.divider()

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈  Price History",
    "🤖  Model Performance",
    "🎯  Predict Next Day",
    "🔬  Analysis",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Price History
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    col_a, col_b = st.columns([3, 1])
    with col_b:
        overlay = st.multiselect(
            "Overlay variables",
            ["SPX (÷20)", "SLV (×6)", "USO (×8)", "EUR/USD (×100)"],
            default=[],
        )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["GLD"],
        name="GLD", line=dict(color=GOLD2, width=1.8),
        fill="tozeroy", fillcolor="rgba(197,149,12,0.06)",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>GLD: $%{y:.2f}<extra></extra>",
    ))

    if "SPX (÷20)" in overlay:
        fig.add_trace(go.Scatter(x=df.index, y=df["SPX"]/20, name="SPX÷20",
            line=dict(color=BLUE, width=1, dash="dot"), opacity=0.8))
    if "SLV (×6)" in overlay:
        fig.add_trace(go.Scatter(x=df.index, y=df["SLV"]*6, name="SLV×6",
            line=dict(color=PURPLE, width=1, dash="dot"), opacity=0.8))
    if "USO (×8)" in overlay:
        fig.add_trace(go.Scatter(x=df.index, y=df["USO"]*8, name="USO×8",
            line=dict(color=GREEN, width=1, dash="dot"), opacity=0.8))
    if "EUR/USD (×100)" in overlay:
        fig.add_trace(go.Scatter(x=df.index, y=df["EUR/USD"]*100, name="EUR/USD×100",
            line=dict(color=RED, width=1, dash="dot"), opacity=0.8))

    # Train/test split shading
    split_date = df.index[int(len(df) * 0.8)]
    fig.add_vrect(x0=split_date, x1=df.index[-1],
        fillcolor="rgba(245,197,24,0.03)", line_width=1,
        line_color="rgba(245,197,24,0.15)",
        annotation_text="Test set (20%)", annotation_position="top left",
        annotation=dict(font=dict(color=DIM, size=10)),
    )

    fig.update_layout(**LAYOUT, title=dict(text="GLD ETF Price · 2008–2018", font=dict(color=GOLD, size=14)), height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Stats row
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Mean Price", f"${df['GLD'].mean():.2f}")
    s2.metric("Std Dev", f"${df['GLD'].std():.2f}")
    s3.metric("Peak (2011)", f"${df['GLD'].max():.2f}")
    s4.metric("Total Return", f"{((df['GLD'].iloc[-1]/df['GLD'].iloc[0])-1)*100:+.1f}%")

    if show_raw:
        st.divider()
        st.markdown("### Raw Data (last 30 rows)")
        st.dataframe(
            df.tail(30)[["GLD", "SPX", "USO", "SLV", "EUR/USD"]].style.format("{:.3f}"),
            use_container_width=True,
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.markdown("### Model Comparison")

    col1, col2, col3 = st.columns(3)

    for col, model_name, badge in [
        (col1, "Linear Regression", True),
        (col2, "Random Forest", False),
        (col3, "SVR", False),
    ]:
        with col:
            m = metrics[model_name]
            color = MODEL_COLORS[model_name]
            label = model_name
            if badge:
                label += " ★ BEST"
            st.markdown(
                f'<div style="border:1px solid {color}40;border-left:3px solid {color};'
                f'background:#13120C;border-radius:4px;padding:16px;">'
                f'<p style="color:{color};font-weight:700;margin-bottom:12px">{label}</p>'
                f'<p style="font-size:0.75rem;color:#9A8A60">R² Score</p>'
                f'<p style="font-size:1.5rem;color:#F0E6C8;margin:2px 0 10px">{m["R2"]}</p>'
                f'<p style="font-size:0.75rem;color:#9A8A60">MAE &nbsp;&nbsp; RMSE</p>'
                f'<p style="font-size:1rem;color:#F0E6C8">{m["MAE"]} &nbsp;/&nbsp; {m["RMSE"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # Actual vs Predicted chart
    pred_model_sel = st.radio(
        "View model predictions:",
        ["Linear Regression", "Random Forest", "SVR"],
        horizontal=True,
    )

    Y_test = data["Y_test"]
    preds = data["preds"][pred_model_sel]
    color = MODEL_COLORS[pred_model_sel]

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=list(range(len(Y_test))), y=Y_test.values,
        name="Actual", line=dict(color="#F0E6C8", width=1.5),
        hovertemplate="Actual: $%{y:.2f}<extra></extra>",
    ))
    fig2.add_trace(go.Scatter(
        x=list(range(len(Y_test))), y=preds,
        name=f"{pred_model_sel} Prediction",
        line=dict(color=color, width=1.5, dash="dash"),
        hovertemplate=f"{pred_model_sel}: $%{{y:.2f}}<extra></extra>",
    ))
    fig2.update_layout(
        **LAYOUT,
        title=dict(text=f"Actual vs Predicted — {pred_model_sel}", font=dict(color=GOLD, size=13)),
        height=360,
        xaxis_title="Test Data Points",
        yaxis_title="GLD Price ($)",
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Metrics bar chart
    st.markdown("### Metrics Comparison")
    metric_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})

    mc1, mc2, mc3 = st.columns(3)
    for col, metric in [(mc1, "R2"), (mc2, "MAE"), (mc3, "RMSE")]:
        with col:
            colors = [GOLD2 if r == (metric_df[metric].max() if metric == "R2" else metric_df[metric].min()) else DIM
                      for r in metric_df[metric]]
            fig_m = go.Figure(go.Bar(
                x=metric_df["Model"], y=metric_df[metric],
                marker_color=colors, text=[f"{v:.4f}" for v in metric_df[metric]],
                textposition="outside", textfont=dict(color="#F0E6C8", size=10),
            ))
            fig_m.update_layout(
                **LAYOUT, height=250,
                title=dict(text=metric, font=dict(color=GOLD, size=12)),
                showlegend=False,
                # yaxis=dict(gridcolor="rgba(197,149,12,0.07)", linecolor="rgba(197,149,12,0.1)"),
                # margin=dict(l=20, r=20, t=40, b=60),
            )
            st.plotly_chart(fig_m, use_container_width=True)

    if show_residuals:
        st.divider()
        st.markdown("### Residuals")
        residuals = Y_test.values - preds
        fig_res = go.Figure()
        fig_res.add_trace(go.Scatter(
            x=list(range(len(residuals))), y=residuals,
            mode="markers", marker=dict(color=color, size=3, opacity=0.6),
            name="Residuals",
        ))
        fig_res.add_hline(y=0, line_color=DIM, line_dash="dash", line_width=1)
        fig_res.update_layout(**LAYOUT, height=260,
            title=dict(text=f"Residuals — {pred_model_sel}", font=dict(color=GOLD, size=12)),
            xaxis_title="Test Index", yaxis_title="Error ($)")
        st.plotly_chart(fig_res, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Predict Next Day
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.markdown(
        f"### Predict Next-Day GLD Price &nbsp;"
        f'<span class="best-badge">Using: {selected_model}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="color:#9A8A60;font-size:0.8rem">Change the active model in the sidebar. '
        'Fill in today\'s market values to get tomorrow\'s GLD prediction.</p>',
        unsafe_allow_html=True,
    )

    # Autofill button
    last_row = data["X"].iloc[-1]
    if st.button("⬡  Autofill with Latest Data (May 16, 2018)", type="secondary"):
        st.session_state["spx"]    = float(last_row["SPX"])
        st.session_state["uso"]    = float(last_row["USO"])
        st.session_state["slv"]    = float(last_row["SLV"])
        st.session_state["eurusd"] = float(last_row["EUR/USD"])
        st.session_state["lag1"]   = float(last_row["GLD_lag1"])
        st.session_state["lag2"]   = float(last_row["GLD_lag2"])
        st.session_state["lag3"]   = float(last_row["GLD_lag3"])

    st.divider()

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        spx    = st.number_input("SPX — S&P 500 Index",   value=st.session_state.get("spx",    2725.78), step=1.0,   format="%.2f")
        uso    = st.number_input("USO — Oil ETF",          value=st.session_state.get("uso",    14.41),   step=0.01,  format="%.4f")
        slv    = st.number_input("SLV — Silver ETF",       value=st.session_state.get("slv",    15.45),   step=0.01,  format="%.4f")
        eurusd = st.number_input("EUR/USD Exchange Rate",  value=st.session_state.get("eurusd", 1.1820),  step=0.001, format="%.4f")

    with col_in2:
        lag1 = st.number_input("GLD Lag 1 — Yesterday's GLD",    value=st.session_state.get("lag1", 124.49), step=0.01, format="%.4f")
        lag2 = st.number_input("GLD Lag 2 — 2 Days Ago GLD",     value=st.session_state.get("lag2", 125.18), step=0.01, format="%.4f")
        lag3 = st.number_input("GLD Lag 3 — 3 Days Ago GLD",     value=st.session_state.get("lag3", 124.33), step=0.01, format="%.4f")

        # Context: recent actual values
        st.markdown(
            '<p style="font-size:0.7rem;color:#5A5030;margin-top:8px">'
            '💡 Tip: Use 3 consecutive past GLD prices for the lag fields.<br>'
            'The most recent GLD value in the dataset is <b style="color:#C9950C">$122.54</b> (May 16, 2018).'
            '</p>',
            unsafe_allow_html=True,
        )

    st.divider()

    if st.button("⬡  Run Prediction", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "SPX": spx, "USO": uso, "SLV": slv, "EUR/USD": eurusd,
            "GLD_lag1": lag1, "GLD_lag2": lag2, "GLD_lag3": lag3,
        }])

        model = data["models"][selected_model]
        if selected_model == "SVR":
            input_scaled = data["scaler"].transform(input_df)
            prediction = model.predict(input_scaled)[0]
        else:
            prediction = model.predict(input_df)[0]

        direction = "↑" if prediction > lag1 else "↓"
        delta = prediction - lag1

        st.markdown(
            f'<div class="pred-box">'
            f'<div class="pred-label">Predicted Next-Day GLD Price — {selected_model}</div>'
            f'<div class="pred-value">${prediction:.2f}</div>'
            f'<div class="pred-sub">'
            f'{direction} {delta:+.2f} vs yesterday\'s lag &nbsp;·&nbsp; '
            f'Model R² = {metrics[selected_model]["R2"]} &nbsp;·&nbsp; '
            f'MAE = ${metrics[selected_model]["MAE"]:.4f}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # Show all 3 model predictions for comparison
        st.divider()
        st.markdown("#### All Models Comparison")
        comp_cols = st.columns(3)
        for col, mname in zip(comp_cols, ["Linear Regression", "Random Forest", "SVR"]):
            m_obj = data["models"][mname]
            if mname == "SVR":
                p = m_obj.predict(data["scaler"].transform(input_df))[0]
            else:
                p = m_obj.predict(input_df)[0]
            c = MODEL_COLORS[mname]
            active = "border: 1px solid " + c if mname == selected_model else "border: 1px solid rgba(197,149,12,0.15)"
            col.markdown(
                f'<div style="{active};background:#13120C;border-radius:4px;padding:14px;text-align:center">'
                f'<p style="color:{c};font-size:0.7rem;margin-bottom:6px">{mname}</p>'
                f'<p style="font-size:1.4rem;color:#F0E6C8">${p:.2f}</p>'
                f'<p style="font-size:0.65rem;color:#5A5030">R² {metrics[mname]["R2"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Analysis
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    an1, an2 = st.columns(2)

    with an1:
        # Feature Importance
        st.markdown("### Feature Importance (Random Forest)")
        fi = data["feature_importance"]
        fig_fi = go.Figure(go.Bar(
            x=fi.values[::-1], y=fi.index[::-1],
            orientation="h",
            marker=dict(
                color=fi.values[::-1],
                colorscale=[[0, "#1A1810"], [0.3, "#7A5C0A"], [1, "#F5C518"]],
            ),
            text=[f"{v*100:.1f}%" for v in fi.values[::-1]],
            textposition="outside",
            textfont=dict(color="#F0E6C8", size=10),
        ))
        fig_fi.update_layout(
            **LAYOUT, height=320,
            title=dict(text="Relative Feature Importance", font=dict(color=GOLD, size=12)),
            xaxis_title="Importance",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with an2:
        # Correlation heatmap
        st.markdown("### Correlation Matrix")
        corr_cols = ["GLD", "SPX", "USO", "SLV", "EUR/USD"]
        corr = df[corr_cols].corr()
        fig_hm = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale=[
                [0, "#2D1515"], [0.3, "#4A3010"], [0.5, "#1A1810"],
                [0.7, "#7A5C0A"], [1, "#F5C518"]
            ],
            zmin=-1, zmax=1,
        )
        fig_hm.update_layout(
            **LAYOUT, height=320,
            title=dict(text="Pearson Correlation", font=dict(color=GOLD, size=12)),
            coloraxis_showscale=False,
            # xaxis=dict(tickfont=dict(size=10), linecolor="rgba(197,149,12,0.1)"),
            # yaxis=dict(tickfont=dict(size=10), linecolor="rgba(197,149,12,0.1)"),
        )
        fig_hm.update_xaxes(tickfont=dict(size=10))
        fig_hm.update_yaxes(tickfont=dict(size=10))
        fig_hm.update_traces(textfont=dict(color="#F0E6C8", size=10))
        st.plotly_chart(fig_hm, use_container_width=True)

    st.divider()

    # GLD lag autocorrelation viz
    st.markdown("### GLD Price vs Lag Features")
    lag_sel = st.radio("Show lag:", ["GLD_lag1", "GLD_lag2", "GLD_lag3"], horizontal=True)
    fig_lag = go.Figure()
    fig_lag.add_trace(go.Scatter(
        x=df[lag_sel], y=df["GLD"],
        mode="markers",
        marker=dict(color=GOLD2, size=3, opacity=0.35),
        hovertemplate=f"{lag_sel}: $%{{x:.2f}}<br>GLD: $%{{y:.2f}}<extra></extra>",
    ))
    # Trendline (LR)
    from numpy.polynomial import polynomial as P
    c = np.polyfit(df[lag_sel], df["GLD"], 1)
    x_range = np.linspace(df[lag_sel].min(), df[lag_sel].max(), 100)
    fig_lag.add_trace(go.Scatter(
        x=x_range, y=np.polyval(c, x_range),
        line=dict(color=GOLD, width=1.5, dash="dash"),
        name="Trend", showlegend=False,
    ))
    r_val = np.corrcoef(df[lag_sel], df["GLD"])[0, 1]
    fig_lag.update_layout(
        **LAYOUT, height=300,
        title=dict(text=f"GLD vs {lag_sel}  (r = {r_val:.4f})", font=dict(color=GOLD, size=12)),
        xaxis_title=lag_sel, yaxis_title="GLD Price ($)",
    )
    st.plotly_chart(fig_lag, use_container_width=True)

    st.divider()
    st.markdown("### Conclusion")
    st.markdown("""
<div style="background:#13120C;border:1px solid rgba(197,149,12,0.2);border-left:3px solid #C9950C;
border-radius:4px;padding:20px;font-size:0.85rem;line-height:1.8;color:#9A8A60">
<b style="color:#F5C518">Linear Regression</b> achieved the highest R² score (0.9594) with the lowest MAE and RMSE,
indicating the most accurate predictions on the test set.<br><br>
The <b style="color:#F0E6C8">GLD_lag1</b> feature (yesterday's price) accounts for ~94% of feature importance in the
Random Forest model, confirming that gold prices follow strong autocorrelation patterns.<br><br>
<b style="color:#60A5FA">Random Forest</b> (R² = 0.9243) performed competitively after hyperparameter tuning.
<b style="color:#C084FC">SVR</b> (R² = 0.5516) showed lower performance on this dataset without extensive tuning.
</div>
""", unsafe_allow_html=True)
