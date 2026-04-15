"""
app.py — Streamlit Frontend for Gold Price Prediction
AD LAB PROJECT (GROUP-4)
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# Page config

st.set_page_config(
    page_title="Gold Price Oracle",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background:#0A0A08; color:#F0E6C8; }
  [data-testid="stSidebar"]          { background:#111109; border-right:1px solid rgba(197,149,12,0.2); }
  [data-testid="stSidebar"] *        { color:#F0E6C8 !important; }
  [data-testid="stHeader"]           { background:transparent; }
  [data-testid="metric-container"]   { background:#13120C; border:1px solid rgba(197,149,12,0.2);
                                       border-radius:4px; padding:12px 16px;
                                       border-bottom:2px solid #C9950C; }
  [data-testid="stMetricValue"]  { color:#F5C518 !important; font-size:1.6rem !important; }
  [data-testid="stMetricLabel"]  { color:#9A8A60 !important; font-size:0.7rem !important; }
  button[data-baseweb="tab"]                        { background:transparent !important; color:#9A8A60 !important; }
  button[data-baseweb="tab"][aria-selected="true"]  { color:#F5C518 !important; border-bottom:2px solid #C9950C !important; }
  h1 { color:#F5C518 !important; }
  h2, h3 { color:#C9950C !important; }
  [data-testid="stNumberInput"] input { background:#181610 !important; border:1px solid rgba(197,149,12,0.25) !important; color:#F0E6C8 !important; }
  [data-testid="baseButton-primary"]   { background:linear-gradient(135deg,#7A5C0A,#C9950C) !important; border:none !important; color:#0A0A08 !important; font-weight:600 !important; }
  [data-testid="baseButton-secondary"] { background:#181610 !important; border:1px solid rgba(197,149,12,0.3) !important; color:#9A8A60 !important; }
  hr { border-color:rgba(197,149,12,0.15) !important; }
  #MainMenu, footer, header { visibility:hidden; }
  .pred-box  { background:linear-gradient(135deg,#13120C,#1A1810); border:1px solid rgba(245,197,24,0.4);
               border-radius:6px; padding:28px; text-align:center; margin-top:16px; }
  .pred-val  { color:#F5C518; font-size:3rem; font-weight:700; }
  .pred-sub  { color:#9A8A60; font-size:0.75rem; margin-top:6px; }
  .pred-lbl  { color:#9A8A60; font-size:0.65rem; letter-spacing:0.2em; text-transform:uppercase; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)

# ── Load saved models

@st.cache_resource
def load_everything():
    try:
        models = {
            'Linear Regression':   joblib.load('model_lr.pkl'),
            'Tuned Random Forest': joblib.load('model_rf.pkl'),
            'SVR':                 joblib.load('model_svr.pkl'),
        }
        scaler = joblib.load('scaler.pkl')
        data   = joblib.load('model_data.pkl')
        return models, scaler, data
    except FileNotFoundError as e:
        return None, None, str(e)

models, scaler, data = load_everything()

# ── Guard: show setup instructions if models not found

if models is None:
    st.error("⚠️ Model files not found. Please run **model.py** first.")
    st.code("python model.py", language="bash")
    st.markdown("""
**Make sure these files are all in the same folder:**
- `model.py`
- `app.py`
- `gld_price_data.csv`
""")
    st.stop()

# ── Unpack data─

df             = data['df']
X              = data['X']
Y              = data['Y']
X_test         = data['X_test']
Y_test         = data['Y_test']
lr_pred        = data['lr_pred']
rf_pred        = data['rf_pred']
svr_pred       = data['svr_pred']
comparison     = data['comparison']
best_model_name= data['best_model_name']
future_price   = data['future_price']
next_date      = data['next_date']
metrics        = data['metrics']
feature_imp    = data['feature_importance']

PREDS = {
    'Linear Regression':   lr_pred,
    'Tuned Random Forest': rf_pred,
    'SVR':                 svr_pred,
}

# ── Colors──────

GOLD   = "#F5C518"
GOLD2  = "#C9950C"
PANEL  = "#13120C"
DIM    = "#9A8A60"
GREEN  = "#4ADE80"
BLUE   = "#60A5FA"
PURPLE = "#C084FC"
MODEL_COLORS = {'Linear Regression': GOLD2, 'Tuned Random Forest': BLUE, 'SVR': PURPLE}

BASE_LAYOUT = dict(
    paper_bgcolor=PANEL, plot_bgcolor=PANEL,
    font=dict(color=DIM, family="monospace", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor="rgba(197,149,12,0.07)", linecolor="rgba(197,149,12,0.15)"),
    yaxis=dict(gridcolor="rgba(197,149,12,0.07)", linecolor="rgba(197,149,12,0.15)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
)

# ── Sidebar─────

with st.sidebar:
    st.markdown("## ⬡ Gold Price Oracle")
    st.markdown('<p style="color:#9A8A60;font-size:0.8rem;font-style:italic">AD Lab · Group 4</p>', unsafe_allow_html=True)
    st.divider()
    selected_model = st.selectbox("Active Model for Prediction", list(models.keys()), index=0)
    show_residuals = st.toggle("Show residuals plot", value=False)
    st.divider()
    st.markdown(f"""
<p style="font-size:0.75rem;color:#9A8A60;line-height:1.8">
Dataset: GLD ETF<br>
Period: Jan 2008 – May 2018<br>
Records: {len(df):,} trading days<br>
Train / Test: 80% / 20%<br>
Best Model: <b style="color:#F5C518">{best_model_name}</b>
</p>""", unsafe_allow_html=True)

# ── Header──────

st.markdown("# ⬡ Gold Price Forecasting Dashboard")
st.markdown(
    '<p style="color:#9A8A60;font-size:0.9rem;font-style:italic;margin-top:-12px">'
    'AD Lab Project · Group 4 · Linear Regression · Random Forest · SVR</p>',
    unsafe_allow_html=True,
)
st.divider()

# ── KPI strip───

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    latest = df['GLD'].iloc[-1]
    prev   = df['GLD'].iloc[-2]
    st.metric("Latest GLD Close", f"${latest:.2f}", f"{latest-prev:+.2f}")
with k2:
    st.metric("10-Year Range", f"${df['GLD'].min():.0f} – ${df['GLD'].max():.0f}")
with k3:
    best_r2 = metrics[best_model_name]['R2']
    st.metric("Best Model R²", f"{best_r2:.4f}", best_model_name)
with k4:
    st.metric("Best Model MAE", f"${metrics[best_model_name]['MAE']:.4f}")
with k5:
    st.metric("Next Day Forecast", f"${future_price:.2f}", str(next_date.date()))

st.divider()

# ── Tabs────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈  Price History",
    "🤖  Model Performance",
    "🎯  Predict Next Day",
    "🔬  Analysis",
])

# TAB 1 — Price History

with tab1:
    overlay = st.multiselect(
        "Overlay variables (scaled to GLD range for comparison)",
        ["SPX (÷20)", "SLV (×6)", "USO (×8)"],
        default=[],
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df['GLD'],
        name='GLD', line=dict(color=GOLD2, width=1.8),
        fill='tozeroy', fillcolor='rgba(197,149,12,0.06)',
        hovertemplate='<b>%{x|%b %d %Y}</b><br>GLD: $%{y:.2f}<extra></extra>',
    ))
    if "SPX (÷20)"  in overlay: fig.add_trace(go.Scatter(x=df.index, y=df['SPX']/20,   name='SPX÷20', line=dict(color=BLUE,   width=1, dash='dot')))
    if "SLV (×6)"   in overlay: fig.add_trace(go.Scatter(x=df.index, y=df['SLV']*6,    name='SLV×6',  line=dict(color=PURPLE, width=1, dash='dot')))
    if "USO (×8)"   in overlay: fig.add_trace(go.Scatter(x=df.index, y=df['USO']*8,    name='USO×8',  line=dict(color=GREEN,  width=1, dash='dot')))

    split_date = df.index[int(len(df)*0.8)]
    fig.add_vrect(x0=split_date, x1=df.index[-1], fillcolor='rgba(245,197,24,0.03)',
        line_width=1, line_color='rgba(245,197,24,0.15)',
        annotation_text='Test set', annotation_position='top left',
        annotation=dict(font=dict(color=DIM, size=10)),
    )
    fig.update_layout(**BASE_LAYOUT, height=400,
        title=dict(text='GLD ETF Price · 2008–2018', font=dict(color=GOLD, size=14)))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Price",    f"${df['GLD'].mean():.2f}")
    c2.metric("Std Deviation", f"${df['GLD'].std():.2f}")
    c3.metric("All-Time High", f"${df['GLD'].max():.2f}")
    c4.metric("Total Return",  f"{((df['GLD'].iloc[-1]/df['GLD'].iloc[0])-1)*100:+.1f}%")

# TAB 2 — Model Performance

with tab2:
    st.markdown("### Model Comparison")
    col1, col2, col3 = st.columns(3)
    for col, mname in zip([col1, col2, col3], list(metrics.keys())):
        m = metrics[mname]
        c = MODEL_COLORS[mname]
        badge = " ★ BEST" if mname == best_model_name else ""
        col.markdown(
            f'<div style="border:1px solid {c}40;border-left:3px solid {c};background:#13120C;border-radius:4px;padding:16px">'
            f'<p style="color:{c};font-weight:700;margin-bottom:10px">{mname}{badge}</p>'
            f'<p style="font-size:0.7rem;color:#9A8A60">R² Score</p>'
            f'<p style="font-size:1.5rem;color:#F0E6C8;margin:2px 0 10px">{m["R2"]}</p>'
            f'<p style="font-size:0.7rem;color:#9A8A60">MAE &nbsp;/&nbsp; RMSE</p>'
            f'<p style="font-size:1rem;color:#F0E6C8">{m["MAE"]} &nbsp;/&nbsp; {m["RMSE"]}</p>'
            f'</div>', unsafe_allow_html=True,
        )

    st.divider()

    # Actual vs Predicted
    pred_sel = st.radio("View predictions for:", list(metrics.keys()), horizontal=True)
    c = MODEL_COLORS[pred_sel]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=list(range(len(Y_test))), y=Y_test.values,
        name='Actual', line=dict(color='#F0E6C8', width=1.5),
        hovertemplate='Actual: $%{y:.2f}<extra></extra>'))
    fig2.add_trace(go.Scatter(x=list(range(len(Y_test))), y=PREDS[pred_sel],
        name=pred_sel, line=dict(color=c, width=1.5, dash='dash'),
        hovertemplate=f'{pred_sel}: $%{{y:.2f}}<extra></extra>'))
    fig2.update_layout(**BASE_LAYOUT, height=350,
        title=dict(text=f'Actual vs Predicted — {pred_sel}', font=dict(color=GOLD, size=13)),
        xaxis_title='Test Data Points', yaxis_title='GLD Price ($)')
    st.plotly_chart(fig2, use_container_width=True)

    # Metrics bar charts
    st.markdown("### Metrics Comparison")
    mc1, mc2, mc3 = st.columns(3)
    metric_df = pd.DataFrame(metrics).T.reset_index().rename(columns={'index': 'Model'})
    for col, metric, higher_better in [(mc1,'R2',True),(mc2,'MAE',False),(mc3,'RMSE',False)]:
        best_val = metric_df[metric].max() if higher_better else metric_df[metric].min()
        bar_colors = [GOLD2 if v == best_val else DIM for v in metric_df[metric]]
        fig_m = go.Figure(go.Bar(
            x=metric_df['Model'], y=metric_df[metric],
            marker_color=bar_colors,
            text=[f'{v:.4f}' for v in metric_df[metric]],
            textposition='outside', textfont=dict(color='#F0E6C8', size=10),
        ))
        fig_m.update_layout(**BASE_LAYOUT, height=260, showlegend=False,
            title=dict(text=metric, font=dict(color=GOLD, size=12)))
        col.plotly_chart(fig_m, use_container_width=True)

    if show_residuals:
        st.divider()
        st.markdown("### Residuals")
        residuals = Y_test.values - PREDS[pred_sel]
        fig_res = go.Figure()
        fig_res.add_trace(go.Scatter(x=list(range(len(residuals))), y=residuals,
            mode='markers', marker=dict(color=c, size=3, opacity=0.6)))
        fig_res.add_hline(y=0, line_color=DIM, line_dash='dash', line_width=1)
        fig_res.update_layout(**BASE_LAYOUT, height=260,
            title=dict(text=f'Residuals — {pred_sel}', font=dict(color=GOLD, size=12)),
            xaxis_title='Test Index', yaxis_title='Error ($)')
        st.plotly_chart(fig_res, use_container_width=True)

# TAB 3 — Predict Next Day

with tab3:
    st.markdown(f"### Predict Next-Day GLD Price")
    st.markdown(
        f'<p style="color:#9A8A60;font-size:0.8rem">Active model: '
        f'<b style="color:{MODEL_COLORS[selected_model]}">{selected_model}</b> '
        f'(change in sidebar) · R² = {metrics[selected_model]["R2"]}</p>',
        unsafe_allow_html=True,
    )

    # Autofill from last known row
    last_row = X.iloc[-1]
    if st.button("⬡  Autofill with Latest Data (May 16, 2018)", type="secondary"):
        for key in ['spx','uso','slv','eurusd','lag1','lag2','lag3']:
            st.session_state[key] = float(last_row[{
                'spx':'SPX','uso':'USO','slv':'SLV','eurusd':'EUR/USD',
                'lag1':'GLD_lag1','lag2':'GLD_lag2','lag3':'GLD_lag3'
            }[key]])

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        spx    = st.number_input("SPX — S&P 500",         value=st.session_state.get('spx',    2725.78), step=1.0,   format="%.2f")
        uso    = st.number_input("USO — Oil ETF",          value=st.session_state.get('uso',    14.41),   step=0.01,  format="%.4f")
        slv    = st.number_input("SLV — Silver ETF",       value=st.session_state.get('slv',    15.45),   step=0.01,  format="%.4f")
        eurusd = st.number_input("EUR/USD",                value=st.session_state.get('eurusd', 1.1820),  step=0.001, format="%.4f")
    with col_b:
        lag1   = st.number_input("GLD Lag 1 — Yesterday", value=st.session_state.get('lag1',   124.49),  step=0.01,  format="%.4f")
        lag2   = st.number_input("GLD Lag 2 — 2 Days Ago",value=st.session_state.get('lag2',   125.18),  step=0.01,  format="%.4f")
        lag3   = st.number_input("GLD Lag 3 — 3 Days Ago",value=st.session_state.get('lag3',   124.33),  step=0.01,  format="%.4f")
        st.markdown(
            '<p style="font-size:0.7rem;color:#5A5030;margin-top:8px">'
            '💡 Lag fields = the last 3 GLD closing prices in order.</p>',
            unsafe_allow_html=True,
        )

    st.divider()

    if st.button("⬡  Run Prediction", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            'SPX': spx, 'USO': uso, 'SLV': slv, 'EUR/USD': eurusd,
            'GLD_lag1': lag1, 'GLD_lag2': lag2, 'GLD_lag3': lag3,
        }])

        # Use the actual saved model — same predict() call as the notebook
        model = models[selected_model]
        if selected_model == 'SVR':
            prediction = model.predict(scaler.transform(input_df))[0]
        else:
            prediction = model.predict(input_df)[0]

        delta = prediction - lag1
        direction = '↑' if delta > 0 else '↓'

        st.markdown(
            f'<div class="pred-box">'
            f'<div class="pred-lbl">Predicted Next-Day GLD Price · {selected_model}</div>'
            f'<div class="pred-val">${prediction:.2f}</div>'
            f'<div class="pred-sub">'
            f'{direction} {delta:+.2f} vs yesterday · '
            f'R² = {metrics[selected_model]["R2"]} · '
            f'MAE = ${metrics[selected_model]["MAE"]:.4f}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # All 3 models side by side
        st.divider()
        st.markdown("#### All Models Comparison")
        comp_cols = st.columns(3)
        for col, mname in zip(comp_cols, list(models.keys())):
            m_obj = models[mname]
            p = m_obj.predict(scaler.transform(input_df))[0] if mname == 'SVR' else m_obj.predict(input_df)[0]
            c = MODEL_COLORS[mname]
            border = f'border:1px solid {c}' if mname == selected_model else 'border:1px solid rgba(197,149,12,0.15)'
            col.markdown(
                f'<div style="{border};background:#13120C;border-radius:4px;padding:14px;text-align:center">'
                f'<p style="color:{c};font-size:0.7rem;margin-bottom:6px">{mname}</p>'
                f'<p style="font-size:1.4rem;color:#F0E6C8">${p:.2f}</p>'
                f'<p style="font-size:0.65rem;color:#5A5030">R² {metrics[mname]["R2"]}</p>'
                f'</div>', unsafe_allow_html=True,
            )

# TAB 4 — Analysis

with tab4:
    a1, a2 = st.columns(2)

    with a1:
        st.markdown("### Feature Importance (Random Forest)")
        fig_fi = go.Figure(go.Bar(
            x=feature_imp.values[::-1], y=feature_imp.index[::-1],
            orientation='h',
            marker=dict(color=feature_imp.values[::-1],
                colorscale=[[0,'#1A1810'],[0.3,'#7A5C0A'],[1,'#F5C518']]),
            text=[f'{v*100:.1f}%' for v in feature_imp.values[::-1]],
            textposition='outside', textfont=dict(color='#F0E6C8', size=10),
        ))
        fig_fi.update_layout(**BASE_LAYOUT, height=320,
            title=dict(text='Feature Importance', font=dict(color=GOLD, size=12)),
            xaxis_title='Importance')
        st.plotly_chart(fig_fi, use_container_width=True)

    with a2:
        st.markdown("### Correlation Matrix")
        corr = df[['GLD','SPX','USO','SLV','EUR/USD']].corr()
        fig_hm = px.imshow(corr, text_auto='.2f', aspect='auto',
            color_continuous_scale=[[0,'#2D1515'],[0.5,'#1A1810'],[1,'#F5C518']],
            zmin=-1, zmax=1)
        fig_hm.update_layout(**BASE_LAYOUT, height=320, coloraxis_showscale=False,
            title=dict(text='Pearson Correlation', font=dict(color=GOLD, size=12)))
        fig_hm.update_traces(textfont=dict(color='#F0E6C8', size=10))
        st.plotly_chart(fig_hm, use_container_width=True)

    st.divider()

    # Notebook's ranking table
    st.markdown("### Model Ranking")
    display_cols = ['Model','R2 Score','MAE','RMSE','Average Rank']
    st.dataframe(
        comparison[display_cols].style
            .format({'R2 Score':'{:.4f}','MAE':'{:.4f}','RMSE':'{:.4f}','Average Rank':'{:.2f}'})
            .highlight_min(subset=['Average Rank'], color='#2A2000'),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("### Conclusion")
    st.markdown(f"""
<div style="background:#13120C;border:1px solid rgba(197,149,12,0.2);border-left:3px solid #C9950C;
border-radius:4px;padding:20px;font-size:0.85rem;line-height:1.8;color:#9A8A60">
<b style="color:#F5C518">{best_model_name}</b> was selected as the best model based on combined metric ranking
(R², MAE, RMSE). It achieved R² = <b style="color:#F0E6C8">{metrics[best_model_name]['R2']}</b>,
MAE = <b style="color:#F0E6C8">{metrics[best_model_name]['MAE']}</b>,
RMSE = <b style="color:#F0E6C8">{metrics[best_model_name]['RMSE']}</b>.<br><br>
The <b style="color:#F0E6C8">GLD_lag1</b> feature dominates with ~{feature_imp.iloc[0]*100:.0f}% importance,
confirming that gold prices are highly autocorrelated — yesterday's price is the strongest predictor of today's.
</div>
""", unsafe_allow_html=True)
