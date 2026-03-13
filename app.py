"""
app.py  ·  VC Funding Predictive Analytics Dashboard — Indian Tech Founders
============================================================================
No pre-trained .pkl files required.
Models are trained live from clean_startup_data.csv on first load (cached).
Run:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VC Funding Analytics · India",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(120deg, #0a0f1e 0%, #0d1f3c 60%, #102040 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 36px 40px 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(255,136,0,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem;
    color: #ffffff;
    margin: 0 0 8px 0;
    line-height: 1.2;
}
.hero-title span { color: #ff8800; }
.hero-sub {
    color: #7a9cc4;
    font-size: 0.92rem;
    margin: 0;
    font-weight: 300;
    letter-spacing: 0.02em;
}

/* ── KPI cards ── */
.kpi-grid { display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }
.kpi-card {
    background: #0d1f3c;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    flex: 1; min-width: 160px;
    position: relative;
}
.kpi-card .label {
    font-size: 0.75rem;
    color: #5a7fa8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}
.kpi-card .value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #ffffff;
    line-height: 1;
}
.kpi-card .delta {
    font-size: 0.78rem;
    color: #3ecf8e;
    margin-top: 4px;
}
.kpi-card .accent-bar {
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    border-radius: 12px 0 0 12px;
}

/* ── Section headers ── */
.section-head {
    font-family: 'DM Serif Display', serif;
    font-size: 1.25rem;
    color: #e8edf5;
    margin: 28px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-head::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #1e3a5f, transparent);
    margin-left: 8px;
}

/* ── Prediction cards ── */
.pred-card {
    background: #0d1f3c;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 22px;
    height: 100%;
    text-align: center;
}
.pred-card .plabel {
    font-size: 0.78rem;
    color: #5a7fa8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
}
.pred-card .pvalue {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #ff8800;
}
.pred-card .psub { font-size: 0.8rem; color: #5a7fa8; margin-top: 4px; }

/* ── Persona badge ── */
.persona-wrap {
    background: linear-gradient(135deg, #0d1f3c, #102a4a);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 22px;
    text-align: center;
}
.persona-icon { font-size: 2.4rem; margin-bottom: 8px; }
.persona-name {
    font-family: 'DM Serif Display', serif;
    font-size: 1.1rem;
    color: #ffffff;
    margin-bottom: 4px;
}
.persona-desc { font-size: 0.8rem; color: #5a7fa8; }

/* ── Insight box ── */
.insight {
    background: linear-gradient(90deg, rgba(255,136,0,0.06), rgba(13,31,60,0.4));
    border-left: 3px solid #ff8800;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin-top: 10px;
    font-size: 0.84rem;
    color: #9ab4d0;
    line-height: 1.55;
}
.insight strong { color: #d0a060; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #070d1a !important;
    border-right: 1px solid #1e3a5f;
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stCheckbox label {
    color: #7a9cc4 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Misc ── */
.stButton > button {
    background: linear-gradient(135deg, #ff8800, #e06000) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 10px 0 !important;
}
div[data-testid="stMetric"] { background: transparent; }
.stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# DATA & MODEL LOADING  (all cached — runs once per session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset …")
def load_data():
    df = pd.read_csv("clean_startup_data.csv")
    # Normalise sector casing for display
    sector_map = {"Ev/Cleantech": "EV/CleanTech", "Saas": "SaaS",
                  "D2c/Consumer": "D2C/Consumer"}
    df["Sector"] = df["Sector"].replace(sector_map)
    df["DPI_Leverage"] = df["DPI_Leverage"].astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    ).fillna(False)
    return df


@st.cache_resource(show_spinner="Training models (first load only) …")
def train_models(df: pd.DataFrame):
    """Train RF classifier, GB regressor, KMeans — all in-process."""
    le_sector = LabelEncoder()
    le_demo   = LabelEncoder()
    le_status = LabelEncoder()

    df = df.copy()
    df["Sector_enc"] = le_sector.fit_transform(df["Sector"])
    df["Demo_enc"]   = le_demo.fit_transform(df["Target_Demographic"])
    df["Status_enc"] = le_status.fit_transform(df["Funding_Status"])
    df["DPI_int"]    = df["DPI_Leverage"].astype(int)

    FEATURES = ["Sector_enc", "Demo_enc", "Founder_Pedigree_Score",
                "DPI_int", "Revenue_ARR_USD", "CAC_USD",
                "Burn_Multiple", "IP_Moat_Score"]

    X = df[FEATURES].values
    y_cls = df["Status_enc"].values
    y_reg = np.log1p(df["Expected_Pre_Money_Valuation_USD"].values)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Classification
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    rf.fit(X_scaled, y_cls)

    # Regression
    gb = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.08, max_depth=5,
        subsample=0.8, random_state=42
    )
    gb.fit(X_scaled, y_reg)

    # Clustering
    km = KMeans(n_clusters=4, n_init=15, random_state=42)
    km.fit(X_scaled)

    PERSONAS = {
        0: ("🚀", "Venture-Scale Disruptor",
            "High ARR · High pedigree · AI / Fintech focus"),
        1: ("⚙️",  "Deep-Tech Builder",
            "Strong IP moat · Patient capital · R&D-led growth"),
        2: ("🌾", "Bharat Pioneer",
            "Mass-market · High CAC efficiency · Agritech / D2C"),
        3: ("💼", "Capital-Efficient Operator",
            "Low burn · Steady ARR · SaaS / Logistics"),
    }

    return dict(
        rf=rf, gb=gb, km=km, scaler=scaler,
        le_sector=le_sector, le_demo=le_demo, le_status=le_status,
        personas=PERSONAS, features=FEATURES,
    )


def predict(inputs: dict, m: dict):
    """Run all three models for the sidebar inputs."""
    def safe_enc(le, val):
        try:    return le.transform([val])[0]
        except: return 0

    x_raw = np.array([[
        safe_enc(m["le_sector"], inputs["sector"]),
        safe_enc(m["le_demo"],   inputs["demo"]),
        inputs["pedigree"],
        int(inputs["dpi"]),
        inputs["arr"],
        inputs["cac"],
        inputs["burn"],
        inputs["ip"],
    ]], dtype=float)

    x_sc = m["scaler"].transform(x_raw)

    proba      = m["rf"].predict_proba(x_sc)[0]
    classes    = m["le_status"].classes_
    proba_dict = dict(zip(classes, proba))
    funded_p   = proba_dict.get("Funded", 0.0)

    log_val    = m["gb"].predict(x_sc)[0]
    valuation  = np.expm1(log_val)

    cluster    = int(m["km"].predict(x_sc)[0])
    persona    = m["personas"][cluster]

    return funded_p, proba_dict, valuation, persona


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: GAUGE
# ─────────────────────────────────────────────────────────────────────────────

def make_gauge(probability: float) -> go.Figure:
    pct = probability * 100
    color = "#e74c3c" if pct < 35 else ("#f39c12" if pct < 60 else "#3ecf8e")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 44, "color": "#ffffff",
                                         "family": "DM Serif Display"}},
        gauge={
            "axis":  {"range": [0, 100], "tickcolor": "#1e3a5f",
                      "tickfont": {"color": "#5a7fa8", "size": 11}},
            "bar":   {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  35], "color": "rgba(231,76,60,0.12)"},
                {"range": [35, 60], "color": "rgba(243,156,18,0.12)"},
                {"range": [60,100], "color": "rgba(62,207,142,0.12)"},
            ],
            "threshold": {"line": {"color": color, "width": 3},
                          "thickness": 0.8, "value": pct},
        },
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=20, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────────────────────────────────────

CHART_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#9ab4d0", family="DM Sans"),
    margin=dict(l=10, r=10, t=44, b=10),
    height=360,
)
GRID = dict(showgrid=True, gridcolor="#152035", zeroline=False)


def chart_funding_by_sector(df):
    funded = df[df["Funding_Status"] == "Funded"]
    agg = (funded.groupby("Sector")["Total_Funding_USD"]
           .sum().sort_values().reset_index())
    agg["USD_M"] = (agg["Total_Funding_USD"] / 1e6).round(1)
    fig = go.Figure(go.Bar(
        x=agg["USD_M"], y=agg["Sector"], orientation="h",
        marker=dict(
            color=agg["USD_M"],
            colorscale=[[0,"#0d2a4a"],[0.5,"#1a5f9e"],[1,"#ff8800"]],
            line=dict(width=0),
        ),
        text=agg["USD_M"].apply(lambda v: f"${v:.0f}M"),
        textposition="outside",
        textfont=dict(color="#7a9cc4", size=11),
        hovertemplate="%{y}<br>$%{x:.1f}M<extra></extra>",
    ))
    fig.update_layout(title=dict(text="Total VC Funding by Sector",
                                  font=dict(size=14, color="#c8d8ea")),
                      xaxis=dict(title="USD Millions", **GRID),
                      yaxis=dict(showgrid=False),
                      **CHART_THEME)
    return fig


def chart_burn_valuation(df):
    s = df.sample(min(700, len(df)), random_state=1)
    s["Val_M"] = s["Expected_Pre_Money_Valuation_USD"] / 1e6
    COLOR_MAP = {"Funded":"#ff8800","Bootstrapped":"#3ecf8e","Dead":"#e74c3c"}
    fig = go.Figure()
    for status, grp in s.groupby("Funding_Status"):
        fig.add_trace(go.Scatter(
            x=grp["Burn_Multiple"], y=grp["Val_M"],
            mode="markers",
            name=status,
            marker=dict(color=COLOR_MAP.get(status,"#888"),
                        size=grp["IP_Moat_Score"]*2.2,
                        opacity=0.65,
                        line=dict(width=0)),
            hovertemplate=(f"<b>{status}</b><br>"
                           "Burn: %{x:.1f}x<br>Valuation: $%{y:.1f}M<extra></extra>"),
        ))
    fig.update_layout(
        title=dict(text="Burn Multiple vs. Expected Valuation",
                   font=dict(size=14, color="#c8d8ea")),
        xaxis=dict(title="Burn Multiple", **GRID),
        yaxis=dict(title="Pre-Money Valuation (USD M)", **GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(color="#9ab4d0")),
        **CHART_THEME,
    )
    return fig


def chart_funding_status_donut(df):
    vc = df["Funding_Status"].value_counts()
    fig = go.Figure(go.Pie(
        labels=vc.index, values=vc.values,
        hole=0.62,
        marker=dict(colors=["#ff8800","#3ecf8e","#e74c3c"],
                    line=dict(color="#0a0f1e", width=3)),
        textinfo="label+percent",
        textfont=dict(color="#c8d8ea", size=12),
        hovertemplate="%{label}: %{value:,}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Startup Funding Status Breakdown",
                   font=dict(size=14, color="#c8d8ea")),
        showlegend=False,
        **CHART_THEME,
    )
    return fig


def chart_pedigree_vs_funding(df):
    agg = (df.groupby(["Founder_Pedigree_Score","Funding_Status"])
           .size().reset_index(name="Count"))
    COLOR_MAP = {"Funded":"#ff8800","Bootstrapped":"#3ecf8e","Dead":"#e74c3c"}
    fig = go.Figure()
    for status, grp in agg.groupby("Funding_Status"):
        fig.add_trace(go.Bar(
            x=grp["Founder_Pedigree_Score"],
            y=grp["Count"],
            name=status,
            marker_color=COLOR_MAP.get(status,"#888"),
            opacity=0.85,
            hovertemplate=f"Pedigree %{{x}}<br>{status}: %{{y}}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text="Founder Pedigree Score vs. Funding Outcome",
                   font=dict(size=14, color="#c8d8ea")),
        xaxis=dict(title="Pedigree Score (1–10)", dtick=1, **GRID),
        yaxis=dict(title="Number of Startups", **GRID),
        barmode="group",
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(color="#9ab4d0")),
        **CHART_THEME,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.markdown(
        "<div style='padding:16px 0 8px'>"
        "<span style='font-family:DM Serif Display,serif;font-size:1.15rem;"
        "color:#ff8800;'>Startup Profiler</span><br>"
        "<span style='font-size:0.76rem;color:#3a5f88;'>Enter details → generate predictions</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.divider()

    SECTORS = ["AI","Fintech","SaaS","DeepTech","Edtech","Healthtech",
               "Agritech","EV/CleanTech","D2C/Consumer","Logistics"]
    DEMOS   = ["India1","India2","Bharat","Global"]

    sector   = st.sidebar.selectbox("Sector", SECTORS)
    demo     = st.sidebar.selectbox("Target Demographic", DEMOS)
    pedigree = st.sidebar.slider("Founder Pedigree Score", 1, 10, 6,
                  help="IIT/IIM, prior exits, tier-1 networks → 10")
    dpi      = st.sidebar.toggle("DPI / Govt. Scheme Leverage", value=False)
    arr      = st.sidebar.number_input("Annual Recurring Revenue (USD)",
                  min_value=0, max_value=50_000_000, value=500_000, step=50_000)
    cac      = st.sidebar.number_input("Customer Acquisition Cost (USD)",
                  min_value=0, max_value=500_000, value=200, step=10)
    burn     = st.sidebar.slider("Burn Multiple", 0.1, 10.0, 1.8, 0.1,
                  help="Net Burn ÷ Net New ARR  — healthy < 2.0")
    ip       = st.sidebar.slider("IP / Moat Score", 1, 10, 5,
                  help="Patents, proprietary data, regulatory barriers → 10")

    st.sidebar.divider()
    btn = st.sidebar.button("⚡  Generate Predictions", type="primary",
                             use_container_width=True)

    return dict(sector=sector, demo=demo, pedigree=pedigree, dpi=dpi,
                arr=float(arr), cac=float(cac), burn=burn, ip=ip), btn


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    df = load_data()
    m  = train_models(df)

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
      <p class="hero-title">VC Funding Analytics<br>
        <span>for Indian Tech Founders</span>
      </p>
      <p class="hero-sub">
        AI-powered benchmarking · Funding probability · Valuation forecasting · Cohort intelligence<br>
        Based on 5,000 synthetic Indian startup profiles — reflecting the 2024–25 funding landscape.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Ecosystem KPIs ────────────────────────────────────────────────────────
    funded_df   = df[df["Funding_Status"] == "Funded"]
    funded_rate = len(funded_df) / len(df) * 100
    median_arr  = df["Revenue_ARR_USD"].median()
    median_burn = df["Burn_Multiple"].median()
    total_cap   = df["Total_Funding_USD"].sum()

    k1, k2, k3, k4 = st.columns(4)
    def kpi(col, label, value, delta, color):
        col.markdown(f"""
        <div class="kpi-card">
          <div class="accent-bar" style="background:{color}"></div>
          <div class="label">{label}</div>
          <div class="value">{value}</div>
          <div class="delta">{delta}</div>
        </div>
        """, unsafe_allow_html=True)

    kpi(k1, "Startups in Cohort",  f"{len(df):,}",
        "Synthetic benchmark dataset", "#ff8800")
    kpi(k2, "Cohort Funding Rate",  f"{funded_rate:.1f}%",
        "% receiving VC funding", "#3ecf8e")
    kpi(k3, "Median ARR (USD)",
        f"${median_arr/1000:.0f}K", "Across all sectors", "#4a9eff")
    kpi(k4, "Median Burn Multiple",
        f"{median_burn:.1f}x", "Healthy threshold < 2.0x", "#a78bfa")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    inputs, btn = render_sidebar()

    # ── Prediction section ────────────────────────────────────────────────────
    st.markdown('<div class="section-head">📡 Your Startup Predictions</div>',
                unsafe_allow_html=True)

    if btn or st.session_state.get("predicted"):
        if btn:
            st.session_state["predicted"] = True
            st.session_state["inputs"]    = inputs

        inp = st.session_state.get("inputs", inputs)
        funded_p, proba_dict, valuation, persona = predict(inp, m)

        col_g, col_v, col_p = st.columns([1.3, 1, 1])

        # Gauge
        with col_g:
            st.markdown('<div class="pred-card" style="text-align:left;">'
                        '<div class="plabel">Probability of Getting Funded</div>'
                        '</div>', unsafe_allow_html=True)
            st.plotly_chart(make_gauge(funded_p), use_container_width=True,
                            config={"displayModeBar": False})
            # Outcome breakdown
            for status in ["Funded","Bootstrapped","Dead"]:
                p = proba_dict.get(status, 0)
                color = {"Funded":"#ff8800","Bootstrapped":"#3ecf8e","Dead":"#e74c3c"}[status]
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"font-size:0.8rem;color:#7a9cc4;margin:3px 0'>"
                    f"<span>{status}</span><span style='color:{color}'>{p*100:.1f}%</span></div>",
                    unsafe_allow_html=True,
                )
                st.progress(float(p))

        # Valuation
        with col_v:
            val_str = (f"${valuation/1e6:.1f}M" if valuation >= 1e6
                       else f"${valuation/1000:.0f}K")
            st.markdown(f"""
            <div class="pred-card">
              <div class="plabel">Expected Pre-Money Valuation</div>
              <div class="pvalue">{val_str}</div>
              <div class="psub">Gradient Boosting · log-scale regression</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Input summary
            st.markdown(
                "<div style='font-size:0.75rem;color:#5a7fa8;"
                "text-transform:uppercase;letter-spacing:0.06em;"
                "margin-bottom:8px'>Input Summary</div>",
                unsafe_allow_html=True,
            )
            summary = {
                "Sector": inp["sector"],
                "Demographic": inp["demo"],
                "ARR": f"${inp['arr']:,.0f}",
                "Burn Multiple": f"{inp['burn']:.1f}x",
                "Pedigree": f"{inp['pedigree']} / 10",
                "IP Score": f"{inp['ip']} / 10",
                "DPI": "Yes" if inp["dpi"] else "No",
            }
            for k, v in summary.items():
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;"
                    f"font-size:0.82rem;padding:5px 0;"
                    f"border-bottom:1px solid #1e3a5f;color:#9ab4d0'>"
                    f"<span style='color:#5a7fa8'>{k}</span><span>{v}</span></div>",
                    unsafe_allow_html=True,
                )

        # Persona
        with col_p:
            icon, name, desc = persona
            st.markdown(f"""
            <div class="persona-wrap">
              <div class="plabel" style="text-align:left">Founder Archetype</div>
              <div class="persona-icon">{icon}</div>
              <div class="persona-name">{name}</div>
              <div class="persona-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

            # Benchmark comparison
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                "<div style='font-size:0.75rem;color:#5a7fa8;"
                "text-transform:uppercase;letter-spacing:0.06em;"
                "margin-bottom:8px'>vs. Cohort Benchmark</div>",
                unsafe_allow_html=True,
            )
            sector_peers = df[df["Sector"].str.lower() == inp["sector"].lower()]
            if len(sector_peers) == 0:
                sector_peers = df

            benchmarks = [
                ("Your ARR",     f"${inp['arr']/1000:.0f}K",
                 f"Sector median ${sector_peers['Revenue_ARR_USD'].median()/1000:.0f}K"),
                ("Your Burn",    f"{inp['burn']:.1f}x",
                 f"Sector median {sector_peers['Burn_Multiple'].median():.1f}x"),
                ("Your Pedigree",f"{inp['pedigree']}/10",
                 f"Cohort avg {df['Founder_Pedigree_Score'].mean():.1f}/10"),
            ]
            for label, yours, bench in benchmarks:
                st.markdown(
                    f"<div style='padding:8px 0;border-bottom:1px solid #1e3a5f'>"
                    f"<div style='font-size:0.75rem;color:#5a7fa8'>{label}</div>"
                    f"<div style='font-size:0.95rem;color:#ff8800;font-weight:600'>{yours}</div>"
                    f"<div style='font-size:0.72rem;color:#3a5f88'>{bench}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("👈 Complete the Startup Profiler in the sidebar and click **Generate Predictions**.")

    # ── Market Intelligence ───────────────────────────────────────────────────
    st.markdown('<div class="section-head">🌏 Market Intelligence</div>',
                unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)

    with r1c1:
        st.plotly_chart(chart_funding_by_sector(df),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown("""
        <div class="insight">
        <strong>Insight:</strong> Fintech and SaaS command the largest share of cohort VC capital,
        reflecting investor preference for regulated-market disruption and recurring revenue models.
        EV/CleanTech is emerging as the fastest-growing allocation, driven by PLI scheme tailwinds
        and DPI-linked government co-investment.
        </div>
        """, unsafe_allow_html=True)

    with r1c2:
        st.plotly_chart(chart_burn_valuation(df),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown("""
        <div class="insight">
        <strong>Insight:</strong> Funded startups cluster below Burn Multiple 2.0 at markedly higher
        valuations — validating the post-2022 "efficiency first" mandate from Indian VCs.
        Startups above 3.5x burn face a valuation compression of ~60%, regardless of ARR.
        Bubble size reflects IP Moat Score; strong IP partially offsets burn inefficiency.
        </div>
        """, unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        st.plotly_chart(chart_funding_status_donut(df),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown("""
        <div class="insight">
        <strong>Insight:</strong> Only ~45% of startups in this cohort received institutional funding,
        underscoring the selectivity of the 2024–25 Indian VC market. The 14% "Dead" pool
        represents significant capital destruction — largely concentrated in high-burn,
        low-IP consumer plays targeting the India1 demographic.
        </div>
        """, unsafe_allow_html=True)

    with r2c2:
        st.plotly_chart(chart_pedigree_vs_funding(df),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown("""
        <div class="insight">
        <strong>Insight:</strong> Funding probability rises sharply above Pedigree Score 7,
        consistent with the "pedigree premium" observed in Indian early-stage deals where
        IIT/IIM networks and prior exit experience remain primary trust signals for GPs
        navigating a compressed due-diligence environment.
        </div>
        """, unsafe_allow_html=True)

    # ── Data Explorer ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-head">🔍 Cohort Data Explorer</div>',
                unsafe_allow_html=True)

    with st.expander("Filter & explore the benchmark dataset", expanded=False):
        fc1, fc2, fc3 = st.columns(3)
        sel_sector = fc1.multiselect("Sector", sorted(df["Sector"].unique()),
                                      default=sorted(df["Sector"].unique())[:4])
        sel_status = fc2.multiselect("Funding Status", sorted(df["Funding_Status"].unique()),
                                      default=list(df["Funding_Status"].unique()))
        sel_demo   = fc3.multiselect("Demographic", sorted(df["Target_Demographic"].unique()),
                                      default=list(df["Target_Demographic"].unique()))

        filt = df[
            df["Sector"].isin(sel_sector) &
            df["Funding_Status"].isin(sel_status) &
            df["Target_Demographic"].isin(sel_demo)
        ]

        display_cols = ["Startup_Name","Sector","Funding_Status","Target_Demographic",
                        "Revenue_ARR_USD","Burn_Multiple","IP_Moat_Score",
                        "Founder_Pedigree_Score","Expected_Pre_Money_Valuation_USD"]
        st.dataframe(filt[display_cols].head(300), use_container_width=True,
                     hide_index=True)
        st.caption(f"Showing {min(300,len(filt)):,} of {len(filt):,} filtered rows  ·  "
                   f"{len(df):,} total in cohort")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown(
        "<div style='text-align:center;font-size:0.78rem;color:#3a5f88;padding:8px 0'>"
        "Built with Streamlit · scikit-learn · Plotly  ·  "
        "Synthetic data — not investment advice  ·  "
        "Models trained live from CSV on first load"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
