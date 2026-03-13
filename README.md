# VC Funding Predictive Analytics Dashboard
### *AI-Powered Intelligence for Indian Tech Founders*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

---

## What This Is

A fully self-contained Streamlit dashboard for Indian tech founders to benchmark their startup against a 5,000-company synthetic cohort and receive real-time ML predictions on:

- **Funding Probability** — Random Forest classifier trained on sector, ARR, burn, pedigree, IP moat
- **Pre-Money Valuation** — Gradient Boosting regressor with log-scale target
- **Founder Archetype** — K-Means clustering into 4 canonical Indian startup personas
- **Market Intelligence** — 4 interactive Plotly charts from the cohort dataset

> **No `.pkl` files required.** Models train live from `clean_startup_data.csv` on first load and are cached for the session.

---

## Repository Structure

```
├── app.py                     # Streamlit dashboard (all-in-one)
├── clean_startup_data.csv     # 5,000-row benchmark dataset
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Setup & Run

### Local

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`

### Streamlit Cloud (Recommended)

1. Push this repo to GitHub (all 4 files)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy** — done

---

## Algorithms

| Model | Task | Library |
|---|---|---|
| Random Forest | Predict Funding Status (Funded / Bootstrapped / Dead) | scikit-learn |
| Gradient Boosting | Forecast Pre-Money Valuation (log-transformed USD) | scikit-learn |
| K-Means (k=4) | Cluster founders into archetypes / personas | scikit-learn |

All models are trained inside `@st.cache_resource` — they run once per session and are reused on every interaction.

---

## The Four Founder Archetypes

| # | Archetype | Signature |
|---|---|---|
| 🚀 | Venture-Scale Disruptor | High ARR · High pedigree · AI/Fintech |
| ⚙️ | Deep-Tech Builder | Strong IP · Patient capital · R&D-led |
| 🌾 | Bharat Pioneer | Mass-market · CAC-efficient · Agritech/D2C |
| 💼 | Capital-Efficient Operator | Low burn · Steady ARR · SaaS/Logistics |

---

## Business Rationale

India's startup ecosystem entered a structural correction post-2022. Three forces now govern every term sheet:

- **DPI Pressure** — LPs demanding realised returns, not paper markups
- **Profitability Mandate** — Burn Multiple < 2.0 is now table-stakes for Series A
- **Bharat vs India1 Divergence** — Unit economics differ fundamentally across demographic segments

This dashboard operationalises that institutional knowledge for founders who lack a quant benchmark.

---

*Synthetic data only — not investment advice.*
