"""
Basic Investment Robo-Advisor
-----------------------------
A simple Streamlit app that:
  1. Profiles the investor's risk tolerance via a short questionnaire
  2. Recommends a diversified asset allocation
  3. Estimates portfolio return/risk using capital market assumptions
  4. Runs a Monte Carlo simulation to project goal outcomes
  5. Provides a rebalancing calculator

Educational purposes only. Not financial advice.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="Robo Advisor", page_icon="📈", layout="wide")

# --------------------------------------------------------------------------
# Capital market assumptions (long-term, illustrative, annual)
# --------------------------------------------------------------------------
ASSETS = ["Equities", "Bonds", "Real Estate (REITs)", "Gold", "Cash"]
EXP_RETURN = np.array([0.080, 0.040, 0.065, 0.040, 0.020])
VOLATILITY = np.array([0.160, 0.060, 0.180, 0.150, 0.010])
CORRELATION = np.array(
    [
        [1.00, 0.10, 0.70, 0.05, 0.00],
        [0.10, 1.00, 0.20, 0.25, 0.20],
        [0.70, 0.20, 1.00, 0.10, 0.00],
        [0.05, 0.25, 0.10, 1.00, 0.05],
        [0.00, 0.20, 0.00, 0.05, 1.00],
    ]
)
COV = np.outer(VOLATILITY, VOLATILITY) * CORRELATION

# --------------------------------------------------------------------------
# Risk profiles and model portfolios (% weights, order matches ASSETS)
# --------------------------------------------------------------------------
PROFILES = [
    "Conservative",
    "Moderately Conservative",
    "Moderate",
    "Moderately Aggressive",
    "Aggressive",
]
MODEL_PORTFOLIOS = {
    "Conservative": [15, 55, 5, 10, 15],
    "Moderately Conservative": [30, 45, 5, 10, 10],
    "Moderate": [50, 30, 7, 8, 5],
    "Moderately Aggressive": [65, 18, 7, 7, 3],
    "Aggressive": [80, 5, 8, 5, 2],
}

QUESTIONS = {
    "If your portfolio fell 20% in a month, what would you do?": {
        "Sell everything": 1,
        "Sell some": 2,
        "Hold and wait": 3,
        "Buy a little more": 4,
        "Buy aggressively": 5,
    },
    "What is your primary investment goal?": {
        "Protect my capital": 1,
        "Steady income": 2,
        "Balanced growth": 3,
        "Long-term growth": 4,
        "Maximum growth": 5,
    },
    "How much investing experience do you have?": {
        "None": 1,
        "Beginner (< 1 year)": 2,
        "Some (1-3 years)": 3,
        "Experienced (3-7 years)": 4,
        "Expert (7+ years)": 5,
    },
    "What share of your total savings is this investment?": {
        "Over 75%": 1,
        "50-75%": 2,
        "25-50%": 3,
        "10-25%": 4,
        "Under 10%": 5,
    },
    "How stable is your income?": {
        "Very unstable": 1,
        "Somewhat unstable": 2,
        "Moderately stable": 3,
        "Stable": 4,
        "Very stable": 5,
    },
}


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------
def risk_profile_from_score(avg_score: float, horizon_years: int) -> str:
    """Map average questionnaire score (1-5) to a profile, capped by horizon."""
    idx = min(4, int((avg_score - 1) / 4 * 5))
    # Short horizons limit how much risk is sensible
    if horizon_years <= 2:
        idx = min(idx, 1)
    elif horizon_years <= 5:
        idx = min(idx, 2)
    elif horizon_years <= 8:
        idx = min(idx, 3)
    return PROFILES[idx]


def portfolio_stats(weights: np.ndarray):
    ret = float(weights @ EXP_RETURN)
    vol = float(np.sqrt(weights @ COV @ weights))
    return ret, vol


@st.cache_data(show_spinner=False)
def monte_carlo(
    initial: float,
    monthly: float,
    years: int,
    mu: float,
    sigma: float,
    n_sims: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Simulate monthly portfolio values. Returns array (n_sims, months+1)."""
    rng = np.random.default_rng(seed)
    months = years * 12
    m_mean = (mu - 0.5 * sigma**2) / 12
    m_std = sigma / np.sqrt(12)
    shocks = rng.normal(m_mean, m_std, size=(n_sims, months))
    paths = np.empty((n_sims, months + 1))
    paths[:, 0] = initial
    for t in range(months):
        paths[:, t + 1] = (paths[:, t] + monthly) * np.exp(shocks[:, t])
    return paths


def fmt_money(x: float, symbol: str) -> str:
    return f"{symbol}{x:,.0f}"


# --------------------------------------------------------------------------
# Sidebar: investor inputs
# --------------------------------------------------------------------------
st.sidebar.header("Your Details")
currency = st.sidebar.selectbox("Currency", ["$", "€", "£", "PKR ", "AED "], index=0)
age = st.sidebar.number_input("Age", 18, 90, 25)
horizon = st.sidebar.slider("Investment horizon (years)", 1, 40, 10)
initial = st.sidebar.number_input(
    "Initial investment", min_value=0.0, value=10000.0, step=500.0
)
monthly = st.sidebar.number_input(
    "Monthly contribution", min_value=0.0, value=500.0, step=50.0
)
goal = st.sidebar.number_input(
    "Target goal amount", min_value=0.0, value=100000.0, step=1000.0
)
inflation = st.sidebar.slider("Expected inflation (%)", 0.0, 15.0, 3.0, 0.5) / 100
real_terms = st.sidebar.checkbox("Show results in today's money (inflation-adjusted)", True)

# --------------------------------------------------------------------------
# Main layout
# --------------------------------------------------------------------------
st.title("📈 Basic Investment Robo-Advisor")
st.caption("Answer the questionnaire, get a model portfolio, and test it against thousands of market scenarios.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Risk Profile", "2. Recommended Portfolio", "3. Projection", "4. Rebalance"]
)

# ---- Tab 1: Risk questionnaire -------------------------------------------
with tab1:
    st.subheader("Risk Tolerance Questionnaire")
    scores = []
    for i, (q, options) in enumerate(QUESTIONS.items()):
        choice = st.radio(q, list(options.keys()), index=2, key=f"q{i}", horizontal=True)
        scores.append(options[choice])

    avg_score = float(np.mean(scores))
    profile = risk_profile_from_score(avg_score, horizon)

    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Risk score (1-5)", f"{avg_score:.1f}")
    c2.metric("Your risk profile", profile)
    if horizon <= 8:
        st.info(
            f"Your {horizon}-year horizon may cap how much risk is suitable, "
            "so your profile can be lower than your questionnaire score alone suggests."
        )

# Shared calculations (use latest widget state)
weights = np.array(MODEL_PORTFOLIOS[profile]) / 100
exp_ret, exp_vol = portfolio_stats(weights)

# ---- Tab 2: Portfolio ----------------------------------------------------
with tab2:
    st.subheader(f"Recommended Allocation: {profile}")
    alloc_df = pd.DataFrame(
        {
            "Asset Class": ASSETS,
            "Weight (%)": weights * 100,
            "Amount": weights * initial,
            "Expected Return (%)": EXP_RETURN * 100,
            "Volatility (%)": VOLATILITY * 100,
        }
    )

    left, right = st.columns([1, 1])
    with left:
        fig = px.pie(
            alloc_df,
            names="Asset Class",
            values="Weight (%)",
            hole=0.45,
        )
        fig.update_traces(textinfo="label+percent")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        m1, m2 = st.columns(2)
        m1.metric("Expected annual return", f"{exp_ret * 100:.2f}%")
        m2.metric("Expected volatility", f"{exp_vol * 100:.2f}%")
        st.metric(
            "Return / risk ratio", f"{(exp_ret / exp_vol):.2f}" if exp_vol else "n/a"
        )
        st.dataframe(
            alloc_df.style.format(
                {
                    "Weight (%)": "{:.1f}",
                    "Amount": lambda v: fmt_money(v, currency),
                    "Expected Return (%)": "{:.1f}",
                    "Volatility (%)": "{:.1f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    st.caption(
        "Return and volatility figures are illustrative long-term assumptions, not forecasts."
    )

# ---- Tab 3: Monte Carlo --------------------------------------------------
with tab3:
    st.subheader("Monte Carlo Projection (1,000 scenarios)")
    paths = monte_carlo(initial, monthly, horizon, exp_ret, exp_vol)

    months_axis = np.arange(paths.shape[1])
    years_axis = months_axis / 12
    if real_terms:
        deflator = (1 + inflation) ** years_axis
        paths_view = paths / deflator
    else:
        paths_view = paths

    p10, p50, p90 = np.percentile(paths_view, [10, 50, 90], axis=0)
    final_vals = paths_view[:, -1]
    prob_goal = float((final_vals >= goal).mean()) * 100
    total_contrib = initial + monthly * horizon * 12

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Median outcome", fmt_money(p50[-1], currency))
    k2.metric("Pessimistic (10th pct)", fmt_money(p10[-1], currency))
    k3.metric("Optimistic (90th pct)", fmt_money(p90[-1], currency))
    k4.metric("Chance of reaching goal", f"{prob_goal:.0f}%")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=years_axis, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(
            x=years_axis,
            y=p10,
            fill="tonexty",
            fillcolor="rgba(46,134,222,0.2)",
            line=dict(width=0),
            name="10th-90th percentile",
        )
    )
    fig.add_trace(
        go.Scatter(x=years_axis, y=p50, line=dict(color="#2e86de", width=3), name="Median")
    )
    fig.add_trace(
        go.Scatter(
            x=years_axis,
            y=np.full_like(years_axis, goal),
            line=dict(color="#e74c3c", dash="dash"),
            name="Goal",
        )
    )
    fig.update_layout(
        xaxis_title="Years",
        yaxis_title=f"Portfolio value ({currency.strip()})"
        + (" - today's money" if real_terms else ""),
        hovermode="x unified",
        margin=dict(t=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.write(
        f"You would contribute about **{fmt_money(total_contrib, currency)}** in total "
        f"over {horizon} years."
    )
    if prob_goal < 50:
        st.warning(
            "Your goal looks hard to reach with the current inputs. "
            "Consider a longer horizon, higher monthly contributions, or a lower target."
        )
    elif prob_goal >= 80:
        st.success("Your plan has a high probability of reaching the goal under these assumptions.")

    hist = px.histogram(
        x=final_vals,
        nbins=40,
        labels={"x": f"Final value ({currency.strip()})"},
        title="Distribution of final portfolio values",
    )
    hist.add_vline(x=goal, line_dash="dash", line_color="#e74c3c", annotation_text="Goal")
    st.plotly_chart(hist, use_container_width=True)

# ---- Tab 4: Rebalancing --------------------------------------------------
with tab4:
    st.subheader("Rebalancing Calculator")
    st.write("Enter what you currently hold to see the trades needed to match the target allocation.")

    holdings = pd.DataFrame({"Asset Class": ASSETS, "Current Value": [0.0] * len(ASSETS)})
    edited = st.data_editor(
        holdings,
        hide_index=True,
        disabled=["Asset Class"],
        use_container_width=True,
        key="holdings_editor",
    )
    total = float(edited["Current Value"].sum())

    if total > 0:
        target_val = weights * total
        result = pd.DataFrame(
            {
                "Asset Class": ASSETS,
                "Current Value": edited["Current Value"].values,
                "Current %": edited["Current Value"].values / total * 100,
                "Target %": weights * 100,
                "Target Value": target_val,
                "Action": target_val - edited["Current Value"].values,
            }
        )
        result["Trade"] = result["Action"].apply(
            lambda x: f"Buy {fmt_money(x, currency)}"
            if x > 0.5
            else (f"Sell {fmt_money(-x, currency)}" if x < -0.5 else "Hold")
        )
        st.dataframe(
            result[["Asset Class", "Current %", "Target %", "Trade"]].style.format(
                {"Current %": "{:.1f}", "Target %": "{:.1f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        drift = np.abs(result["Current %"] - result["Target %"]).max()
        if drift > 5:
            st.warning(f"Largest drift from target is {drift:.1f} percentage points. Rebalancing is advisable.")
        else:
            st.success("Your portfolio is within 5 percentage points of target.")
    else:
        st.info("Enter your current holdings above to calculate trades.")

# --------------------------------------------------------------------------
# Disclaimer
# --------------------------------------------------------------------------
st.divider()
st.caption(
    "⚠️ Disclaimer: This tool is for educational purposes only and does not constitute financial advice. "
    "Assumptions are simplified and past or simulated results do not guarantee future performance. "
    "Consult a licensed financial advisor before investing."
)
