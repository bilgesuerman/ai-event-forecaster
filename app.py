"""Event-aware USD/TRY forecaster - Streamlit app.

    streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import DEFAULT_NEWS_QUERY, fetch_news, load_events, load_rates, to_weekly
from src.events import DEFAULT_MODEL, LLMScorer, RuleScorer, event_signal, explain_forecast, has_credentials
from src.models import arx_forecast, overlay_forecast

RESULTS = Path(__file__).resolve().parent / "results"

st.set_page_config(page_title="Event-aware forecaster", page_icon="📈", layout="wide")
st.title("📈 Event-aware USD/TRY forecaster")
st.caption("A time-series model (AR on weekly log returns) combined with an LLM that turns real-world "
           "events into a numeric signal. Academic project, not financial advice.")

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                            help="Leave empty to use ANTHROPIC_API_KEY from the environment.") or None
    llm_ready = has_credentials(api_key)
    scorer_name = st.radio("Event scorer", ["LLM (Claude)", "Keyword rules"], index=0 if llm_ready else 1,
                           disabled=not llm_ready)
    if not llm_ready:
        st.info("No API key found, so events are scored with keyword rules.")
    model_name = st.text_input("Claude model", DEFAULT_MODEL, disabled=not llm_ready)
    horizon = st.slider("Forecast horizon (weeks)", 1, 12, 4)
    use_news = st.checkbox("Include live news headlines", value=True)
    news_query = st.text_input("News search query", DEFAULT_NEWS_QUERY, disabled=not use_news)
    if st.button("Refresh exchange-rate data"):
        st.cache_data.clear()
        load_rates(refresh=True)


@st.cache_data(ttl=6 * 3600)
def get_prices() -> pd.Series:
    return to_weekly(load_rates())


@st.cache_data(ttl=3600)
def get_news(query: str) -> pd.DataFrame:
    return fetch_news(query)


def get_scorer():
    if scorer_name.startswith("LLM") and llm_ready:
        return LLMScorer(model=model_name, api_key=api_key)
    return RuleScorer()


prices = get_prices()
hist_events = load_events().assign(source="historical")
news = pd.DataFrame(columns=["date", "headline", "source"])
if use_news:
    try:
        news = get_news(news_query).assign(source="live news")
    except Exception as e:  # network problems should not break the app
        st.warning(f"Could not fetch news: {e}")

tab_fc, tab_ev, tab_bt, tab_about = st.tabs(["Forecast", "Events", "Backtest", "How it works"])

# ----------------------------------------------------------------------------- forecast tab
with tab_fc:
    st.subheader("What-if scenario")
    c1, c2 = st.columns([4, 1])
    whatif = c1.text_input("Add a hypothetical event (optional)",
                           placeholder="e.g. Central bank unexpectedly cuts its policy rate by 500 basis points")
    whatif_date = c2.date_input("Event date", value=prices.index[-1].date())

    all_events = pd.concat([hist_events, news], ignore_index=True)
    if whatif:
        all_events = pd.concat([all_events, pd.DataFrame([{"date": pd.Timestamp(whatif_date), "headline": whatif,
                                                           "source": "what-if"}])], ignore_index=True)
    all_events["date"] = pd.to_datetime(all_events["date"])
    all_events = all_events.sort_values("date").reset_index(drop=True)

    try:
        with st.spinner("Scoring events ..."):
            scored = get_scorer().score(all_events[["date", "headline"]])
        scored["source"] = all_events["source"].values
    except Exception as e:
        st.error(f"Event scoring with Claude failed ({type(e).__name__}: {e}). Falling back to keyword rules.")
        scored = RuleScorer().score(all_events[["date", "headline"]])
        scored["source"] = all_events["source"].values
    st.session_state["scored"] = scored

    base = arx_forecast(prices, horizon, None)
    arx = arx_forecast(prices, horizon, scored)
    evt = overlay_forecast(prices, horizon, scored, include_future_events=True)

    def pct(fc):
        return f"{(fc.mean[-1] / last - 1) * 100:+.2f}%"

    last = prices.iloc[-1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last weekly close", f"{last:.3f}", help=f"week ending {prices.index[-1].date()}")
    m2.metric(f"Baseline AR(1), {horizon} wk", f"{base.mean[-1]:.3f}", pct(base))
    m3.metric(f"Event overlay, {horizon} wk", f"{evt.mean[-1]:.3f}", pct(evt),
              help=f"Event-study scale: {evt.beta:+.4f} log points per unit of impact")
    m4.metric(f"ARX regression, {horizon} wk", f"{arx.mean[-1]:.3f}", pct(arx),
              help="Event pressure as a regressor; beta = "
                   + ("n/a" if arx.beta is None else f"{arx.beta:+.4f}"))

    window = prices.iloc[-52:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=window.index, y=window.values, name="USD/TRY (weekly)", line=dict(color="#1f4e79")))
    for fc, name, color, band in [(base, "Baseline AR(1)", "#7f7f7f", True), (arx, "ARX regression", "#ff7f0e", False),
                                  (evt, "Event overlay", "#d62728", True)]:
        x = [prices.index[-1], *fc.index]
        if band:
            fig.add_trace(go.Scatter(x=x + x[::-1], y=[last, *fc.upper] + [last, *fc.lower][::-1], fill="toself",
                                     fillcolor=color, opacity=0.15, line=dict(width=0), name=f"{name} 90% interval",
                                     hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=[last, *fc.mean], name=name, line=dict(color=color, dash="dash")))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.15),
                      yaxis_title="TRY per USD")
    st.plotly_chart(fig, use_container_width=True)

    table = pd.DataFrame({"week ending": base.index.date, "baseline": base.mean, "ARX": arx.mean,
                          "event overlay": evt.mean, "overlay lower 90%": evt.lower, "overlay upper 90%": evt.upper})
    st.dataframe(table.style.format(precision=3), hide_index=True, use_container_width=True)

    pressure = event_signal(scored, prices.index[-104:])
    st.subheader("Event pressure (last two years)")
    st.bar_chart(pressure, height=200)

    if llm_ready and st.button("Explain this forecast with Claude"):
        top = scored.assign(w=scored["impact"].abs()).sort_values("date").tail(40).nlargest(8, "w")
        summary = (f"USD/TRY last weekly close {last:.3f} (week ending {prices.index[-1].date()}).\n"
                   f"Baseline AR(1) forecast in {horizon} weeks: {base.mean[-1]:.3f}.\n"
                   f"Event-aware forecast (event-study overlay): {evt.mean[-1]:.3f} "
                   f"(90% interval {evt.lower[-1]:.3f}-{evt.upper[-1]:.3f}).\n"
                   f"ARX regression forecast: {arx.mean[-1]:.3f}.\nMost influential recent events:\n"
                   + "\n".join(f"- {r.date.date()} [{r.direction}, impact {r.impact:+.2f}] {r.headline}"
                               for r in top.itertuples()))
        with st.spinner("Asking Claude ..."):
            try:
                st.markdown(explain_forecast(summary, model=model_name, api_key=api_key))
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")

# ----------------------------------------------------------------------------- events tab
with tab_ev:
    scored = st.session_state.get("scored")
    if scored is not None:
        st.write(f"{len(scored)} events, scored with **{scorer_name}**. Impact > 0 means the lira is expected "
                 "to weaken (USD/TRY up).")
        show = scored.sort_values("date", ascending=False)[
            ["date", "source", "headline", "direction", "relevance", "magnitude", "persistence_weeks", "impact", "rationale"]]
        show["date"] = show["date"].dt.date
        st.dataframe(show.style.format({"relevance": "{:.2f}", "magnitude": "{:.2f}", "impact": "{:+.2f}"})
                     .background_gradient(subset=["impact"], cmap="RdYlGn_r", vmin=-1, vmax=1),
                     hide_index=True, use_container_width=True, height=600)

# ----------------------------------------------------------------------------- backtest tab
with tab_bt:
    st.write("Rolling-origin backtest: at every week since 2021 each model is refit on the data and events "
             "known at that time, then forecasts 1-4 weeks ahead. Run `python backtest.py` to regenerate.")
    if (RESULTS / "metrics.csv").exists():
        m = pd.read_csv(RESULTS / "metrics.csv")
        h = st.select_slider("Horizon (weeks)", sorted(m["h"].unique()), value=m["h"].max())
        st.dataframe(m[m["h"] == h].drop(columns="h").sort_values("RMSE")
                     .style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE": "{:.3f}%", "direction_acc": "{:.1%}"}, na_rep="-"),
                     hide_index=True, use_container_width=True)
        if (RESULTS / "diebold_mariano.csv").exists():
            st.caption("Diebold-Mariano test against AR(1) without events (negative = event model better, p < 0.05 = significant)")
            st.dataframe(pd.read_csv(RESULTS / "diebold_mariano.csv"), hide_index=True)
        for img in ["fig_rmse_by_horizon.png", "fig_series_events.png"]:
            if (RESULTS / img).exists():
                st.image(str(RESULTS / img))
    else:
        st.info("No backtest results yet. Run `python backtest.py` in the project folder.")

# ----------------------------------------------------------------------------- about tab
with tab_about:
    st.markdown((Path(__file__).resolve().parent / "README.md").read_text(encoding="utf-8"))
