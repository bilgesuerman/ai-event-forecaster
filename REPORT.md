# Event-Aware Exchange-Rate Forecasting: Combining a Time-Series Model with a Large Language Model

*AI Applications: course project*

## Abstract

Statistical forecasting models learn only from past values of a series and cannot read the news. Large language models (LLMs) can read the news but cannot produce calibrated numeric forecasts. This project combines the two. An LLM (Claude) reads real-world events, such as central-bank decisions, political shocks and crises, and converts each one into a structured judgment of its likely effect on the USD/TRY exchange rate. These judgments become a numeric *event pressure* signal, which a time-series model uses in two ways: as a regressor (ARX) and as an event-study overlay on an AR(1) baseline. The system is delivered as an interactive Streamlit application with live news input and what-if scenarios. It is evaluated with a leakage-free rolling-origin backtest over 305 weekly forecast origins (2021–2026).

## 1. Introduction

The Turkish lira is a good test case for event-aware forecasting. Between 2018 and 2026, USD/TRY rose from about 3.8 to over 50. Much of that move came in sudden jumps tied to identifiable events: the 2018 US tariff dispute, the unorthodox rate cuts of late 2021, the policy U-turn after the 2023 elections, and the March 2025 political shock. A model that sees only past prices treats these jumps as random noise. The question this project asks is:

> Can an LLM that reads event descriptions provide information that improves a statistical time-series forecast?

## 2. Data

| Source | Content | Frequency |
|---|---|---|
| European Central Bank reference rates (Frankfurter API) | USD/TRY, 2018-01 to 2026-11 | daily, aggregated to weekly (Friday close), 466 weeks |
| `data/events.csv` | 48 hand-curated events, 2018–2025: policy-rate decisions, governor dismissals, elections, sanctions/tariffs, earthquake, war, pandemic | irregular |
| Google News RSS | Live headlines for "Turkish lira", "Turkish central bank", "Turkey economy" | on demand |

The model works on weekly log returns r_t = ln(P_t / P_{t-1}). Weekly data removes day-of-week noise and makes event alignment simple.

## 3. Method

### 3.1 Time-series model

The baseline is an AR(1) model with a constant on weekly log returns, estimated with `statsmodels` (state-space SARIMAX):

  r_t = c + φ·r_{t−1} + ε_t

It is re-estimated at every forecast origin on the latest 156 weeks, so it adapts to policy regimes. Return forecasts are cumulated back into price levels. 90% prediction intervals come from 1,000 simulated paths of the fitted model.

Two simple benchmarks are also reported: a **naive random walk** (next value = last value) and a **random walk with drift** (the drift is the mean weekly log return over the past year).

### 3.2 LLM event scorer

Each event (date + headline) is sent to Claude (`claude-opus-5-5`) in batches. A JSON schema (structured outputs) forces the model to return, for every event:

| Field | Meaning |
|---|---|
| `direction` | `lira_weakens` / `lira_strengthens` / `neutral` |
| `magnitude` | 0–1, size of the expected move (1 = crisis-scale) |
| `relevance` | 0–1, how much the event matters for USD/TRY |
| `persistence_weeks` | 1–26, how long the effect lasts |
| `rationale` | one sentence |

The system prompt makes three points. The model must judge each event only with information available on its date. It should score the effect *relative to the existing depreciation trend*. And it should weigh *surprises* more than expected moves. The impact of an event is then

  impact = sign(direction) × magnitude × relevance ∈ [−1, 1].

Scores are cached on disk, so each event costs one API call in total. To quantify what the LLM adds, a **keyword-rule scorer** produces the same fields from simple patterns (e.g. "cuts … rate" → lira weakens). It serves as the "no-LLM" control.

### 3.3 Event pressure and the ARX model

Event impacts are turned into a weekly signal with exponential decay (half-life = persistence / 2):

  x_t = Σ_{events e with date ≤ t} impact_e · 0.5^{(t − date_e) / half-life_e}

The **ARX** model adds this signal as a regressor: r_t = c + φ·r_{t−1} + β·x_t + ε_t.

### 3.4 Event-study overlay

The regression coefficient β turned out to be unstable (Section 5). A second approach therefore calibrates the size of event effects directly with an event study. For every past event whose effect window has ended, it measures the excess log return over that window (actual return minus the previous year's drift). It then regresses these returns on the event impacts without an intercept. The slope k says how many log points one unit of impact moves the rate (k ≈ 0.03 with rule scores on the full sample). The forecast is the AR(1) baseline plus k × impact for the part of each event's effect that has not yet been realized, spread linearly over its persistence window.

### 3.5 Evaluation without look-ahead

Rolling-origin backtest: for every week from January 2021 to October 2026 (305 origins), each model is fitted only on data up to that week and forecasts 1–4 weeks ahead. The event signal's future values are built only from events dated on or before the origin. The overlay's scale k uses only events whose full window has closed before the origin. Metrics: MAE, RMSE (in TRY), MAPE and direction accuracy. A Diebold-Mariano test (with the Harvey-Leybourne-Newbold correction) checks whether differences from the AR(1) baseline are statistically significant.

## 4. Application

`streamlit run app.py` opens a web app with four tabs:

* **Forecast**: last close, baseline, ARX and overlay forecasts with 90% bands, a forecast table and the event-pressure chart. The user can type a **what-if event** (e.g. "Central bank unexpectedly cuts its policy rate by 500 basis points"). It is scored live and the forecast updates. With the keyword rules, this example moves the 4-week overlay forecast from +1.45% to +4.89%. A button asks Claude for a short plain-language explanation of the forecast.
* **Events**: all historical, live-news and what-if events with their scores and the LLM's rationale.
* **Backtest**: the metrics, the Diebold-Mariano results and the figures from `backtest.py`.
* **How it works**: the README.

The app runs without an API key (it falls back to the keyword rules) and uses Claude when a key is available.

## 5. Results

### 5.1 Benchmarks and keyword rules (no LLM)

Backtest from 2021-01-01, 305 origins (`python backtest.py --no-llm`):

| Model | RMSE h=1 | MAPE h=1 | RMSE h=4 | MAPE h=4 | Dir. acc. h=4 |
|---|---|---|---|---|---|
| Random walk with drift | **0.459** | **1.11%** | **0.893** | **2.68%** | 89.5% |
| Naive random walk | 0.468 | 1.15% | 0.977 | 2.86% | – |
| AR(1), no events | 0.493 | 1.19% | 0.914 | 2.73% | 89.2% |
| ARX, rule events | 0.519 | 1.34% | 1.009 | 3.07% | 88.5% |
| Overlay, rule events | 0.523 | 1.35% | 1.045 | 3.33% | 88.5% |

Diebold-Mariano vs. AR(1): ARX-rules DM = +1.60 (p = 0.11) at h=1 and +1.36 (p = 0.17) at h=4. Overlay-rules DM = +1.42 (p = 0.16) at h=1 and +2.25 (p = 0.03) at h=4. A positive DM means the event model is worse.

**Keyword rules make the forecast worse.** The event-pressure figure (`results/fig_series_events.png`) shows why. In mid-2023 every "central bank raises its rate" headline was scored as lira-strengthening. Yet the lira lost about 23% of its value between late May and early July 2023 (USD/TRY 20.0 → 26.1), because the first hike (8.5% → 15%) was *smaller than markets expected*. A keyword rule cannot read "less than expected". This is the kind of nuance an LLM is expected to handle.

### 5.2 LLM event scores

> **To complete this section:** set `ANTHROPIC_API_KEY` and run `python backtest.py`. The script adds the rows `ARX (LLM events)` and `Overlay (LLM events)` to `results/metrics.csv` and `results/diebold_mariano.csv`, and copies Claude's scores and rationales to `results/scored_events_llm.csv`. Paste the h=1 and h=4 rows into the table above and discuss them in the same way.

Things to check in the discussion:

* Does the LLM classify the June 2023 hike and the December 2021 FX-protected deposit scheme correctly, where the rules failed?
* Is the event-study scale k larger and more stable with LLM scores than with rule scores? A larger k means the scores line up better with real moves.
* Do the event models beat AR(1) mainly in turbulent weeks (late 2021, mid-2023, March 2025)? If so, they may still lose overall in calm periods.

## 6. Discussion and limitations

* **Hard baseline.** Since mid-2023 the lira has followed a tightly managed, steady depreciation path (see the upper panel of the figure). In such a regime a random walk with drift is very hard to beat. Event information can only pay off in the few weeks around shocks.
* **Hindsight bias.** Claude's training data includes how the lira reacted to historical events. The prompt forbids using that knowledge, but this cannot be guaranteed. Backtest gains from LLM scores on historical events are therefore an *upper bound*. Live headlines and what-if events don't have this problem, so a fair test needs forecasts made and recorded in real time.
* **Event coverage.** Only 48 curated events plus recent news are used. Missing events count as "no news".
* **Linear, additive effects.** Overlapping events simply add up. In reality markets react non-linearly (e.g. reserve depletion makes later shocks larger).
* **Contemporaneous timing.** An event and its market reaction often fall in the same week, so the forecast benefits only from the part of the effect that persists after the origin.

## 7. Conclusion

The project shows a working pipeline that turns unstructured real-world events into numeric inputs for a time-series model, through an LLM with schema-constrained outputs. It is evaluated honestly against strong naive benchmarks, without look-ahead. Simple keyword scoring hurts accuracy, which shows that event information is only useful when it is interpreted correctly: in context, and relative to market expectations. The application also supports what an analyst does in practice: entering a hypothetical event and immediately seeing a quantified, explained scenario forecast.

## Reproducing

```powershell
pip install -r requirements.txt
```

```powershell
python backtest.py
```

```powershell
streamlit run app.py
```

This is an academic exercise, not investment advice.
