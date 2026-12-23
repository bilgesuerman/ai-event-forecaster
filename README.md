# Event-aware USD/TRY Forecaster

An AI application that combines two models:

1. **A time-series forecasting model.** An AR(1) model on weekly log returns of the USD/TRY exchange rate, built with `statsmodels`.
2. **An LLM (Claude) that reads real-world events.** It turns each news headline into a structured judgment: does the event weaken or strengthen the lira, how strongly, and for how long. These judgments become a numeric *event pressure* signal. The time-series model uses it in two ways: as an extra regressor (ARX), and as an event-study overlay whose size is calibrated on how the rate reacted to past events.

The app shows the plain forecast next to the event-aware forecast. You can type a hypothetical event ("what-if") and see how the forecast changes. A rolling backtest measures whether the events actually improve accuracy.

## Quick start

```powershell
pip install -r requirements.txt
```

```powershell
streamlit run app.py
```

To use Claude, set an API key before starting, or paste it into the app's sidebar:

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

Without a key the app still runs. It then scores events with simple keyword rules instead of the LLM.

To run the backtest and regenerate the tables and figures in `results/`:

```powershell
python backtest.py
```

Add `--no-llm` to use only the keyword rules. Claude's scores are cached in `data/cache/`, so each event is sent to the API only once.

## How it works

```
 exchange rates (ECB via Frankfurter API) ──► weekly log returns r_t ─────────────┐
                                                                                  ▼
 historical events (data/events.csv) ─┐                                 ARX model:
 live headlines (Google News RSS) ────┼─► Claude scores each event ─►   r_t = c + φ·r_{t-1} + β·x_t + e_t
 what-if event typed by the user ─────┘   (direction, magnitude,                  │
                                           relevance, persistence)                ▼
                                                │                        forecast + 90% interval
                                                ▼                        (simulated paths)
                                   event pressure x_t = Σ impact·0.5^(weeks since / half-life)
```

* **Impact** of an event = direction (+1 lira weakens / −1 strengthens) × magnitude × relevance, a number in [−1, 1].
* **Event pressure** x_t adds up the impacts of all past events, each decaying with a half-life of half its persistence.
* **No look-ahead.** At a forecast origin T, the future part of x is built only from events dated on or before T, so events can't leak information from the future.
* The LLM is told to judge each event only with information available on its date. Structured outputs (JSON schema) guarantee machine-readable answers.
* The model is refit on the latest 156 weeks (3 years), so it follows regime changes in Turkish monetary policy.
* **Event-study overlay.** For past events whose effect window has ended, the excess return over that window is regressed on the impact score. The slope (log points per unit of impact) scales the still-unrealized effect of recent and what-if events, which is added to the AR(1) forecast.

## Files

| Path | What it does |
|---|---|
| `app.py` | Streamlit user interface |
| `backtest.py` | Rolling-origin evaluation, writes `results/` |
| `src/data.py` | Downloads exchange rates and news, loads events |
| `src/events.py` | LLM and keyword event scorers, event-pressure signal |
| `src/models.py` | AR/ARX forecasting, baselines, metrics, Diebold-Mariano test |
| `data/events.csv` | 48 hand-curated events, 2018–2025 (central bank decisions, political shocks, crises) |
| `REPORT.md` | Project report |

## Configuration

* `CLAUDE_MODEL` environment variable: model id (default `claude-opus-5-5`).
* Requests use server-side refusal fallbacks (`fallbacks="default"`). If the model declines a request, the API retries it on a fallback model.
* To add events, append rows to `data/events.csv` (`date,headline`).

## Limitations

* **Hindsight bias.** The LLM was trained on text written after most historical events, so it may "know" how the lira reacted, even though the prompt forbids using that. Backtest gains from LLM scores are therefore an upper bound. Live news and what-if events are free of this bias.
* Exchange rates are driven by many factors besides headlines. The event signal covers only the curated events and recent news.
* This is an academic exercise, not investment advice.
