"""Time-series forecasting models and the rolling-origin backtest.

The model works on weekly log returns of USD/TRY:

    r_t = c + phi * r_{t-1} + beta * x_t + e_t

where x_t is the event pressure signal (see events.py). Without x_t this is the
plain AR(1) baseline. Forecasts of r are turned back into price levels, and
prediction intervals come from simulating the fitted model.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .events import event_signal

TRAIN_WINDOW_WEEKS = 156  # three years: long enough to estimate, short enough to follow regime changes


@dataclass
class Forecast:
    index: pd.DatetimeIndex
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    beta: float | None = None  # estimated effect of event pressure on weekly returns

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"forecast": self.mean, "lower": self.lower, "upper": self.upper}, index=self.index)


def future_index(last: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(last + pd.Timedelta(weeks=1), periods=horizon, freq="W-FRI")


def _fit(returns: pd.Series, exog: pd.Series | None):
    model = SARIMAX(returns.values, exog=None if exog is None else exog.values.reshape(-1, 1),
                    order=(1, 0, 0), trend="c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(disp=False)


def arx_forecast(prices: pd.Series, horizon: int, scored_events: pd.DataFrame | None = None,
                 n_sims: int = 1000, level: float = 0.9, seed: int = 0) -> Forecast:
    """Forecast `horizon` weeks ahead from the end of `prices` (a weekly series).

    If `scored_events` is given, the event pressure signal is used as a regressor. Its future
    values are built only from events dated on or before the last observation.
    """
    prices = prices.iloc[-(TRAIN_WINDOW_WEEKS + 1):]
    returns = np.log(prices).diff().dropna()
    origin = prices.index[-1]
    fidx = future_index(origin, horizon)

    exog_hist = exog_future = None
    if scored_events is not None:
        exog_hist = event_signal(scored_events, returns.index, known_until=origin)
        exog_future = event_signal(scored_events, fidx, known_until=origin)
        if exog_hist.std() < 1e-9:  # no events in the training window: nothing to learn from
            exog_hist = exog_future = None

    res = _fit(returns, exog_hist)
    beta = float(res.params[1]) if exog_hist is not None else None
    sims = res.simulate(nsimulations=horizon, repetitions=n_sims, anchor="end",
                        exog=None if exog_future is None else exog_future.values.reshape(-1, 1),
                        random_state=np.random.default_rng(seed))
    sims = np.asarray(sims).reshape(horizon, -1)
    paths = prices.iloc[-1] * np.exp(np.cumsum(sims, axis=0))

    mean_returns = res.forecast(steps=horizon, exog=None if exog_future is None else exog_future.values.reshape(-1, 1))
    mean = prices.iloc[-1] * np.exp(np.cumsum(mean_returns))
    a = (1 - level) / 2
    return Forecast(fidx, np.asarray(mean), np.quantile(paths, a, axis=1), np.quantile(paths, 1 - a, axis=1), beta)


# --------------------------------------------------------------------------- event-study overlay
def _week_end(d: pd.Timestamp) -> pd.Timestamp:
    """Friday that closes the week containing d (matches the W-FRI weekly index)."""
    d = pd.Timestamp(d).normalize()
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7)


def _realized(weeks_since: np.ndarray, persistence: np.ndarray) -> np.ndarray:
    """Share of an event's total effect realized after `weeks_since` weeks (linear over its persistence)."""
    return np.clip((weeks_since + 1) / persistence, 0.0, 1.0) * (weeks_since >= 0)


def calibrate_event_scale(prices: pd.Series, scored: pd.DataFrame, known_until: pd.Timestamp) -> tuple[float, int]:
    """Event study: how many log points does one unit of LLM/rule 'impact' move USD/TRY?

    For every past event whose full effect window has ended by `known_until`, measure the
    exchange rate's excess log return over that window (actual return minus the drift of the
    previous year). Regress it on the event impact without intercept. Returns (scale, n_events).
    """
    lp = np.log(prices)
    pos = {d: i for i, d in enumerate(prices.index)}
    xs, ys = [], []
    for ev in scored[(scored["impact"] != 0) & (scored["date"] <= known_until)].itertuples():
        w0 = pos.get(_week_end(ev.date))
        if w0 is None or w0 < 53:
            continue
        end = w0 + int(ev.persistence_weeks) - 1
        if end >= len(prices) or prices.index[end] > known_until:
            continue
        mu = lp.iloc[w0 - 53: w0].diff().mean()
        ys.append(lp.iloc[end] - lp.iloc[w0 - 1] - mu * ev.persistence_weeks)
        xs.append(ev.impact)
    if len(xs) < 5:
        return 0.0, len(xs)
    x, y = np.array(xs), np.array(ys)
    return float((x * y).sum() / (x * x).sum()), len(xs)


def overlay_forecast(prices: pd.Series, horizon: int, scored: pd.DataFrame, n_sims: int = 1000,
                     level: float = 0.9, include_future_events: bool = False) -> Forecast:
    """AR(1) baseline plus an event-study adjustment for the part of each event's effect still to come.

    Only events dated on or before the forecast origin are used, unless `include_future_events`
    is set (for user-defined what-if scenarios dated in the future).
    """
    base = arx_forecast(prices, horizon, None, n_sims=n_sims, level=level)
    origin = prices.index[-1]
    scale, _ = calibrate_event_scale(prices, scored, origin)
    ev = scored if include_future_events else scored[scored["date"] <= origin]
    ev = ev[ev["impact"] != 0]
    shift = np.zeros(horizon)
    if len(ev) and scale != 0:
        ends = np.array([_week_end(d) for d in ev["date"]], dtype="datetime64[ns]")
        pers = ev["persistence_weeks"].values.astype(float)
        since_origin = (np.datetime64(origin, "ns") - ends) / np.timedelta64(7, "D")
        done_now = _realized(since_origin, pers)
        for j, t in enumerate(base.index):
            since_t = (np.datetime64(t, "ns") - ends) / np.timedelta64(7, "D")
            shift[j] = scale * (ev["impact"].values * (_realized(since_t, pers) - done_now)).sum()
    factor = np.exp(shift)
    return Forecast(base.index, base.mean * factor, base.lower * factor, base.upper * factor, scale)


def naive_forecast(prices: pd.Series, horizon: int) -> np.ndarray:
    """Random walk: tomorrow looks like today."""
    return np.repeat(prices.iloc[-1], horizon)


def drift_forecast(prices: pd.Series, horizon: int) -> np.ndarray:
    """Random walk with drift estimated on the last year of weekly log returns."""
    mu = np.log(prices.iloc[-53:]).diff().mean()
    return prices.iloc[-1] * np.exp(mu * np.arange(1, horizon + 1))


# --------------------------------------------------------------------------- backtest
def backtest(prices: pd.Series, scorers: dict[str, pd.DataFrame], start: str = "2021-01-01",
             horizon: int = 4, step: int = 1) -> pd.DataFrame:
    """Rolling-origin evaluation. At each origin every model sees only data (and events) up to it.

    `scorers` maps a scorer name to its scored events table, e.g. {"LLM": df}. For each scorer two
    event-aware models are evaluated: the ARX regression and the event-study overlay.
    Returns one row per (origin, horizon step, model) with the forecast and the actual value.
    """
    rows = []
    origins = [i for i in range(len(prices)) if prices.index[i] >= pd.Timestamp(start) and i + horizon < len(prices)]
    for i in origins[::step]:
        hist = prices.iloc[: i + 1]
        actual = prices.iloc[i + 1: i + 1 + horizon].values
        preds = {
            "Naive (random walk)": naive_forecast(hist, horizon),
            "Drift": drift_forecast(hist, horizon),
            "AR(1) - no events": arx_forecast(hist, horizon, None, n_sims=1).mean,
        }
        for name, scored in scorers.items():
            preds[f"ARX ({name} events)"] = arx_forecast(hist, horizon, scored, n_sims=1).mean
            preds[f"Overlay ({name} events)"] = overlay_forecast(hist, horizon, scored, n_sims=1).mean
        for name, p in preds.items():
            for h in range(horizon):
                rows.append({"origin": hist.index[-1], "h": h + 1, "model": name,
                             "forecast": float(p[h]), "actual": float(actual[h]), "last": float(hist.iloc[-1])})
    return pd.DataFrame(rows)


def metrics(bt: pd.DataFrame) -> pd.DataFrame:
    """Error metrics per model and horizon."""
    bt = bt.copy()
    bt["err"] = bt["forecast"] - bt["actual"]
    bt["ape"] = (bt["err"].abs() / bt["actual"]) * 100
    # direction accuracy is undefined for a flat forecast (the naive model), so leave it empty there
    pred_dir = np.sign(bt["forecast"] - bt["last"])
    bt["dir_ok"] = (pred_dir == np.sign(bt["actual"] - bt["last"])).astype(float).where(pred_dir != 0)
    out = bt.groupby(["h", "model"]).agg(
        MAE=("err", lambda e: e.abs().mean()),
        RMSE=("err", lambda e: np.sqrt((e ** 2).mean())),
        MAPE=("ape", "mean"),
        direction_acc=("dir_ok", "mean"),
        n=("err", "size"),
    )
    return out.reset_index()


def diebold_mariano(bt: pd.DataFrame, model_a: str, model_b: str, h: int) -> tuple[float, float]:
    """Diebold-Mariano test (squared-error loss, Harvey-Leybourne-Newbold correction).

    Negative statistic = model_a has lower loss than model_b. Returns (statistic, p-value).
    """
    sub = bt[bt["h"] == h].pivot_table(index="origin", columns="model", values=["forecast", "actual"])
    d = (sub["forecast"][model_a] - sub["actual"][model_a]) ** 2 - (sub["forecast"][model_b] - sub["actual"][model_b]) ** 2
    d = d.dropna().values
    n = len(d)
    gamma = [np.mean((d[k:] - d.mean()) * (d[: n - k] - d.mean())) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d.mean() / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return float(dm), float(p)
