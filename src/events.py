"""Turning real-world events into numbers the forecasting model can use.

Two scorers produce the same output format:
  * LLMScorer  - Claude reads each headline and judges its likely effect on USD/TRY.
  * RuleScorer - a simple keyword baseline (no LLM), used for comparison and offline runs.

Each scored event becomes an "impact" in [-1, 1] (positive = lira weakens, USD/TRY rises)
that decays over the following weeks. Summing decayed impacts gives a weekly
"event pressure" signal used as an exogenous regressor by the time-series model.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
DIRECTION_SIGN = {"lira_weakens": 1.0, "neutral": 0.0, "lira_strengthens": -1.0}

SCORE_COLUMNS = ["relevance", "direction", "magnitude", "persistence_weeks", "rationale"]


# --------------------------------------------------------------------------- caching
def _key(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


def _load_cache(name: str) -> dict:
    path = CACHE_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_cache(name: str, cache: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{name}.json").write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _finalize(events: pd.DataFrame, scores: list[dict]) -> pd.DataFrame:
    out = events.reset_index(drop=True).copy()
    s = pd.DataFrame(scores, columns=SCORE_COLUMNS)
    out = pd.concat([out, s], axis=1)
    out["relevance"] = out["relevance"].astype(float).clip(0, 1)
    out["magnitude"] = out["magnitude"].astype(float).clip(0, 1)
    out["persistence_weeks"] = out["persistence_weeks"].astype(int).clip(1, 26)
    out["impact"] = out["direction"].map(DIRECTION_SIGN).fillna(0.0) * out["magnitude"] * out["relevance"]
    return out


# --------------------------------------------------------------------------- rule-based baseline
class RuleScorer:
    """Keyword heuristics. Deliberately simple: it is the 'no LLM' comparison point."""

    name = "rules"

    WEAKEN = [r"dismiss", r"detain", r"sanction", r"tariff", r"earthquake", r"invade", r"pandemic",
              r"military operation", r"plunge", r"crisis", r"resign", r"war\b", r"downgrade", r"slide"]
    STRENGTHEN = [r"market-friendly", r"grey list", r"upgrade", r"fx-protected", r"defend the lira",
                  r"support currency"]

    def score(self, events: pd.DataFrame) -> pd.DataFrame:
        scores = []
        for headline in events["headline"]:
            h = headline.lower()
            direction, magnitude, relevance = "neutral", 0.0, 0.2
            if re.search(r"\bcut", h) and "rate" in h:
                direction, magnitude, relevance = "lira_weakens", 0.6, 1.0
            elif re.search(r"\b(raise|hike)", h) and "rate" in h:
                direction, magnitude, relevance = "lira_strengthens", 0.5, 1.0
            elif any(re.search(p, h) for p in self.WEAKEN):
                direction, magnitude, relevance = "lira_weakens", 0.6, 0.8
            elif any(re.search(p, h) for p in self.STRENGTHEN):
                direction, magnitude, relevance = "lira_strengthens", 0.5, 0.8
            if re.search(r"surpris|unexpected|much larger|far above", h):
                magnitude = min(1.0, magnitude + 0.2)
            scores.append({"relevance": relevance, "direction": direction, "magnitude": magnitude,
                           "persistence_weeks": 8, "rationale": "keyword rule"})
        return _finalize(events, scores)


# --------------------------------------------------------------------------- LLM scorer
SYSTEM_PROMPT = """You are a macroeconomic and FX analyst. You assess how news events are likely \
to move the USD/TRY exchange rate (the price of one US dollar in Turkish lira) over the weeks after \
each event.

Judge every event only with information that was available on its date. Do not use knowledge of \
what actually happened to the exchange rate or of later events; the assessments are used to test \
a forecasting model, so hindsight would make the test meaningless.

Keep in mind that the lira has a persistent depreciation trend driven by high inflation; score the \
event's effect relative to that trend, not the trend itself. Market expectations matter: a policy \
move that was fully expected has a small effect, a surprise has a large one.

For each event return:
- relevance: 0-1, how much the event matters for USD/TRY at all
- direction: lira_weakens (USD/TRY up), lira_strengthens (USD/TRY down) or neutral
- magnitude: 0-1, size of the expected move if relevant (1 = crisis-scale shock)
- persistence_weeks: 1-26, roughly how many weeks the effect keeps pushing the rate
- rationale: one short sentence"""

ASSESSMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "relevance": {"type": "number"},
                    "direction": {"type": "string", "enum": list(DIRECTION_SIGN)},
                    "magnitude": {"type": "number"},
                    "persistence_weeks": {"type": "integer"},
                    "rationale": {"type": "string"},
                },
                "required": ["id", "relevance", "direction", "magnitude", "persistence_weeks", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["assessments"],
    "additionalProperties": False,
}


def has_credentials(api_key: str | None = None) -> bool:
    return bool(api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


class LLMRefusal(RuntimeError):
    pass


def _make_client(api_key: str | None):
    import anthropic

    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _call_claude(client, model: str, system: str, user: str, json_schema: dict | None, max_tokens: int = 16000):
    """One Claude request. Server-side refusal fallbacks are enabled (fallbacks='default')."""
    output_config: dict = {"effort": "medium"}
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    response = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config=output_config,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise LLMRefusal(f"Claude declined the request: {response.stop_details}")
    return next(b.text for b in response.content if b.type == "text")


class LLMScorer:
    """Scores events with Claude. Results are cached on disk, so each event is scored once."""

    name = "llm"

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, batch_size: int = 20,
                 target: str = "USD/TRY"):
        self.model = model
        self.api_key = api_key
        self.batch_size = batch_size
        self.target = target
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = _make_client(self.api_key)
        return self._client

    def _cache_key(self, d: pd.Timestamp, headline: str) -> str:
        return _key(self.model, self.target, str(pd.Timestamp(d).date()), headline)

    def score(self, events: pd.DataFrame) -> pd.DataFrame:
        cache = _load_cache(f"scores_{self.name}")
        events = events.reset_index(drop=True)
        keys = [self._cache_key(d, h) for d, h in zip(events["date"], events["headline"])]
        missing = [i for i, k in enumerate(keys) if k not in cache]

        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            items = [{"id": i, "date": str(events.loc[i, "date"].date()), "headline": events.loc[i, "headline"]}
                     for i in batch]
            user = (f"Target series: {self.target}.\nAssess each of these events:\n"
                    + json.dumps(items, indent=2, ensure_ascii=False))
            text = _call_claude(self.client, self.model, SYSTEM_PROMPT, user, ASSESSMENT_SCHEMA)
            for a in json.loads(text)["assessments"]:
                if a["id"] in batch:
                    cache[keys[a["id"]]] = {c: a[c] for c in SCORE_COLUMNS}
            _save_cache(f"scores_{self.name}", cache)

        scores = []
        for k in keys:  # an event the model skipped counts as neutral
            scores.append(cache.get(k, {"relevance": 0.0, "direction": "neutral", "magnitude": 0.0,
                                        "persistence_weeks": 1, "rationale": "not assessed"}))
        return _finalize(events, scores)


def explain_forecast(summary: str, model: str = DEFAULT_MODEL, api_key: str | None = None) -> str:
    """Short plain-language explanation of a forecast, written by Claude."""
    system = ("You explain exchange-rate forecasts to university students. Be concrete and brief "
              "(at most 150 words), mention the main events driving the adjustment and the uncertainty. "
              "This is an academic exercise, not financial advice.")
    return _call_claude(_make_client(api_key), model, system, summary, None, max_tokens=4000)


# --------------------------------------------------------------------------- event signal
def _half_life(persistence_weeks: np.ndarray) -> np.ndarray:
    return np.maximum(1.0, persistence_weeks / 2.0)


def event_signal(scored: pd.DataFrame, index: pd.DatetimeIndex, known_until: pd.Timestamp | None = None) -> pd.Series:
    """Weekly event pressure on each date of `index`.

    Each event contributes impact * 0.5 ** (weeks_since_event / half_life) from the week it happened.
    If `known_until` is given, only events dated on or before it are used. This is what keeps the
    backtest honest: the future part of the signal is built only from events already known at the
    forecast origin.
    """
    ev = scored if known_until is None else scored[scored["date"] <= known_until]
    values = np.zeros(len(index))
    if len(ev):
        t = index.values.astype("datetime64[D]").astype(float)[:, None]
        d = ev["date"].values.astype("datetime64[D]").astype(float)[None, :]
        weeks = (t - d) / 7.0
        # index dates are week ends, so an event counts from the week that contains it (weeks >= 0)
        decay = np.where(weeks >= 0, 0.5 ** (np.clip(weeks, 0, None) / _half_life(ev["persistence_weeks"].values)), 0.0)
        values = (decay * ev["impact"].values[None, :]).sum(axis=1)
    return pd.Series(values, index=index, name="event_pressure")
