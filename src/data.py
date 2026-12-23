"""Data loading: exchange-rate history, historical events and live news headlines."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RATES_CSV = DATA_DIR / "usdtry_daily.csv"
EVENTS_CSV = DATA_DIR / "events.csv"

FRANKFURTER_URL = "https://api.frankfurter.dev/v1/{start}..{end}?base=USD&symbols=TRY"
NEWS_RSS_URL = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
DEFAULT_NEWS_QUERY = '"Turkish lira" OR "Turkish central bank" OR "Turkey economy"'


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "event-aware-forecaster/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_rates(start: str = "2018-01-01", end: str | None = None) -> pd.DataFrame:
    """Download daily USD/TRY reference rates (European Central Bank via Frankfurter API)."""
    end = end or date.today().isoformat()
    payload = json.loads(_http_get(FRANKFURTER_URL.format(start=start, end=end)))
    rows = [(d, v["TRY"]) for d, v in payload["rates"].items()]
    df = pd.DataFrame(rows, columns=["date", "usdtry"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(RATES_CSV, index=False)
    return df


def load_rates(refresh: bool = False) -> pd.Series:
    """Daily USD/TRY series indexed by date. Uses the cached CSV unless refresh=True."""
    if refresh or not RATES_CSV.exists():
        try:
            df = download_rates()
        except Exception:
            if not RATES_CSV.exists():
                raise
            df = pd.read_csv(RATES_CSV, parse_dates=["date"])
    else:
        df = pd.read_csv(RATES_CSV, parse_dates=["date"])
    return df.set_index("date")["usdtry"].astype(float)


def to_weekly(daily: pd.Series) -> pd.Series:
    """Weekly series: last available rate of each week (weeks end on Friday)."""
    return daily.resample("W-FRI").last().dropna()


def load_events(path: Path = EVENTS_CSV) -> pd.DataFrame:
    """Hand-curated historical events (date, headline)."""
    ev = pd.read_csv(path, parse_dates=["date"])
    ev["headline"] = ev["headline"].str.strip()
    return ev.sort_values("date").reset_index(drop=True)


def fetch_news(query: str = DEFAULT_NEWS_QUERY, limit: int = 25) -> pd.DataFrame:
    """Recent headlines from the Google News RSS feed for the query."""
    import feedparser

    url = NEWS_RSS_URL.format(q=urllib.parse.quote(query))
    feed = feedparser.parse(_http_get(url))
    rows = []
    for e in feed.entries:
        published = pd.to_datetime(getattr(e, "published", None), utc=True, errors="coerce")
        if pd.isna(published):
            continue
        rows.append({"date": published.tz_convert(None).normalize(), "headline": e.title.strip()})
    news = pd.DataFrame(rows, columns=["date", "headline"])
    news = news.drop_duplicates("headline").sort_values("date", ascending=False)
    return news.head(limit).reset_index(drop=True)
