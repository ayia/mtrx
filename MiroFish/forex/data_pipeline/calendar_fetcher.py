"""
calendar_fetcher.py
Fetches this week's high-impact economic calendar from Forex Factory's public JSON endpoint.
Free, no auth, updated daily.

Returns list of events:
[
  {
    "date": "2026-04-10",
    "time": "12:30",
    "currency": "USD",
    "event": "Non-Farm Payrolls",
    "impact": "High",
    "forecast": "180K",
    "previous": "151K"
  },
  ...
]
"""

import requests
from datetime import datetime
from typing import List, Dict, Any

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

# Map currency codes to pairs that are affected
CURRENCY_TO_PAIRS = {
    "USD": ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"],
    "EUR": ["EURUSD", "EURJPY", "EURGBP"],
    "GBP": ["GBPUSD", "GBPJPY", "EURGBP"],
    "JPY": ["USDJPY", "EURJPY", "GBPJPY"],
    "AUD": ["AUDUSD"],
    "CAD": ["USDCAD"],
    "CHF": ["USDCHF"],
    "NZD": ["NZDUSD"],
}


def fetch_calendar(high_impact_only: bool = True) -> List[Dict[str, Any]]:
    """
    Fetch this week's economic calendar.

    Args:
        high_impact_only: If True, only return High-impact events (red on FF).

    Returns:
        List of event dicts, sorted by date/time.
    """
    try:
        resp = requests.get(CALENDAR_URL, timeout=15)
        resp.raise_for_status()
        raw = resp.json()
    except Exception as e:
        return [{"error": f"Calendar fetch failed: {e}"}]

    events = []
    for item in raw:
        impact = item.get("impact", "").strip()
        if high_impact_only and impact.lower() not in ("high", "red"):
            continue

        currency = item.get("country", "").upper()
        date_str = item.get("date", "")
        time_str = item.get("time", "")
        title = item.get("title", "")
        forecast = item.get("forecast", "")
        previous = item.get("previous", "")
        actual   = item.get("actual",   "")   # released value — empty for future events

        # Normalize date
        try:
            dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            date_fmt = dt.strftime("%Y-%m-%d")
            time_fmt = dt.strftime("%H:%M") if time_str == "" else time_str
        except Exception:
            date_fmt = date_str
            time_fmt = time_str

        affected_pairs = CURRENCY_TO_PAIRS.get(currency, [])

        events.append({
            "date": date_fmt,
            "time": time_fmt,
            "currency": currency,
            "event": title,
            "impact": "High",
            "actual":   actual,
            "forecast": forecast,
            "previous": previous,
            "affects_pairs": affected_pairs,
        })

    # Sort by date then time
    events.sort(key=lambda x: (x.get("date", ""), x.get("time", "")))
    return events


def get_calendar_by_pair(pair: str, events: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Filter calendar events relevant to a specific pair.
    If events is None, fetches fresh data.
    """
    if events is None:
        events = fetch_calendar()

    pair_upper = pair.upper()
    return [e for e in events if pair_upper in e.get("affects_pairs", [])]
