"""
news_fetcher.py
Fetches forex news headlines from RSS feeds (FXStreet, ForexLive, DailyFX).
Returns last 48 hours, filtered by pair-relevant keywords.

Returns:
{
    "EURUSD": [
        {"title": "...", "source": "FXStreet", "published": "2026-04-09 14:22"},
        ...
    ],
    "GBPUSD": [...],
    ...
}
"""

import feedparser
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any

RSS_FEEDS = [
    {"url": "https://www.fxstreet.com/rss/news",       "source": "FXStreet"},
    {"url": "https://www.forexlive.com/feed/news",     "source": "ForexLive"},
    {"url": "https://www.dailyfx.com/feeds/all",       "source": "DailyFX"},
]

# Keywords to match each pair
PAIR_KEYWORDS = {
    "EURUSD": ["euro", "eur", "ecb", "eurozone", "lagarde", "eurusd"],
    "GBPUSD": ["pound", "gbp", "boe", "bank of england", "bailey", "gbpusd", "sterling"],
    "USDJPY": ["yen", "jpy", "boj", "bank of japan", "ueda", "usdjpy"],
    "USDCHF": ["franc", "chf", "snb", "swiss", "usdchf"],
    "AUDUSD": ["aussie", "aud", "rba", "australia", "audusd"],
    "USDCAD": ["loonie", "cad", "boc", "bank of canada", "usdcad", "oil"],
    "NZDUSD": ["kiwi", "nzd", "rbnz", "new zealand", "nzdusd"],
    "EURJPY": ["euro", "eur", "ecb", "yen", "jpy", "boj", "eurjpy"],
    "GBPJPY": ["pound", "gbp", "boe", "yen", "jpy", "boj", "gbpjpy"],
    "EURGBP": ["euro", "eur", "ecb", "pound", "gbp", "boe", "eurgbp"],
    # Global macro — attached to all pairs
    "_GLOBAL": ["fed", "federal reserve", "powell", "dollar", "usd", "inflation", "cpi",
                "nfp", "non-farm", "gdp", "rate decision", "hawkish", "dovish",
                "risk-on", "risk-off", "recession"],
}


def _parse_date(entry) -> datetime:
    for attr in ("published_parsed", "updated_parsed"):
        val = getattr(entry, attr, None)
        if val:
            import time
            return datetime.fromtimestamp(time.mktime(val), tz=timezone.utc)
    return datetime.now(tz=timezone.utc)


def fetch_news(pairs: list = None, hours: int = 48) -> Dict[str, List[Dict[str, Any]]]:
    """
    Fetch and filter forex news headlines from RSS feeds.

    Args:
        pairs: Pairs to filter for. Defaults to all known pairs.
        hours: How far back to look (default 48h).

    Returns:
        Dict of pair → list of relevant headlines.
    """
    if pairs is None:
        pairs = [k for k in PAIR_KEYWORDS if not k.startswith("_")]

    cutoff = datetime.now(tz=timezone.utc) - timedelta(hours=hours)

    # Collect all headlines
    all_headlines = []
    for feed_cfg in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_cfg["url"])
            for entry in feed.entries:
                pub_date = _parse_date(entry)
                if pub_date < cutoff:
                    continue
                title = entry.get("title", "").strip()
                if not title:
                    continue
                all_headlines.append({
                    "title": title,
                    "source": feed_cfg["source"],
                    "published": pub_date.strftime("%Y-%m-%d %H:%M"),
                    "published_dt": pub_date,
                })
        except Exception:
            continue

    # Sort newest first
    all_headlines.sort(key=lambda x: x["published_dt"], reverse=True)

    # Filter per pair
    results = {pair: [] for pair in pairs}
    global_kw = [k.lower() for k in PAIR_KEYWORDS.get("_GLOBAL", [])]

    for pair in pairs:
        pair_kw = [k.lower() for k in PAIR_KEYWORDS.get(pair, [])] + global_kw
        seen = set()
        for h in all_headlines:
            title_lower = h["title"].lower()
            if any(kw in title_lower for kw in pair_kw):
                if h["title"] not in seen:
                    seen.add(h["title"])
                    results[pair].append({
                        "title": h["title"],
                        "source": h["source"],
                        "published": h["published"],
                    })
            if len(results[pair]) >= 10:
                break

    return results
