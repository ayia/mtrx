"""
sentiment_fetcher.py
--------------------
Fetches retail trader positioning (% long) for contrarian signalling.

Sources tried in priority order:
  1. Myfxbook Community Outlook  — JSON blob embedded in page script tags
  2. DailyFX Sentiment           — JSON embedded in page source
  3. Neutral fallback (50/50)    — score_retail_contrarian() will use COT non-reportable instead

Retail positioning is used as a CONTRARIAN signal:
  If 70%+ retail are long → we short (fade the crowd)
  If 30%- retail are long → we long (fade the crowd)

Returns:
{
    "EURUSD": {"pct_long": 62.4, "pct_short": 37.6, "contrarian_bias": "bearish", "source": "myfxbook"},
    "GBPUSD": {"pct_long": 45.1, "pct_short": 54.9, "contrarian_bias": "bullish", "source": "dailyfx"},
    ...
}
"""

import re
import json
import requests
from typing import Dict, Any, Optional

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Pair aliases per source (lower-case display names)
_MYFXBOOK_SYMBOLS = {
    "EURUSD": "eurusd",  "GBPUSD": "gbpusd",  "USDJPY": "usdjpy",
    "USDCHF": "usdchf",  "AUDUSD": "audusd",   "USDCAD": "usdcad",
    "NZDUSD": "nzdusd",  "EURJPY": "eurjpy",   "GBPJPY": "gbpjpy",
    "EURGBP": "eurgbp",
}

_DAILYFX_SYMBOLS = {
    "EURUSD": "EUR/USD",  "GBPUSD": "GBP/USD",  "USDJPY": "USD/JPY",
    "USDCHF": "USD/CHF",  "AUDUSD": "AUD/USD",  "USDCAD": "USD/CAD",
    "NZDUSD": "NZD/USD",  "EURJPY": "EUR/JPY",  "GBPJPY": "GBP/JPY",
    "EURGBP": "EUR/GBP",
}


def _contrarian_bias(pct_long: float) -> str:
    if pct_long >= 60:
        return "bearish"   # crowd too long → fade
    if pct_long <= 40:
        return "bullish"   # crowd too short → fade
    return "neutral"


def _neutral_result(pair: str) -> Dict[str, Any]:
    return {
        "pct_long": 50.0,
        "pct_short": 50.0,
        "contrarian_bias": "neutral",
        "source": "fallback",
    }


# ─── Source 1: Myfxbook ─────────────────────────────────────────────────────

def _fetch_myfxbook(pairs: list) -> Dict[str, Dict[str, Any]]:
    """
    Fetch Myfxbook community outlook.
    Looks for JSON data embedded inside <script> tags (pre-rendered for SEO).
    Pattern: {"symbolName": "EURUSD", "longPercentage": 62.4, "shortPercentage": 37.6}
    or: "shorts":37.6,"longs":62.4
    """
    try:
        resp = requests.get(
            "https://www.myfxbook.com/community/outlook",
            headers=_HEADERS, timeout=20
        )
        resp.raise_for_status()
        html = resp.text
    except Exception:
        return {}

    results = {}

    # Strategy 1: Look for structured JSON objects inside any <script> tag
    # Myfxbook sometimes embeds data as: {symbol:"eurusd", longPercentage:62.4, shortPercentage:37.6}
    for pair in pairs:
        sym = _MYFXBOOK_SYMBOLS.get(pair.upper(), pair.lower())

        # Try multiple JSON-like patterns
        patterns = [
            # {"symbol":"eurusd","longPercentage":62.4,"shortPercentage":37.6}
            rf'["\'](?:symbol|name)["\']:[ \t]*["\'](?i:{re.escape(sym)})["\'][^}}]*?'
            rf'["\'](?:long(?:Percentage)?)["\']:[ \t]*(\d+\.?\d*)'
            rf'[^}}]*?["\'](?:short(?:Percentage)?)["\']:[ \t]*(\d+\.?\d*)',

            # "eurusd":{"longs":62.4,"shorts":37.6}
            rf'["\'](?i:{re.escape(sym)})["\"]\s*:\s*\{{[^}}]*?'
            rf'["\']longs?["\']:[ \t]*(\d+\.?\d*)'
            rf'[^}}]*?["\']shorts?["\']:[ \t]*(\d+\.?\d*)',

            # data-symbol="eurusd" ... 62.4% ... 37.6%
            rf'(?i:data-(?:symbol|name)=["\']{re.escape(sym)}["\'][^>]*>)'
            rf'.{{0,400}}?(\d{{2,3}}\.?\d*)\s*%'
            rf'.{{0,200}}?(\d{{2,3}}\.?\d*)\s*%',
        ]

        for pat in patterns:
            m = re.search(pat, html, re.IGNORECASE | re.DOTALL)
            if m:
                try:
                    pct_long  = float(m.group(1))
                    pct_short = float(m.group(2))
                    if 0 < pct_long < 100 and 0 < pct_short < 100:
                        results[pair] = {
                            "pct_long": round(pct_long, 1),
                            "pct_short": round(pct_short, 1),
                            "contrarian_bias": _contrarian_bias(pct_long),
                            "source": "myfxbook",
                        }
                        break
                except (ValueError, IndexError):
                    continue

    return results


# ─── Source 2: DailyFX Sentiment ────────────────────────────────────────────

def _fetch_dailyfx(pairs: list) -> Dict[str, Dict[str, Any]]:
    """
    Fetch DailyFX client sentiment from their public page.
    They embed sentiment data as JSON within a <script> tag in the page source.
    Pattern: {"instrument":"EUR/USD","percentLong":62.0,"percentShort":38.0}
    """
    try:
        resp = requests.get(
            "https://www.dailyfx.com/sentiment",
            headers=_HEADERS, timeout=20
        )
        resp.raise_for_status()
        html = resp.text
    except Exception:
        return {}

    results = {}

    # DailyFX pre-renders sentiment data in a JSON array inside a script tag
    # Pattern: window.sentimentData = [...] or __NEXT_DATA__ / __NUXT_DATA__
    json_candidates = []

    # Try window-assigned data
    for var_pat in [
        r'window\.__sentimentData\s*=\s*(\[.+?\])\s*;',
        r'"sentimentData"\s*:\s*(\[.+?\])',
        r'sentimentList\s*[:=]\s*(\[.+?\])',
    ]:
        m = re.search(var_pat, html, re.DOTALL)
        if m:
            try:
                json_candidates.append(json.loads(m.group(1)))
                break
            except json.JSONDecodeError:
                continue

    # Parse whatever we found
    for data_list in json_candidates:
        if not isinstance(data_list, list):
            continue
        for item in data_list:
            if not isinstance(item, dict):
                continue
            instrument = (item.get("instrument") or item.get("symbol") or "").upper().replace("/", "")
            long_pct = item.get("percentLong") or item.get("longPercentage") or item.get("long")
            short_pct = item.get("percentShort") or item.get("shortPercentage") or item.get("short")
            if instrument in [p.upper() for p in pairs] and long_pct is not None:
                try:
                    pct_long = float(long_pct)
                    pct_short = float(short_pct) if short_pct else (100.0 - pct_long)
                    # Find which pair key this maps to
                    for pair in pairs:
                        if pair.upper() == instrument:
                            results[pair] = {
                                "pct_long": round(pct_long, 1),
                                "pct_short": round(pct_short, 1),
                                "contrarian_bias": _contrarian_bias(pct_long),
                                "source": "dailyfx",
                            }
                except (ValueError, TypeError):
                    continue

    # Fallback: plain text search near instrument names in the HTML
    if not results:
        for pair in pairs:
            sym_slash = _DAILYFX_SYMBOLS.get(pair.upper(), "")
            if not sym_slash:
                continue
            idx = html.find(sym_slash)
            if idx == -1:
                continue
            snippet = html[idx: idx + 300]
            nums = re.findall(r'(\d{1,3}\.?\d*)\s*%', snippet)
            if len(nums) >= 2:
                try:
                    pct_long  = float(nums[0])
                    pct_short = float(nums[1])
                    if 5 < pct_long < 95:
                        results[pair] = {
                            "pct_long": round(pct_long, 1),
                            "pct_short": round(pct_short, 1),
                            "contrarian_bias": _contrarian_bias(pct_long),
                            "source": "dailyfx",
                        }
                except ValueError:
                    continue

    return results


# ─── Public API ─────────────────────────────────────────────────────────────

def fetch_sentiment(pairs: list = None) -> Dict[str, Any]:
    """
    Fetch retail trader positioning from live sources.

    Priority:
      1. Myfxbook Community Outlook (JSON embedded in page)
      2. DailyFX Sentiment (JSON embedded in page)
      3. Neutral 50/50 fallback — score_retail_contrarian() will then
         use COT non-reportable data as the real contrarian signal.

    Args:
        pairs: List of forex pairs. Defaults to all tracked pairs.

    Returns:
        Dict of pair → {"pct_long", "pct_short", "contrarian_bias", "source"}
    """
    if pairs is None:
        pairs = list(_MYFXBOOK_SYMBOLS.keys())

    results: Dict[str, Any] = {}

    # Source 1: Myfxbook
    myfxbook = _fetch_myfxbook(pairs)
    if myfxbook:
        results.update(myfxbook)
        found = [p for p in pairs if p in results and results[p]["source"] == "myfxbook"]
        if found:
            print(f"  [sentiment] myfxbook: {len(found)}/{len(pairs)} pairs scraped")

    # Source 2: DailyFX for any pairs still missing
    missing = [p for p in pairs if p not in results]
    if missing:
        dailyfx = _fetch_dailyfx(missing)
        if dailyfx:
            results.update(dailyfx)
            found = [p for p in missing if p in dailyfx]
            if found:
                print(f"  [sentiment] dailyfx:  {len(found)}/{len(missing)} pairs scraped")

    # Fill remaining with neutral (COT fallback kicks in at signal_engine level)
    still_missing = [p for p in pairs if p not in results]
    for pair in still_missing:
        results[pair] = _neutral_result(pair)

    if still_missing:
        print(f"  [sentiment] fallback: {len(still_missing)} pairs neutral (COT retail data used)")

    return results
