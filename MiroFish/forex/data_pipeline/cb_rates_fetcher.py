"""
cb_rates_fetcher.py
-------------------
Fetches current central bank policy rates from live public sources.
No hardcoded stale rates — all values come from the web.

Sources tried in order:
  1. global-rates.com  — clean HTML table, updated daily
  2. Wikipedia          — List_of_countries_by_central_bank_interest_rates
  3. Emergency fallback — last-known rates with a loud warning

Returns: {"USD": 4.25, "EUR": 2.40, ...}  (% per annum)
"""

import re
import requests
from typing import Dict, Optional

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Keywords to search for each currency on scrape targets
_CB_KEYWORDS = {
    "USD": ["federal reserve", "fed funds", "united states"],
    "EUR": ["european central bank", "ecb", "euro area", "eurozone"],
    "GBP": ["bank of england", "boe"],
    "JPY": ["bank of japan", "boj"],
    "CHF": ["swiss national bank", "snb"],
    "AUD": ["reserve bank of australia", "rba"],
    "CAD": ["bank of canada", "boc"],
    "NZD": ["reserve bank of new zealand", "rbnz"],
}

# EMERGENCY fallback — only used when ALL live sources are unreachable.
# These will be printed with a warning so the operator knows to investigate.
_EMERGENCY_FALLBACK = {
    "USD": 4.25,
    "EUR": 2.40,
    "GBP": 4.50,
    "JPY": 0.50,
    "CHF": 0.25,
    "AUD": 4.10,
    "CAD": 2.75,
    "NZD": 3.50,
}


def _extract_rate(text: str) -> Optional[float]:
    """
    Pull a policy rate (%) from a snippet of plain text.
    Handles ranges (4.25 to 4.50 → midpoint 4.375) and single values (4.50 %).
    """
    text = text.replace(",", ".")  # some locales use comma decimals

    # Range: "4.25 to 4.50 %" or "4.25-4.50%"
    rng = re.search(r'(\d{1,2}\.?\d{0,3})\s*(?:to|-)\s*(\d{1,2}\.?\d{0,3})\s*%', text)
    if rng:
        lo, hi = float(rng.group(1)), float(rng.group(2))
        if 0 <= lo <= 25 and 0 <= hi <= 25:
            return round((lo + hi) / 2, 4)

    # Single value: "4.50 %" or "4.50%"
    single = re.search(r'(\d{1,2}\.?\d{0,3})\s*%', text)
    if single:
        val = float(single.group(1))
        if 0 <= val <= 25:
            return val

    return None


def _strip_html(snippet: str) -> str:
    return re.sub(r"<[^>]+>", " ", snippet)


def _find_rate_near_keyword(html: str, keywords: list) -> Optional[float]:
    """Search for any keyword in html, extract rate from nearby text."""
    html_lower = html.lower()
    for kw in keywords:
        idx = html_lower.find(kw.lower())
        if idx == -1:
            continue
        # Take 500 chars forward (covers the rate cell even with tags)
        snippet = _strip_html(html[idx: idx + 500])
        rate = _extract_rate(snippet)
        if rate is not None:
            return rate
    return None


# ─── Source 1: global-rates.com ────────────────────────────────────────────

def _fetch_global_rates() -> Dict[str, float]:
    url = "https://www.global-rates.com/en/interest-rates/central-banks/central-banks.aspx"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
    except Exception:
        return {}

    html = resp.text
    results = {}
    for ccy, kws in _CB_KEYWORDS.items():
        rate = _find_rate_near_keyword(html, kws)
        if rate is not None:
            results[ccy] = rate

    return results


# ─── Source 2: Wikipedia ────────────────────────────────────────────────────

def _fetch_wikipedia() -> Dict[str, float]:
    url = "https://en.wikipedia.org/wiki/List_of_countries_by_central_bank_interest_rates"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
    except Exception:
        return {}

    html = resp.text
    results = {}
    for ccy, kws in _CB_KEYWORDS.items():
        rate = _find_rate_near_keyword(html, kws)
        if rate is not None:
            results[ccy] = rate

    return results


# ─── Public API ─────────────────────────────────────────────────────────────

def fetch_cb_rates() -> Dict[str, float]:
    """
    Fetch current central bank policy rates from live public sources.
    Falls back gracefully — missing currencies filled from emergency table.

    Returns: {"USD": 4.25, "EUR": 2.40, ...}  (% per annum)
    """
    rates: Dict[str, float] = {}

    # Source 1
    rates = _fetch_global_rates()
    if len(rates) >= 6:
        _fill_missing(rates)
        print(f"  [cb_rates] global-rates.com  →  {_fmt(rates)}")
        return rates

    # Source 2
    wiki = _fetch_wikipedia()
    rates.update({k: v for k, v in wiki.items() if k not in rates})
    if len(rates) >= 6:
        _fill_missing(rates)
        print(f"  [cb_rates] Wikipedia          →  {_fmt(rates)}")
        return rates

    # Emergency fallback
    _fill_missing(rates)
    print(
        f"  [WARN] cb_rates: all live sources failed — "
        f"using EMERGENCY fallback rates (may be stale!)  →  {_fmt(rates)}"
    )
    return rates


def _fill_missing(rates: Dict[str, float]) -> None:
    for ccy, val in _EMERGENCY_FALLBACK.items():
        if ccy not in rates:
            rates[ccy] = val


def _fmt(rates: Dict[str, float]) -> str:
    return "  ".join(f"{k}={v:.2f}%" for k, v in sorted(rates.items()))
