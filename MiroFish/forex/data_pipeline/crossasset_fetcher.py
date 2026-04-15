"""
crossasset_fetcher.py
Fetches cross-asset data: DXY, Gold, S&P500, VIX, US10Y Yield, Oil.
These give the macro risk-on/risk-off context that forex agents need.

Returns:
{
    "DXY":   {"price": 104.32, "change_pct_1d": +0.21, "trend_5d": "rising"},
    "GOLD":  {"price": 2341.5, "change_pct_1d": -0.35, "trend_5d": "falling"},
    "SP500": {"price": 5180.0, "change_pct_1d": +0.55, "trend_5d": "rising"},
    "VIX":   {"price": 16.4,  "change_pct_1d": -1.20, "trend_5d": "falling"},
    "US10Y": {"price": 4.28,  "change_pct_1d": +0.02, "trend_5d": "rising"},
    "OIL":   {"price": 83.7,  "change_pct_1d": -0.80, "trend_5d": "neutral"},
    "risk_environment": "risk_on",   # risk_on / risk_off / neutral
    "error": None
}
"""

import yfinance as yf
import pandas as pd
import time
from typing import Dict, Any

TICKERS = {
    "DXY":   "DX-Y.NYB",
    "GOLD":  "GC=F",
    "SP500": "ES=F",
    "VIX":   "^VIX",
    "US10Y": "^TNX",
    "OIL":   "CL=F",
}


def _trend_5d(closes: pd.Series) -> str:
    if len(closes) < 5:
        return "neutral"
    first = float(closes.iloc[-5])
    last  = float(closes.iloc[-1])
    change = (last - first) / first * 100
    if change > 0.5:
        return "rising"
    if change < -0.5:
        return "falling"
    return "neutral"


def _assess_risk_environment(data: Dict[str, Any]) -> str:
    """
    Simple risk-on/risk-off heuristic:
    - risk_on:  equities rising, VIX falling, oil rising, gold neutral/falling
    - risk_off: equities falling, VIX rising, gold rising, DXY rising or JPY bid
    """
    score = 0

    sp500 = data.get("SP500", {})
    vix   = data.get("VIX", {})
    gold  = data.get("GOLD", {})
    dxy   = data.get("DXY", {})

    # Equity rising → +1
    if sp500.get("trend_5d") == "rising":
        score += 1
    elif sp500.get("trend_5d") == "falling":
        score -= 1

    # VIX falling → risk-on +1
    if vix.get("trend_5d") == "falling":
        score += 1
    elif vix.get("trend_5d") == "rising":
        score -= 1

    # Gold rising → risk-off -1
    if gold.get("trend_5d") == "rising":
        score -= 1
    elif gold.get("trend_5d") == "falling":
        score += 1

    # DXY rising → slight risk-off (dollar bid = safety)
    if dxy.get("trend_5d") == "rising":
        score -= 0.5
    elif dxy.get("trend_5d") == "falling":
        score += 0.5

    if score >= 1.5:
        return "risk_on"
    if score <= -1.5:
        return "risk_off"
    return "neutral"


def fetch_crossasset() -> Dict[str, Any]:
    """
    Fetch cross-asset prices and trends using yfinance.
    Returns structured dict with risk environment assessment.
    """
    results = {}
    errors = []

    for label, ticker_sym in TICKERS.items():
        try:
            # Retry logic for transient yfinance failures
            hist = pd.DataFrame()
            for attempt in range(3):
                try:
                    ticker = yf.Ticker(ticker_sym)
                    hist = ticker.history(period="10d", interval="1d")
                    if not hist.empty and len(hist) >= 2:
                        break
                except Exception:
                    pass
                if attempt < 2:
                    time.sleep(1.5)

            if hist.empty or len(hist) < 2:
                results[label] = {"price": None, "change_pct_1d": None, "trend_5d": "unknown"}
                errors.append(f"{label}: no data")
                continue

            closes = hist["Close"]
            price       = round(float(closes.iloc[-1]), 4)
            prev_close  = round(float(closes.iloc[-2]), 4)
            change_pct  = round((price - prev_close) / prev_close * 100, 3)
            trend       = _trend_5d(closes)

            results[label] = {
                "price": price,
                "change_pct_1d": change_pct,
                "trend_5d": trend,
            }

        except Exception as e:
            results[label] = {"price": None, "change_pct_1d": None, "trend_5d": "unknown"}
            errors.append(f"{label}: {e}")

    results["risk_environment"] = _assess_risk_environment(results)
    results["error"] = "; ".join(errors) if errors else None

    return results
