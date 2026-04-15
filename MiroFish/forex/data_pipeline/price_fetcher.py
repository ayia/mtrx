"""
price_fetcher.py
Fetches live intraday price data (1h candles) for each forex pair using yfinance.

Returns dict per pair:
{
    "symbol": "EURUSD=X",
    "current_price": 1.0823,
    "change_pct_1h":  -0.08,   # last 1h bar change
    "change_pct_1d":  -0.42,   # last 24h change
    "day_open":       1.0840,
    "prev_day_high":  1.0910,
    "prev_day_low":   1.0770,
    "ema20":          1.0831,   # 20-period EMA on 1h → ~1 trading day
    "ema50":          1.0795,   # 50-period EMA on 1h → ~2 trading days
    "ema200":         1.0712,   # 200-period EMA on 1h → ~8 trading days
    "rsi14":          48.3,     # RSI14 on 1h candles
    "trend":          "bearish",
    "candles":        [...last 5 hourly OHLCV...],
    "error":          None
}
"""

import yfinance as yf
import pandas as pd
import requests
import time
from typing import Dict, Any

PAIR_TICKERS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "NZDUSD": "NZDUSD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "EURGBP": "EURGBP=X",
}

# Fallback: free API sources for spot prices when yfinance fails
FALLBACK_SOURCES = [
    "frankfurter",   # ECB rates via frankfurter.app
    "exchangerate",  # exchangerate.host
]


def _fetch_spot_fallback(pair: str) -> float | None:
    """
    Fetch current spot price from free APIs when yfinance fails.
    Tries multiple sources in order.
    """
    base = pair[:3]
    quote = pair[3:]

    # Source 1: frankfurter.app (ECB reference rates, free, no key)
    try:
        url = f"https://api.frankfurter.app/latest?from={base}&to={quote}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            rate = data.get("rates", {}).get(quote)
            if rate:
                return round(float(rate), 5)
    except Exception:
        pass

    # Source 2: exchangerate.host (free tier)
    try:
        url = f"https://api.exchangerate.host/latest?base={base}&symbols={quote}"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            rate = data.get("rates", {}).get(quote)
            if rate:
                return round(float(rate), 5)
    except Exception:
        pass

    return None


def _yf_fetch_with_retry(ticker_sym: str, period: str, interval: str,
                          retries: int = 2, delay: float = 1.5) -> pd.DataFrame:
    """
    Fetch yfinance data with retry logic for transient failures.
    """
    for attempt in range(retries + 1):
        try:
            ticker = yf.Ticker(ticker_sym)
            hist = ticker.history(period=period, interval=interval)
            if not hist.empty and len(hist) >= 2:
                return hist
        except Exception:
            pass
        if attempt < retries:
            time.sleep(delay)
    return pd.DataFrame()


def _calc_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2) if not rsi.empty else 50.0


def _trend_label(price: float, ema20: float, ema50: float, ema200: float) -> str:
    if price > ema20 > ema50 > ema200:
        return "strongly_bullish"
    if price > ema20 and price > ema50:
        return "bullish"
    if price < ema20 < ema50 < ema200:
        return "strongly_bearish"
    if price < ema20 and price < ema50:
        return "bearish"
    return "neutral"


def _find_nearby_psych_levels(price: float, pair: str, pip_range: int = 30) -> list:
    """
    Find psychological round-number levels near current price.
    These act as support/resistance and cause reversals.
    Returns list of {'level': float, 'distance_pips': float, 'type': 'support'|'resistance'}
    """
    is_jpy = "JPY" in pair.upper()
    pip_size = 0.01 if is_jpy else 0.0001
    step = 1.0 if is_jpy else 0.01  # round to nearest 100 pips (x.xx00)

    levels = []
    # Check .x000 and .x500 levels (major) and .xx00 levels (minor)
    for offset_mult in [-3, -2, -1, 0, 1, 2, 3]:
        if is_jpy:
            base = round(price)
            level = base + offset_mult
        else:
            base = round(price, 2)
            level = round(base + offset_mult * 0.01, 4)

        dist_pips = abs(price - level) / pip_size
        if dist_pips <= pip_range:
            ltype = "support" if level < price else "resistance"
            levels.append({
                "level": level,
                "distance_pips": round(dist_pips, 1),
                "type": ltype,
            })
    return sorted(levels, key=lambda x: x["distance_pips"])


def fetch_price_data(pairs: list = None) -> Dict[str, Any]:
    """
    Fetch live intraday price data for all pairs (1h candles, last 5 days).
    """
    if pairs is None:
        pairs = list(PAIR_TICKERS.keys())

    results = {}

    for pair in pairs:
        ticker_sym = PAIR_TICKERS.get(pair.upper())
        if not ticker_sym:
            results[pair] = {"error": f"Unknown pair: {pair}"}
            continue

        try:
            # Primary: yfinance with retry
            hist = _yf_fetch_with_retry(ticker_sym, period="5d", interval="1h")

            if hist.empty or len(hist) < 20:
                # FALLBACK: fetch spot price from free APIs
                spot = _fetch_spot_fallback(pair)
                if spot is not None:
                    print(f"  [price] {pair}: yfinance failed → fallback spot={spot}")
                    results[pair] = {
                        "symbol":         ticker_sym,
                        "current_price":  spot,
                        "change_pct_1h":  0.0,
                        "change_pct_1d":  0.0,
                        "day_open":       spot,
                        "prev_day_high":  spot,
                        "prev_day_low":   spot,
                        "prev_week_high": spot,
                        "prev_week_low":  spot,
                        "ema20":          spot,
                        "ema50":          spot,
                        "ema200":         spot,
                        "rsi14":          50.0,  # neutral when no history
                        "trend":          "neutral",
                        "candles":        [],
                        "fallback":       True,
                        "error":          None,
                    }
                else:
                    results[pair] = {"error": "All sources failed (yfinance + fallback APIs)"}
                continue

            closes = hist["Close"]
            current_price = round(float(closes.iloc[-1]), 5)

            # 1h change: current bar vs bar before
            prev_1h = float(closes.iloc[-2])
            change_pct_1h = round((current_price - prev_1h) / prev_1h * 100, 3)

            # 24h change: current vs 24 bars ago (approx)
            idx_24h = max(0, len(closes) - 25)
            prev_24h = float(closes.iloc[idx_24h])
            change_pct_1d = round((current_price - prev_24h) / prev_24h * 100, 3)

            # EMAs on 1h candles
            ema20  = round(float(closes.ewm(span=20,  adjust=False).mean().iloc[-1]), 5)
            ema50  = round(float(closes.ewm(span=50,  adjust=False).mean().iloc[-1]), 5)
            ema200 = round(float(closes.ewm(span=200, adjust=False).mean().iloc[-1]), 5)

            # RSI14 on 1h + RSI direction (slope over last 5 bars)
            rsi14 = _calc_rsi(closes)
            rsi_series = []
            for i in range(max(0, len(closes) - 5), len(closes)):
                sub = closes.iloc[:i + 1]
                if len(sub) >= 14:
                    rsi_series.append(_calc_rsi(sub))
            if len(rsi_series) >= 2:
                rsi_direction = "rising" if rsi_series[-1] > rsi_series[0] + 2.0 else (
                    "falling" if rsi_series[-1] < rsi_series[0] - 2.0 else "flat"
                )
            else:
                rsi_direction = "flat"

            # Day open = first candle of today (UTC date of last bar)
            hist.index = pd.to_datetime(hist.index, utc=True)
            today = hist.index[-1].date()
            today_bars = hist[hist.index.date == today]
            day_open = round(float(today_bars["Open"].iloc[0]), 5) if not today_bars.empty else current_price

            # Previous day H/L
            yesterday = pd.Timestamp(today) - pd.Timedelta(days=1)
            # Walk back to find last trading day
            prev_day_bars = pd.DataFrame()
            for offset in range(1, 5):
                check_day = (pd.Timestamp(today) - pd.Timedelta(days=offset)).date()
                prev_day_bars = hist[hist.index.date == check_day]
                if not prev_day_bars.empty:
                    break

            if not prev_day_bars.empty:
                prev_day_high = round(float(prev_day_bars["High"].max()), 5)
                prev_day_low  = round(float(prev_day_bars["Low"].min()),  5)
            else:
                # fallback: last 24 bars
                prev_day_high = round(float(hist["High"].iloc[-25:-1].max()), 5)
                prev_day_low  = round(float(hist["Low"].iloc[-25:-1].min()),  5)

            # Last 5 hourly candles
            candles = []
            for i in range(-5, 0):
                row = hist.iloc[i]
                candles.append({
                    "time":  str(hist.index[i]),
                    "open":  round(float(row["Open"]),  5),
                    "high":  round(float(row["High"]),  5),
                    "low":   round(float(row["Low"]),   5),
                    "close": round(float(row["Close"]), 5),
                })

            trend = _trend_label(current_price, ema20, ema50, ema200)

            # Detect nearby psychological levels (round numbers)
            # These act as support/resistance and can cause reversals
            psych_levels = _find_nearby_psych_levels(current_price, pair)

            results[pair] = {
                "symbol":         ticker_sym,
                "current_price":  current_price,
                "change_pct_1h":  change_pct_1h,
                "change_pct_1d":  change_pct_1d,
                "day_open":       day_open,
                "prev_day_high":  prev_day_high,
                "prev_day_low":   prev_day_low,
                # keep compat field names for signal_engine / build_tp_sl
                "prev_week_high": prev_day_high,
                "prev_week_low":  prev_day_low,
                "ema20":          ema20,
                "ema50":          ema50,
                "ema200":         ema200,
                "rsi14":          rsi14,
                "rsi_direction":  rsi_direction,
                "trend":          trend,
                "psych_levels":   psych_levels,
                "candles":        candles,
                "error":          None,
            }

        except Exception as e:
            results[pair] = {"error": str(e)}

    return results
