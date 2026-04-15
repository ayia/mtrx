"""
cot_fetcher.py
Downloads CFTC Commitments of Traders (COT) data -- Financial Futures.
Free, updated weekly (Tuesday positions, released Friday).

Source: https://www.cftc.gov/dea/newcot/FinFutCsv.zip

Returns dict per currency:
{
    "EUR": {
        "net_noncommercial": 45200,    # longs - shorts (non-commercial / speculative)
        "net_normalized":    0.15,     # net / 300k, clamped [-1,1] (use for COT score)
        "net_change_wk":     0,        # not available in weekly snapshot
        "pct_52w":           50.0,     # not available without history -- kept for compat
        "bias":              "long",   # long / short / neutral
        "retail_pct_long":   42.3,     # non-reportable (retail) % long -- contrarian signal
    },
    ...
}
"""

import io
import requests
import pandas as pd
from typing import Dict, Any

COT_URL = "https://www.cftc.gov/dea/newcot/FinFutWk.txt"

# CFTC market name fragments -> our currency label
MARKET_MAP = {
    "EURO FX":           "EUR",
    "JAPANESE YEN":      "JPY",
    "BRITISH POUND":     "GBP",
    "SWISS FRANC":       "CHF",
    "CANADIAN DOLLAR":   "CAD",
    "AUSTRALIAN DOLLAR": "AUD",
    "NZ DOLLAR":         "NZD",
}

# FinFutWk.txt column indices (0-based, no header row)
NAME_IDX   = 0
OI_IDX     = 7   # Open Interest
LONG_IDX   = 8   # NonComm_Positions_Long_All
SHORT_IDX  = 9   # NonComm_Positions_Short_All
SPREAD_IDX = 10  # NonComm_Positions_Spreading_All
CLONG_IDX  = 11  # Comm_Positions_Long_All
CSHORT_IDX = 12  # Comm_Positions_Short_All

# Normalisation scale for net speculative positioning -> [-1, +1]
# EUR can be +-300k, others +-150k; use 300k as global cap
NET_SCALE = 300_000


def _safe_float(val) -> float:
    try:
        return float(str(val).strip())
    except Exception:
        return 0.0


def fetch_cot() -> Dict[str, Any]:
    """
    Downloads and parses CFTC COT data.
    Returns net non-commercial positioning + retail (non-reportable) % long per currency.
    """
    try:
        resp = requests.get(COT_URL, timeout=60)
        resp.raise_for_status()
    except Exception as e:
        return {"error": f"COT download failed: {e}"}

    try:
        df = pd.read_csv(io.StringIO(resp.text), header=None, low_memory=False)
    except Exception as e:
        return {"error": f"COT parse failed: {e}"}

    results = {}
    for market_fragment, currency in MARKET_MAP.items():
        mask = df[NAME_IDX].str.upper().str.contains(market_fragment.upper(), na=False)
        rows = df[mask]

        if rows.empty:
            results[currency] = {"error": f"No COT data for {market_fragment}"}
            continue

        try:
            row = rows.iloc[0]

            open_interest  = _safe_float(row[OI_IDX])
            noncomm_long   = _safe_float(row[LONG_IDX])
            noncomm_short  = _safe_float(row[SHORT_IDX])
            noncomm_spread = _safe_float(row[SPREAD_IDX])
            comm_long      = _safe_float(row[CLONG_IDX])
            comm_short     = _safe_float(row[CSHORT_IDX])

            net = noncomm_long - noncomm_short

            # Normalised score: divide by NET_SCALE, clamp to [-1, 1]
            net_normalized = max(-1.0, min(1.0, net / NET_SCALE))

            # Bias from raw positioning
            if net > 10_000:
                bias = "long"
            elif net < -10_000:
                bias = "short"
            else:
                bias = "neutral"

            # ---- Retail (non-reportable) positioning ----------------------------
            # Total reportable = NonComm + Spreading + Commercial
            tot_rept_long  = noncomm_long  + noncomm_spread + comm_long
            tot_rept_short = noncomm_short + noncomm_spread + comm_short

            # Non-reportable = Open Interest - Total Reportable
            retail_long  = max(0.0, open_interest - tot_rept_long)
            retail_short = max(0.0, open_interest - tot_rept_short)
            retail_total = retail_long + retail_short

            if retail_total > 0:
                retail_pct_long = round(retail_long / retail_total * 100, 1)
            else:
                retail_pct_long = 50.0  # no data

            results[currency] = {
                "net_noncommercial": int(net),
                "net_normalized":    round(net_normalized, 4),
                "net_change_wk":     0,     # not available in weekly snapshot
                "pct_52w":           50.0,  # not available without history
                "bias":              bias,
                "retail_pct_long":  retail_pct_long,
            }

        except Exception as e:
            results[currency] = {"error": f"Parse error: {e}"}

    return results
