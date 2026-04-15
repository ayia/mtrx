"""
sim_score_reader.py
-------------------
Reads MiroFish forex interview results and converts them to
SOCIAL_SCORES format used by compute_live_signals.py and compute_weekly_signals.py.

Interview scores from forex_run.py are in [-2, +2] range.
SOCIAL_SCORES format expected: [-1, +1], positive = bullish base currency.

Lookup order:
  1. forex/results/signals_*.json  (latest file from forex_run.py --interview)
  2. Returns empty dict {} if no file found or file too old

Recency: simulations older than SIM_MAX_AGE_DAYS are not used (stale weekly bias
  shouldn't override fresh intraday quant data).
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

RESULTS_DIR = Path(__file__).parent / "results"

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"]

SIM_MAX_AGE_DAYS = 7   # sim older than 7 days is treated as stale


def load_social_scores(pairs: list = None) -> Dict[str, float]:
    """
    Reads the latest MiroFish interview results file and returns
    social scores per pair in [-1, +1] range.

    Returns empty dict if no results file exists yet.
    """
    scores, _, _ = load_social_scores_with_meta(pairs)
    return scores


def load_social_scores_with_meta(
    pairs: list = None,
) -> Tuple[Dict[str, float], Optional[float], Optional[str]]:
    """
    Reads the latest MiroFish interview results file and returns
    (scores_dict, age_days, filename).

    scores_dict: per-pair scores in [-1, +1].  Empty dict if:
                 - no file found
                 - file unreadable
                 - file older than SIM_MAX_AGE_DAYS
    age_days:    days since sim ran (None if no file found)
    filename:    name of file used  (None if no file found)
    """
    if pairs is None:
        pairs = PAIRS

    files = sorted(RESULTS_DIR.glob("signals_*.json")) if RESULTS_DIR.exists() else []
    if not files:
        return {}, None, None

    latest = files[-1]

    # Age check
    mtime = latest.stat().st_mtime
    age_days = (datetime.now().timestamp() - mtime) / 86400.0

    if age_days > SIM_MAX_AGE_DAYS:
        print(
            f"  [social] MiroFish sim too old ({age_days:.1f}d > {SIM_MAX_AGE_DAYS}d) "
            f"— not used: {latest.name}"
        )
        return {}, age_days, latest.name

    try:
        data = json.loads(latest.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  [warn] sim_score_reader: could not read {latest}: {e}")
        return {}, age_days, latest.name

    signals = data.get("signals", [])
    if not signals:
        return {}, age_days, latest.name

    scores: Dict[str, float] = {}
    for sig in signals:
        pair = sig.get("pair")
        if pair not in pairs:
            continue
        raw_score = sig.get("score", 0.0)   # [-2, +2] from forex_run.py
        scores[pair] = round(max(-1.0, min(1.0, raw_score / 2.0)), 4)

    print(
        f"  [social] MiroFish sim loaded: {latest.name}  "
        f"({len(scores)} pairs, {age_days:.1f}d old)"
    )
    return scores, age_days, latest.name
