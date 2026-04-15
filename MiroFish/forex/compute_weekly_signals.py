"""
compute_weekly_signals.py
--------------------------
Standalone live-data weekly signal generator.
- Fetches live prices, COT, cross-asset, sentiment, calendar from data_pipeline/
- Fetches real news (RSS) and scores sentiment with Claude LLM
- Computes 7 quant dimensions via signal_engine.py
- Blends quant (85%) + live news sentiment (15%)
- Generates TP/SL trade ideas from live technical levels
- Saves JSON report to _bmad-output/forex/

No hardcoded prices or scores. Everything live.
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Path setup ──────────────────────────────────────────────────────────────
FOREX_DIR = Path(__file__).parent
sys.path.insert(0, str(FOREX_DIR.parent))   # MiroFish/ on path

from forex.data_pipeline import (
    fetch_price_data,
    fetch_cot,
    fetch_crossasset,
    fetch_sentiment,
    fetch_calendar,
    fetch_news_sentiment,
)
from forex.signal_engine import (
    compute_quant_score,
    blend_signals,
    print_final_blended_report,
    PairScores,
    QUANT_BLEND_WEIGHT,
    NEWS_BLEND_WEIGHT,
    _clamp,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"]

OUTPUT_DIR = Path(__file__).parent.parent.parent / "_bmad-output" / "forex"


# ─────────────────────────────────────────────────────────────────────────────
# Live data fetch
# ─────────────────────────────────────────────────────────────────────────────

def fetch_all(pairs: list) -> dict:
    """Fetch all market data in parallel."""
    tasks = {
        "price":         lambda: fetch_price_data(pairs),
        "cot":           lambda: fetch_cot(),
        "crossasset":    lambda: fetch_crossasset(),
        "sentiment":     lambda: fetch_sentiment(pairs),
        "calendar":      lambda: fetch_calendar(high_impact_only=True),
        "news_sentiment": lambda: fetch_news_sentiment(pairs),
    }
    results = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(fn): name for name, fn in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
                if name != "news_sentiment":   # news already prints per-pair detail
                    print(f"  [ok] {name}")
            except Exception as e:
                print(f"  [err] {name}: {e}")
                results[name] = {}
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TP / SL generation from live technical levels
# ─────────────────────────────────────────────────────────────────────────────

def _pip_size(pair: str) -> float:
    """Returns the pip size for a pair (for RR display)."""
    return 0.01 if "JPY" in pair else 0.0001


def build_tp_sl(pair: str, price_d: dict, direction: str) -> dict:
    """
    Generate TP/SL from live technical levels.

    Uses prev-week high/low as natural S/R. Falls back to ATR% if levels unavailable.
    ATR proxy: 0.8% of price for majors, 1.0% for JPY pairs.
    Risk-reward: minimum 2:1.
    """
    if direction not in ("bullish", "bearish"):
        return {}

    price = price_d.get("current_price")
    if not price:
        return {}

    pw_high = price_d.get("prev_week_high")
    pw_low  = price_d.get("prev_week_low")
    ema50   = price_d.get("ema50")
    ema200  = price_d.get("ema200")

    atr_pct = 0.010 if "JPY" in pair else 0.008  # 1% / 0.8% of spot

    if direction == "bullish":
        # SL: below prev week low or EMA50 (whichever is closer but valid)
        sl_candidates = [c for c in [pw_low, ema50] if c and c < price]
        sl = min(sl_candidates) if sl_candidates else price * (1 - atr_pct)

        # TP: above prev week high, or price + 2× risk
        risk = price - sl
        tp_min = price + risk * 2.0  # minimum 2:1 RR
        tp_candidates = [c for c in [pw_high, ema200] if c and c > price + risk]
        tp = max([tp_min] + [c for c in tp_candidates])

    else:  # bearish
        # SL: above prev week high or EMA50
        sl_candidates = [c for c in [pw_high, ema50] if c and c > price]
        sl = max(sl_candidates) if sl_candidates else price * (1 + atr_pct)

        # TP: below prev week low, or price - 2× risk
        risk = sl - price
        tp_max = price - risk * 2.0  # minimum 2:1 RR
        tp_candidates = [c for c in [pw_low, ema200] if c and c < price - risk]
        tp = min([tp_max] + [c for c in tp_candidates])

    risk_pts = abs(sl - price)
    rr = abs(tp - price) / risk_pts if risk_pts > 0 else 0

    # Round cleanly
    decimals = 3 if "JPY" in pair else 5
    return {
        "entry":  round(price, decimals),
        "sl":     round(sl,    decimals),
        "tp":     round(tp,    decimals),
        "risk_pct": round(abs(sl - price) / price * 100, 3),
        "rr":     round(rr, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  FOREX LIVE SIGNAL COMPUTE")
    print(f"  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 60)
    print()
    print("Fetching live market data...")

    # ── Step 1: Fetch all live data (prices, COT, cross-asset, calendar, news) ──
    all_data = fetch_all(PAIRS)

    price_data    = all_data.get("price",          {})
    cot           = all_data.get("cot",            {})
    crossasset    = all_data.get("crossasset",     {})
    sentiment     = all_data.get("sentiment",      {})
    calendar      = all_data.get("calendar",       [])
    news_sentiment = all_data.get("news_sentiment", {})

    # ── Step 2: Compute quant scores for each pair ────────────────────────────
    print("\nComputing quant scores...")
    quant_scores = {}
    for pair in PAIRS:
        ps = compute_quant_score(pair, price_data, calendar, cot, sentiment, crossasset)
        quant_scores[pair] = ps
        price = price_data.get(pair, {}).get("current_price", "N/A")
        print(f"  {pair}: price={price}  quant={ps.quant_score:+.3f} "
              f"(tech={ps.technical:+.2f} cot={ps.cot:+.2f} carry={ps.carry:+.2f})")

    # ── Step 3: Blend with live news sentiment ────────────────────────────────
    print("\nBlending quant + news sentiment...")
    blended = blend_signals(news_sentiment, quant_scores)

    # ── Step 4: Print formatted report ───────────────────────────────────────
    print_final_blended_report(blended, price_data)

    # ── Step 5: Generate TP/SL trade ideas ───────────────────────────────────
    sorted_pairs = sorted(blended.items(), key=lambda x: abs(x[1].final_score), reverse=True)

    trade_ideas = []
    for pair, ps in sorted_pairs:
        if ps.strength in ("strong", "moderate") and abs(ps.final_score) > 0.20:
            pd = price_data.get(pair, {})
            levels = build_tp_sl(pair, pd, ps.direction)
            if not levels:
                continue

            base  = pair[:3]
            quote = pair[3:]
            side  = "LONG" if ps.direction == "bullish" else "SHORT"
            trade_ideas.append({
                "pair":       pair,
                "trade":      f"{side} {base}/{quote}",
                "direction":  ps.direction,
                "strength":   ps.strength,
                "final_score": round(ps.final_score, 4),
                "quant_score": round(ps.quant_score, 4),
                "news_score":   round(ps.news_score, 4),
                "confidence": ps.confidence,
                **levels,
                "dimensions": {
                    "technical":  round(ps.technical,  3),
                    "momentum":   round(ps.momentum,   3),
                    "cot":        round(ps.cot,        3),
                    "carry":      round(ps.carry,      3),
                    "macro_surp": round(ps.macro_surp, 3),
                    "crossasset": round(ps.crossasset, 3),
                    "retail_inv": round(ps.retail_inv, 3),
                },
            })

    # ── Step 6: Print trade ideas ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TOP TRADE IDEAS (live prices)")
    print("=" * 60)
    for i, t in enumerate(trade_ideas[:3], 1):
        print(f"\n{i}. {t['trade']}  |  score={t['final_score']:+.3f}  "
              f"strength={t['strength']}  confidence={t['confidence']:.1f}%")
        print(f"   Entry: {t['entry']}  |  TP: {t['tp']}  |  SL: {t['sl']}")
        print(f"   Risk: {t['risk_pct']:.3f}%  |  R:R = 1:{t['rr']}")

    # ── Step 7: Save JSON report ──────────────────────────────────────────────
    now = datetime.utcnow()
    report = {
        "report_id":   f"mirofish_forex_live_{ts}",
        "generated_at": now.isoformat() + "Z",
        "week":        f"Week {now.isocalendar()[1]} - {now.strftime('%d %b %Y')}",
        "methodology": {
            "quant_weight":   QUANT_BLEND_WEIGHT,
            "news_weight":    NEWS_BLEND_WEIGHT,
            "quant_engine":   "signal_engine.compute_quant_score (7 dimensions)",
            "news_source":    "RSS feeds (FXStreet/ForexLive/DailyFX) + Claude Haiku sentiment",
            "price_source":   "yfinance (live)",
            "cot_source":     "cot_fetcher (CFTC)",
            "cross_asset":    "crossasset_fetcher (yfinance)",
        },
        "market_context": {
            "dxy":             crossasset.get("DXY", {}).get("price"),
            "dxy_trend_5d":    crossasset.get("DXY", {}).get("trend_5d"),
            "vix":             crossasset.get("VIX", {}).get("price"),
            "gold":            crossasset.get("GOLD", {}).get("price"),
            "sp500":           crossasset.get("SP500", {}).get("price"),
            "us10y":           crossasset.get("US10Y", {}).get("price"),
            "risk_environment": crossasset.get("risk_environment"),
        },
        "signals": {
            pair: {
                "current_price": price_data.get(pair, {}).get("current_price"),
                "trend":         price_data.get(pair, {}).get("trend"),
                "rsi14":         price_data.get(pair, {}).get("rsi14"),
                "ema20":         price_data.get(pair, {}).get("ema20"),
                "ema50":         price_data.get(pair, {}).get("ema50"),
                "ema200":        price_data.get(pair, {}).get("ema200"),
                "final_score":   round(ps.final_score,  4),
                "quant_score":   round(ps.quant_score,  4),
                "news_score":    round(ps.news_score, 4),
                "direction":     ps.direction,
                "strength":      ps.strength,
                "confidence":    ps.confidence,
                "dimensions": {
                    "technical":  round(ps.technical,  3),
                    "momentum":   round(ps.momentum,   3),
                    "cot":        round(ps.cot,        3),
                    "carry":      round(ps.carry,      3),
                    "macro_surp": round(ps.macro_surp, 3),
                    "crossasset": round(ps.crossasset, 3),
                    "retail_inv": round(ps.retail_inv, 3),
                },
            }
            for pair, ps in blended.items()
        },
        "trade_ideas": trade_ideas[:3],
    }

    out_path = OUTPUT_DIR / f"weekly_signals_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Report saved: {out_path}")

    return str(out_path)


if __name__ == "__main__":
    main()
