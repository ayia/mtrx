"""
compute_live_signals.py
------------------------
Live instantaneous signal generator — RIGHT NOW, not weekly.
- Fetches 1h intraday prices (EMA20/50/200 on 1h, RSI14 on 1h)
- Fetches live COT, cross-asset, retail sentiment, economic calendar
- Fetches real news (RSS last 48h) and scores with DeepSeek LLM
- Loads MiroFish weekly swarm bias from latest simulation (if ≤7 days old)
- Computes 7 quant dimensions via signal_engine.py
- Blends: quant 80% + MiroFish 12% + news 8%  (with sim)
          quant 85% + news 15%                 (no recent sim)
- Generates TP/SL trade ideas from live intraday S/R levels
- Saves JSON report to _bmad-output/forex/

No hardcoded prices or scores. Everything live. Intraday timeframe.
"""

import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Path setup ──────────────────────────────────────────────────────────────
FOREX_DIR = Path(__file__).parent
sys.path.insert(0, str(FOREX_DIR.parent))   # MiroFish/ on path

from forex.data_pipeline import (
    fetch_price_data,
    fetch_cot,
    fetch_cb_rates,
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
    QUANT_BLEND_WEIGHT_SIM,
    SIM_BLEND_WEIGHT,
    NEWS_BLEND_WEIGHT_SIM,
    _clamp,
)
from forex.sim_score_reader import load_social_scores_with_meta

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
        "price":          lambda: fetch_price_data(pairs),
        "cot":            lambda: fetch_cot(),
        "cb_rates":       lambda: fetch_cb_rates(),
        "crossasset":     lambda: fetch_crossasset(),
        "sentiment":      lambda: fetch_sentiment(pairs),
        "calendar":       lambda: fetch_calendar(high_impact_only=True),
        "news_sentiment": lambda: fetch_news_sentiment(pairs),
    }
    results = {}
    with ThreadPoolExecutor(max_workers=7) as ex:
        futures = {ex.submit(fn): name for name, fn in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
                if name != "news_sentiment":
                    print(f"  [ok] {name}")
            except Exception as e:
                print(f"  [err] {name}: {e}")
                results[name] = {}
    return results


# ─────────────────────────────────────────────────────────────────────────────
# TP / SL from live intraday levels
# ─────────────────────────────────────────────────────────────────────────────

def build_tp_sl(pair: str, price_d: dict, direction: str) -> dict:
    """
    Generate intraday TP/SL from live technical levels.
    Uses prev-day high/low as natural intraday S/R.
    ATR proxy: 0.4% (intraday scale) for majors, 0.6% for JPY.
    Risk-reward: minimum 2:1.
    """
    if direction not in ("bullish", "bearish"):
        return {}

    price = price_d.get("current_price")
    if not price:
        return {}

    pd_high = price_d.get("prev_day_high") or price_d.get("prev_week_high")
    pd_low  = price_d.get("prev_day_low")  or price_d.get("prev_week_low")
    ema50   = price_d.get("ema50")
    ema200  = price_d.get("ema200")

    atr_pct = 0.006 if "JPY" in pair else 0.004  # intraday scale

    if direction == "bullish":
        sl_candidates = [c for c in [pd_low, ema50] if c and c < price]
        sl = min(sl_candidates) if sl_candidates else price * (1 - atr_pct)
        risk = price - sl
        tp_min = price + risk * 2.0
        tp_candidates = [c for c in [pd_high, ema200] if c and c > price + risk]
        tp = max([tp_min] + list(tp_candidates))
    else:
        sl_candidates = [c for c in [pd_high, ema50] if c and c > price]
        sl = max(sl_candidates) if sl_candidates else price * (1 + atr_pct)
        risk = sl - price
        tp_max = price - risk * 2.0
        tp_candidates = [c for c in [pd_low, ema200] if c and c < price - risk]
        tp = min([tp_max] + list(tp_candidates))

    risk_pts = abs(sl - price)
    rr = abs(tp - price) / risk_pts if risk_pts > 0 else 0

    decimals = 3 if "JPY" in pair else 5
    return {
        "entry":    round(price, decimals),
        "sl":       round(sl,    decimals),
        "tp":       round(tp,    decimals),
        "risk_pct": round(abs(sl - price) / price * 100, 3),
        "rr":       round(rr, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  FOREX LIVE SIGNAL COMPUTE  [INTRADAY - 1H]")
    print(f"  {now.strftime('%Y-%m-%d %H:%M UTC')}")
    print("=" * 60)
    print()
    print("Fetching live market data...")

    all_data = fetch_all(PAIRS)

    price_data     = all_data.get("price",           {})
    cot            = all_data.get("cot",             {})
    cb_rates       = all_data.get("cb_rates",        {})
    crossasset     = all_data.get("crossasset",      {})
    sentiment      = all_data.get("sentiment",       {})
    calendar       = all_data.get("calendar",        [])
    news_sentiment = all_data.get("news_sentiment",  {})

    # ── Quant scores ──────────────────────────────────────────────────────────
    # ── MiroFish swarm bias (weekly sim) ──────────────────────────────────────
    print("\nLoading MiroFish simulation bias...")
    sim_scores, sim_age_days, sim_filename = load_social_scores_with_meta(PAIRS)
    if not sim_scores:
        sim_age_days   = None
        sim_filename   = None
        print("  [social] No recent MiroFish sim — using quant+news blend only")

    print("\nComputing quant scores (1h intraday)...")
    quant_scores = {}
    for pair in PAIRS:
        ps = compute_quant_score(pair, price_data, calendar, cot, sentiment, crossasset, cb_rates)
        quant_scores[pair] = ps
        pd_pair = price_data.get(pair, {})
        price   = pd_pair.get("current_price", "N/A")
        chg_1h  = pd_pair.get("change_pct_1h", 0.0)
        rsi     = pd_pair.get("rsi14", 0.0)
        sim_tag = f"  sim={sim_scores[pair]:+.3f}" if pair in sim_scores else ""
        print(f"  {pair}: price={price}  1h={chg_1h:+.3f}%  rsi={rsi:.1f}  "
              f"quant={ps.quant_score:+.3f}  (tech={ps.technical:+.2f} mom={ps.momentum:+.2f}){sim_tag}")

    # ── Blend ─────────────────────────────────────────────────────────────────
    if sim_scores:
        print(f"\nBlending quant + MiroFish swarm bias + news sentiment...")
    else:
        print("\nBlending quant + news sentiment (no MiroFish sim)...")
    blended = blend_signals(news_sentiment, quant_scores, sim_scores=sim_scores or None)

    # ── Report ────────────────────────────────────────────────────────────────
    print_final_blended_report(blended, price_data)

    # ── Trade ideas ───────────────────────────────────────────────────────────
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
            # MiroFish sim alignment note
            sim_alignment = None
            if ps.sim_score != 0.0:
                if ps.sim_score * ps.final_score > 0:
                    sim_alignment = "aligned"
                else:
                    sim_alignment = "divergent"
            trade_ideas.append({
                "pair":          pair,
                "trade":         f"{side} {base}/{quote}",
                "direction":     ps.direction,
                "strength":      ps.strength,
                "final_score":   round(ps.final_score, 4),
                "quant_score":   round(ps.quant_score, 4),
                "sim_score":     round(ps.sim_score,   4),
                "news_score":    round(ps.news_score,  4),
                "sim_alignment": sim_alignment,
                "confidence":    ps.confidence,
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

    # ── Print trade ideas ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TOP TRADE IDEAS (live intraday)")
    print("=" * 60)
    if not trade_ideas:
        print("  No moderate/strong signals right now.")
    for i, t in enumerate(trade_ideas[:3], 1):
        sim_tag = ""
        if t["sim_score"] != 0.0:
            sim_tag = f"  MiroFish={t['sim_score']:+.3f}({t['sim_alignment']})"
        print(f"\n{i}. {t['trade']}  |  score={t['final_score']:+.3f}  "
              f"strength={t['strength']}  confidence={t['confidence']:.1f}%{sim_tag}")
        print(f"   Entry: {t['entry']}  |  TP: {t['tp']}  |  SL: {t['sl']}")
        print(f"   Risk: {t['risk_pct']:.3f}%  |  R:R = 1:{t['rr']}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    blend_used = (
        {"quant": QUANT_BLEND_WEIGHT_SIM, "sim": SIM_BLEND_WEIGHT, "news": NEWS_BLEND_WEIGHT_SIM}
        if sim_scores else
        {"quant": QUANT_BLEND_WEIGHT, "sim": 0.0, "news": NEWS_BLEND_WEIGHT}
    )

    report = {
        "report_id":    f"mirofish_forex_live_{ts}",
        "generated_at": now.isoformat(),
        "timeframe":    "1h intraday",
        "methodology": {
            "blend_weights":  blend_used,
            "price_tf":       "1h candles (5-day window)",
            "quant_engine":   "signal_engine.compute_quant_score (7 dimensions)",
            "quant_weights":  "technical=30% momentum=20% cot=10% carry=10% macro=10% crossasset=10% retail=10%",
            "mirofish_sim":   sim_filename or "not available",
            "sim_age_days":   round(sim_age_days, 2) if sim_age_days is not None else None,
            "news_source":    "RSS feeds (FXStreet/ForexLive/DailyFX) + DeepSeek sentiment",
            "price_source":   "yfinance (live 1h)",
            "cot_source":     "cot_fetcher (CFTC weekly)",
            "cb_rates_src":   "cb_rates_fetcher (global-rates.com / Wikipedia / emergency fallback)",
            "cross_asset":    "crossasset_fetcher (yfinance)",
            "sentiment_src":  "sentiment_fetcher (Myfxbook / DailyFX / COT non-reportable fallback)",
        },
        "market_context": {
            "dxy":              crossasset.get("DXY",   {}).get("price"),
            "dxy_trend_5d":     crossasset.get("DXY",   {}).get("trend_5d"),
            "vix":              crossasset.get("VIX",   {}).get("price"),
            "gold":             crossasset.get("GOLD",  {}).get("price"),
            "sp500":            crossasset.get("SP500", {}).get("price"),
            "us10y":            crossasset.get("US10Y", {}).get("price"),
            "risk_environment": crossasset.get("risk_environment"),
            "cb_rates":         cb_rates,
            "mirofish_bias":    sim_scores if sim_scores else None,
        },
        "signals": {
            pair: {
                "current_price":  price_data.get(pair, {}).get("current_price"),
                "change_pct_1h":  price_data.get(pair, {}).get("change_pct_1h"),
                "change_pct_1d":  price_data.get(pair, {}).get("change_pct_1d"),
                "trend":          price_data.get(pair, {}).get("trend"),
                "rsi14":          price_data.get(pair, {}).get("rsi14"),
                "ema20":          price_data.get(pair, {}).get("ema20"),
                "ema50":          price_data.get(pair, {}).get("ema50"),
                "ema200":         price_data.get(pair, {}).get("ema200"),
                "prev_day_high":  price_data.get(pair, {}).get("prev_day_high"),
                "prev_day_low":   price_data.get(pair, {}).get("prev_day_low"),
                "final_score":    round(ps.final_score,  4),
                "quant_score":    round(ps.quant_score,  4),
                "sim_score":      round(ps.sim_score,    4),
                "news_score":     round(ps.news_score,   4),
                "direction":      ps.direction,
                "strength":       ps.strength,
                "confidence":     ps.confidence,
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

    out_path = OUTPUT_DIR / f"live_signals_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Report saved: {out_path}")
    return str(out_path)


if __name__ == "__main__":
    main()
