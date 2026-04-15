"""
seed_builder.py
Assembles all fetched market data into:
  1. A rich seed_forex.md file — fed to MiroFish simulation as background knowledge
  2. A compact week_context string — injected into each interview prompt

Both serve the same purpose: give MiroFish agents the market context they need to
think like real forex traders. The seed is for the simulation setup; the week_context
is for the interview questions (refreshed weekly).
"""

import os
from datetime import datetime
from typing import Dict, Any, List

from .data_pipeline import (
    fetch_price_data,
    fetch_calendar,
    fetch_cot,
    fetch_news,
    fetch_sentiment,
    fetch_crossasset,
)


PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "_bmad-output", "forex")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_calendar_block(events: List[Dict[str, Any]]) -> str:
    if not events or (len(events) == 1 and "error" in events[0]):
        return "  No high-impact events found this week."
    lines = []
    for e in events:
        lines.append(
            f"  [{e.get('date','')} {e.get('time','')}] {e.get('currency','')} — "
            f"{e.get('event','')}  "
            f"(Forecast: {e.get('forecast','N/A')} | Previous: {e.get('previous','N/A')})"
        )
    return "\n".join(lines)


def _fmt_cot_block(cot: Dict[str, Any]) -> str:
    if "error" in cot:
        return f"  COT data unavailable: {cot['error']}"
    lines = []
    for currency, data in cot.items():
        if "error" in data:
            lines.append(f"  {currency}: data error")
            continue
        lines.append(
            f"  {currency}: net={data['net_noncommercial']:+,} | "
            f"wk_chg={data['net_change_wk']:+,} | "
            f"52w_pct={data['pct_52w']}% | bias={data['bias'].upper()}"
        )
    return "\n".join(lines)


def _fmt_crossasset_block(ca: Dict[str, Any]) -> str:
    lines = []
    for label in ("DXY", "GOLD", "SP500", "VIX", "US10Y", "OIL"):
        d = ca.get(label, {})
        price = d.get("price")
        chg   = d.get("change_pct_1d")
        trend = d.get("trend_5d", "?")
        if price is not None:
            lines.append(f"  {label:<6}: {price:>10}  ({chg:+.3f}%)  trend_5d={trend}")
    lines.append(f"\n  Risk Environment: {ca.get('risk_environment','unknown').upper()}")
    return "\n".join(lines)


def _fmt_pair_price_block(pd_data: Dict[str, Any]) -> str:
    lines = []
    for pair, d in pd_data.items():
        if d.get("error"):
            lines.append(f"  {pair}: [ERROR] {d['error']}")
            continue
        lines.append(
            f"  {pair}:  price={d['current_price']}  chg_1d={d['change_pct_1d']:+.3f}%  "
            f"trend={d['trend']}  RSI={d['rsi14']}"
        )
        lines.append(
            f"         EMA20={d['ema20']}  EMA50={d['ema50']}  EMA200={d['ema200']}"
        )
        lines.append(
            f"         weekly_open={d['weekly_open']}  "
            f"prev_wk_high={d['prev_week_high']}  prev_wk_low={d['prev_week_low']}"
        )
    return "\n".join(lines)


def _fmt_sentiment_block(sent: Dict[str, Any]) -> str:
    lines = []
    for pair, d in sent.items():
        lines.append(
            f"  {pair}: retail_long={d.get('pct_long',50)}%  "
            f"retail_short={d.get('pct_short',50)}%  "
            f"contrarian_signal={d.get('contrarian_bias','neutral').upper()}"
        )
    return "\n".join(lines)


def _fmt_news_block(news: Dict[str, Any]) -> str:
    lines = []
    for pair, headlines in news.items():
        if not headlines:
            continue
        lines.append(f"  {pair}:")
        for h in headlines[:5]:
            lines.append(f"    • [{h['published']}] {h['title']}  ({h['source']})")
    return "\n".join(lines) if lines else "  No significant headlines in past 48h."


# ─────────────────────────────────────────────────────────────────────────────
# Main builders
# ─────────────────────────────────────────────────────────────────────────────

def build_seed_and_context(
    pairs: List[str] = None,
    all_data: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Assemble rich seed markdown + compact week_context string.

    Args:
        pairs:    List of pairs to include. Defaults to PAIRS.
        all_data: Pre-fetched data dict (keys: price, calendar, cot, news, sentiment, crossasset).
                  If None, fetches fresh data. Pass pre-fetched data from run_weekly to avoid
                  double-fetching.

    Returns:
        {
            "seed_text": str,         # Full markdown for seed_forex.md
            "week_context": str,      # Compact string for interview prompt injection
            "seed_path": str,         # Path where seed was written
            "data": dict,             # All fetched data (for signal_engine)
        }
    """
    if pairs is None:
        pairs = PAIRS

    # Use provided data or fetch fresh
    if all_data is None:
        price_data   = fetch_price_data(pairs)
        calendar     = fetch_calendar()
        cot          = fetch_cot()
        news         = fetch_news(pairs)
        sentiment    = fetch_sentiment(pairs)
        crossasset   = fetch_crossasset()
    else:
        price_data   = all_data.get("price", {})
        calendar     = all_data.get("calendar", [])
        cot          = all_data.get("cot", {})
        news         = all_data.get("news", {})
        sentiment    = all_data.get("sentiment", {})
        crossasset   = all_data.get("crossasset", {})

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M UTC")
    week_num = datetime.now().isocalendar()[1]

    # ── Build full seed markdown ──────────────────────────────────────────────
    seed_lines = [
        f"# Forex Market Seed — Week {week_num} ({now_str})",
        "",
        "This document provides current market context for all trading agents.",
        "Use this information to form your views on forex pairs this week.",
        "",
        "---",
        "",
        "## 1. MACRO RISK ENVIRONMENT",
        "",
        _fmt_crossasset_block(crossasset),
        "",
        "---",
        "",
        "## 2. THIS WEEK'S HIGH-IMPACT ECONOMIC CALENDAR",
        "",
        _fmt_calendar_block(calendar),
        "",
        "---",
        "",
        "## 3. CURRENT PRICE ACTION & KEY LEVELS",
        "",
        _fmt_pair_price_block(price_data),
        "",
        "---",
        "",
        "## 4. COT — SPECULATIVE POSITIONING (Non-Commercial / Hedge Funds)",
        "",
        _fmt_cot_block(cot),
        "",
        "---",
        "",
        "## 5. RETAIL TRADER SENTIMENT (CONTRARIAN SIGNAL)",
        "",
        _fmt_sentiment_block(sentiment),
        "",
        "---",
        "",
        "## 6. RECENT HEADLINES (Last 48 Hours)",
        "",
        _fmt_news_block(news),
        "",
        "---",
        "",
        "## AGENT INSTRUCTIONS",
        "",
        "When asked about a forex pair this week:",
        "- Consider the macro risk environment (DXY, VIX, Gold, Equities)",
        "- Factor in the economic calendar events — particularly HIGH-IMPACT releases",
        "- Analyse current price relative to key levels (weekly open, prev H/L, EMAs)",
        "- Note COT positioning — institutional bias is a powerful directional signal",
        "- INVERT the retail sentiment signal — if retail is heavily long, consider bearish",
        "- Synthesise news narrative with technical structure",
        "- Express a directional view: BULLISH / BEARISH / NEUTRAL with a confidence level",
        "",
    ]

    seed_text = "\n".join(seed_lines)

    # ── Build compact week_context for interview prompt ───────────────────────
    ctx_lines = [
        f"=== WEEK {week_num} MARKET CONTEXT ({now_str}) ===",
        "",
        f"RISK ENV: {crossasset.get('risk_environment','?').upper()}  |  "
        f"DXY={crossasset.get('DXY',{}).get('price','?')} ({crossasset.get('DXY',{}).get('trend_5d','?')})  |  "
        f"VIX={crossasset.get('VIX',{}).get('price','?')}  |  "
        f"GOLD={crossasset.get('GOLD',{}).get('price','?')} ({crossasset.get('GOLD',{}).get('trend_5d','?')})  |  "
        f"S&P500={crossasset.get('SP500',{}).get('price','?')} ({crossasset.get('SP500',{}).get('trend_5d','?')})  |  "
        f"US10Y={crossasset.get('US10Y',{}).get('price','?')}%",
        "",
        "HIGH-IMPACT EVENTS THIS WEEK:",
    ]

    # Top 6 events
    hi_events = [e for e in calendar if "error" not in e][:6]
    if hi_events:
        for e in hi_events:
            ctx_lines.append(
                f"  [{e.get('date','')} {e.get('time','')}] {e.get('currency','')} {e.get('event','')} "
                f"(prev={e.get('previous','?')}, fcst={e.get('forecast','?')})"
            )
    else:
        ctx_lines.append("  No major events this week.")

    ctx_lines.append("")
    ctx_lines.append("PAIR SNAPSHOTS:")
    for pair in pairs:
        d = price_data.get(pair, {})
        if d.get("error"):
            continue
        cot_base = pair[:3]
        cot_d    = cot.get(cot_base, {}) if not isinstance(cot.get(cot_base), dict) or "error" not in cot.get(cot_base, {}) else {}
        sent_d   = sentiment.get(pair, {})
        ctx_lines.append(
            f"  {pair}: price={d.get('current_price','?')}  trend={d.get('trend','?')}  RSI={d.get('rsi14','?')}  "
            f"wk_open={d.get('weekly_open','?')}  pw_H={d.get('prev_week_high','?')} pw_L={d.get('prev_week_low','?')}  "
            f"cot={cot_d.get('bias','?')} ({cot_d.get('pct_52w','?')}%)  "
            f"retail_long={sent_d.get('pct_long',50)}%"
        )

    week_context = "\n".join(ctx_lines)

    # ── Write seed file ───────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seed_path = os.path.join(OUTPUT_DIR, "seed_forex.md")
    with open(seed_path, "w", encoding="utf-8") as f:
        f.write(seed_text)

    return {
        "seed_text": seed_text,
        "week_context": week_context,
        "seed_path": seed_path,
        "data": {
            "price": price_data,
            "calendar": calendar,
            "cot": cot,
            "news": news,
            "sentiment": sentiment,
            "crossasset": crossasset,
        },
    }
