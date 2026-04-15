"""
signal_engine.py
Computes 7 quantitative signal dimensions and blends them with MiroFish social scores.

7 Quant Dimensions (scalping-tuned weights):
  1. Technical Trend       30%  — EMA alignment + price above/below key EMAs (1h)
  2. Price Momentum        20%  — RSI14 + 1h and 1d price change
  3. COT Positioning       10%  — Net speculative positioning (CFTC, weekly — direction filter only)
  4. Carry / Rate Diff     10%  — Live central bank rate differentials (cb_rates_fetcher)
  5. Macro Surprise        10%  — actual-forecast surprise (released) or forecast-previous (upcoming)
  6. Cross-Asset Correl    10%  — DXY / risk-env alignment with pair direction
  7. Retail Sentiment Inv  10%  — Contrarian signal from retail positioning

Blend formula (when MiroFish weekly sim is available, ≤7 days old):
  final_score = quant_score * 0.80 + sim_score * 0.12 + news_score * 0.08

Blend formula (fallback — no recent sim):
  final_score = quant_score * 0.85 + news_score * 0.15

All scores normalised to [-1.0, +1.0] where:
  +1.0 = strong bullish  (buy base currency)
  -1.0 = strong bearish  (sell base currency)
   0.0 = neutral
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class PairScores:
    pair: str
    # Individual dimension scores [-1, +1]
    technical:   float = 0.0
    momentum:    float = 0.0
    cot:         float = 0.0
    carry:       float = 0.0
    macro_surp:  float = 0.0
    crossasset:  float = 0.0
    retail_inv:  float = 0.0
    # Aggregates
    quant_score: float = 0.0
    news_score:  float = 0.0
    sim_score:   float = 0.0   # MiroFish weekly swarm bias [-1, +1]; 0 = not available
    final_score: float = 0.0
    # Signal
    direction: str = "neutral"    # bullish / bearish / neutral
    strength: str = "weak"        # strong / moderate / weak
    confidence: float = 0.0       # 0-100
    # Data quality
    degraded_dims: list = None    # list of dimension names with missing data


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def _normalize_rsi(rsi: float) -> float:
    """RSI to [-1, +1]: >70 → -0.8 (overbought/bearish), <30 → +0.8 (oversold/bullish)"""
    if rsi >= 70:
        return _clamp(-((rsi - 70) / 30) * 1.0)
    if rsi <= 30:
        return _clamp(((30 - rsi) / 30) * 1.0)
    # 30-70: linear scale centred at 50
    return _clamp((50 - rsi) / 20 * 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 1: Technical Trend
# ─────────────────────────────────────────────────────────────────────────────
def score_technical(price_d: Dict[str, Any]) -> float:
    """
    EMA alignment + psychological level proximity penalty.
    A bearish signal near a round-number support gets penalised
    (price tends to bounce). Same for bullish near round-number resistance.
    """
    trend = price_d.get("trend", "neutral")
    trend_map = {
        "strongly_bullish": 1.0,
        "bullish":          0.6,
        "neutral":          0.0,
        "bearish":         -0.6,
        "strongly_bearish":-1.0,
    }
    base_score = trend_map.get(trend, 0.0)

    # Psychological level penalty: if TP path crosses a round number
    # within 15 pips, reduce conviction (reversals are common there)
    psych_levels = price_d.get("psych_levels", [])
    psych_penalty = 0.0
    for lvl in psych_levels:
        dist = lvl.get("distance_pips", 999)
        if dist <= 15:
            # Close to a round number: if bearish and level is support below,
            # price may bounce; if bullish and level is resistance above, may reject
            if base_score < 0 and lvl["type"] == "support":
                psych_penalty += 0.15  # reduce bearish conviction
            elif base_score > 0 and lvl["type"] == "resistance":
                psych_penalty -= 0.15  # reduce bullish conviction
            break  # only apply once for closest level

    return _clamp(base_score + psych_penalty)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 2: Price Momentum
# ─────────────────────────────────────────────────────────────────────────────
def score_momentum(price_d: Dict[str, Any]) -> float:
    """
    Combines RSI14 (1h) with 1h and 24h price change direction.
    Also factors in RSI DIRECTION: rising RSI contradicting a bearish
    signal (or falling RSI contradicting bullish) penalises the score.
    """
    rsi = price_d.get("rsi14", 50.0)
    rsi_dir = price_d.get("rsi_direction", "flat")
    chg_1h = price_d.get("change_pct_1h", 0.0) or 0.0
    chg_1d = price_d.get("change_pct_1d", 0.0) or 0.0

    rsi_score = _normalize_rsi(rsi)

    # RSI direction adjustment:
    # If RSI says bearish (score < 0) but RSI is rising -> momentum is turning,
    # reduce the bearish conviction. Vice versa for bullish.
    rsi_dir_adj = 0.0
    if rsi_dir == "rising":
        rsi_dir_adj = +0.25  # momentum shifting bullish
    elif rsi_dir == "falling":
        rsi_dir_adj = -0.25  # momentum shifting bearish

    # 1h change: +/-0.5% = full +/-0.5 contribution (intraday scale)
    chg_1h_score = _clamp(chg_1h / 0.5 * 0.5)
    # 24h change: +/-1.5% = full +/-0.3 contribution
    chg_1d_score = _clamp(chg_1d / 1.5 * 0.3)

    return _clamp(rsi_score * 0.4 + rsi_dir_adj * 0.2 + chg_1h_score * 0.25 + chg_1d_score * 0.15)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 3: COT Positioning
# ─────────────────────────────────────────────────────────────────────────────
def score_cot(pair: str, cot: Dict[str, Any]) -> float:
    """
    Net speculative positioning → [-1, +1].
    Uses net_normalized = net_noncommercial / 300k from cot_fetcher.
    For USD pairs where USD is base (USDJPY, USDCHF, USDCAD):
      we invert — strong quote COT long bias = bearish for the pair.
    """
    base = pair[:3].upper()
    quote = pair[3:].upper()

    # USD is quote (e.g. EURUSD) → use base currency COT directly
    if quote == "USD" or base not in ("USD",):
        data = cot.get(base, {})
        if "error" in data or not data:
            return 0.0
        return _clamp(data.get("net_normalized", 0.0))

    # USD is base (e.g. USDJPY) → invert quote currency COT
    data = cot.get(quote, {})
    if "error" in data or not data:
        return 0.0
    return -_clamp(data.get("net_normalized", 0.0))


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 4: Carry / Interest Rate Differential
# ─────────────────────────────────────────────────────────────────────────────
def score_carry(pair: str, cb_rates: Dict[str, float]) -> float:
    """
    Rate differential between base and quote currencies.
    Higher base rate → carry trade buy base → bullish.
    Normalised: ±5% spread → ±1.0

    Args:
        cb_rates: Live central bank rates dict {"USD": 4.25, "EUR": 2.40, ...}
    """
    base  = pair[:3].upper()
    quote = pair[3:].upper()

    rate_base  = cb_rates.get(base, 2.0)
    rate_quote = cb_rates.get(quote, 2.0)
    diff = rate_base - rate_quote

    # ±5% or more → max score
    return _clamp(diff / 5.0)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 5: Macro Surprise (calendar proxy)
# ─────────────────────────────────────────────────────────────────────────────
def score_macro_surprise(pair: str, calendar: List[Dict[str, Any]]) -> float:
    """
    Uses economic calendar to estimate surprise direction.
    If forecast > previous for base currency → positive surprise → bullish.
    Simple heuristic: compares forecast vs previous for relevant events.
    """
    base  = pair[:3].upper()
    quote = pair[3:].upper()

    def _parse_val(s: str) -> float:
        """Parse economic figure strings like '180K', '2.5%', '-3.1'."""
        s = str(s).strip()
        if not s:
            return float("nan")
        s = s.replace("K", "e3").replace("M", "e6").replace("B", "e9").replace("%", "").replace(",", "")
        try:
            return float(s)
        except ValueError:
            return float("nan")

    def _surprise_for_ccy(ccy: str) -> float:
        events = [e for e in calendar if e.get("currency") == ccy and "error" not in e]
        if not events:
            return 0.0
        scores = []
        for e in events:
            try:
                actual   = _parse_val(e.get("actual",   ""))
                forecast = _parse_val(e.get("forecast", ""))
                previous = _parse_val(e.get("previous", ""))

                if actual == actual and forecast == forecast:
                    # Event already released: actual vs forecast is the real surprise
                    diff = (actual - forecast) / (abs(forecast) + 1e-9)
                elif forecast == forecast and previous == previous:
                    # Future event: forward-looking expectation vs prior print
                    # Positive = market expects improvement (mild bullish lean)
                    diff = (forecast - previous) / (abs(previous) + 1e-9) * 0.5
                else:
                    continue

                scores.append(_clamp(diff * 2))
            except (ValueError, ZeroDivisionError):
                continue
        return sum(scores) / len(scores) if scores else 0.0

    base_surp  = _surprise_for_ccy(base)
    quote_surp = _surprise_for_ccy(quote)

    # Base positive surprise → bullish for pair; quote positive → bearish for pair
    return _clamp(base_surp - quote_surp)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 6: Cross-Asset Correlation
# ─────────────────────────────────────────────────────────────────────────────
def score_crossasset(pair: str, crossasset: Dict[str, Any]) -> float:
    """
    Align pair direction with macro cross-asset signals.

    Known correlations:
    - Risk-on   → AUD↑ NZD↑ CAD↑ JPY↓ CHF↓ GBP↑ EUR↑
    - Risk-off  → JPY↑ CHF↑ AUD↓ NZD↓ USD↑
    - DXY rise  → all USD pairs bearish (quote USD up = pair price up for non-USD base)
    """
    risk_env = crossasset.get("risk_environment", "neutral")
    dxy_trend = crossasset.get("DXY", {}).get("trend_5d", "neutral")

    base  = pair[:3].upper()
    quote = pair[3:].upper()

    risk_on_beneficiaries  = {"AUD", "NZD", "CAD", "GBP", "EUR"}
    risk_off_beneficiaries = {"JPY", "CHF", "USD"}

    score = 0.0

    # Risk environment effect on base
    if risk_env == "risk_on":
        if base in risk_on_beneficiaries:
            score += 0.5
        if base in risk_off_beneficiaries:
            score -= 0.5
    elif risk_env == "risk_off":
        if base in risk_off_beneficiaries:
            score += 0.5
        if base in risk_on_beneficiaries:
            score -= 0.5

    # Risk environment effect on quote (inverted)
    if risk_env == "risk_on":
        if quote in risk_on_beneficiaries:
            score -= 0.3
        if quote in risk_off_beneficiaries:
            score += 0.3
    elif risk_env == "risk_off":
        if quote in risk_off_beneficiaries:
            score -= 0.3
        if quote in risk_on_beneficiaries:
            score += 0.3

    # DXY trend
    if dxy_trend == "rising":
        if quote == "USD":
            score -= 0.2   # DXY up → USD stronger → pair price (e.g. EURUSD) falls
        if base == "USD":
            score += 0.2   # DXY up → USDJPY rises
    elif dxy_trend == "falling":
        if quote == "USD":
            score += 0.2
        if base == "USD":
            score -= 0.2

    return _clamp(score)


# ─────────────────────────────────────────────────────────────────────────────
# Dimension 7: Retail Sentiment (Contrarian / Inverted)
# ─────────────────────────────────────────────────────────────────────────────
def score_retail_contrarian(pair: str, sentiment: Dict[str, Any], cot: Dict[str, Any] = None) -> float:
    """
    Retail positioning → contrarian signal.
    If 70%+ retail are long → bearish (-1.0 direction).
    If 30%- retail are long → bullish (+1.0 direction).
    Uses sentiment (Myfxbook) when available, falls back to COT non-reportable data.
    """
    d = sentiment.get(pair, {})
    pct_long = d.get("pct_long", 50.0)

    # If sentiment is fallback (50/50), use COT retail positioning instead
    if pct_long == 50.0 and cot:
        base  = pair[:3].upper()
        quote = pair[3:].upper()
        # For USD-quote pairs use base ccy retail; for USD-base pairs use quote ccy
        ccy = base if quote == "USD" or base not in ("USD",) else quote
        cot_d = cot.get(ccy, {})
        pct_long = cot_d.get("retail_pct_long", 50.0)

    # Transform: heavy retail long → negative score (we fade them)
    # 50% → 0.0, 80% long → -0.6, 20% long → +0.6
    return _clamp(-(pct_long - 50) / 50 * 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate quant score
# ─────────────────────────────────────────────────────────────────────────────
QUANT_WEIGHTS = {
    "technical":  0.30,    # Most intraday-responsive — EMA alignment on 1h candles
    "momentum":   0.20,    # RSI + price change — real-time intraday signal
    "cot":        0.10,    # Weekly CFTC data — structural direction filter only
    "carry":      0.10,
    "macro_surp": 0.10,
    "crossasset": 0.10,
    "retail_inv": 0.10,
}

assert abs(sum(QUANT_WEIGHTS.values()) - 1.0) < 1e-9, "Quant weights must sum to 1.0"


def compute_quant_score(
    pair: str,
    price_data: Dict[str, Any],
    calendar: List[Dict[str, Any]],
    cot: Dict[str, Any],
    sentiment: Dict[str, Any],
    crossasset: Dict[str, Any],
    cb_rates: Optional[Dict[str, float]] = None,
) -> PairScores:
    """
    Compute all 7 quant dimensions and aggregate.
    Returns a PairScores dataclass with all dimension scores.

    When data sources fail, their weights are redistributed proportionally
    to the dimensions that still have valid data, so the remaining signals
    carry full weight instead of being diluted by zeros.
    """
    if cb_rates is None:
        cb_rates = {}

    pd_pair = price_data.get(pair, {})

    s = PairScores(pair=pair, degraded_dims=[])

    # Detect which dimensions have real data vs are degraded
    price_missing = pd_pair.get("error") is not None or pd_pair.get("current_price") is None
    crossasset_missing = crossasset.get("risk_environment", "neutral") == "neutral" and crossasset.get("error") is not None
    carry_missing = not cb_rates

    # Compute all scores
    s.technical  = score_technical(pd_pair)
    s.momentum   = score_momentum(pd_pair)
    s.cot        = score_cot(pair, cot)
    s.carry      = score_carry(pair, cb_rates)
    s.macro_surp = score_macro_surprise(pair, calendar)
    s.crossasset = score_crossasset(pair, crossasset)
    s.retail_inv = score_retail_contrarian(pair, sentiment, cot)

    # Build dynamic weights: exclude degraded dimensions and redistribute
    active_weights = dict(QUANT_WEIGHTS)
    dim_scores = {
        "technical":  s.technical,
        "momentum":   s.momentum,
        "cot":        s.cot,
        "carry":      s.carry,
        "macro_surp": s.macro_surp,
        "crossasset": s.crossasset,
        "retail_inv": s.retail_inv,
    }

    if price_missing:
        # Technical and Momentum are unreliable without price data
        active_weights.pop("technical", None)
        active_weights.pop("momentum", None)
        s.degraded_dims.extend(["technical", "momentum"])
    if crossasset_missing:
        active_weights.pop("crossasset", None)
        s.degraded_dims.append("crossasset")
    if carry_missing:
        active_weights.pop("carry", None)
        s.degraded_dims.append("carry")

    # Redistribute weights proportionally among active dimensions
    if active_weights:
        total_active = sum(active_weights.values())
        scale = 1.0 / total_active  # normalise so active weights sum to 1.0

        s.quant_score = _clamp(sum(
            dim_scores[dim] * wt * scale
            for dim, wt in active_weights.items()
        ))
    else:
        s.quant_score = 0.0

    if s.degraded_dims:
        print(f"  [reweight] {pair}: {', '.join(s.degraded_dims)} degraded -> "
              f"redistributed to {list(active_weights.keys())}")

    return s


# ─────────────────────────────────────────────────────────────────────────────
# Blend: quant + MiroFish swarm bias + live news sentiment
# ─────────────────────────────────────────────────────────────────────────────

# Weights when MiroFish weekly sim is NOT available (fallback)
QUANT_BLEND_WEIGHT = 0.85
NEWS_BLEND_WEIGHT  = 0.15

# Weights when MiroFish weekly sim IS available (≤7 days old)
QUANT_BLEND_WEIGHT_SIM = 0.80
SIM_BLEND_WEIGHT       = 0.12
NEWS_BLEND_WEIGHT_SIM  = 0.08


def blend_signals(
    news_signals: Dict[str, float],             # pair → [-1, +1] from live LLM news scoring
    quant_scores: Dict[str, PairScores],
    sim_scores:   Optional[Dict[str, float]] = None,  # pair → [-1, +1] MiroFish swarm bias
) -> Dict[str, PairScores]:
    """
    Blend quant scores with MiroFish swarm bias and live news sentiment.

    Args:
        news_signals: pair → score [-1, +1] from DeepSeek LLM on live news.
        quant_scores: pair → PairScores with quant_score already set.
        sim_scores:   pair → score [-1, +1] from MiroFish weekly simulation.
                      None or empty → fallback to quant + news only.

    Returns:
        Updated PairScores dicts with final_score, direction, strength, confidence.

    Blend formula:
        With sim:    final = quant*0.80 + sim*0.12 + news*0.08
        Without sim: final = quant*0.85 + news*0.15
    """
    use_sim = bool(sim_scores)
    results  = {}

    for pair, ps in quant_scores.items():
        news_score = news_signals.get(pair, 0.0)
        sim_score  = sim_scores.get(pair, 0.0) if use_sim else 0.0

        ps.news_score = news_score
        ps.sim_score  = sim_score

        if use_sim:
            raw_final = (
                ps.quant_score * QUANT_BLEND_WEIGHT_SIM +
                sim_score      * SIM_BLEND_WEIGHT       +
                news_score     * NEWS_BLEND_WEIGHT_SIM
            )
        else:
            raw_final = (
                ps.quant_score * QUANT_BLEND_WEIGHT +
                news_score     * NEWS_BLEND_WEIGHT
            )
        ps.final_score = _clamp(raw_final)

        # Direction
        if ps.final_score > 0.1:
            ps.direction = "bullish"
        elif ps.final_score < -0.1:
            ps.direction = "bearish"
        else:
            ps.direction = "neutral"

        # Strength (intraday thresholds)
        abs_score = abs(ps.final_score)
        if abs_score >= 0.50:
            ps.strength = "strong"
        elif abs_score >= 0.20:
            ps.strength = "moderate"
        else:
            ps.strength = "weak"

        # Confidence (0-100): % of weighted quant dimensions that agree with final direction.
        # A dimension "agrees" if sign(dim_score) == sign(final_score).
        direction_sign = 1 if ps.final_score > 0 else (-1 if ps.final_score < 0 else 0)
        if direction_sign == 0:
            ps.confidence = 0.0
        else:
            dim_scores = {
                "technical":  ps.technical,
                "momentum":   ps.momentum,
                "cot":        ps.cot,
                "carry":      ps.carry,
                "macro_surp": ps.macro_surp,
                "crossasset": ps.crossasset,
                "retail_inv": ps.retail_inv,
            }
            # Exclude degraded dimensions from confidence calculation
            degraded = set(ps.degraded_dims or [])
            active_dims = {d: sc for d, sc in dim_scores.items() if d not in degraded}
            active_total_wt = sum(QUANT_WEIGHTS[d] for d in active_dims)
            agree_weight = sum(
                QUANT_WEIGHTS[dim] for dim, sc in active_dims.items()
                if sc * direction_sign > 0.0
            )
            # Normalise agreement to the active weight pool, not the full 100%
            if active_total_wt > 0:
                agree_weight = agree_weight / active_total_wt
            base_conf = round(agree_weight * 100, 1)
            # Penalty when operating with degraded data
            if degraded:
                penalty = len(degraded) * 3.0  # -3% per missing dimension
                base_conf = max(0.0, base_conf - penalty)

            # News alignment bonus/penalty
            if news_score * direction_sign > 0:
                base_conf = min(100.0, base_conf + 5.0)
            elif news_score * direction_sign < 0:
                base_conf = max(0.0,   base_conf - 10.0)

            # MiroFish sim alignment bonus/penalty
            if use_sim and sim_score != 0.0:
                if sim_score * direction_sign > 0:
                    base_conf = min(100.0, base_conf + 5.0)   # swarm agrees → conviction up
                else:
                    base_conf = max(0.0,   base_conf - 8.0)   # swarm disagrees → reduce confidence

            ps.confidence = base_conf

        results[pair] = ps

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Report printer
# ─────────────────────────────────────────────────────────────────────────────
def print_final_blended_report(
    blended: Dict[str, PairScores],
    price_data: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Prints and returns a formatted final blended signal report.
    """
    from datetime import datetime
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Check if any pair has a non-zero sim_score (MiroFish sim was used)
    sim_available = any(ps.sim_score != 0.0 for ps in blended.values())

    header_scores = (
        f"{'FINAL':>7}  {'QUANT':>7}  {'SIM':>7}  {'NEWS':>7}"
        if sim_available else
        f"{'FINAL':>7}  {'QUANT':>7}  {'NEWS':>7}"
    )
    lines = [
        "",
        "=" * 72,
        f"  MIROFISH FOREX SIGNAL REPORT - {now}",
        "=" * 72,
        "",
        f"  {'PAIR':<10} {'DIRECTION':<12} {'STRENGTH':<10} {'CONF':>6}%  {header_scores}",
        "  " + "-" * (72 if sim_available else 68),
    ]

    # Sort by abs(final_score) descending
    sorted_pairs = sorted(blended.items(), key=lambda x: abs(x[1].final_score), reverse=True)

    for pair, ps in sorted_pairs:
        dir_icon = "^" if ps.direction == "bullish" else ("v" if ps.direction == "bearish" else "-")
        price = ""
        if price_data:
            pd = price_data.get(pair, {})
            p = pd.get("current_price")
            if p:
                price = f"  @{p}"

        score_cols = (
            f"{ps.final_score:>+7.3f}  {ps.quant_score:>+7.3f}  {ps.sim_score:>+7.3f}  {ps.news_score:>+7.3f}"
            if sim_available else
            f"{ps.final_score:>+7.3f}  {ps.quant_score:>+7.3f}  {ps.news_score:>+7.3f}"
        )
        lines.append(
            f"  {pair:<10} {dir_icon} {ps.direction:<10} {ps.strength:<10} "
            f"{ps.confidence:>6.1f}%  {score_cols}{price}"
        )

    lines += [
        "",
        "  QUANT BREAKDOWN (top 3 signals):",
        "  " + "-" * 68,
    ]

    for pair, ps in sorted_pairs[:3]:
        lines.append(f"\n  {pair}:")
        breakdown = [
            ("Technical",     ps.technical,  QUANT_WEIGHTS["technical"]),
            ("Momentum",      ps.momentum,   QUANT_WEIGHTS["momentum"]),
            ("COT",           ps.cot,        QUANT_WEIGHTS["cot"]),
            ("Carry",         ps.carry,      QUANT_WEIGHTS["carry"]),
            ("Macro Surprise",ps.macro_surp, QUANT_WEIGHTS["macro_surp"]),
            ("Cross-Asset",   ps.crossasset, QUANT_WEIGHTS["crossasset"]),
            ("Retail Inv",    ps.retail_inv, QUANT_WEIGHTS["retail_inv"]),
        ]
        for name, score, wt in breakdown:
            bar = "#" * int(abs(score) * 10)
            direction = "+" if score > 0 else ("-" if score < 0 else " ")
            lines.append(f"    {name:<18} {direction}{bar:<10} {score:>+.3f} (wt={wt:.0%})")
        if sim_available and ps.sim_score != 0.0:
            lines.append(f"    {'MiroFish Swarm':<18}  {'#' * int(abs(ps.sim_score)*10):<10} {ps.sim_score:>+.3f} (structural bias)")

    blend_label = (
        f"Quant x{QUANT_BLEND_WEIGHT_SIM:.0%} + MiroFish x{SIM_BLEND_WEIGHT:.0%} + News x{NEWS_BLEND_WEIGHT_SIM:.0%}"
        if sim_available else
        f"Quant x{QUANT_BLEND_WEIGHT:.0%} + News x{NEWS_BLEND_WEIGHT:.0%}"
    )
    lines += [
        "",
        f"  Blend: {blend_label}",
        "=" * 72,
        "",
    ]

    report = "\n".join(lines)
    print(report)
    return report
