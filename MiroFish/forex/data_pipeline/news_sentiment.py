"""
news_sentiment.py
-----------------
Fetches real forex news headlines from RSS feeds (via news_fetcher)
and uses DeepSeek LLM to compute a directional sentiment score per pair.

Model  : deepseek-chat  (via OpenAI-compatible API)
Source : LLM_API_KEY / LLM_BASE_URL / LLM_MODEL_NAME from MiroFish/.env
Scores : [-1.0, +1.0]  (+1 = bullish base, -1 = bearish base, 0 = neutral)

No hardcoded scores. Returns 0.0 (no signal) only when news is unavailable
or the API cannot be reached.
"""

import os
import re
import json
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

from .news_fetcher import fetch_news

# Load MiroFish/.env  (3 levels up: data_pipeline/ → forex/ → MiroFish/)
_ENV_PATH = Path(__file__).parent.parent.parent / ".env"
load_dotenv(_ENV_PATH, override=False)   # override=False: don't clobber already-set vars

# max_tokens must be large enough: reasoning ≈ 60-120 tokens + JSON overhead ≈ 30
_MAX_TOKENS = 400
_MAX_RETRIES = 2


def _strip_think(text: str) -> str:
    """Remove DeepSeek <think>...</think> reasoning blocks from response."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _strip_fences(text: str) -> str:
    """Strip markdown code fences that some models add."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1] if len(parts) > 1 else text
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def _repair_json(text: str) -> str:
    """
    Attempt to repair truncated JSON from DeepSeek.
    Handles the common case: {"score": -0.3, "reasoning": "Some text...
    (string cut mid-value, missing closing brace)
    """
    text = text.strip()
    if not text.startswith("{"):
        return text

    # Walk the string tracking open/close state
    in_string = False
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

    # Close any dangling open string
    if in_string:
        text += '"'
    # Close any open object braces
    if depth > 0:
        text += "}" * depth

    return text


def _call_llm(client, model: str, prompt: str) -> dict:
    """
    Call DeepSeek with retry on JSON parse failure.
    Returns parsed dict with at least {"score": float}.
    Raises on permanent failure.
    """
    last_err = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=_MAX_TOKENS,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.choices[0].message.content or ""
            text = _strip_fences(_strip_think(raw))

            try:
                return json.loads(text)
            except json.JSONDecodeError:
                # Try repairing truncated JSON before giving up
                repaired = _repair_json(text)
                if repaired != text:
                    return json.loads(repaired)
                raise

        except json.JSONDecodeError as e:
            last_err = e
            if attempt < _MAX_RETRIES:
                # retry — DeepSeek occasionally truncates; a fresh call usually succeeds
                continue
        except Exception as e:
            raise e  # non-JSON errors (network, auth) — raise immediately

    raise last_err


def fetch_news_sentiment(pairs: list) -> Dict[str, float]:
    """
    Fetches RSS headlines (last 48h) per pair and uses DeepSeek to score
    directional sentiment.

    Returns:
        {pair: score}  score in [-1.0, +1.0]
        +1.0 = strongly bullish base currency
        -1.0 = strongly bearish base currency
         0.0 = neutral / no data / API unavailable
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("  [warn] news_sentiment: openai package not installed — pip install openai")
        return {pair: 0.0 for pair in pairs}

    api_key  = os.environ.get("LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model    = os.environ.get("LLM_MODEL_NAME", "deepseek-chat")

    if not api_key:
        print("  [warn] news_sentiment: LLM_API_KEY not set in MiroFish/.env")
        return {pair: 0.0 for pair in pairs}

    client = OpenAI(api_key=api_key, base_url=base_url)

    # Fetch all headlines in one RSS pass
    headlines_by_pair = fetch_news(pairs, hours=48)

    results = {}

    for pair in pairs:
        headlines = headlines_by_pair.get(pair, [])
        base  = pair[:3]
        quote = pair[3:]

        if not headlines:
            print(f"  [news] {pair}: no headlines found")
            results[pair] = 0.0
            continue

        headline_text = "\n".join(
            f"[{h['source']}] {h['title']}"
            for h in headlines[:10]   # 10 is enough; fewer tokens = less truncation risk
        )

        prompt = (
            f"You are a professional forex analyst. "
            f"Analyze the following recent news headlines and rate the directional sentiment for {base}/{quote}.\n\n"
            f"HEADLINES (last 48h):\n{headline_text}\n\n"
            f"Based ONLY on these headlines, what is the net directional bias for {base} vs {quote}?\n"
            f"- Positive score  = bullish {base} (expect {pair} to rise)\n"
            f"- Negative score  = bearish {base} (expect {pair} to fall)\n"
            f"- Score near 0    = ambiguous / no clear signal\n\n"
            f"Respond with ONLY valid JSON, no other text:\n"
            f'{{\"score\": <float -1.0 to 1.0>, \"reasoning\": \"<one concise sentence>\"}}'
        )

        try:
            data      = _call_llm(client, model, prompt)
            score     = max(-1.0, min(1.0, float(data.get("score", 0.0))))
            reasoning = data.get("reasoning", "")
            results[pair] = round(score, 4)
            print(f"  [news] {pair}: score={score:+.3f}  \"{reasoning}\"  ({len(headlines)} articles)")

        except Exception as e:
            print(f"  [warn] news_sentiment {pair}: {e}")
            results[pair] = 0.0

    return results
