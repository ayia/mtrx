"""
forex_run.py — MiroFish Forex Prediction Engine (v2)
=====================================================
Architecture correcte :

  ÉTAPE 1 — Seed → Zep Graph
    Le contexte macro/technique de la semaine est ingéré dans Zep.
    Les entités (Fed, BCE, Goldman...) deviennent des nœuds avec relations.

  ÉTAPE 2 — Simulation OASIS
    Les agents (reformulés comme "analystes sur un forum finance") absorbent
    le contexte du graphe et interagissent. Ils ne prédisent pas directement —
    ils forment une opinion collective via leurs échanges.

  ÉTAPE 3 — INTERVIEW ciblé (feature native MiroFish)
    APRÈS la simulation, on interroge chaque agent institutionnel avec
    une question Forex structurée. C'est ici que la prédiction emerge.
    Le LLM de l'agent répond en pleine connaissance de son persona ET
    du contexte absorbé pendant la simulation.

  ÉTAPE 4 — Agrégation pondérée des réponses d'interview
    Les réponses LLM sont parsées via un prompt d'extraction structuré.
    Chaque agent a un poids. Le consensus pondéré = le signal.

Usage:
    # 1. Démarrer le backend MiroFish
    cd MiroFish/backend && python run.py

    # 2. Lancer la simulation Forex (via UI ou API)
    #    → Importer seed_forex.md, utiliser ontology_forex.json
    #    → Lancer simulation avec agents_forex.json

    # 3. Après simulation terminée, extraire les signaux
    python forex/forex_run.py --interview --sim-id <simulation_id> --pairs EURUSD USDJPY

    # 4. Analyser une simulation existante
    python forex/forex_run.py --analyze <path_to_simulation_dir>
"""

import sys
import os
import json
import argparse
import re
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "backend"))

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env", override=True)

FOREX_DIR = Path(__file__).parent
AGENTS_FILE = FOREX_DIR / "agents_forex.json"
RESULTS_DIR = FOREX_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

BACKEND_URL = "http://localhost:5001"

# Endpoint réels (vérifiés depuis app/__init__.py et app/api/simulation.py)
INTERVIEW_URL = f"{BACKEND_URL}/api/simulation/interview"
BATCH_INTERVIEW_URL = f"{BACKEND_URL}/api/simulation/interview/batch"
HEALTH_URL = f"{BACKEND_URL}/health"

# Poids par agent pour l'agrégation du signal final
# Institutionnels > Market makers > Retail
AGENT_WEIGHTS = {
    "federal_reserve_fomc":    10,
    "ecb_governing_council":   10,
    "bank_of_japan_official":  10,
    "mof_japan_intervention":   8,
    "goldman_sachs_fx":         8,
    "jpmorgan_fx_desk":         8,
    "citadel_macro_fund":       7,
    "us_treasury_dept":         6,
    "algo_hft_fx_systems":      5,
    "bloomberg_fx_reporter":    3,
    "retail_eurusd_bulls":      1,  # signal contrarian (fading)
    "retail_usdjpy_bears":      1,  # signal contrarian (fading)
}

# Les agents retail sont CONTRA-indicateurs : si retail est long, c'est bearish
CONTRARIAN_AGENTS = {"retail_eurusd_bulls", "retail_usdjpy_bears"}


# ============================================================
# PROMPTS D'INTERVIEW — Structurés pour extraction fiable
# ============================================================

def make_interview_prompt(pairs: list, week_context: str) -> str:
    """
    Génère un prompt d'interview couvrant TOUTES les paires en une seule question.
    Un seul appel API par agent pour toutes les paires.
    Le format structuré par bloc permet une extraction fiable ensuite.
    """
    pairs_str = ", ".join(pairs)
    date_str = datetime.now().strftime('%B %d, %Y')

    pair_blocks = "\n".join(
        f"""=== {pair} ===
DIRECTION: [STRONG_LONG/LONG/NEUTRAL/SHORT/STRONG_SHORT]
CONFIDENCE: [0-100]%
KEY_DRIVER: [one sentence]
MAIN_RISK: [one sentence]
PRICE_TARGET: [price level or range or N/A]"""
        for pair in pairs
    )

    return f"""FOREX ANALYST INTERVIEW — Week of {date_str}
Pairs to analyze: {pairs_str}

Market Context:
{week_context.strip()}

For each currency pair listed above, provide your directional view based on your expertise
and the context above. Respond using EXACTLY this format with no extra commentary:

{pair_blocks}
"""


WEEK_CONTEXT = """
Fed hawkish at 4.50% vs ECB dovish at 2.25% — policy divergence remains key.
USD/JPY at 148.30 with record short JPY positions in COT — squeeze risk high.
Critical events: US CPI Wednesday + Powell speech Friday.
Trade war escalation: US tariffs 60% on China — risk-off pressure.
DXY at 103.2, slightly weak. French elections uncertainty weighs on EUR.
"""


# ============================================================
# EXTRACTION DU SIGNAL — Via LLM (fiable vs keyword matching)
# ============================================================

def _extract_pair_block(response_text: str, pair: str) -> str:
    """Extrait le bloc de texte correspondant à une paire depuis la réponse multi-paires."""
    # Chercher le bloc === PAIR === jusqu'au prochain === ou fin de texte
    m = re.search(
        rf"===\s*{re.escape(pair)}\s*===(.*?)(?===\s*\w|$)",
        response_text,
        re.S | re.I
    )
    return m.group(1).strip() if m else response_text


def parse_interview_response(response_text: str, agent_username: str, pair: str) -> dict:
    """
    Parse la réponse d'interview structurée (format multi-paires ou mono-paire).
    Utilise regex sur le format imposé — pas de keyword matching aléatoire.
    """
    direction_map = {
        "STRONG_LONG": 2, "LONG": 1, "NEUTRAL": 0, "SHORT": -1, "STRONG_SHORT": -2
    }

    result = {
        "agent": agent_username,
        "pair": pair,
        "direction": None,
        "confidence": 0,
        "key_driver": None,
        "main_risk": None,
        "price_target": None,
        "raw": response_text,
        "parse_success": False,
    }

    # Extraire le bloc spécifique à la paire (format multi-paires)
    block = _extract_pair_block(response_text, pair)

    try:
        m = re.search(r"DIRECTION:\s*(STRONG_LONG|LONG|NEUTRAL|SHORT|STRONG_SHORT)", block, re.I)
        if m:
            result["direction"] = m.group(1).upper()
            result["direction_score"] = direction_map[result["direction"]]

        m = re.search(r"CONFIDENCE:\s*(\d+)", block)
        if m:
            result["confidence"] = min(100, max(0, int(m.group(1))))

        m = re.search(r"KEY_DRIVER:\s*(.+?)(?:\n|$)", block)
        if m:
            result["key_driver"] = m.group(1).strip()

        m = re.search(r"MAIN_RISK:\s*(.+?)(?:\n|$)", block)
        if m:
            result["main_risk"] = m.group(1).strip()

        m = re.search(r"PRICE_TARGET:\s*(.+?)(?:\n|$)", block)
        if m:
            result["price_target"] = m.group(1).strip()

        result["parse_success"] = result["direction"] is not None

    except Exception as e:
        result["parse_error"] = str(e)

    return result


# ============================================================
# AGRÉGATION PONDÉRÉE — Le vrai signal
# ============================================================

def aggregate_signals(interview_results: list, pair: str) -> dict:
    """
    Agrège les réponses d'interview en un signal final pondéré.

    Logique :
    - Chaque agent vote avec son score directionnel (-2 à +2)
    - Multiplié par son poids institutionnel
    - Les agents retail sont inversés (contrarian signal)
    - Le score final est normalisé et converti en signal
    """
    weighted_score = 0.0
    total_weight = 0.0
    total_confidence = 0.0
    votes = []
    drivers = []
    risks = []

    for res in interview_results:
        if not res.get("parse_success"):
            continue
        if res.get("pair") != pair:
            continue

        username = res["agent"]
        weight = AGENT_WEIGHTS.get(username, 1)
        direction_score = res.get("direction_score", 0)
        confidence = res.get("confidence", 50) / 100.0

        # Retail agents : signal contra-indicateur (inversion)
        if username in CONTRARIAN_AGENTS:
            direction_score = -direction_score

        effective_score = direction_score * weight * confidence
        weighted_score += effective_score
        total_weight += weight
        total_confidence += confidence * weight

        votes.append({
            "agent": username,
            "direction": res["direction"],
            "score": direction_score,
            "weight": weight,
            "confidence": res["confidence"],
        })

        if res.get("key_driver"):
            drivers.append(f"[{username}] {res['key_driver']}")
        if res.get("main_risk"):
            risks.append(res["main_risk"])

    if total_weight == 0:
        return {"pair": pair, "signal": "NO_DATA", "confidence": 0}

    normalized_score = weighted_score / total_weight  # -2 à +2
    avg_confidence = (total_confidence / total_weight) * 100

    # Conversion en signal lisible
    if normalized_score >= 1.2:
        signal = "STRONG_LONG"
    elif normalized_score >= 0.4:
        signal = "LONG"
    elif normalized_score <= -1.2:
        signal = "STRONG_SHORT"
    elif normalized_score <= -0.4:
        signal = "SHORT"
    else:
        signal = "NEUTRAL"

    # Déduplication des risques
    unique_risks = list(dict.fromkeys(risks))[:3]

    return {
        "pair": pair,
        "signal": signal,
        "score": round(normalized_score, 3),
        "confidence": round(avg_confidence, 1),
        "votes": votes,
        "top_drivers": drivers[:3],
        "top_risks": unique_risks,
        "tradeable": avg_confidence >= 65 and signal != "NEUTRAL",
    }


# ============================================================
# INTERVIEW VIA API BACKEND
# ============================================================

def check_backend() -> bool:
    """Vérifie que le backend MiroFish est démarré."""
    try:
        urllib.request.urlopen(HEALTH_URL, timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False


def _post_json(url: str, payload: dict, timeout: int = 120) -> dict:
    """Helper HTTP POST JSON."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"error": str(e)}


def run_interviews(sim_id: str, pairs: list, agents: list, week_context: str = None) -> list:
    """
    Interroge les agents institutionnels via BATCH interview.

    Architecture réelle (vérifiée):
      POST /api/simulation/interview/batch
      Body: {"simulation_id": str, "interviews": [{"agent_id": int, "prompt": str}], "platform": "reddit"}
      Response: {"success": true, "data": {"result": {"results": {"reddit_N": {"response": "..."}}}}}

    Une seule requête batch couvre tous les agents avec un prompt multi-paires.
    Réduit N×M appels → 1 appel.

    Args:
        week_context: Dynamic market context string from seed_builder.
                      Falls back to the static WEEK_CONTEXT if not provided.
    """
    # On n'interroge que les agents avec un vrai avis d'analyste
    skip_for_interview = {"bloomberg_fx_reporter", "algo_hft_fx_systems"}
    eligible = [a for a in agents if a["username"] not in skip_for_interview]

    print(f"\nBatch interview : {len(eligible)} agents | paires : {pairs}")

    # Un prompt couvrant toutes les paires en une seule question
    context = week_context if week_context else WEEK_CONTEXT
    combined_prompt = make_interview_prompt(pairs, context)

    interviews = [
        {"agent_id": a["user_id"], "prompt": combined_prompt}
        for a in eligible
    ]

    resp = _post_json(
        BATCH_INTERVIEW_URL,
        {"simulation_id": sim_id, "interviews": interviews, "platform": "reddit"},
        timeout=len(eligible) * 30,
    )

    if "error" in resp or not resp.get("success"):
        print(f"ERREUR batch: {resp.get('error') or resp}")
        return []

    # Naviguer la structure de réponse réelle
    # resp["data"]["result"]["results"] = {"reddit_0": {"response": "..."}, ...}
    raw_results = (
        resp.get("data", {})
            .get("result", {})
            .get("results", {})
    )

    # Indexer les agents par user_id pour retrouver l'username
    agent_by_id = {a["user_id"]: a["username"] for a in eligible}

    results = []
    for key, item in raw_results.items():
        # key = "reddit_<agent_id>"
        try:
            agent_id = int(key.split("_")[-1])
        except (ValueError, IndexError):
            continue

        username = agent_by_id.get(agent_id, f"agent_{agent_id}")
        raw_text = item.get("response", "")

        if not raw_text:
            print(f"  ⚠ {username}: réponse vide")
            continue

        for pair in pairs:
            parsed = parse_interview_response(raw_text, username, pair)
            results.append(parsed)
            status = parsed["direction"] if parsed["parse_success"] else "PARSE_FAIL"
            print(f"  {username:30s} | {pair} | {status} ({parsed['confidence']}%)")

    return results


# ============================================================
# ANALYSE D'UNE SIMULATION EXISTANTE (depuis fichier actions)
# ============================================================

def analyze_simulation_dir(sim_path: Path, pairs: list) -> list:
    """
    Analyse un dossier de simulation déjà exécuté.
    Lit les fichiers d'interview s'ils existent, sinon lit les actions.
    """
    # Chercher des fichiers d'interview sauvegardés
    interview_files = list(sim_path.rglob("interview_*.json"))
    if interview_files:
        print(f"  {len(interview_files)} fichiers d'interview trouvés")
        results = []
        for f in interview_files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                results.append(data)
            except Exception:
                continue
        return results

    # Fallback : lire les actions.jsonl et chercher les INTERVIEW actions
    actions_file = sim_path / "reddit" / "actions.jsonl"
    if not actions_file.exists():
        actions_file = sim_path / "twitter" / "actions.jsonl"
    if not actions_file.exists():
        print(f"  Aucun fichier d'actions trouvé dans {sim_path}")
        return []

    print(f"  Lecture de {actions_file}")
    results = []
    agents = json.loads(AGENTS_FILE.read_text(encoding="utf-8"))
    agent_map = {a["user_id"]: a["username"] for a in agents}

    with open(actions_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                action = json.loads(line.strip())
                if action.get("action_type") != "INTERVIEW":
                    continue
                agent_id = action.get("agent_id")
                username = agent_map.get(agent_id, f"agent_{agent_id}")
                content = action.get("content") or action.get("response") or ""

                for pair in pairs:
                    if pair.lower() in content.lower():
                        parsed = parse_interview_response(content, username, pair)
                        results.append(parsed)
            except (json.JSONDecodeError, KeyError):
                continue

    return results


# ============================================================
# RAPPORT FINAL
# ============================================================

def print_report(aggregated: list, timestamp: str):
    ICONS = {
        "STRONG_LONG":  "⬆⬆",
        "LONG":         "⬆ ",
        "NEUTRAL":      "➡ ",
        "SHORT":        "⬇ ",
        "STRONG_SHORT": "⬇⬇",
        "NO_DATA":      "❓ ",
    }

    print()
    print("=" * 65)
    print(f"  MIROFISH FOREX SIGNALS — {timestamp}")
    print("=" * 65)

    for sig in aggregated:
        pair = sig["pair"]
        signal = sig["signal"]
        conf = sig["confidence"]
        score = sig.get("score", 0)
        tradeable = sig.get("tradeable", False)
        icon = ICONS.get(signal, "  ")
        trade_tag = " [TRADE]" if tradeable else " [SKIP] "

        bar_len = int(abs(conf) / 10)
        bar = "█" * bar_len + "░" * (10 - bar_len)

        print(f"  {pair:8s} {icon} {signal:12s} | {conf:5.1f}% |{bar}|{trade_tag}")

        if sig.get("top_drivers"):
            print(f"           Drivers: {sig['top_drivers'][0]}")
        if sig.get("top_risks"):
            print(f"           Risque:  {sig['top_risks'][0]}")
        print()

    print("=" * 65)
    print("  RÈGLES IMPÉRATIVES")
    print("  - Ne trader que les signaux [TRADE] (confiance ≥ 65%)")
    print("  - Max 1% du capital par trade")
    print("  - Stop = niveau technique clé + buffer 10 pips")
    print("  - Pas de trade dans les 30 min autour des news majeures")
    print("=" * 65)
    print()


# ============================================================
# MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="MiroFish Forex Signal Extractor v2")
    parser.add_argument("--pairs", nargs="+", default=["EURUSD", "USDJPY"],
                        help="Paires à analyser (ex: EURUSD USDJPY GBPUSD)")
    parser.add_argument("--interview", action="store_true",
                        help="Lancer les interviews post-simulation via l'API backend")
    parser.add_argument("--sim-id", type=str, default=None,
                        help="ID de simulation MiroFish (requis avec --interview)")
    parser.add_argument("--week-context", type=str, default=None, metavar="FILE_OR_TEXT",
                        help="Chemin vers un fichier contexte OU texte inline (override WEEK_CONTEXT statique)")
    parser.add_argument("--analyze", type=str, default=None, metavar="PATH",
                        help="Analyser un dossier de simulation existant")
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    print()
    print("MiroFish Forex Engine v2")
    print(f"  Paires : {args.pairs}")
    print(f"  Mode   : {'interview' if args.interview else 'analyze' if args.analyze else 'demo'}")
    print()

    agents = json.loads(AGENTS_FILE.read_text(encoding="utf-8"))
    interview_results = []

    # --- Mode 1: Interview live après simulation ---
    if args.interview:
        if not args.sim_id:
            print("ERREUR: --sim-id requis avec --interview")
            print("Ex: python forex/forex_run.py --interview --sim-id abc123 --pairs EURUSD USDJPY")
            return

        if not check_backend():
            print("ERREUR: Backend MiroFish non démarré.")
            print("  cd MiroFish/backend && python run.py")
            return

        # Resolve optional dynamic week_context
        week_context_str = None
        if args.week_context:
            ctx_path = Path(args.week_context)
            if ctx_path.exists():
                week_context_str = ctx_path.read_text(encoding="utf-8")
            else:
                week_context_str = args.week_context  # treat as inline text

        interview_results = run_interviews(args.sim_id, args.pairs, agents, week_context=week_context_str)

    # --- Mode 2: Analyser une simulation existante ---
    elif args.analyze:
        sim_path = Path(args.analyze)
        if not sim_path.exists():
            print(f"ERREUR: Chemin non trouvé : {sim_path}")
            return
        print(f"Analyse de : {sim_path}")
        interview_results = analyze_simulation_dir(sim_path, args.pairs)

    # --- Mode 3: Demo / guide ---
    else:
        print("Aucun mode spécifié. Voici le workflow complet :\n")
        print("ÉTAPE 1 — Démarrer le backend MiroFish")
        print("  cd MiroFish/backend && python run.py")
        print()
        print("ÉTAPE 2 — Lancer une simulation via l'interface web")
        print("  → Ouvrir http://localhost:5000")
        print("  → Créer un projet > Importer forex/seed_forex.md")
        print("  → Utiliser ontologie : forex/ontology_forex.json")
        print("  → Importer agents  : forex/agents_forex.json")
        print("  → Lancer simulation (15 rounds, mode Reddit)")
        print("  → Noter le simulation_id")
        print()
        print("ÉTAPE 3 — Extraire les signaux après simulation")
        print("  python forex/forex_run.py --interview --sim-id <id> --pairs EURUSD USDJPY GBPUSD")
        print()
        print("ÉTAPE 4 — Ou analyser une simulation existante")
        print("  python forex/forex_run.py --analyze <path_to_sim_dir>")
        return

    if not interview_results:
        print("Aucun résultat d'interview. Simulation non terminée ou aucun INTERVIEW trouvé.")
        return

    # Agrégation par paire
    aggregated = []
    for pair in args.pairs:
        pair_results = [r for r in interview_results if r.get("pair") == pair and r.get("parse_success")]
        if not pair_results:
            aggregated.append({"pair": pair, "signal": "NO_DATA", "confidence": 0, "tradeable": False})
            continue
        agg = aggregate_signals(pair_results, pair)
        aggregated.append(agg)

    # Affichage
    print_report(aggregated, timestamp)

    # Sauvegarde
    out_file = RESULTS_DIR / f"signals_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    out_file.write_text(
        json.dumps({
            "timestamp": timestamp,
            "pairs": args.pairs,
            "signals": aggregated,
            "raw_interviews": interview_results,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"Résultats sauvegardés : {out_file}")


if __name__ == "__main__":
    main()
