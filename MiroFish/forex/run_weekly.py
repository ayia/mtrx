"""
run_weekly.py — MiroFish Forex Weekly Orchestrator
====================================================
Full automated pipeline:

  FIRST RUN (setup):
    1. Fetch all market data in parallel
    2. Build seed_forex.md + week_context string
    3. Upload seed to MiroFish → generate ontology → build Zep graph
    4. Create simulation + prepare (LLM generates agent profiles)
    5. Save simulation_id to state file for future re-runs

  WEEKLY RE-RUN (uses saved simulation_id):
    1. Fetch fresh market data
    2. Build new seed_forex.md + week_context
    3. Start simulation with force=True (fresh rounds)
    4. Poll until rounds complete
    5. Wait for env_alive=True
    6. Run batch interviews on all agents
    7. Compute 7 quant scores per pair
    8. Blend MiroFish social scores with quant scores
    9. Print + save final blended report

Usage:
    cd MiroFish
    python forex/run_weekly.py --pairs EURUSD GBPUSD USDJPY AUDUSD USDCAD

Options:
    --pairs      : Pairs to trade (default: EURUSD GBPUSD USDJPY AUDUSD USDCAD USDCHF NZDUSD)
    --platform   : reddit | twitter | parallel (default: reddit)
    --rounds     : Simulation rounds (default: 15)
    --no-fetch   : Skip data fetch, use existing seed_forex.md (for re-run)
    --no-sim     : Skip simulation start, go straight to interview (env must already be alive)
    --reset      : Force full re-setup (re-create project/graph/simulation from scratch)
"""

import sys
import os
import json
import time
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
FOREX_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(FOREX_DIR.parent))

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv
load_dotenv(ROOT / ".env", override=True)

# ── Internal imports ─────────────────────────────────────────────────────────
from forex.data_pipeline import (
    fetch_price_data,
    fetch_calendar,
    fetch_cot,
    fetch_news,
    fetch_sentiment,
    fetch_crossasset,
)
from forex.seed_builder import build_seed_and_context
from forex.signal_engine import (
    compute_quant_score,
    blend_signals,
    print_final_blended_report,
    PairScores,
)
from forex.forex_run import (
    run_interviews,
    aggregate_signals,
    check_backend,
    _post_json,
    AGENTS_FILE,
    RESULTS_DIR,
)

# ── Backend URLs ──────────────────────────────────────────────────────────────
BACKEND_URL        = "http://localhost:5001"
START_URL          = f"{BACKEND_URL}/api/simulation/start"
RUN_STATUS_URL_TPL = f"{BACKEND_URL}/api/simulation/{{sim_id}}/run-status"
ENV_STATUS_URL     = f"{BACKEND_URL}/api/simulation/env-status"
CLOSE_ENV_URL      = f"{BACKEND_URL}/api/simulation/close-env"
HEALTH_URL         = f"{BACKEND_URL}/health"
ONTOLOGY_URL       = f"{BACKEND_URL}/api/graph/ontology/generate"
BUILD_GRAPH_URL    = f"{BACKEND_URL}/api/graph/build"
TASK_STATUS_URL    = f"{BACKEND_URL}/api/graph/task/{{task_id}}"
CREATE_SIM_URL     = f"{BACKEND_URL}/api/simulation/create"
PREPARE_SIM_URL    = f"{BACKEND_URL}/api/simulation/prepare"
PREPARE_STATUS_URL = f"{BACKEND_URL}/api/simulation/prepare/status"

DEFAULT_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]

# State file stores the simulation_id between weekly runs
OUTPUT_DIR  = ROOT.parent / "_bmad-output" / "forex"
STATE_FILE  = OUTPUT_DIR / "forex_sim_state.json"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


def _get(url: str, timeout: int = 15) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return {}


def _load_state() -> Optional[str]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8")).get("simulation_id")
        except Exception:
            pass
    return None


def _save_state(simulation_id: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"simulation_id": simulation_id, "created_at": datetime.now().isoformat()},
                   indent=2),
        encoding="utf-8"
    )
    _log(f"  State saved → {STATE_FILE}")


# ─────────────────────────────────────────────────────────────────────────────
# Step helpers
# ─────────────────────────────────────────────────────────────────────────────

def step_fetch_data(pairs: list) -> Dict[str, Any]:
    _log("Fetching market data (parallel)...")
    tasks = {
        "price":      lambda: fetch_price_data(pairs),
        "calendar":   lambda: fetch_calendar(high_impact_only=True),
        "cot":        lambda: fetch_cot(),
        "news":       lambda: fetch_news(pairs, hours=48),
        "sentiment":  lambda: fetch_sentiment(pairs),
        "crossasset": lambda: fetch_crossasset(),
    }
    results = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fn): name for name, fn in tasks.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
                _log(f"  ✓ {name}")
            except Exception as e:
                _log(f"  ✗ {name}: {e}")
                results[name] = {}
    return results


def step_build_seed(pairs: list, all_data: Dict[str, Any]) -> Dict[str, Any]:
    _log("Building seed + week context...")
    result = build_seed_and_context(pairs=pairs, all_data=all_data)
    _log(f"  Seed written → {result['seed_path']}")
    return result


def step_setup_simulation(seed_path: str) -> Optional[str]:
    """
    Full first-time setup:
      1. Upload seed_forex.md → generate ontology → get project_id
      2. Build Zep graph (async, poll until done)
      3. Create simulation → get simulation_id
      4. Prepare simulation (LLM profiles, async, poll until done)
    Returns simulation_id or None on failure.
    """
    import urllib.request

    seed_file = Path(seed_path)
    ontology_file = FOREX_DIR / "ontology_forex.json"

    _log("=== FIRST-TIME SETUP ===")

    # ── Step A: Upload seed + generate ontology ───────────────────────────────
    _log("Uploading seed to MiroFish (ontology generation)...")
    try:
        import mimetypes
        boundary = "----MiroFishBoundary"
        body_parts = []

        # seed file
        seed_bytes = seed_file.read_bytes()
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; "
            f"filename=\"seed_forex.md\"\r\nContent-Type: text/markdown\r\n\r\n".encode()
            + seed_bytes + b"\r\n"
        )

        # ontology file (if exists)
        if ontology_file.exists():
            ont_bytes = ontology_file.read_bytes()
            body_parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; "
                f"filename=\"ontology_forex.json\"\r\nContent-Type: application/json\r\n\r\n".encode()
                + ont_bytes + b"\r\n"
            )

        # simulation requirement
        req_text = (
            "Forex market simulation: institutional traders, hedge fund analysts, "
            "macro economists, and retail traders discuss weekly forex opportunities. "
            "Agents should debate directional bias for major currency pairs based on "
            "technical analysis, COT positioning, economic calendar, and macro sentiment."
        )
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"simulation_requirement\"\r\n\r\n"
            f"{req_text}\r\n".encode()
        )
        body_parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"project_name\"\r\n\r\n"
            f"Forex Weekly {datetime.now().strftime('%Y-W%W')}\r\n".encode()
        )
        body_parts.append(f"--{boundary}--\r\n".encode())

        body = b"".join(body_parts)
        req = urllib.request.Request(
            ONTOLOGY_URL, data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read())

        if not resp.get("success"):
            _log(f"  ✗ Ontology generation failed: {resp}")
            return None

        project_id = resp["data"]["project_id"]
        _log(f"  ✓ Project created: {project_id}")

    except Exception as e:
        _log(f"  ✗ Upload failed: {e}")
        return None

    # ── Step B: Build Zep graph (async) ───────────────────────────────────────
    _log("Building Zep graph (this takes a few minutes)...")
    resp = _post_json(BUILD_GRAPH_URL, {"project_id": project_id}, timeout=30)
    if not resp.get("success"):
        _log(f"  ✗ Graph build failed: {resp}")
        return None

    task_id = resp["data"]["task_id"]
    _log(f"  Graph build task: {task_id}")

    # Poll task
    task_url = TASK_STATUS_URL.format(task_id=task_id)
    start = time.time()
    while time.time() - start < 600:
        task = _get(task_url, timeout=15)
        status = task.get("data", {}).get("status", "unknown")
        progress = task.get("data", {}).get("progress", 0)
        _log(f"  Graph build: {status} ({progress:.0f}%)")
        if status == "completed":
            _log("  ✓ Graph built")
            break
        if status == "failed":
            _log(f"  ✗ Graph build failed: {task.get('data', {}).get('error')}")
            return None
        time.sleep(15)
    else:
        _log("  ✗ Graph build timeout")
        return None

    # ── Step C: Create simulation ─────────────────────────────────────────────
    _log("Creating simulation...")
    resp = _post_json(CREATE_SIM_URL, {
        "project_id": project_id,
        "enable_twitter": True,
        "enable_reddit": True,
    }, timeout=30)
    if not resp.get("success"):
        _log(f"  ✗ Simulation creation failed: {resp}")
        return None

    simulation_id = resp["data"]["simulation_id"]
    _log(f"  ✓ Simulation created: {simulation_id}")

    # ── Step D: Prepare simulation (LLM generates profiles, async) ────────────
    _log("Preparing simulation (LLM generates agent profiles — takes a few minutes)...")
    resp = _post_json(PREPARE_SIM_URL, {
        "simulation_id": simulation_id,
        "use_llm_for_profiles": True,
        "parallel_profile_count": 5,
    }, timeout=60)
    if not resp.get("success"):
        _log(f"  ✗ Prepare failed: {resp}")
        return None

    if resp["data"].get("already_prepared"):
        _log("  ✓ Already prepared")
        return simulation_id

    task_id = resp["data"].get("task_id")
    if task_id:
        start = time.time()
        while time.time() - start < 600:
            status_resp = _post_json(PREPARE_STATUS_URL, {
                "task_id": task_id,
                "simulation_id": simulation_id,
            }, timeout=15)
            status = status_resp.get("data", {}).get("status", "unknown")
            progress = status_resp.get("data", {}).get("progress", 0)
            _log(f"  Prepare: {status} ({progress:.0f}%)")
            if status == "completed":
                _log("  ✓ Simulation ready")
                break
            if status == "failed":
                _log(f"  ✗ Prepare failed: {status_resp}")
                return None
            time.sleep(10)
        else:
            _log("  ✗ Prepare timeout")
            return None

    return simulation_id


def step_start_simulation(
    sim_id: str,
    platform: str = "reddit",
    rounds: int = 15,
) -> bool:
    _log(f"Starting simulation: {sim_id} (platform={platform}, rounds={rounds})")
    resp = _post_json(START_URL, {
        "simulation_id": sim_id,
        "platform": platform,
        "max_rounds": rounds,
        "force": True,
    }, timeout=30)
    if resp.get("success"):
        pid = resp.get("data", {}).get("process_pid", "?")
        _log(f"  ✓ Simulation started (PID={pid})")
        return True
    _log(f"  ✗ Start failed: {resp}")
    return False


def step_wait_for_rounds(sim_id: str, total_rounds: int, poll_interval: int = 10):
    _log(f"Waiting for {total_rounds} rounds to complete...")
    url = RUN_STATUS_URL_TPL.format(sim_id=sim_id)
    start_time = time.time()
    timeout = total_rounds * 120

    while time.time() - start_time < timeout:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                data = json.loads(r.read())
        except Exception:
            data = {}

        status      = data.get("data", {}).get("runner_status", "unknown")
        current_rnd = data.get("data", {}).get("current_round", 0)
        pct         = data.get("data", {}).get("progress_percent", 0.0)
        _log(f"  Round {current_rnd}/{total_rounds} ({pct:.0f}%) — {status}")

        if status in ("idle", "completed", "waiting"):
            _log("  ✓ Rounds complete")
            return True
        time.sleep(poll_interval)

    _log("  ✗ Timeout waiting for rounds")
    return False


def step_wait_for_env(sim_id: str, poll_interval: int = 5, timeout: int = 300) -> bool:
    _log("Waiting for env_alive=True...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        resp = _post_json(ENV_STATUS_URL, {"simulation_id": sim_id}, timeout=10)
        if resp.get("data", {}).get("env_alive", False):
            _log("  ✓ Env alive — ready for interviews")
            return True
        time.sleep(poll_interval)
    _log("  ✗ Timeout waiting for env_alive")
    return False


def step_close_env(sim_id: str):
    _log("Closing simulation env...")
    resp = _post_json(CLOSE_ENV_URL, {"simulation_id": sim_id}, timeout=30)
    if resp.get("success"):
        _log("  ✓ Env closed")
    else:
        _log(f"  ✗ Close failed (non-critical): {resp}")


def step_compute_quant(pairs: list, all_data: Dict[str, Any]) -> Dict[str, PairScores]:
    _log("Computing quantitative scores...")
    price_data  = all_data.get("price", {})
    calendar    = all_data.get("calendar", [])
    cot         = all_data.get("cot", {})
    sentiment   = all_data.get("sentiment", {})
    crossasset  = all_data.get("crossasset", {})

    quant_scores = {}
    for pair in pairs:
        ps = compute_quant_score(pair, price_data, calendar, cot, sentiment, crossasset)
        quant_scores[pair] = ps
        _log(f"  {pair}: quant={ps.quant_score:+.3f} "
             f"(tech={ps.technical:+.2f} cot={ps.cot:+.2f} carry={ps.carry:+.2f})")
    return quant_scores


def step_blend_and_report(
    pairs: list,
    interview_results: list,
    quant_scores: Dict[str, PairScores],
    price_data: Dict[str, Any],
    output_dir: Optional[str] = None,
) -> str:
    _log("Blending MiroFish + quant signals...")

    mirofish_signals = {}
    for pair in pairs:
        agg = aggregate_signals(interview_results, pair)
        raw_score = agg.get("score", 0.0)
        mirofish_signals[pair] = max(-1.0, min(1.0, raw_score / 2.0))

    blended = blend_signals(mirofish_signals, quant_scores)
    report_text = print_final_blended_report(blended, price_data)

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = Path(output_dir) if output_dir else RESULTS_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    report_file = out_path / f"weekly_signals_{ts}.json"
    payload = {
        "timestamp": datetime.now().isoformat(),
        "pairs": pairs,
        "blended_signals": {
            pair: {
                "final_score":    ps.final_score,
                "quant_score":    ps.quant_score,
                "mirofish_score": ps.mirofish_score,
                "direction":      ps.direction,
                "strength":       ps.strength,
                "confidence":     ps.confidence,
                "dimensions": {
                    "technical":   ps.technical,
                    "momentum":    ps.momentum,
                    "cot":         ps.cot,
                    "carry":       ps.carry,
                    "macro_surp":  ps.macro_surp,
                    "crossasset":  ps.crossasset,
                    "retail_inv":  ps.retail_inv,
                },
            }
            for pair, ps in blended.items()
        },
        "mirofish_raw": mirofish_signals,
        "interview_results": interview_results,
    }

    report_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"  ✓ Report saved → {report_file}")
    return report_text


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="MiroFish Forex Weekly Signal Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # First run (auto-creates simulation):
  python forex/run_weekly.py

  # Custom pairs:
  python forex/run_weekly.py --pairs EURUSD GBPUSD USDJPY

  # Skip sim (env already running):
  python forex/run_weekly.py --no-sim

  # Re-use cached seed:
  python forex/run_weekly.py --no-fetch

  # Force full re-setup (wipe state):
  python forex/run_weekly.py --reset
        """
    )
    p.add_argument("--pairs",    nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--platform", type=str, default="reddit",
                   choices=["reddit", "twitter", "parallel"])
    p.add_argument("--rounds",   type=int, default=15)
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--no-sim",   action="store_true")
    p.add_argument("--reset",    action="store_true",
                   help="Wipe saved state and re-create simulation from scratch")
    p.add_argument("--output",   type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    print()
    print("=" * 65)
    print("  MIROFISH FOREX WEEKLY PIPELINE")
    print(f"  pairs    : {args.pairs}")
    print(f"  platform : {args.platform}")
    print(f"  rounds   : {args.rounds}")
    print("=" * 65)
    print()

    # ── Pre-flight ─────────────────────────────────────────────────────────────
    if not check_backend():
        print("ERROR: MiroFish backend not running.")
        print("  Start with:  cd MiroFish/backend && python run.py")
        sys.exit(1)
    _log("✓ Backend healthy")

    agents = json.loads(AGENTS_FILE.read_text(encoding="utf-8"))

    # ── Step 1: Fetch data ─────────────────────────────────────────────────────
    all_data: Dict[str, Any] = {}
    if not args.no_fetch:
        all_data = step_fetch_data(args.pairs)
    else:
        _log("Skipping data fetch (--no-fetch)")
        all_data = {"price": {}, "calendar": [], "cot": {}, "news": {}, "sentiment": {}, "crossasset": {}}

    # ── Step 2: Build seed ─────────────────────────────────────────────────────
    seed_result  = step_build_seed(args.pairs, all_data)
    week_context = seed_result["week_context"]
    seed_path    = seed_result["seed_path"]

    # ── Step 3: Resolve simulation_id ─────────────────────────────────────────
    if args.reset and STATE_FILE.exists():
        STATE_FILE.unlink()
        _log("State file removed (--reset)")

    sim_id = _load_state()

    if sim_id:
        _log(f"✓ Using saved simulation: {sim_id}")
    else:
        _log("No saved simulation — running first-time setup...")
        sim_id = step_setup_simulation(seed_path)
        if not sim_id:
            print("ERROR: Simulation setup failed. Check backend logs.")
            sys.exit(1)
        _save_state(sim_id)

    print(f"\n  sim_id   : {sim_id}\n")

    # ── Step 4: Start simulation ───────────────────────────────────────────────
    if not args.no_sim:
        ok = step_start_simulation(sim_id, args.platform, args.rounds)
        if not ok:
            print("ERROR: Simulation failed to start.")
            sys.exit(1)
        step_wait_for_rounds(sim_id, args.rounds, poll_interval=10)

    # ── Step 5: Wait for env_alive ─────────────────────────────────────────────
    env_ready = step_wait_for_env(sim_id, poll_interval=5, timeout=300)
    if not env_ready:
        print("ERROR: Simulation env not ready for interviews.")
        sys.exit(1)

    # ── Step 6: Batch interviews ───────────────────────────────────────────────
    _log("Running batch interviews...")
    interview_results = run_interviews(
        sim_id=sim_id,
        pairs=args.pairs,
        agents=agents,
        week_context=week_context,
    )
    if not interview_results:
        _log("WARNING: No interview results. Quant-only mode.")

    # ── Step 7: Quant scores ───────────────────────────────────────────────────
    quant_scores = step_compute_quant(args.pairs, all_data)

    # ── Step 8: Blend + report ─────────────────────────────────────────────────
    step_blend_and_report(
        pairs=args.pairs,
        interview_results=interview_results,
        quant_scores=quant_scores,
        price_data=all_data.get("price", {}),
        output_dir=args.output,
    )

    # ── Step 9: Close env ──────────────────────────────────────────────────────
    step_close_env(sim_id)

    _log("Pipeline complete.")
    print()


if __name__ == "__main__":
    main()
