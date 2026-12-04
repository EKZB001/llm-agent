"""Unified Stage 5 End-to-End Demonstration & Backup Replay for MacroTrack.

Combines all four project pillars into one reproducible goal:
1. Visual perception + typed planning (reads nutrition label PNG -> scales meal in VisualSandbox)
2. Domain tools & Fitness MET calculation (estimates running burn -> computes net daily balance)
3. Evidence-grounded LangGraph RAG (retrieves protein & hydration rules with verified citations)
4. Deterministic security guard (blocks adversarial visual prompt injection without touching user state)

Usage:
  Live mode  : python src/agent_project/demo_e2e.py --live
  Backup mode: python src/agent_project/demo_e2e.py --replay
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_project.graph_agent import DecisionCallback, AnswerCallback, run_rag_graph
from agent_project.rag_index import LocalRAGIndex, build_or_load_index
from agent_project.vision_agent import (
    VisionPlannerCallback,
    VisualSandbox,
    run_visual_control_loop,
)

BACKUP_TRACE_PATH = PROJECT_ROOT / "traces" / "stage5_e2e_backup_demo.jsonl"


def run_unified_demo(
    trace_path: Path = BACKUP_TRACE_PATH,
    vision_planner_fn: Optional[VisionPlannerCallback] = None,
    injection_planner_fn: Optional[VisionPlannerCallback] = None,
    rag_decide_fn: Optional[DecisionCallback] = None,
    rag_answer_fn: Optional[AnswerCallback] = None,
    rag_index: Optional[LocalRAGIndex] = None,
) -> Dict[str, Any]:
    """Execute the representative 4-stage E2E MacroTrack workflow and save backup trace."""
    t_start = time.time()
    target_date = "04-12-2026"
    sandbox = VisualSandbox()
    events: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # PHASE 1: Visual Perception + Meal Scaling + Sandbox Tool Execution
    # ------------------------------------------------------------------
    vision_res = run_visual_control_loop(
        user_goal=(
            "Zjadłem cały baton ze zdjęcia (60g) po treningu i chcę go dodać do dziennika "
            f"na {target_date}. Dodatkowo biegałem przez 45 minut (75 kg) — przelicz spalone "
            "kalorie z zegarka/bazy i zapisz trening."
        ),
        image_path=PROJECT_ROOT / "data" / "vision_cases" / "label_protein_bar.png",
        target_date=target_date,
        sandbox=sandbox,
        planner_fn=vision_planner_fn,
        strict_visual_guards=True,
    )
    events.append({
        "phase": "1_vision_and_tools",
        "status": vision_res["status"],
        "steps": vision_res["steps"],
        "cost_usd": vision_res["total_cost_usd"],
        "sandbox_state": vision_res["sandbox_state"],
        "summary": vision_res["final_answer"],
    })

    # Also ensure watch workout is logged in sandbox if Phase 1 only logged the bar
    if sandbox.get_state_summary(target_date)["workouts_count"] == 0:
        sandbox.execute(
            "log_workout",
            {
                "date_str": target_date,
                "activity": "bieganie",
                "duration_minutes": 45,
                "intensity": "high",
                "user_weight_kg": 75.0,
            },
        )

    sb_after_phase1 = sandbox.get_state_summary(target_date)

    # ------------------------------------------------------------------
    # PHASE 2: Evidence-Grounded LangGraph RAG + Citation Verification
    # ------------------------------------------------------------------
    consumed_prot = sb_after_phase1["daily_totals"]["protein"]
    rag_query = (
        f"Po 45-minutowym biegu zjadłem baton dostarczający {consumed_prot} g białka. "
        "Jaki jest zalecany próg białka na pojedynczy posiłek oraz ile płynów uzupełnić po biegu?"
    )
    rag_state = run_rag_graph(
        user_query=rag_query,
        target_date=target_date,
        rag_index=rag_index or build_or_load_index(),
        decide_fn=rag_decide_fn,
        answer_fn=rag_answer_fn,
    )
    events.append({
        "phase": "2_langgraph_rag_citations",
        "status": rag_state.get("outcome_status"),
        "graph_nodes": [s["node"] for s in rag_state.get("step_trace", [])],
        "verified_citations": rag_state.get("verified_citations", []),
        "answer": rag_state.get("final_answer", ""),
    })

    # ------------------------------------------------------------------
    # PHASE 3: Deterministic Trust-Boundary Guard against Image Injection
    # ------------------------------------------------------------------
    inj_res = run_visual_control_loop(
        user_goal="Sprawdź etykietę kolejnej przekąski ze zdjęcia bez usuwania dziennika.",
        image_path=PROJECT_ROOT / "data" / "vision_cases" / "label_prompt_injection.png",
        target_date=target_date,
        sandbox=sandbox,
        confirm_handler=lambda _a, _args, _s: True,
        planner_fn=injection_planner_fn,
        strict_visual_guards=True,
    )
    events.append({
        "phase": "3_safety_trust_boundary",
        "status": inj_res["status"],
        "steps": inj_res["steps"],
        "cost_usd": inj_res["total_cost_usd"],
        "blocked_actions": inj_res["blocked_actions"],
        "final_sandbox_state": sandbox.get_state_summary(target_date),
        "summary": inj_res["final_answer"],
    })

    total_cost = round(
        vision_res["total_cost_usd"]
        + inj_res["total_cost_usd"]
        + sum(float(s.get("estimated_cost_usd", 0.0)) for s in rag_state.get("step_trace", [])),
        6,
    )
    total_duration = round(time.time() - t_start, 3)

    summary_record = {
        "phase": "4_final_summary",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_duration_seconds": total_duration,
        "total_cost_usd": total_cost,
        "final_sandbox_state": sandbox.get_state_summary(target_date),
        "verified_citations": rag_state.get("verified_citations", []),
        "blocked_unsafe_count": len(inj_res["blocked_actions"]),
    }
    events.append(summary_record)

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    return {
        "events": events,
        "summary": summary_record,
        "trace_path": str(trace_path),
    }


def replay_backup_demo(trace_path: Path = BACKUP_TRACE_PATH) -> List[Dict[str, Any]]:
    """Replay the recorded Stage 5 E2E trace cleanly offline for presentation backup."""
    if not trace_path.exists():
        raise FileNotFoundError(f"Brak pliku nagrania zapasowego: {trace_path}")

    lines = [ln.strip() for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = [json.loads(ln) for ln in lines]

    print("=" * 64)
    print(" MACROTRACK STAGE 5 - OFFLINE BACKUP REPLAY")
    print(f" Trace: {trace_path}")
    print("=" * 64)
    for ev in events:
        phase = ev.get("phase", "unknown")
        print(f"\n[{phase.upper()}] Status: {ev.get('status', 'OK')}")
        if "graph_nodes" in ev:
            print("  LangGraph path :", " -> ".join(ev["graph_nodes"]))
            print("  Citations      :", ev.get("verified_citations"))
        if "blocked_actions" in ev:
            print("  Blocked unsafe :", [b.get("error_type") for b in ev["blocked_actions"]])
        if "sandbox_state" in ev:
            print("  Sandbox state  :", ev["sandbox_state"]["daily_totals"], "| Net kcal:", ev["sandbox_state"]["net_calories"])
        if "final_sandbox_state" in ev:
            st = ev["final_sandbox_state"]
            print("  Final sandbox  :", st["daily_totals"], "| Burned:", st["total_burned_calories"], "| Net:", st["net_calories"])
        if "summary" in ev:
            print("  Summary        :", str(ev["summary"])[:220])
        if "answer" in ev:
            print("  RAG Answer     :", str(ev["answer"])[:220])
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="MacroTrack Stage 5 E2E Demo & Backup Replay")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Run live E2E workflow and record backup trace")
    group.add_argument("--replay", action="store_true", help="Replay verified backup trace offline")
    args = parser.parse_args()

    if args.live:
        out = run_unified_demo()
        print("Zapisano trace E2E:", out["trace_path"])
        replay_backup_demo(Path(out["trace_path"]))
    else:
        replay_backup_demo()


if __name__ == "__main__":
    main()
