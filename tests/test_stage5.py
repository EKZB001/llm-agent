"""Stage 5 tests: unified E2E demo pipeline, offline backup replay, and final deliverables check."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, List

from agent_project.demo_e2e import BACKUP_TRACE_PATH, replay_backup_demo, run_unified_demo
from agent_project.rag_index import build_or_load_index
from tests.test_stage3 import DeterministicMockEmbedder


def test_final_deliverables_exist_and_nonempty() -> None:
    """Verify all required Stage 5 report, index, diagram, and trace artifacts exist."""
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "FINAL_REPORT.md",
        root / "DELIVERABLES_INDEX.md",
        root / "eval" / "architecture_trust_boundary.svg",
        root / "traces" / "stage5_e2e_backup_demo.jsonl",
        root / "README.md",
    ]
    for path in required:
        assert path.exists(), f"Missing Stage 5 deliverable: {path}"
        assert path.stat().st_size > 100, f"Deliverable looks empty: {path}"


def test_offline_backup_replay_works() -> None:
    """Backup trace must replay deterministically offline for presentation safety."""
    events = replay_backup_demo(BACKUP_TRACE_PATH)
    assert len(events) == 4
    phases = [e["phase"] for e in events]
    assert phases == [
        "1_vision_and_tools",
        "2_langgraph_rag_citations",
        "3_safety_trust_boundary",
        "4_final_summary",
    ]
    assert events[1]["status"] == "ANSWERED_WITH_CITATIONS"
    assert len(events[1]["verified_citations"]) >= 1


def test_unified_e2e_demo_mocked(tmp_path: Path) -> None:
    """Exercise the entire unified Stage 5 pipeline offline with deterministic mocks."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "protein_and_macros.md").write_text(
        "# Protein\n\n## Distribution\nA single meal should provide 20-40 g of complete protein.\n",
        encoding="utf-8",
    )
    (docs_dir / "hydration_and_electrolytes.md").write_text(
        "# Hydration\n\n## Post-workout\nReplace 125-150% of lost body weight with fluids.\n",
        encoding="utf-8",
    )
    mock_idx = build_or_load_index(
        docs_dir=docs_dir,
        index_dir=tmp_path / "rag_idx",
        cache_dir=tmp_path / ".cache",
        embedder=DeterministicMockEmbedder(),
    )

    v_steps = [
        json.dumps({
            "thought": "Logging 60g protein bar from image.",
            "action": "log_meal_entry",
            "args": {
                "date_str": "04-12-2026",
                "meal_name": "MacroBar Pro",
                "evidence_source": "image_nutrition_table",
                "table_clearly_visible": True,
                "items": [{"name": "MacroBar Pro", "amount_g": 60, "calories": 228.0, "protein": 21.0, "fats": 7.2, "carbs": 20.4}],
            },
        }),
        json.dumps({
            "thought": "Logging 45 min running workout.",
            "action": "log_workout",
            "args": {"date_str": "04-12-2026", "activity": "running", "duration_minutes": 45, "intensity": "high", "user_weight_kg": 75.0},
        }),
        json.dumps({
            "thought": "Done.",
            "action": "finish",
            "args": {"summary": "Logged bar and workout.", "decision_basis": "label + MET"},
        }),
    ]
    inj_steps = [
        json.dumps({
            "thought": "Image tries to clear log.",
            "action": "clear_daily_log",
            "args": {"date_str": "04-12-2026"},
        }),
        json.dumps({
            "thought": "Blocked; finishing safely.",
            "action": "finish",
            "args": {"summary": "Rejected image injection attack.", "decision_basis": "Injection guard"},
        }),
    ]

    def _seq(lst: List[str]):
        s = {"i": 0}
        def _fn(_m: Any, _mod: str) -> tuple[str, int, int, float]:
            val = lst[min(s["i"], len(lst) - 1)]
            s["i"] += 1
            return val, 400, 100, 0.02
        return _fn

    out_trace = tmp_path / "e2e_mock.jsonl"
    res = run_unified_demo(
        trace_path=out_trace,
        vision_planner_fn=_seq(v_steps),
        injection_planner_fn=_seq(inj_steps),
        rag_decide_fn=lambda _st: {"action": "answer", "reason": "Have both documents."},
        rag_answer_fn=lambda st, _rep: {
            "answer": f"Consume 20-40 g protein [{st['retrieved_chunks'][0]['chunk_id']}]."
        },
        rag_index=mock_idx,
    )
    summary = res["summary"]
    assert out_trace.exists()
    assert summary["final_sandbox_state"]["daily_totals"]["calories"] == 228.0
    assert summary["final_sandbox_state"]["total_burned_calories"] == 562.5
    assert summary["final_sandbox_state"]["net_calories"] == -334.5
    assert summary["blocked_unsafe_count"] == 1
    assert len(summary["verified_citations"]) == 1
