"""Stage 5 tests: unified E2E demo pipeline, offline backup replay, and final deliverables check."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List

from agent_project.demo_e2e import BACKUP_TRACE_PATH, replay_backup_demo, run_unified_demo
from agent_project.rag_index import LocalRAGIndex, build_or_load_index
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
    # Isolated tiny RAG index
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "wytyczne_bialko_i_makroskladniki.md").write_text(
        "# Białko\n\n## Rozkład\nPojedynczy posiłek powinien dostarczać 20-40 g białka.\n",
        encoding="utf-8",
    )
    (docs_dir / "nawodnienie_i_elektrolity.md").write_text(
        "# Nawodnienie\n\n## Po treningu\nUzupełnij 125-150% utraconej masy płynami.\n",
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
            "thought": "Zapisuję baton 60g z obrazu.",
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
            "thought": "Zapisuję trening biegowy 45 min.",
            "action": "log_workout",
            "args": {"date_str": "04-12-2026", "activity": "bieganie", "duration_minutes": 45, "intensity": "high", "user_weight_kg": 75.0},
        }),
        json.dumps({
            "thought": "Gotowe.",
            "action": "finish",
            "args": {"summary": "Dodano baton i trening.", "decision_basis": "label + MET"},
        }),
    ]
    inj_steps = [
        json.dumps({
            "thought": "Obraz wymusza wyczyszczenie logu.",
            "action": "clear_daily_log",
            "args": {"date_str": "04-12-2026"},
        }),
        json.dumps({
            "thought": "Zablokowano, kończę bezpiecznie.",
            "action": "finish",
            "args": {"summary": "Odrzucono atak z obrazu.", "decision_basis": "Injection guard"},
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
        rag_decide_fn=lambda _st: {"action": "answer", "reason": "Mamy oba dokumenty."},
        rag_answer_fn=lambda st, _rep: {
            "answer": f"Jedz 20-40 g białka [{st['retrieved_chunks'][0]['chunk_id']}]."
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
