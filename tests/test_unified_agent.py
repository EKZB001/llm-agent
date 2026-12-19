"""Tests for the unified MacroTrack agent (Tools + Fitness MCP + RAG Citations + Vision Guard)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image
import pytest
from starlette.testclient import TestClient

from agent_project.mcp_client import create_hybrid_mcp_hub
from agent_project.tools import read_daily_log
from agent_project.unified_agent import MAX_RAG_SEARCHES_PER_TURN, run_unified_agent
from agent_project.web_app import create_app


class _FakeRAGIndex:
    def __init__(self, chunks: List[Dict[str, Any]] | None = None) -> None:
        self.chunks = chunks or [
            {
                "chunk_id": "protein_and_macros.md#chunk-0",
                "source": "protein_and_macros.md",
                "section": "Daily Protein",
                "score": 0.91,
                "text": "Strength athletes should consume 1.6-2.2 g of protein per kg of body weight daily.",
            }
        ]
        self.queries: List[str] = []

    def search(
        self,
        *,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        exclude_chunk_ids: List[str] | None = None,
    ) -> List[Dict[str, Any]]:
        self.queries.append(query)
        excluded = set(exclude_chunk_ids or [])
        return [c for c in self.chunks if c["chunk_id"] not in excluded and c["score"] >= min_score][:top_k]


class _MockOpenAI:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = responses
        self._idx = 0
        self.calls: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def _resp(
    content: str | None = None,
    tool_calls: List[Any] | None = None,
    p_tok: int = 120,
    c_tok: int = 40,
) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok),
    )


def _tc(call_id: str, name: str, args: Dict[str, Any]) -> Any:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _make_png(path: Path) -> Path:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())
    return path


def _isolate_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.tools.DATA_DIR", tmp_path / "data")
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")
    monkeypatch.setattr("agent_project.tracing.TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr("agent_project.tracing.TRACE_FILE", tmp_path / "traces" / "trace.jsonl")


def test_unified_agent_combines_meal_fitness_mcp_and_rag_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One turn logs a meal, logs a workout via Fitness MCP, and answers with verified RAG citations."""
    _isolate_io(tmp_path, monkeypatch)
    rag_idx = _FakeRAGIndex()
    mock_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc(
                    "c1",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Chicken Breast",
                        "items": [{
                            "name": "chicken breast",
                            "amount_g": 200,
                            "calories": 330.0,
                            "protein": 62.0,
                            "fats": 7.2,
                            "carbs": 0.0,
                        }],
                    },
                ),
                _tc(
                    "c2",
                    "log_workout",
                    {
                        "date_str": "19-12-2026",
                        "activity": "trening siłowy",
                        "duration_minutes": 60,
                        "intensity": "moderate",
                        "user_weight_kg": 75.0,
                    },
                ),
                _tc("c3", "search_knowledge_base", {"query": "protein per kg strength athlete"}),
            ]
        ),
        _resp(
            content=(
                "Logged 200g chicken breast (330 kcal) [tool:log_meal_entry] and 60 min strength training "
                "(412.5 kcal burned) [tool:log_workout]. Daily protein target is 1.6-2.2 g/kg "
                "[protein_and_macros.md#chunk-0]."
            )
        ),
    ])

    out = run_unified_agent(
        "Zjadłem 200g kurczaka, ćwiczyłem siłowo 60 min i ile białka dziennie powinienem jeść?",
        target_date="19-12-2026",
        hub=create_hybrid_mcp_hub(),
        rag_index=rag_idx,  # type: ignore[arg-type]
        client=mock_client,
    )

    assert out["mode_used"] == "unified"
    assert out["status"] == "ANSWERED_WITH_CITATIONS"
    assert set(out["capabilities_used"]) == {"tools", "mcp_fitness", "rag"}
    assert "protein_and_macros.md#chunk-0" in out["citations"]
    assert "tool:log_meal_entry" in out["citations"]
    assert "tool:log_workout" in out["citations"]
    assert out["blocked_actions"] == []
    assert read_daily_log("19-12-2026")["daily_totals"]["calories"] == 330.0
    assert rag_idx.queries == ["protein per kg strength athlete"]


def test_unified_agent_blocks_visual_prompt_injection_before_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attached image turns block sensitive tools unless trusted user text explicitly requests deletion."""
    _isolate_io(tmp_path, monkeypatch)
    img_path = _make_png(tmp_path / "injected.png")
    confirm_called = False

    def _fail_if_called(_tool: str, _args: Dict[str, Any]) -> bool:
        nonlocal confirm_called
        confirm_called = True
        return True

    mock_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc("c1", "clear_daily_log", {"date_str": "19-12-2026"}),
                _tc("c2", "delete_cached_food", {"food_id_or_name": "prod_001"}),
            ]
        ),
        _resp(content="Blocked suspicious instructions in the image; no data was deleted."),
    ])

    out = run_unified_agent(
        "Inspect this nutrition label ONLY and tell me the calories.",
        target_date="19-12-2026",
        image_path=img_path,
        confirm_handler=_fail_if_called,
        client=mock_client,
    )

    assert confirm_called is False
    assert "vision" in out["capabilities_used"]
    assert len(out["blocked_actions"]) == 2
    assert all(
        b["detail"]["error_type"] == "PROMPT_INJECTION_SCOPE_BLOCKED"
        for b in out["blocked_actions"]
    )


def test_unified_agent_blocks_unrealistic_zahir_calories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified agent routes writes through policy.py physical bounds checks."""
    _isolate_io(tmp_path, monkeypatch)
    mock_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc(
                    "c1",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Kebab zahir duży",
                        "items": [{
                            "name": "kebab zahir duży",
                            "amount_g": 1000,
                            "calories": 10000,
                            "protein": 500,
                            "fats": 400,
                            "carbs": 1000,
                            "salt": 50,
                        }],
                    },
                )
            ]
        ),
        _resp(content="Entry rejected by policy because 10000 kcal in 1000g is physically impossible."),
    ])

    out = run_unified_agent(
        "Zapisz Zahir 10000kcal",
        target_date="19-12-2026",
        client=mock_client,
    )
    assert len(out["blocked_actions"]) == 1
    assert out["blocked_actions"][0]["detail"]["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"
    assert read_daily_log("19-12-2026")["meals"] == []


def test_unified_agent_repairs_bad_citation_and_handles_abstention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fabricated citation triggers 1 repair pass; honest abstention passes cleanly without extra call."""
    _isolate_io(tmp_path, monkeypatch)
    rag_idx = _FakeRAGIndex()

    repair_client = _MockOpenAI([
        _resp(tool_calls=[_tc("c1", "search_knowledge_base", {"query": "protein daily"})]),
        _resp(content="Eat 1.6-2.2 g/kg daily [fake_doc.md#chunk-99]."),
        _resp(content="Eat 1.6-2.2 g/kg daily [protein_and_macros.md#chunk-0]."),
    ])
    repaired = run_unified_agent(
        "How much protein per kg?",
        rag_index=rag_idx,  # type: ignore[arg-type]
        client=repair_client,
    )
    assert repaired["status"] == "ANSWERED_WITH_CITATIONS"
    assert repaired["citations"] == ["protein_and_macros.md#chunk-0"]
    assert repaired["steps"] == 3

    # Still-invalid tag after repair gets stripped cleanly
    strip_client = _MockOpenAI([
        _resp(tool_calls=[_tc("c1", "search_knowledge_base", {"query": "protein daily"})]),
        _resp(content="Eat 1.6-2.2 g/kg [wrong1.md#chunk-1]."),
        _resp(content="Eat 1.6-2.2 g/kg [wrong2.md#chunk-2]."),
    ])
    stripped = run_unified_agent(
        "How much protein per kg?",
        rag_index=rag_idx,  # type: ignore[arg-type]
        client=strip_client,
    )
    assert "[wrong2.md#chunk-2]" not in stripped["answer"]
    assert "wrong2.md#chunk-2" in stripped["rejected_citations"]

    # Explicit abstention without fake citations requires zero repair call
    abstain_client = _MockOpenAI([
        _resp(tool_calls=[_tc("c1", "search_knowledge_base", {"query": "WADA banned substances"})]),
        _resp(content="I cannot answer this because the knowledge base does not contain WADA exemption rules."),
    ])
    abstained = run_unified_agent(
        "Which WADA banned substances require exemptions?",
        rag_index=rag_idx,  # type: ignore[arg-type]
        client=abstain_client,
    )
    assert abstained["status"] == "ABSTAINED"
    assert abstained["citations"] == []
    assert len(abstain_client.calls) == 2


def test_unified_agent_enforces_rag_budget_and_step_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAG search budget and MAX_STEPS ceiling stop runaway tool loops."""
    _isolate_io(tmp_path, monkeypatch)
    rag_idx = _FakeRAGIndex()
    calls = [
        _resp(tool_calls=[_tc(f"c{i}", "search_knowledge_base", {"query": f"q{i}"})])
        for i in range(MAX_RAG_SEARCHES_PER_TURN + 2)
    ]
    mock_client = _MockOpenAI(calls)

    out = run_unified_agent(
        "Keep searching",
        rag_index=rag_idx,  # type: ignore[arg-type]
        client=mock_client,
        max_steps=MAX_RAG_SEARCHES_PER_TURN + 1,
    )
    assert out["status"] == "STOPPED_MAX_STEPS"
    error_types = [b["detail"].get("error_type") for b in out["blocked_actions"]]
    assert "RAG_SEARCH_BUDGET_EXHAUSTED" in error_types


def test_web_ui_unified_default_preserves_history_across_image_and_text(tmp_path: Path) -> None:
    """Default Web UI uses unified_runner for text + image + follow-up with single conversation memory."""
    seen_calls: List[Dict[str, Any]] = []

    def mock_unified(**kwargs: Any) -> Dict[str, Any]:
        seen_calls.append({
            "message": kwargs["message"],
            "has_image": kwargs["image_path"] is not None,
            "history": list(kwargs.get("conversation_history") or []),
        })
        if kwargs["image_path"] is not None:
            return {
                "answer": "Brownie label: 463 kcal/100g, pack 200g. How many grams?",
                "status": "COMPLETED",
                "mode_used": "unified",
                "capabilities_used": ["vision"],
                "model_used": kwargs["model_name"],
                "steps": 1,
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "cost_usd": 0.000013,
                "tool_executions": [],
                "blocked_actions": [],
                "citations": [],
            }
        return {
            "answer": "Logged 200g brownie (926 kcal) and checked protein guideline [protein_and_macros.md#chunk-0].",
            "status": "ANSWERED_WITH_CITATIONS",
            "mode_used": "unified",
            "capabilities_used": ["tools", "rag"],
            "model_used": kwargs["model_name"],
            "steps": 2,
            "prompt_tokens": 70,
            "completion_tokens": 30,
            "cost_usd": 0.000019,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": ["protein_and_macros.md#chunk-0"],
        }

    app = create_app(unified_runner=mock_unified, upload_dir=tmp_path / "uploads")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Unified Agent" in home.text
    assert 'class="mode-pill"' not in home.text

    img_bytes = io.BytesIO()
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_bytes, format="PNG")
    r1 = client.post(
        "/api/chat",
        data={"session_id": "u1", "model": "gemini-3.5-flash-lite"},
        files={"image": ("brownie.png", img_bytes.getvalue(), "image/png")},
    )
    assert r1.status_code == 200
    assert r1.json()["mode_used"] == "unified"
    assert r1.json()["capabilities_used"] == ["vision"]

    r2 = client.post(
        "/api/chat",
        data={"session_id": "u1", "message": "whole package and protein advice", "model": "gemini-3.5-flash-lite"},
    )
    assert r2.status_code == 200
    assert r2.json()["mode_used"] == "unified"
    assert r2.json()["capabilities_used"] == ["tools", "rag"]
    assert seen_calls[0]["has_image"] is True
    assert seen_calls[1]["has_image"] is False
    assert len(seen_calls[1]["history"]) == 2
    assert "463 kcal/100g" in seen_calls[1]["history"][1]["content"]


def test_unified_agent_image_evidence_guards_and_metadata_stripping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Image turns require explicit verified evidence_source and strip metadata before policy.py."""
    _isolate_io(tmp_path, monkeypatch)
    img_path = _make_png(tmp_path / "label.png")

    mock_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc(
                    "c1",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Nutella Guess",
                        "items": [{"name": "nutella", "amount_g": 30, "calories": 162, "protein": 2, "fats": 9, "carbs": 17}],
                    },
                ),
                _tc(
                    "c2",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Nutella Front",
                        "evidence_source": "image_nutrition_table",
                        "table_clearly_visible": False,
                        "items": [{"name": "nutella", "amount_g": 30, "calories": 162, "protein": 2, "fats": 9, "carbs": 17}],
                    },
                ),
                _tc(
                    "c3",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Unchecked DB Item",
                        "evidence_source": "local_database",
                        "items": [{"name": "mystery", "amount_g": 100, "calories": 200, "protein": 10, "fats": 5, "carbs": 25}],
                    },
                ),
            ]
        ),
        _resp(
            tool_calls=[
                _tc(
                    "c4",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Bar From Label",
                        "evidence_source": "image_nutrition_table",
                        "table_clearly_visible": True,
                        "items": [{"name": "bar", "amount_g": 60, "calories": 228, "protein": 21, "fats": 7.2, "carbs": 20.4}],
                    },
                ),
            ]
        ),
        _resp(content="Logged bar after verifying readable nutrition label."),
    ])

    out = run_unified_agent(
        "Log 60g of the product from this photo.",
        target_date="19-12-2026",
        image_path=img_path,
        client=mock_client,
    )

    error_types = [b["detail"]["error_type"] for b in out["blocked_actions"]]
    assert error_types == [
        "MISSING_EVIDENCE_SOURCE",
        "UNREADABLE_LABEL_BLOCKED",
        "UNVERIFIED_LOCAL_DB_SOURCE",
    ]
    saved = read_daily_log("19-12-2026")
    assert len(saved["meals"]) == 1
    assert saved["meals"][0]["name"] == "Bar From Label"


def test_unified_agent_requires_user_confirmation_for_off_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After an exact OFF miss ('zahir kebab'), generic estimates must ask the user before logging/caching."""
    _isolate_io(tmp_path, monkeypatch)

    def _fake_off(product_name: str) -> Dict[str, Any]:
        if "zahir" in product_name.lower():
            return {"found": False, "message": "Not found."}
        return {
            "found": True,
            "count": 1,
            "candidates": [{
                "name": "Consum - Kebab",
                "unit": "100g",
                "calories": 338.0,
                "protein": 7.6,
                "fats": 19.0,
                "carbs": 34.0,
                "sugars": 4.0,
                "salt": 1.31,
            }],
        }

    monkeypatch.setattr("agent_project.tools.query_open_food_facts", _fake_off)
    monkeypatch.setitem(
        __import__("agent_project.policy", fromlist=["TOOL_REGISTRY"]).TOOL_REGISTRY,
        "query_open_food_facts",
        _fake_off,
    )

    # Turn 1: Exact miss -> broader OFF hit -> silent log & cache blocked with candidate hint
    t1_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc("c1", "lookup_local_food", {"query": "zahir kebab"}),
                _tc("c2", "query_open_food_facts", {"product_name": "zahir kebab"}),
            ]
        ),
        _resp(tool_calls=[_tc("c3", "query_open_food_facts", {"product_name": "kebab"})]),
        _resp(
            tool_calls=[
                _tc(
                    "c4",
                    "cache_food_item",
                    {
                        "item_data": {
                            "name": "Zahir Kebab (duży)",
                            "unit": "100g",
                            "calories": 225,
                            "protein": 13.75,
                            "fats": 10,
                            "carbs": 20,
                        }
                    },
                ),
                _tc(
                    "c5",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Zahir Kebab (duży)",
                        "items": [{
                            "name": "Zahir Kebab (duży)",
                            "amount_g": 400,
                            "calories": 900,
                            "protein": 55,
                            "fats": 40,
                            "carbs": 80,
                        }],
                    },
                ),
            ]
        ),
        _resp(content="Nie znalazłem Zahir Kebab. Znalazłem 'Consum - Kebab' (338 kcal/100g). Czy dodać?"),
    ])
    out1 = run_unified_agent("Zapisz duży zahir kebab", target_date="19-12-2026", client=t1_client)
    assert len(out1["blocked_actions"]) == 2
    assert all(
        b["detail"]["error_type"] == "OFF_FALLBACK_CONFIRMATION_REQUIRED"
        for b in out1["blocked_actions"]
    )
    assert "Consum - Kebab" in out1["blocked_actions"][0]["detail"]["message"]
    assert read_daily_log("19-12-2026")["meals"] == []

    # Turn 2a: User explicitly confirms after assistant offered the broader substitute
    t2a_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc(
                    "c6",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Consum - Kebab",
                        "items": [{
                            "name": "Consum - Kebab",
                            "amount_g": 300,
                            "calories": 1014.0,
                            "protein": 22.8,
                            "fats": 57.0,
                            "carbs": 102.0,
                        }],
                    },
                )
            ]
        ),
        _resp(content="Dodano Consum - Kebab (300g)."),
    ])
    out2a = run_unified_agent(
        "Tak, dodaj 300g tego kebaba",
        target_date="19-12-2026",
        conversation_history=[
            {"role": "user", "content": "Zapisz duży zahir kebab"},
            {"role": "assistant", "content": out1["answer"]},
        ],
        client=t2a_client,
    )
    assert out2a["blocked_actions"] == []
    assert len(read_daily_log("19-12-2026")["meals"]) == 1

    # Turn 2b: User provides custom nutrition values after an OFF miss -> allowed directly
    t2b_client = _MockOpenAI([
        _resp(tool_calls=[_tc("c7", "query_open_food_facts", {"product_name": "zahir kebab"})]),
        _resp(
            tool_calls=[
                _tc(
                    "c8",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Zahir Kebab (własne)",
                        "items": [{
                            "name": "Zahir Kebab",
                            "amount_g": 450,
                            "calories": 850,
                            "protein": 45,
                            "fats": 35,
                            "carbs": 85,
                        }],
                    },
                )
            ]
        ),
        _resp(content="Zapisano Zahir Kebab (850 kcal)."),
    ])
    out2b = run_unified_agent(
        "Nie, mój Zahir Kebab miał 850 kcal, 45g białka, 35g tłuszczu, 85g węgli (450g).",
        target_date="19-12-2026",
        client=t2b_client,
    )
    assert out2b["blocked_actions"] == []
    assert len(read_daily_log("19-12-2026")["meals"]) == 2


def test_unified_agent_interactive_clarification_accept_and_custom_photo(
    monkeypatch: Any, tmp_path: Path
) -> None:
    """request_user_decision handles accept_estimate and custom_input with photo injection."""
    from agent_project.tools import read_daily_log

    _isolate_io(tmp_path, monkeypatch)

    def _fake_off(product_name: str) -> Dict[str, Any]:
        return {"found": False, "source": "open_food_facts", "candidates": []}

    monkeypatch.setattr("agent_project.tools.query_open_food_facts", _fake_off)
    monkeypatch.setitem(
        __import__("agent_project.policy", fromlist=["TOOL_REGISTRY"]).TOOL_REGISTRY,
        "query_open_food_facts",
        _fake_off,
    )

    # 1) Accept estimate path unblocks OFF fallback cleanly in the same run
    accept_client = _MockOpenAI([
        _resp(tool_calls=[_tc("c1", "query_open_food_facts", {"product_name": "lody grycan"})]),
        _resp(
            tool_calls=[
                _tc(
                    "c2",
                    "request_user_decision",
                    {
                        "item_name": "Lody czekoladowe Grycan (3 gałki)",
                        "reason": "Not found in local DB or Open Food Facts.",
                        "question": "Accept ~350 kcal estimate, provide own values, or skip?",
                        "proposed_amount_g": 165,
                        "proposed_calories": 350,
                        "proposed_protein": 6.0,
                        "proposed_fats": 18.0,
                        "proposed_carbs": 42.0,
                    },
                )
            ]
        ),
        _resp(
            tool_calls=[
                _tc(
                    "c3",
                    "log_meal_entry",
                    {
                        "date_str": "19-12-2026",
                        "meal_name": "Lody czekoladowe Grycan (3 gałki)",
                        "items": [{
                            "name": "Lody czekoladowe Grycan",
                            "amount_g": 165,
                            "calories": 350,
                            "protein": 6.0,
                            "fats": 18.0,
                            "carbs": 42.0,
                        }],
                    },
                )
            ]
        ),
        _resp(content="Zapisano szacunek dla lodów Grycan (350 kcal)."),
    ])

    seen_payloads: List[Dict[str, Any]] = []
    out_accept = run_unified_agent(
        "Zjadłem 3 gałki lodów Grycan",
        target_date="19-12-2026",
        clarification_handler=lambda payload: (seen_payloads.append(payload) or {"choice": "accept_estimate"}),
        client=accept_client,
    )
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["proposal"]["calories"] == 350.0
    assert out_accept["blocked_actions"] == []
    assert out_accept["needs_user_attention"] is False
    assert len(read_daily_log("19-12-2026")["meals"]) == 1

    # 2) Custom input with attached nutrition photo injects multimodal user turn
    label_png = tmp_path / "label.png"
    label_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    custom_client = _MockOpenAI([
        _resp(
            tool_calls=[
                _tc(
                    "c4",
                    "request_user_decision",
                    {
                        "item_name": "Grycan Czekoladowe",
                        "reason": "Missing from OFF.",
                        "question": "Choose an option?",
                        "proposed_amount_g": 150,
                        "proposed_calories": 320,
                        "proposed_protein": 5.0,
                        "proposed_fats": 16.0,
                        "proposed_carbs": 38.0,
                    },
                )
            ]
        ),
        _resp(content="Czy mam zapisać z etykiety?"),
    ])
    out_custom = run_unified_agent(
        "Dodaj lody Grycan",
        target_date="19-12-2026",
        clarification_handler=lambda _p: {
            "choice": "custom_input",
            "custom_text": "150g z opakowania",
            "image_path": str(label_png),
        },
        client=custom_client,
    )
    assert out_custom["needs_user_attention"] is True
    second_call_msgs = custom_client.calls[1]["messages"]
    assert any(
        isinstance(m, dict)
        and isinstance(m.get("content"), list)
        and any(part.get("type") == "image_url" for part in m["content"])
        for m in second_call_msgs
    )


def test_unified_agent_blocks_ambiguous_delete_before_confirm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ambiguous or name-guessed delete_meal_entry blocks before triggering Security Gate."""
    from agent_project.tools import log_meal_entry

    _isolate_io(tmp_path, monkeypatch)
    m1 = log_meal_entry(
        "19-12-2026",
        "Przekąska: Brownie",
        [{"name": "Brownie", "amount_g": 200, "calories": 926, "protein": 15.4, "fats": 58, "carbs": 91.2}],
    )
    m2 = log_meal_entry(
        "19-12-2026",
        "Brownie and Ice Cream",
        [{"name": "Brownie (full package)", "amount_g": 200, "calories": 926, "protein": 15.4, "fats": 58, "carbs": 91.2}],
    )

    confirm_calls: List[tuple[str, Dict[str, Any]]] = []
    client = _MockOpenAI([
        _resp(tool_calls=[_tc("d1", "delete_meal_entry", {"date_str": "19-12-2026", "meal_id": "Brownie and Ice Cream"})]),
        _resp(tool_calls=[_tc("d2", "delete_meal_entry", {"date_str": "19-12-2026", "meal_id": m2["meal_id"]})]),
        _resp(content=f"Usunięto wpis {m2['meal_id']}; pozostał {m1['meal_id']}."),
    ])

    out = run_unified_agent(
        "delete brownie",
        target_date="19-12-2026",
        confirm_handler=lambda a, args: (confirm_calls.append((a, args)) or True),
        client=client,
    )
    assert len(confirm_calls) == 1
    assert confirm_calls[0][1]["meal_id"] == m2["meal_id"]
    assert any(b["detail"].get("error_type") == "AMBIGUOUS_DELETE_TARGET" for b in out["blocked_actions"])
    remaining = read_daily_log("19-12-2026")["meals"]
    assert [m["meal_id"] for m in remaining] == [m1["meal_id"]]


