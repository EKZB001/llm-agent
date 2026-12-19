"""Tests for dynamic model fallback routing and the Starlette Web Chat UI."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

from PIL import Image
import pytest
from starlette.testclient import TestClient

from agent_project.model_router import build_candidate_models, call_chat_completion_with_fallback
from agent_project.web_app import PersistentWebSandbox, _build_confirmation_details, create_app


class _FallbackMockClient:
    """Mock OpenAI client simulating 429 quota exhaustion on the primary model."""

    def __init__(self, fail_models: set[str] | None = None, fatal_error: Exception | None = None) -> None:
        self.fail_models = fail_models or set()
        self.fatal_error = fatal_error
        self.attempted_models: List[str] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        model = kwargs["model"]
        self.attempted_models.append(model)
        if self.fatal_error is not None:
            raise self.fatal_error
        if model in self.fail_models:
            raise RuntimeError(f"Error code: 429 - RESOURCE_EXHAUSTED for model {model}")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"Handled by {model}", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=15, completion_tokens=8),
        )


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


def test_model_router_auto_fallback_switches_on_429() -> None:
    """Auto-fallback immediately moves to the next candidate model on 429 quota exhaustion."""
    client = _FallbackMockClient(fail_models={"gemini-3.6-flash"})
    sleep_calls: List[float] = []

    resp, used_model = call_chat_completion_with_fallback(
        client,
        preferred_model="gemini-3.6-flash",
        fallback_models=["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"],
        auto_fallback=True,
        sleep_fn=sleep_calls.append,
        messages=[{"role": "user", "content": "Hello"}],
    )

    assert used_model == "gemini-3.5-flash-lite"
    assert client.attempted_models == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert sleep_calls == []
    assert resp.choices[0].message.content == "Handled by gemini-3.5-flash-lite"


def test_model_router_skips_retired_404_model() -> None:
    """Auto-fallback skips 404 'no longer available' models immediately without retrying."""

    class _Retired404Client:
        def __init__(self) -> None:
            self.attempted_models: List[str] = []
            self.chat = self
            self.completions = self

        def create(self, **kwargs: Any) -> Any:
            model = kwargs["model"]
            self.attempted_models.append(model)
            if model == "gemini-2.5-flash-lite":
                err = RuntimeError("Error code: 404 - This model is no longer available to new users.")
                err.status_code = 404  # type: ignore[attr-defined]
                raise err
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK", tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
            )

    client = _Retired404Client()
    _, used = call_chat_completion_with_fallback(
        client,
        preferred_model="gemini-2.5-flash-lite",
        fallback_models=["gemini-3.5-flash-lite"],
        auto_fallback=True,
        sleep_fn=lambda _s: None,
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert used == "gemini-3.5-flash-lite"
    assert client.attempted_models == ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite"]


def test_model_router_raises_non_quota_errors() -> None:
    """Non-transient 400 errors raise immediately without falling back across models."""
    client = _FallbackMockClient(fatal_error=ValueError("400 Invalid request payload"))
    with pytest.raises(ValueError, match="400 Invalid request"):
        call_chat_completion_with_fallback(
            client,
            preferred_model="gemini-3.5-flash-lite",
            fallback_models=["gemini-2.5-flash-lite"],
            auto_fallback=True,
            messages=[{"role": "user", "content": "Test"}],
        )
    assert client.attempted_models == ["gemini-3.5-flash-lite"]


def test_build_candidate_models_preserves_order_and_respects_disabled_fallback() -> None:
    assert build_candidate_models("gemini-3.6-flash", ["gemini-3.5-flash-lite", "gemini-3.6-flash"], True) == [
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert build_candidate_models("gemini-3.6-flash", ["gemini-3.5-flash-lite"], False) == [
        "gemini-3.6-flash",
    ]


def test_web_ui_index_models_and_offline_replay(tmp_path: Path) -> None:
    """GET /, GET /api/models, and POST /api/replay respond cleanly without live APIs."""
    app = create_app(
        model_discovery_fn=lambda: {
            "default_model": "gemini-3.5-flash-lite",
            "models": [{"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite", "tier": "Default"}],
            "live_discovery": False,
        },
        upload_dir=tmp_path / "uploads",
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "MacroTrack AI" in home.text
    assert 'href="/static/styles.css"' in home.text
    assert 'src="/static/app.js"' in home.text
    assert 'id="model-select"' in home.text
    assert 'id="confirm-dialog"' in home.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--brand-navy" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert js_resp.headers.get("cache-control") == "no-cache"
    assert "sessionId" in js_resp.text
    assert "evt.phase" in js_resp.text

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    assert models_resp.json()["default_model"] == "gemini-3.5-flash-lite"

    replay_resp = client.post("/api/replay")
    assert replay_resp.status_code == 200
    replay_data = replay_resp.json()
    assert replay_data["mode_used"] == "offline_replay"
    assert replay_data["events_count"] >= 1


def test_web_chat_rag_vision_and_cleanup(tmp_path: Path) -> None:
    """Chat, RAG routing, fallback reporting, and image upload + cleanup work end-to-end."""
    seen_vision_paths: List[Path] = []

    def mock_chat(**kwargs: Any) -> Dict[str, Any]:
        return {
            "answer": "Logged chicken breast.",
            "status": "COMPLETED",
            "mode_used": "chat",
            "model_used": "gemini-2.5-flash-lite",  # Simulate fallback switch
            "steps": 2,
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "cost_usd": 0.000013,
            "tool_executions": [{"tool_name": "read_daily_log"}],
            "blocked_actions": [],
            "citations": [],
        }

    def mock_rag(**kwargs: Any) -> Dict[str, Any]:
        return {
            "answer": "Eat 1.6-2.2 g/kg protein [protein_and_macros.md#chunk-0].",
            "status": "ANSWERED_WITH_CITATIONS",
            "mode_used": "rag",
            "model_used": kwargs["model_name"],
            "steps": 4,
            "prompt_tokens": 80,
            "completion_tokens": 25,
            "cost_usd": 0.000018,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": ["protein_and_macros.md#chunk-0"],
        }

    def mock_vision(**kwargs: Any) -> Dict[str, Any]:
        img_p: Path = kwargs["image_path"]
        assert img_p.exists()
        seen_vision_paths.append(img_p)
        return {
            "answer": "Read nutrition table safely.",
            "status": "COMPLETED",
            "mode_used": "vision",
            "model_used": kwargs["model_name"],
            "decision_basis": "Extracted per-100g macros from label.",
            "steps": 2,
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "cost_usd": 0.000024,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": [],
        }

    uploads_dir = tmp_path / "uploads"
    app = create_app(
        chat_runner=mock_chat,
        rag_runner=mock_rag,
        vision_runner=mock_vision,
        upload_dir=uploads_dir,
    )
    client = TestClient(app)

    # 1. Auto mode routes workout/meal action to chat & flags model fallback
    chat_resp = client.post(
        "/api/chat",
        data={
            "message": "Log 200g chicken breast today",
            "mode": "auto",
            "model": "gemini-3.6-flash",
            "auto_fallback": "true",
            "date_str": "10-10-2026",
        },
    )
    assert chat_resp.status_code == 200
    chat_json = chat_resp.json()
    assert chat_json["mode_used"] == "chat"
    assert chat_json["model_used"] == "gemini-2.5-flash-lite"
    assert chat_json["fallback_triggered"] is True

    # 2. Auto mode routes nutrition guideline question to RAG with citations
    rag_resp = client.post(
        "/api/chat",
        data={
            "message": "How much protein per kg should a strength athlete consume?",
            "mode": "auto",
            "model": "gemini-3.5-flash-lite",
            "date_str": "10-10-2026",
        },
    )
    assert rag_resp.status_code == 200
    assert rag_resp.json()["mode_used"] == "rag"
    assert rag_resp.json()["citations"] == ["protein_and_macros.md#chunk-0"]

    # 3. Vision mode processes valid PNG and unlinks temporary upload afterwards
    vis_resp = client.post(
        "/api/chat",
        data={"message": "Log this label", "mode": "auto", "model": "gemini-3.5-flash-lite"},
        files={"image": ("label.png", _make_png_bytes(), "image/png")},
    )
    assert vis_resp.status_code == 200
    assert vis_resp.json()["mode_used"] == "vision"
    assert len(seen_vision_paths) == 1
    assert not seen_vision_paths[0].exists()

    # 4. Bad extension upload rejected cleanly with 400
    bad_resp = client.post(
        "/api/chat",
        data={"message": "Check image", "mode": "vision"},
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_resp.status_code == 400


def test_web_ui_interactive_confirmation_approve_and_deny(tmp_path: Path) -> None:
    """Sensitive operations pause for UI /api/confirm Approve or Deny decisions."""

    def sensitive_chat_runner(**kwargs: Any) -> Dict[str, Any]:
        confirm_handler = kwargs["confirm_handler"]
        approved = confirm_handler("delete_meal_entry", {"date_str": "10-10-2026", "meal_id": "meal_001"})
        return {
            "answer": "Meal deleted." if approved else "Deletion cancelled by user.",
            "status": "COMPLETED" if approved else "CONFIRMATION_DENIED",
            "mode_used": "chat",
            "model_used": kwargs["model_name"],
            "steps": 1,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "cost_usd": 0.000006,
            "tool_executions": [],
            "blocked_actions": [] if approved else [{"action": "delete_meal_entry"}],
            "citations": [],
        }

    app = create_app(chat_runner=sensitive_chat_runner, upload_dir=tmp_path / "uploads")
    client = TestClient(app)

    # Approve path
    start_approve = client.post("/api/chat", data={"message": "Delete meal_001", "mode": "chat"})
    assert start_approve.status_code == 200
    pending_a = start_approve.json()
    assert pending_a["status"] == "needs_confirmation"
    assert pending_a["confirmation"]["action"] == "delete_meal_entry"

    done_approve = client.post("/api/confirm", json={"job_id": pending_a["job_id"], "approved": True})
    assert done_approve.status_code == 200
    assert done_approve.json()["answer"] == "Meal deleted."

    # Deny path
    start_deny = client.post("/api/chat", data={"message": "Delete meal_001", "mode": "chat"})
    pending_d = start_deny.json()
    assert pending_d["status"] == "needs_confirmation"

    done_deny = client.post("/api/confirm", json={"job_id": pending_d["job_id"], "approved": False})
    assert done_deny.status_code == 200
    assert done_deny.json()["answer"] == "Deletion cancelled by user."


def test_confirmation_details_enrich_existing_and_missing_meal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirmation payload includes readable meal items/calories or notes missing IDs."""
    import json
    import agent_project.tools as tools_mod

    monkeypatch.setattr(tools_mod, "LOGS_DIR", tmp_path)
    log_file = tmp_path / "17-12-2026.json"
    log_file.write_text(
        json.dumps(
            {
                "date": "17-12-2026",
                "meals": [
                    {
                        "meal_id": "meal_abc",
                        "name": "Lunch",
                        "calories": 330,
                        "protein": 62,
                        "fats": 7.2,
                        "carbs": 0.0,
                        "items": [{"name": "Chicken Breast", "amount_g": 200, "calories": 330}],
                    }
                ],
                "daily_totals": {"calories": 330, "protein": 62},
            }
        ),
        encoding="utf-8",
    )

    sb = PersistentWebSandbox()
    existing = _build_confirmation_details(
        action="delete_meal_entry",
        args={"date_str": "17-12-2026", "meal_id": "meal_abc"},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert existing["target_preview"]["exists_in_log"] is True
    assert existing["target_preview"]["meal_name"] == "Lunch"
    assert existing["target_preview"]["meal_totals"]["calories"] == 330.0
    assert "Chicken Breast" in existing["description"]
    assert "330.0 kcal" in existing["description"]

    # Also verify PersistentWebSandbox persists Vision meals to tools.LOGS_DIR
    log_res = sb.execute(
        "log_meal_entry",
        {
            "date_str": "17-12-2026",
            "meal_name": "Brownie",
            "items": [{"name": "Brownie", "amount_g": 200, "calories": 926, "protein": 15.4, "fats": 58, "carbs": 91.2}],
        },
    )
    assert log_res["status"] == "success"
    summary = sb.get_state_summary("17-12-2026")
    assert summary["meals_count"] == 2
    assert summary["daily_totals"]["calories"] == 1256.0

    by_name = _build_confirmation_details(
        action="delete_meal_entry",
        args={"date_str": "17-12-2026", "meal_id": "Brownie"},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert by_name["target_preview"]["exists_in_log"] is True
    assert by_name["target_preview"]["meal_name"] == "Brownie"
    assert "926.0 kcal" in by_name["description"]

    missing = _build_confirmation_details(
        action="delete_meal_entry",
        args={"date_str": "17-12-2026", "meal_id": "meal_missing"},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert missing["target_preview"]["exists_in_log"] is False
    assert "No entry with ID 'meal_missing'" in missing["description"]


def test_web_ui_session_memory_and_vision_followup_without_image(tmp_path: Path) -> None:
    """Image-only upload runs read-only inspect and feeds a text digest to text follow-ups."""
    captured_history: List[List[Dict[str, str]]] = []
    vision_prompts: List[str] = []

    def mock_vision(**kwargs: Any) -> Dict[str, Any]:
        vision_prompts.append(kwargs["message"])
        return {
            "answer": "Chocolate Brownie: 463 kcal / 100g (pack 200g). How many grams did you eat?",
            "status": "COMPLETED",
            "mode_used": "vision",
            "model_used": kwargs["model_name"],
            "decision_basis": "463 kcal, 7.7g protein, 29g fat, 45.6g carbs per 100g",
            "steps": 1,
            "prompt_tokens": 100,
            "completion_tokens": 30,
            "cost_usd": 0.000022,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": [],
        }

    def mock_chat(**kwargs: Any) -> Dict[str, Any]:
        captured_history.append(list(kwargs.get("conversation_history") or []))
        return {
            "answer": "Logged 100g Chocolate Brownie (463 kcal).",
            "status": "COMPLETED",
            "mode_used": "chat",
            "model_used": kwargs["model_name"],
            "steps": 2,
            "prompt_tokens": 60,
            "completion_tokens": 20,
            "cost_usd": 0.000014,
            "tool_executions": [{"tool_name": "log_meal_entry"}],
            "blocked_actions": [],
            "citations": [],
        }

    app = create_app(
        chat_runner=mock_chat,
        vision_runner=mock_vision,
        upload_dir=tmp_path / "uploads",
    )
    client = TestClient(app)

    # 1. Image-only upload asks portion (read-only) without logging blindly
    r1 = client.post(
        "/api/chat",
        data={"session_id": "sess-1", "mode": "auto", "model": "gemini-3.5-flash-lite"},
        files={"image": ("brownie.png", _make_png_bytes(), "image/png")},
    )
    assert r1.status_code == 200
    assert "ONLY (read-only)" in vision_prompts[0]

    # 2. Follow-up text without image (even if mode stayed 'vision') works and receives digest
    r2 = client.post(
        "/api/chat",
        data={
            "session_id": "sess-1",
            "message": "I ate 100g of it today",
            "mode": "vision",
            "model": "gemini-3.5-flash-lite",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["mode_used"] == "chat"
    assert len(captured_history[0]) == 2
    assert "[Vision Label Digest]" in captured_history[0][1]["content"]
    assert "463 kcal" in captured_history[0][1]["content"]

    # 3. Fresh session_id starts cleanly with zero carried history
    r3 = client.post(
        "/api/chat",
        data={"session_id": "sess-2", "message": "Check my daily log", "mode": "chat"},
    )
    assert r3.status_code == 200
    assert captured_history[1] == []


def test_default_chat_runner_executes_meal_and_fitness_mcp_without_policy_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default Web UI chat runner must expose Fitness MCP tools so workouts log with 0 policy blocks."""
    import json

    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")
    monkeypatch.setattr("agent_project.tracing.TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr("agent_project.tracing.TRACE_FILE", tmp_path / "traces" / "trace.jsonl")

    step_idx = {"i": 0}
    seen_tool_names: List[str] = []

    def _mock_create(**kwargs: Any) -> Any:
        if not seen_tool_names and kwargs.get("tools"):
            seen_tool_names.extend(t["function"]["name"] for t in kwargs["tools"])
        i = step_idx["i"]
        step_idx["i"] += 1
        if i == 0:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="c1",
                                    function=SimpleNamespace(
                                        name="log_meal_entry",
                                        arguments=json.dumps({
                                            "date_str": "18-12-2026",
                                            "meal_name": "Chicken",
                                            "items": [{"name": "chicken breast", "amount_g": 200, "calories": 330.0, "protein": 62.0, "fats": 7.2, "carbs": 0.0}],
                                        }),
                                    ),
                                ),
                                SimpleNamespace(
                                    id="c2",
                                    function=SimpleNamespace(
                                        name="log_workout",
                                        arguments=json.dumps({
                                            "date_str": "18-12-2026",
                                            "activity": "running",
                                            "duration_minutes": 45,
                                            "intensity": "moderate",
                                            "user_weight_kg": 75.0,
                                        }),
                                    ),
                                ),
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=40, completion_tokens=15),
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Logged 330 kcal meal and 562.5 kcal run.", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=45, completion_tokens=12),
        )

    class _FakeOpenAI:
        def __init__(self, **_kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=_mock_create))

    monkeypatch.setattr("agent_project.agent.OpenAI", _FakeOpenAI)

    app = create_app(upload_dir=tmp_path / "uploads")
    client = TestClient(app)

    resp = client.post(
        "/api/chat",
        data={
            "message": "I ate 200g of chicken breast and ran 45 minutes.",
            "mode": "chat",
            "model": "gemini-3.5-flash-lite",
            "date_str": "18-12-2026",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "COMPLETED"
    assert data["blocked_actions"] == []
    assert "log_workout" in seen_tool_names
    assert "estimate_burned_calories" in seen_tool_names

    state = client.get("/api/state", params={"date_str": "18-12-2026"}).json()
    assert state["combined_intake_kcal"] == 330.0
    assert state["combined_burned_kcal"] == 562.5
    assert state["combined_net_kcal"] == -232.5


def test_web_ui_model_validation_rag_routing_and_cost_consistency(tmp_path: Path) -> None:
    """Reject malformed model IDs, route 'had'/'ile białka' properly, and align RAG cost tracking."""
    from agent_project.tracing import calculate_cost
    from agent_project.web_app import _default_rag_runner
    from agent_project.web_state import should_route_to_rag

    app = create_app(upload_dir=tmp_path / "uploads")
    client = TestClient(app)

    bad_model = client.post(
        "/api/chat",
        data={"message": "Hello", "mode": "chat", "model": "bad model!!; rm -rf"},
    )
    assert bad_model.status_code == 400

    assert should_route_to_rag("I had 200g of protein bar") is False
    assert should_route_to_rag("Zjadłem 150g skyru") is False
    assert should_route_to_rag("Ile białka potrzebuje sportowiec?") is True
    assert should_route_to_rag("W jaki sposób i ile powinienem przyjmować kreatyny i białka przy treningu siłowym. Także co wiesz na temat kofeiny") is True
    assert should_route_to_rag("How much protein post-workout?") is True
    assert should_route_to_rag("Zapisz trening: bieg 45 min") is False
    assert should_route_to_rag("Show my workouts") is False

    fake_state = {
        "final_answer": "Eat 1.6-2.2 g/kg [protein_and_macros.md#chunk-0].",
        "outcome_status": "ANSWERED_WITH_CITATIONS",
        "model_used": "gemini-3.6-flash",
        "total_prompt_tokens": 1000,
        "total_completion_tokens": 500,
        "step_trace": [],
        "tool_observations": [],
        "verified_citations": ["protein_and_macros.md#chunk-0"],
    }
    import agent_project.web_app as web_app_mod

    orig_get_idx = web_app_mod.get_shared_rag_index
    orig_run_rag = web_app_mod.run_rag_graph
    try:
        web_app_mod.get_shared_rag_index = lambda: object()  # type: ignore[assignment]
        web_app_mod.run_rag_graph = lambda **_kwargs: fake_state  # type: ignore[assignment]
        out = _default_rag_runner(
            message="How much protein?",
            date_str="19-12-2026",
            model_name="gemini-3.6-flash",
            auto_fallback=True,
        )
        assert out["cost_usd"] == calculate_cost(1000, 500, model_name="gemini-3.6-flash")
    finally:
        web_app_mod.get_shared_rag_index = orig_get_idx
        web_app_mod.run_rag_graph = orig_run_rag


def test_clear_daily_log_preview_and_snapshot_reset_to_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmation preview includes workouts and clearing resets snapshot intake/burned/net to 0."""
    from agent_project.fitness_mcp_server import log_workout
    from agent_project.tools import clear_daily_log, log_meal_entry
    from agent_project.web_state import collect_daily_state

    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")

    date_str = "19-12-2026"
    log_meal_entry(
        date_str=date_str,
        meal_name="Lunch",
        items=[{"name": "chicken", "amount_g": 200, "calories": 330.0, "protein": 62.0, "fats": 7.2, "carbs": 0.0}],
    )
    log_workout(date_str, "running", 45, user_weight_kg=75.0)

    sb = PersistentWebSandbox()
    preview = _build_confirmation_details(
        action="clear_daily_log",
        args={"date_str": date_str},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert preview["target_preview"]["workouts_count"] == 1
    assert preview["target_preview"]["total_burned_calories"] == 562.5
    assert "562.5 kcal burned" in preview["description"]

    clear_daily_log(date_str)
    snap = collect_daily_state(date_str, sb)
    assert snap["combined_intake_kcal"] == 0.0
    assert snap["combined_burned_kcal"] == 0.0
    assert snap["combined_net_kcal"] == 0.0
    assert snap["combined_meals_count"] == 0
    assert snap["combined_workouts_count"] == 0


def test_delete_cached_food_preview_and_session_digest_records_cached_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmation preview shows cached food details and session digest remembers cached IDs."""
    from agent_project.tools import cache_food_item

    monkeypatch.setattr("agent_project.tools.DATA_DIR", tmp_path)
    cache_food_item({
        "name": "Chocolate Package",
        "unit": "100g",
        "calories": 463.0,
        "protein": 7.7,
        "fats": 29.0,
        "carbs": 45.6,
    })

    sb = PersistentWebSandbox()
    preview = _build_confirmation_details(
        action="delete_cached_food",
        args={"food_id_or_name": "prod_001"},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert preview["target_preview"]["exists_in_db"] is True
    assert "chocolate package" in preview["description"]
    assert "463.0 kcal" in preview["description"]

    missing = _build_confirmation_details(
        action="delete_cached_food",
        args={"food_id_or_name": "brownie"},
        desc="",
        resolved_mode="chat",
        vision_sandbox=sb,
    )
    assert missing["target_preview"]["exists_in_db"] is False

    seen_history: List[List[Dict[str, str]]] = []

    def mock_chat(**kwargs: Any) -> Dict[str, Any]:
        seen_history.append(list(kwargs.get("conversation_history") or []))
        return {
            "answer": "Logged entire 200g package.",
            "status": "COMPLETED",
            "mode_used": "chat",
            "model_used": kwargs["model_name"],
            "steps": 2,
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "cost_usd": 0.00001,
            "tool_executions": [
                {
                    "tool_name": "cache_food_item",
                    "output": {
                        "status": "success",
                        "result": {
                            "status": "success",
                            "cached_item": {"id": "prod_010", "name": "chocolate package"},
                        },
                    },
                }
            ],
            "blocked_actions": [],
            "citations": [],
        }

    app = create_app(chat_runner=mock_chat, upload_dir=tmp_path / "uploads")
    client = TestClient(app)
    client.post("/api/chat", data={"session_id": "s-cache", "message": "whole package", "mode": "chat"})
    client.post("/api/chat", data={"session_id": "s-cache", "message": "delete it from db", "mode": "chat"})
    assert len(seen_history[1]) == 2
    assert '[Cached DB item: prod_010 "chocolate package"]' in seen_history[1][1]["content"]


def test_web_clarification_flow_accept_and_custom_image_cleanup(tmp_path: Path) -> None:
    """Clarification dialog pauses the run, accepts image+text via /api/clarify, and cleans up uploads."""
    seen_decisions: List[Dict[str, Any]] = []

    def mock_unified(**kwargs: Any) -> Dict[str, Any]:
        clarify = kwargs.get("clarification_handler")
        assert clarify is not None
        decision = clarify({
            "item_name": "Lody czekoladowe Grycan",
            "reason": "Not found in Open Food Facts.",
            "question": "Accept estimate, provide values, or skip?",
            "proposal": {"amount_g": 165, "calories": 350, "protein": 6, "fats": 18, "carbs": 42},
        })
        seen_decisions.append(decision)
        return {
            "answer": "Logged using your uploaded nutrition label (315 kcal).",
            "status": "COMPLETED",
            "mode_used": "unified",
            "model_used": kwargs["model_name"],
            "steps": 2,
            "prompt_tokens": 40,
            "completion_tokens": 18,
            "cost_usd": 0.00001,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": [],
            "needs_user_attention": False,
        }

    upload_dir = tmp_path / "uploads"
    app = create_app(unified_runner=mock_unified, upload_dir=upload_dir)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert 'id="clarify-dialog"' in home.text
    assert 'id="clarify-input-panel"' in home.text
    assert 'id="auto-fallback-btn"' in home.text
    assert 'id="date-popover"' in home.text

    start = client.post("/api/chat", data={"session_id": "s-clarify", "message": "3 galki lodow grycan", "mode": "unified"})
    assert start.status_code == 200
    start_data = start.json()
    assert start_data["status"] == "needs_clarification"
    assert start_data["clarification"]["item_name"] == "Lody czekoladowe Grycan"

    done = client.post(
        "/api/clarify",
        data={
            "job_id": start_data["job_id"],
            "choice": "custom_input",
            "custom_text": "150g from photo",
        },
        files={"image": ("grycan_label.png", _make_png_bytes(), "image/png")},
    )
    assert done.status_code == 200
    done_data = done.json()
    assert done_data["status"] == "COMPLETED"
    assert "315 kcal" in done_data["answer"]
    assert len(seen_decisions) == 1
    assert seen_decisions[0]["choice"] == "custom_input"
    assert seen_decisions[0]["custom_text"] == "150g from photo"
    assert seen_decisions[0]["image_path"].endswith(".png")
    assert list(upload_dir.glob("*")) == []


def test_discover_available_models_local_endpoint_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom/local endpoints (e.g. Ollama) discover all non-embedding models and exclude leftover Gemini defaults."""
    from agent_project.model_router import discover_available_models

    monkeypatch.setenv("MODEL_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("MODEL_NAME", "gemini-3.5-flash-lite")  # Leftover default in .env
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")

    fake_models = SimpleNamespace(
        data=[
            SimpleNamespace(id="llama3.2-vision:latest"),
            SimpleNamespace(id="qwen2.5:14b"),
            SimpleNamespace(id="nomic-embed-text:latest"),
        ]
    )
    fake_client = SimpleNamespace(models=SimpleNamespace(list=lambda: fake_models))
    monkeypatch.setattr("agent_project.config.get_openai_client", lambda **_kw: fake_client)

    info = discover_available_models(api_key="mock-key", base_url="http://localhost:11434/v1")
    ids = [m["id"] for m in info["models"]]
    assert info["provider_kind"] == "custom"
    assert info["live_discovery"] is True
    assert info["default_model"] == "llama3.2-vision:latest"
    assert ids == ["llama3.2-vision:latest", "qwen2.5:14b"]
    assert all("gemini" not in mid for mid in ids)

    # Fallback pool uses discovered local models and NEVER falls back to hardcoded Gemini IDs
    assert build_candidate_models("llama3.2-vision:latest", auto_fallback=True) == [
        "llama3.2-vision:latest",
        "qwen2.5:14b",
    ]


def test_model_router_local_model_never_uses_gemini_fallback_and_fails_fast_on_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single local model neither appends Gemini fallbacks nor wastes retries sleeping on 404."""
    monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:1234/v1")
    monkeypatch.setenv("MODEL_NAME", "custom-local-vlm")

    assert build_candidate_models("custom-local-vlm", auto_fallback=True) == ["custom-local-vlm"]

    class _Local404Client:
        def __init__(self) -> None:
            self.attempts = 0
            self.chat = self
            self.completions = self

        def create(self, **kwargs: Any) -> Any:
            self.attempts += 1
            err = RuntimeError("Error code: 404 - model not found")
            err.status_code = 404  # type: ignore[attr-defined]
            raise err

    client = _Local404Client()
    sleep_calls: List[float] = []
    with pytest.raises(RuntimeError, match="404"):
        call_chat_completion_with_fallback(
            client,
            preferred_model="custom-local-vlm",
            auto_fallback=True,
            sleep_fn=sleep_calls.append,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert client.attempts == 1
    assert sleep_calls == []


def test_web_ui_accepts_long_local_huggingface_model_id(tmp_path: Path) -> None:
    """Web UI accepts valid long HuggingFace / Ollama / OpenRouter identifiers."""
    long_id = "hf.co/bartowski/Qwen2.5-VL-7B-Instruct-GGUF/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
    seen_models: List[str] = []

    def mock_unified(**kwargs: Any) -> Dict[str, Any]:
        seen_models.append(kwargs["model_name"])
        return {
            "answer": "OK",
            "status": "COMPLETED",
            "mode_used": "unified",
            "model_used": kwargs["model_name"],
            "steps": 1,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "cost_usd": 0.0,
            "tool_executions": [],
            "blocked_actions": [],
            "citations": [],
        }

    app = create_app(unified_runner=mock_unified, upload_dir=tmp_path / "uploads")
    client = TestClient(app)
    resp = client.post("/api/chat", data={"message": "hello", "model": long_id, "mode": "unified"})
    assert resp.status_code == 200
    assert seen_models == [long_id]



