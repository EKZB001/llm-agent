"""Unit tests for tools, tracing, and full mock-client agent loop execution."""

from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
import pytest

from agent_project.agent import MAX_STEPS, execute_tool_call, run_agent_loop
from agent_project.tools import lookup_local_food, read_daily_log
from agent_project.tracing import calculate_cost, init_trace_file, record_step


def test_read_daily_log_new_day() -> None:
    data = read_daily_log("01-01-2099")
    assert data["status"] == "new_day"
    assert data["date"] == "01-01-2099"
    assert data["daily_totals"]["calories"] == 0.0
    assert data["meals"] == []


def test_read_daily_log_existing() -> None:
    data = read_daily_log("10-10-2026")
    assert data["status"] == "existing_log"
    assert "daily_totals" in data
    assert len(data["meals"]) >= 1


def test_lookup_local_food_found() -> None:
    items = lookup_local_food("chicken")
    assert len(items) >= 1
    assert any("chicken" in item["name"].lower() for item in items)


def test_lookup_local_food_not_found() -> None:
    items = lookup_local_food("non_existent_food_item_xyz")
    assert items == []


def test_execute_tool_call_valid() -> None:
    res = execute_tool_call("read_daily_log", '{"date_str": "01-01-2099"}')
    assert "result" in res
    assert res["result"]["status"] == "new_day"


def test_policy_rejects_invalid_calendar_date() -> None:
    res = execute_tool_call("read_daily_log", '{"date_str": "99-99-9999"}')
    assert res["status"] == "error"
    assert res["error_type"] == "VALIDATION_FAILED"


def test_execute_tool_call_invalid_name() -> None:
    res = execute_tool_call("non_existent_tool", "{}")
    assert "error" in res


def test_execute_tool_call_malformed_json() -> None:
    res = execute_tool_call("read_daily_log", "{bad_json")
    assert "error" in res


def test_calculate_cost() -> None:
    cost = calculate_cost(1000, 500)
    assert cost > 0.0


def test_calculate_cost_per_model() -> None:
    flash_lite = calculate_cost(1_000_000, 1_000_000, model_name="gemini-3.5-flash-lite")
    flash_36 = calculate_cost(1_000_000, 1_000_000, model_name="gemini-3.6-flash")
    assert flash_lite == 0.5
    assert flash_36 == 4.5
    assert flash_lite < flash_36


def test_record_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace_file = tmp_path / "test_trace.jsonl"
    monkeypatch.setattr("agent_project.tracing.TRACES_DIR", tmp_path)
    monkeypatch.setattr("agent_project.tracing.TRACE_FILE", trace_file)

    init_trace_file()
    record_step({"step": 1, "status": "IN_PROGRESS"})
    record_step({"step": 2, "status": "COMPLETED"})

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["step"] == 1
    assert rec2["status"] == "COMPLETED"

    history_files = list((tmp_path / "history").glob("trace_*.jsonl"))
    assert len(history_files) == 1
    hist_lines = history_files[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(hist_lines) == 2


def test_query_open_food_facts_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_project.tools import query_open_food_facts

    mock_payload = {
        "products": [
            {
                "product_name": "Natural Skyr",
                "brands": "Piatnica",
                "serving_quantity": 150,
                "nutriments": {
                    "energy-kcal_100g": 65,
                    "proteins_100g": 12,
                    "fat_100g": 0.2,
                    "carbohydrates_100g": 4,
                    "sugars_100g": 4,
                    "salt_100g": 0.1,
                },
            }
        ]
    }

    class MockResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(mock_payload).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: MockResponse())

    res = query_open_food_facts("skyr")
    assert res["found"] is True
    assert res["count"] == 1
    assert "candidates" in res
    assert res["candidates"][0]["name"] == "Piatnica - Natural Skyr"
    assert res["candidates"][0]["calories"] == 65.0
    assert res["candidates"][0]["serving_weight_g"] == 150.0


def test_query_open_food_facts_page_size_and_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_project.tools import OFF_PAGE_SIZE, query_open_food_facts

    seen_url: dict[str, str] = {}
    mock_payload = {
        "products": [
            {"product_name": "Incomplete Item", "brands": None, "nutriments": {}},
            {
                "product_name": "Complete Item",
                "brands": "Brand",
                "nutriments": {"energy-kcal_100g": 540, "proteins_100g": 6, "fat_100g": 31, "carbohydrates_100g": 58},
            },
        ]
    }

    class MockResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(mock_payload).encode("utf-8")

    def fake_urlopen(req, timeout):
        seen_url["url"] = req.full_url
        assert timeout == 8
        return MockResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    res = query_open_food_facts("nutella")
    assert f"page_size={OFF_PAGE_SIZE}" in seen_url["url"]
    assert "fields=" in seen_url["url"]
    assert res["count"] == 2
    assert res["candidates"][0]["name"] == "Brand - Complete Item"


def test_query_open_food_facts_search_a_licious_hits_and_list_brands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_project.tools import query_open_food_facts

    mock_payload = {
        "hits": [
            {"product_name": "Other Snack", "brands": ["xx:Other"], "nutriments": {"energy-kcal_100g": 400}},
            {"product_name": "Nutella", "brands": ["xx:Ferrero"], "nutriments": {"energy-kcal_100g": 539, "proteins_100g": 6.3, "fat_100g": 30.9, "carbohydrates_100g": 57.5}},
        ]
    }

    class MockResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(mock_payload).encode("utf-8")

    seen_urls: list[str] = []

    def fake_urlopen(req, timeout):
        seen_urls.append(req.full_url)
        return MockResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    res = query_open_food_facts("nutella")
    assert "search.openfoodfacts.org/search" in seen_urls[0]
    assert res["found"] is True
    assert res["candidates"][0]["name"] == "Ferrero - Nutella"
    assert res["candidates"][0]["calories"] == 539.0


# ============================================================================
# FULL AGENT LOOP TESTS WITH MOCK OPENAI CLIENT (Meeting 1 requirement)
# ============================================================================

class _MockChatCompletions:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = responses
        self._idx = 0
        self.calls: List[Any] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


class _MockOpenAIClient:
    def __init__(self, responses: List[Any]) -> None:
        self.completions = _MockChatCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_mock_response(content: str | None = None, tool_calls: List[Any] | None = None) -> Any:
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg)
    usage = SimpleNamespace(prompt_tokens=200, completion_tokens=50)
    return SimpleNamespace(choices=[choice], usage=usage)


def _make_tool_call(call_id: str, name: str, arguments: str) -> Any:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def test_run_agent_loop_full_mock_client_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the entire run_agent_loop end-to-end with a mocked OpenAI client."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    trace_file = tmp_path / "traces" / "trace.jsonl"
    monkeypatch.setattr("agent_project.tracing.TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr("agent_project.tracing.TRACE_FILE", trace_file)

    test_date = "16-12-2026"
    mock_client = _MockOpenAIClient([
        # Step 1: inspect log and look up chicken breast
        _make_mock_response(
            tool_calls=[
                _make_tool_call("call_1", "read_daily_log", json.dumps({"date_str": test_date})),
                _make_tool_call("call_2", "lookup_local_food", json.dumps({"query": "chicken breast"})),
            ]
        ),
        # Step 2: log 200g chicken breast based on DB values (330 kcal, 62g protein)
        _make_mock_response(
            tool_calls=[
                _make_tool_call(
                    "call_3",
                    "log_meal_entry",
                    json.dumps({
                        "date_str": test_date,
                        "meal_name": "Dinner: Chicken Breast",
                        "items": [{
                            "name": "chicken breast",
                            "amount_g": 200,
                            "calories": 330.0,
                            "protein": 62.0,
                            "fats": 7.2,
                            "carbs": 0.0,
                        }],
                    }),
                )
            ]
        ),
        # Step 3: final summary
        _make_mock_response(
            content="Logged Dinner: Chicken Breast (200g, 330 kcal, 62g protein). Daily total: 330 kcal.",
            tool_calls=None,
        ),
    ])

    final_answer = run_agent_loop(
        f"On {test_date} I ate 200g of chicken breast. Log it and summarize my daily totals.",
        client=mock_client,
    )

    assert "330 kcal" in final_answer
    assert len(mock_client.completions.calls) == 3

    saved_log = read_daily_log(test_date)
    assert len(saved_log["meals"]) == 1
    assert saved_log["daily_totals"]["calories"] == 330.0
    assert saved_log["daily_totals"]["protein"] == 62.0

    trace_records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(trace_records) == 3
    assert trace_records[0]["status"] == "IN_PROGRESS"
    assert trace_records[1]["status"] == "IN_PROGRESS"
    assert trace_records[2]["status"] == "COMPLETED"


def test_run_agent_loop_mock_client_stops_at_max_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loop must terminate safely with STOPPED_MAX_STEPS when mock client keeps calling tools."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    trace_file = tmp_path / "traces" / "trace.jsonl"
    monkeypatch.setattr("agent_project.tracing.TRACES_DIR", tmp_path / "traces")
    monkeypatch.setattr("agent_project.tracing.TRACE_FILE", trace_file)

    endless_calls = [
        _make_mock_response(
            tool_calls=[_make_tool_call(f"c_{i}", "read_daily_log", '{"date_str": "16-12-2026"}')]
        )
        for i in range(MAX_STEPS + 2)
    ]
    mock_client = _MockOpenAIClient(endless_calls)

    result = run_agent_loop("Infinite tool check", client=mock_client)
    assert f"maximum limit of {MAX_STEPS} steps" in result
    assert len(mock_client.completions.calls) == MAX_STEPS

    trace_records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert trace_records[-1]["status"] == "STOPPED_MAX_STEPS"
