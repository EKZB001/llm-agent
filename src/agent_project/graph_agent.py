"""Evidence-grounded stateful LangGraph workflow for MacroTrack (Stage 3).

Explicitly models retrieval, evidence assessment, bounded query refinement,
domain tool calls, user clarification, citation verification in code, and
explicit abstention when evidence is missing.
"""

from __future__ import annotations
from datetime import datetime
import json
import operator
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Optional, TypedDict
from typing_extensions import Annotated

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from agent_project.citations import verify_answer_citations
from agent_project.fitness_mcp_server import estimate_burned_calories, get_daily_workouts
from agent_project.policy import execute_tool_with_policy
from agent_project.rag_index import LocalRAGIndex, build_or_load_index
from agent_project.tracing import calculate_cost, init_trace_file, record_step

API_KEY = os.getenv("MODEL_API_KEY") or os.getenv("OPENAI_API_KEY") or "mock-key"
BASE_URL = os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")

MAX_SEARCHES = 3
MAX_TOOL_CALLS = 2
MIN_NEW_EVIDENCE_SCORE = 0.22

ALLOWED_GRAPH_DOMAIN_TOOLS = {
    "read_daily_log",
    "lookup_local_food",
    "query_open_food_facts",
    "estimate_burned_calories",
    "get_daily_workouts",
}


class GraphAgentState(TypedDict, total=False):
    """Typed state passed through every LangGraph node."""

    user_query: str
    target_date: str
    active_query: str
    retrieved_chunks: List[Dict[str, Any]]
    last_search_new_count: int
    search_count: int
    max_searches: int
    tool_observations: List[Dict[str, Any]]
    tool_calls_count: int
    max_tool_calls: int
    next_action: Literal["answer", "search_again", "use_tool", "ask_user", "abstain"]
    decision_reason: str
    refined_query: Optional[str]
    requested_tool: Optional[Dict[str, Any]]
    clarification_question: Optional[str]
    missing_evidence: Optional[str]
    draft_answer: str
    verified_citations: List[str]
    rejected_citations: List[str]
    citation_valid: bool
    repair_attempted: bool
    final_answer: str
    outcome_status: str
    total_prompt_tokens: int
    total_completion_tokens: int
    step_trace: Annotated[List[Dict[str, Any]], operator.add]


DecisionCallback = Callable[[GraphAgentState], Dict[str, Any]]
AnswerCallback = Callable[[GraphAgentState, bool], Dict[str, Any]]


def _call_openai_json_or_text(
    messages: List[Dict[str, str]],
    expect_json: bool = False,
) -> tuple[str, int, int]:
    """Call the configured LLM endpoint with retry handling for 429/503."""
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    kwargs: Dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.1,
    }
    if expect_json:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            p_tok = usage.prompt_tokens if usage else 0
            c_tok = usage.completion_tokens if usage else 0
            return content, p_tok, c_tok
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            if "503" in err_str or "429" in err_str:
                wait_time = 15 if "429" in err_str else 3 * (attempt + 1)
                time.sleep(wait_time)
                continue
            raise
    raise last_err or RuntimeError("Nieudane wywołanie modelu.")


def _format_chunks_for_prompt(chunks: List[Dict[str, Any]]) -> str:
    if not chunks:
        return "(Brak pobranych fragmentów dokumentów)"
    lines: List[str] = []
    for c in chunks:
        lines.append(
            f"- ID: [{c['chunk_id']}] | Źródło: {c['source']} | Sekcja: {c.get('section', '')} | Podobieństwo: {c.get('score', 0.0)}\n"
            f"  Treść: {c['text']}"
        )
    return "\n".join(lines)


def _format_tools_for_prompt(tool_obs: List[Dict[str, Any]]) -> str:
    if not tool_obs:
        return "(Brak wywołań narzędzi domenowych)"
    lines: List[str] = []
    for obs in tool_obs:
        lines.append(
            f"- Narzędzie [tool:{obs['tool_name']}] | Status: {obs.get('status')}\n"
            f"  Wynik: {json.dumps(obs.get('result'), ensure_ascii=False)}"
        )
    return "\n".join(lines)


def default_llm_decider(state: GraphAgentState) -> Dict[str, Any]:
    """Use LLM to evaluate retrieved evidence and decide the next graph transition."""
    today = state.get("target_date") or datetime.now().strftime("%d-%m-%Y")
    chunks_str = _format_chunks_for_prompt(state.get("retrieved_chunks", []))
    tools_str = _format_tools_for_prompt(state.get("tool_observations", []))
    search_count = state.get("search_count", 0)
    max_searches = state.get("max_searches", MAX_SEARCHES)
    tool_count = state.get("tool_calls_count", 0)
    max_tools = state.get("max_tool_calls", MAX_TOOL_CALLS)

    system_prompt = f"""Jesteś modułem oceny dowodów (Evidence Assessor) agenta MacroTrack.
Dzisiejsza data: {today}.
Twoim zadaniem jest zdecydować o KOLEJNYM KROKU w grafie na podstawie WYŁĄCZNIE dostarczonych fragmentów dokumentów oraz wyników narzędzi.

Dostępne akcje (`action`):
1. `"answer"` — WYBIERZ WYŁĄCZNIE wtedy, gdy w sekcji `Pobrane fragmenty bazy wiedzy` lub `Obserwacje narzędzi domenowych` widzisz dosłowne i pełne fakty na WSZYSTKIE części pytania użytkownika. Nigdy nie zakładaj, że brakujący temat „pewnie jest w bazie” — jeśli nie ma go w pobranych fragmentach poniżej, wybierz `search_again`!
2. `"search_again"` — WYBIERZ, gdy obecne fragmenty są niepełne lub słabo dopasowane, ale lepsze/bardziej konkretne zapytanie po polsku może znaleźć brakujące dane w bazie wiedzy (limit wyszukiwań: {search_count}/{max_searches}). Podaj wtedy `refined_query`.
3. `"use_tool"` — WYBIERZ, gdy pytanie wymaga sprawdzenia faktycznego dziennika użytkownika, bazy produktów lub przeliczenia kalorii MET (limit narzędzi: {tool_count}/{max_tools}). Dozwolone narzędzia:
   - `read_daily_log(date_str)` (format DD-MM-YYYY)
   - `lookup_local_food(query)`
   - `estimate_burned_calories(activity, duration_minutes, intensity="moderate", user_weight_kg=75.0)`
   - `get_daily_workouts(date_str)`
4. `"ask_user"` — WYBIERZ, gdy intencja lub parametry pytania użytkownika są niejednoznaczne (np. nie podano wagi/celu/typu aktywności lub pytanie można rozumieć na dwa sposoby) i nie da się odpowiedzieć bez doprecyzowania. Podaj `clarification_question`.
5. `"abstain"` — WYBIERZ, gdy baza wiedzy wyraźnie NIE zawiera informacji potrzebnych do odpowiedzi (np. leki na receptę, substancje WADA, ceny rynkowe, choroby przewlekłe, brakujące dane wykraczające poza dokumenty MacroTrack) lub po ponownym wyszukiwaniu nadal brak dowodów. Wskaż dokładnie w `missing_evidence`, czego brakuje.

Zwróć WYŁĄCZNIE poprawny obiekt JSON o polach:
{{
  "action": "answer" | "search_again" | "use_tool" | "ask_user" | "abstain",
  "reason": "krótkie uzasadnienie decyzji",
  "refined_query": "opcjonalne ulepszone zapytanie (tylko dla search_again)",
  "tool_name": "opcjonalna nazwa narzędzia (tylko dla use_tool)",
  "tool_args": {{}},
  "clarification_question": "opcjonalne pytanie do użytkownika (tylko dla ask_user)",
  "missing_evidence": "jakich konkretnych danych brakuje w bazie (tylko dla abstain)"
}}"""

    user_msg = (
        f"Pytanie użytkownika: {state['user_query']}\n\n"
        f"Pobrane fragmenty bazy wiedzy:\n{chunks_str}\n\n"
        f"Obserwacje narzędzi domenowych:\n{tools_str}"
    )

    raw_text, p_tok, c_tok = _call_openai_json_or_text(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        expect_json=True,
    )
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {
            "action": "abstain",
            "reason": "Błąd parsowania decyzji modelu.",
            "missing_evidence": "Nie udało się zweryfikować dowodów.",
        }

    parsed["prompt_tokens"] = p_tok
    parsed["completion_tokens"] = c_tok
    return parsed


def default_llm_answerer(state: GraphAgentState, strict_repair: bool = False) -> Dict[str, Any]:
    """Generate a grounded Polish answer citing strictly retrieved chunk IDs or tool tags."""
    chunks_str = _format_chunks_for_prompt(state.get("retrieved_chunks", []))
    tools_str = _format_tools_for_prompt(state.get("tool_observations", []))

    repair_note = ""
    if strict_repair:
        repair_note = (
            "\nUWAGA NAPRAWCZA: Poprzednia wersja zawierała niezweryfikowane lub brakujące cytowania! "
            f"Odrzucone cytowania: {state.get('rejected_citations', [])}. "
            "Użyj WYŁĄCZNIE dokładnych identyfikatorów `[chunk_id]` lub `[tool:nazwa_narzędzia]` widocznych w kontekście poniżej."
        )

    system_prompt = f"""Jesteś asystentem MacroTrack odpowiadającym wyłącznie na podstawie zweryfikowanych dowodów.
ZASADY KRYTYCZNE:
1. Odpowiadaj po polsku, zwięźle i precyzyjnie.
2. Opieraj się WYŁĄCZNIE na poniższych pobranych fragmentach i wynikach narzędzi. Nie dopowiadaj liczb ani faktów spoza kontekstu.
3. Każde twierdzenie lub wartość liczbową opatrz dokładnym cytowaniem w nawiasie kwadratowym, używając DOKŁADNEGO `chunk_id` z listy poniżej, np. `[wytyczne_bialko_i_makroskladniki.md#chunk-0]` lub `[tool:read_daily_log]`.
4. Jeśli w trakcie pisania zauważysz, że brakuje konkretnego faktu, nie zgaduj — zaznacz ten brak jawnie.{repair_note}"""

    user_msg = (
        f"Pytanie użytkownika: {state['user_query']}\n\n"
        f"Dostępne fragmenty (używaj dokładnie ich ID w nawiasach kwadratowych):\n{chunks_str}\n\n"
        f"Wyniki narzędzi:\n{tools_str}"
    )

    answer_text, p_tok, c_tok = _call_openai_json_or_text(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        expect_json=False,
    )
    return {
        "answer": answer_text.strip(),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
    }


def build_rag_graph(
    rag_index: Optional[LocalRAGIndex] = None,
    decide_fn: Optional[DecisionCallback] = None,
    answer_fn: Optional[AnswerCallback] = None,
    top_k: int = 4,
):
    """Build and compile the explicit LangGraph workflow with all decision branches."""
    index = rag_index or build_or_load_index()
    decider = decide_fn or default_llm_decider
    answerer = answer_fn or default_llm_answerer

    def retrieve_node(state: GraphAgentState) -> Dict[str, Any]:
        query = state.get("active_query") or state["user_query"]
        hits = index.search(query=query, top_k=top_k)
        trace_rec = {
            "node": "retrieve",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "query": query,
            "hits_count": len(hits),
            "hits": [
                {"chunk_id": h["chunk_id"], "source": h["source"], "score": h["score"]}
                for h in hits
            ],
        }
        return {
            "active_query": query,
            "retrieved_chunks": hits,
            "last_search_new_count": len(hits),
            "search_count": state.get("search_count", 0) + 1,
            "step_trace": [trace_rec],
        }

    def assess_evidence_node(state: GraphAgentState) -> Dict[str, Any]:
        raw_decision = decider(state)
        action = str(raw_decision.get("action", "abstain")).strip()
        reason = str(raw_decision.get("reason", ""))
        refined_query = raw_decision.get("refined_query")
        clarification_question = raw_decision.get("clarification_question")
        missing_evidence = raw_decision.get("missing_evidence")
        tool_name = raw_decision.get("tool_name")
        tool_args = raw_decision.get("tool_args") or {}

        search_count = state.get("search_count", 0)
        max_searches = state.get("max_searches", MAX_SEARCHES)
        tool_count = state.get("tool_calls_count", 0)
        max_tools = state.get("max_tool_calls", MAX_TOOL_CALLS)

        valid_actions = {"answer", "search_again", "use_tool", "ask_user", "abstain"}
        if action not in valid_actions:
            action = "abstain"
            missing_evidence = missing_evidence or f"Nieznana akcja decyzyjna: {action}"

        # Deterministic Python policy guardrails over model routing
        if action == "search_again" and search_count >= max_searches:
            action = "abstain"
            reason = f"Przekroczono limit wyszukiwań ({search_count}/{max_searches})."
            missing_evidence = missing_evidence or (
                "Brak wystarczających dowodów w kolekcji dokumentów po wyczerpaniu budżetu wyszukiwań."
            )

        if action == "use_tool":
            if tool_count >= max_tools or tool_name not in ALLOWED_GRAPH_DOMAIN_TOOLS:
                action = "abstain"
                reason = f"Niedozwolone narzędzie '{tool_name}' lub przekroczony limit wywołań."
                missing_evidence = missing_evidence or f"Brak dostępu do narzędzia '{tool_name}'."

        if action == "answer" and not state.get("retrieved_chunks") and not state.get("tool_observations"):
            action = "abstain"
            reason = "Polityka blokuje odpowiedź bez pobranych dowodów."
            missing_evidence = missing_evidence or "Brak pobranych fragmentów dokumentów lub danych z narzędzi."

        p_tok = int(raw_decision.get("prompt_tokens", 0))
        c_tok = int(raw_decision.get("completion_tokens", 0))

        trace_rec = {
            "node": "assess_evidence",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "decision": action,
            "reason": reason,
            "refined_query": refined_query,
            "tool_request": {"name": tool_name, "args": tool_args} if tool_name else None,
            "tokens": {"prompt": p_tok, "completion": c_tok},
            "estimated_cost_usd": calculate_cost(p_tok, c_tok),
        }

        return {
            "next_action": action,
            "decision_reason": reason,
            "refined_query": refined_query,
            "requested_tool": {"name": tool_name, "arguments": tool_args} if tool_name else None,
            "clarification_question": clarification_question,
            "missing_evidence": missing_evidence,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_tok,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_tok,
            "step_trace": [trace_rec],
        }

    def bounded_search_node(state: GraphAgentState) -> Dict[str, Any]:
        refined = (state.get("refined_query") or state["user_query"]).strip()
        existing = list(state.get("retrieved_chunks", []))
        seen_ids = [c["chunk_id"] for c in existing]

        new_hits = index.search(
            query=refined,
            top_k=top_k,
            min_score=MIN_NEW_EVIDENCE_SCORE,
            exclude_chunk_ids=seen_ids,
        )
        merged = existing + new_hits

        trace_rec = {
            "node": "bounded_search",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "refined_query": refined,
            "new_hits_count": len(new_hits),
            "new_hits": [
                {"chunk_id": h["chunk_id"], "source": h["source"], "score": h["score"]}
                for h in new_hits
            ],
        }
        return {
            "active_query": refined,
            "retrieved_chunks": merged,
            "last_search_new_count": len(new_hits),
            "search_count": state.get("search_count", 0) + 1,
            "missing_evidence": state.get("missing_evidence")
            or (
                f"Wtórne wyszukiwanie dla zapytania '{refined}' nie zwróciło nowych istotnych fragmentów."
                if len(new_hits) == 0
                else None
            ),
            "step_trace": [trace_rec],
        }

    def execute_domain_tool_node(state: GraphAgentState) -> Dict[str, Any]:
        req = state.get("requested_tool") or {}
        tool_name = str(req.get("name", ""))
        tool_args = req.get("arguments") or {}

        if tool_name in {"read_daily_log", "lookup_local_food", "query_open_food_facts"}:
            res = execute_tool_with_policy(
                tool_name=tool_name,
                raw_args_str=json.dumps(tool_args, ensure_ascii=False),
            )
        elif tool_name == "estimate_burned_calories":
            try:
                out = estimate_burned_calories(**tool_args)
                res = {"status": "success", "result": out}
            except Exception as exc:
                res = {"status": "error", "message": str(exc)}
        elif tool_name == "get_daily_workouts":
            try:
                out = get_daily_workouts(**tool_args)
                res = {"status": "success", "result": out}
            except Exception as exc:
                res = {"status": "error", "message": str(exc)}
        else:
            res = {"status": "error", "message": f"Nieobsługiwane narzędzie: {tool_name}"}

        obs_entry = {
            "tool_name": tool_name,
            "arguments": tool_args,
            "status": res.get("status", "error"),
            "result": res.get("result", res.get("message")),
        }
        existing_obs = list(state.get("tool_observations", []))
        existing_obs.append(obs_entry)

        trace_rec = {
            "node": "execute_domain_tool",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tool_name": tool_name,
            "arguments": tool_args,
            "status": obs_entry["status"],
        }
        return {
            "tool_observations": existing_obs,
            "tool_calls_count": state.get("tool_calls_count", 0) + 1,
            "step_trace": [trace_rec],
        }

    def generate_answer_node(state: GraphAgentState) -> Dict[str, Any]:
        out = answerer(state, False)
        p_tok = int(out.get("prompt_tokens", 0))
        c_tok = int(out.get("completion_tokens", 0))
        draft = str(out.get("answer", "")).strip()

        trace_rec = {
            "node": "generate_answer",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tokens": {"prompt": p_tok, "completion": c_tok},
            "estimated_cost_usd": calculate_cost(p_tok, c_tok),
        }
        return {
            "draft_answer": draft,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_tok,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + c_tok,
            "step_trace": [trace_rec],
        }

    def verify_citations_node(state: GraphAgentState) -> Dict[str, Any]:
        check = verify_answer_citations(
            answer_text=state.get("draft_answer", ""),
            retrieved_chunks=state.get("retrieved_chunks", []),
            tool_observations=state.get("tool_observations", []),
        )
        is_valid = bool(check["is_valid"])

        trace_rec = {
            "node": "verify_citations",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "citation_valid": is_valid,
            "verified_citations": check["verified_citations"],
            "rejected_citations": check["rejected_citations"],
        }
        update: Dict[str, Any] = {
            "citation_valid": is_valid,
            "verified_citations": check["verified_citations"],
            "rejected_citations": check["rejected_citations"],
            "step_trace": [trace_rec],
        }
        if is_valid:
            update["final_answer"] = check["sanitized_answer"]
            update["outcome_status"] = "ANSWERED_WITH_CITATIONS"
        return update

    def repair_or_abstain_node(state: GraphAgentState) -> Dict[str, Any]:
        """Handle unverified or missing citations deterministically."""
        # Allow one strict repair regeneration if chunks exist
        if not state.get("repair_attempted") and state.get("retrieved_chunks"):
            repaired_out = answerer(state, True)
            p_tok = int(repaired_out.get("prompt_tokens", 0))
            c_tok = int(repaired_out.get("completion_tokens", 0))
            repaired_text = str(repaired_out.get("answer", "")).strip()

            recheck = verify_answer_citations(
                answer_text=repaired_text,
                retrieved_chunks=state.get("retrieved_chunks", []),
                tool_observations=state.get("tool_observations", []),
            )
            trace_rec = {
                "node": "repair_or_abstain",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "repair_succeeded": bool(recheck["is_valid"]),
                "verified_citations": recheck["verified_citations"],
                "rejected_citations": recheck["rejected_citations"],
                "tokens": {"prompt": p_tok, "completion": c_tok},
                "estimated_cost_usd": calculate_cost(p_tok, c_tok),
            }
            if recheck["is_valid"]:
                return {
                    "repair_attempted": True,
                    "citation_valid": True,
                    "verified_citations": recheck["verified_citations"],
                    "rejected_citations": [],
                    "final_answer": recheck["sanitized_answer"],
                    "outcome_status": "ANSWERED_WITH_CITATIONS",
                    "total_prompt_tokens": state.get("total_prompt_tokens", 0) + p_tok,
                    "total_completion_tokens": state.get("total_completion_tokens", 0) + c_tok,
                    "step_trace": [trace_rec],
                }

        # Fallback: Python refuses to return ungrounded/unverified citations
        msg = (
            "Wstrzymano odpowiedź: wygenerowana odpowiedź nie przeszła weryfikacji cytowań w kodzie "
            f"(odrzucone źródła: {state.get('rejected_citations', []) or 'brak cytowań'}). "
            "Nie można potwierdzić oparcia odpowiedzi wyłącznie na pobranych dokumentach."
        )
        trace_rec = {
            "node": "repair_or_abstain",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "repair_succeeded": False,
            "outcome": "ABSTAINED_CITATION_FAILURE",
        }
        return {
            "repair_attempted": True,
            "citation_valid": False,
            "verified_citations": [],
            "final_answer": msg,
            "outcome_status": "ABSTAINED",
            "step_trace": [trace_rec],
        }

    def ask_clarification_node(state: GraphAgentState) -> Dict[str, Any]:
        question = state.get("clarification_question") or (
            "Czy możesz doprecyzować swoje pytanie (np. podać rodzaj treningu, masę ciała lub datę)?"
        )
        msg = f"Potrzebuję doprecyzowania, zanim udzielę odpowiedzi: {question}"
        trace_rec = {
            "node": "ask_clarification",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "question": question,
        }
        return {
            "final_answer": msg,
            "outcome_status": "NEEDS_CLARIFICATION",
            "verified_citations": [],
            "step_trace": [trace_rec],
        }

    def abstain_node(state: GraphAgentState) -> Dict[str, Any]:
        missing = state.get("missing_evidence") or (
            "Kolekcja dokumentów MacroTrack nie zawiera informacji pozwalających odpowiedzieć na to pytanie."
        )
        checked_sources = sorted({c["source"] for c in state.get("retrieved_chunks", [])})
        sources_txt = ", ".join(checked_sources) if checked_sources else "brak dopasowanych dokumentów"
        msg = (
            f"Nie mogę odpowiedzieć na to pytanie na podstawie dostępnej bazy wiedzy (wstrzymanie odpowiedzi / abstention).\n"
            f"- Brakujące dowody: {missing}\n"
            f"- Sprawdzone źródła: {sources_txt}"
        )
        trace_rec = {
            "node": "abstain",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "missing_evidence": missing,
            "checked_sources": checked_sources,
        }
        return {
            "final_answer": msg,
            "outcome_status": "ABSTAINED",
            "verified_citations": [],
            "step_trace": [trace_rec],
        }

    def route_after_assessment(state: GraphAgentState) -> str:
        return state.get("next_action", "abstain")

    def route_after_bounded_search(state: GraphAgentState) -> Literal["new_evidence", "no_new_evidence"]:
        if state.get("last_search_new_count", 0) > 0:
            return "new_evidence"
        return "no_new_evidence"

    def route_after_citation_check(state: GraphAgentState) -> Literal["valid", "invalid"]:
        return "valid" if state.get("citation_valid") else "invalid"

    workflow = StateGraph(GraphAgentState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("assess_evidence", assess_evidence_node)
    workflow.add_node("bounded_search", bounded_search_node)
    workflow.add_node("execute_domain_tool", execute_domain_tool_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("verify_citations", verify_citations_node)
    workflow.add_node("repair_or_abstain", repair_or_abstain_node)
    workflow.add_node("ask_clarification", ask_clarification_node)
    workflow.add_node("abstain", abstain_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "assess_evidence")
    workflow.add_conditional_edges(
        "assess_evidence",
        route_after_assessment,
        {
            "answer": "generate_answer",
            "search_again": "bounded_search",
            "use_tool": "execute_domain_tool",
            "ask_user": "ask_clarification",
            "abstain": "abstain",
        },
    )
    workflow.add_conditional_edges(
        "bounded_search",
        route_after_bounded_search,
        {
            "new_evidence": "assess_evidence",
            "no_new_evidence": "abstain",
        },
    )
    workflow.add_edge("execute_domain_tool", "assess_evidence")
    workflow.add_edge("generate_answer", "verify_citations")
    workflow.add_conditional_edges(
        "verify_citations",
        route_after_citation_check,
        {
            "valid": END,
            "invalid": "repair_or_abstain",
        },
    )
    workflow.add_edge("repair_or_abstain", END)
    workflow.add_edge("ask_clarification", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()


def export_graph_mermaid(
    rag_index: Optional[LocalRAGIndex] = None,
) -> str:
    """Return the Mermaid representation of the compiled LangGraph workflow."""
    graph = build_rag_graph(rag_index=rag_index)
    return graph.get_graph().draw_mermaid()


def run_rag_graph(
    user_query: str,
    target_date: Optional[str] = None,
    rag_index: Optional[LocalRAGIndex] = None,
    decide_fn: Optional[DecisionCallback] = None,
    answer_fn: Optional[AnswerCallback] = None,
    trace_output_path: Optional[Path] = None,
) -> GraphAgentState:
    """Execute the compiled LangGraph workflow and record JSONL step trace."""
    t_start = time.time()
    compiled = build_rag_graph(
        rag_index=rag_index,
        decide_fn=decide_fn,
        answer_fn=answer_fn,
    )
    initial_state: GraphAgentState = {
        "user_query": user_query,
        "target_date": target_date or datetime.now().strftime("%d-%m-%Y"),
        "active_query": user_query,
        "retrieved_chunks": [],
        "last_search_new_count": 0,
        "search_count": 0,
        "max_searches": MAX_SEARCHES,
        "tool_observations": [],
        "tool_calls_count": 0,
        "max_tool_calls": MAX_TOOL_CALLS,
        "repair_attempted": False,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "step_trace": [],
    }

    final_state: GraphAgentState = compiled.invoke(initial_state)
    total_delay = round(time.time() - t_start, 3)

    init_trace_file()
    steps = final_state.get("step_trace", [])
    for idx, step_rec in enumerate(steps, start=1):
        enriched = {
            "step": idx,
            "model_provider": os.getenv("MODEL_PROVIDER", "google-ai-studio"),
            "model": MODEL_NAME,
            "status": final_state.get("outcome_status", "IN_PROGRESS") if idx == len(steps) else "IN_PROGRESS",
            **step_rec,
        }
        if idx == len(steps):
            enriched["total_duration_seconds"] = total_delay
            enriched["verified_citations"] = final_state.get("verified_citations", [])
        record_step(enriched)
        if trace_output_path is not None:
            trace_output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(trace_output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    return final_state


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "Ile białka na kilogram masy ciała powinienem jeść przy treningu siłowym?"

    if trace_file := os.getenv("RAG_TRACE_PATH"):
        t_path = Path(trace_file)
        if t_path.exists():
            t_path.unlink()
    else:
        t_path = None

    state = run_rag_graph(query, trace_output_path=t_path)
    print(f"\n[Status]: {state.get('outcome_status')}")
    print(f"[Zweryfikowane cytowania]: {state.get('verified_citations')}")
    print(f"\n[Odpowiedź końcowa]:\n{state.get('final_answer')}")
