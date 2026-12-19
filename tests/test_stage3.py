"""Stage 3 tests: document chunking, local RAG search, citation checks, and LangGraph transitions."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable
import numpy as np

from agent_project.citations import verify_answer_citations
from agent_project.graph_agent import build_rag_graph, export_graph_mermaid, run_rag_graph
from agent_project.rag_index import (
    LocalRAGIndex,
    build_or_load_index,
    load_and_chunk_documents,
    split_markdown_document,
)


class DeterministicMockEmbedder:
    """Fast deterministic keyword embedder for offline unit tests."""

    _KEYWORDS = [
        "protein",
        "creatin",
        "hydrat",
        "sodium",
        "met",
        "running",
        "rice",
        "deficit",
        "caffein",
        "fat",
        "safety",
        "delet",
        "electrolyt",
        "vitamin",
    ]

    def embed(self, documents: str | Iterable[str], **_kwargs: Any) -> Iterable[np.ndarray]:
        docs = [documents] if isinstance(documents, str) else list(documents)
        for doc in docs:
            lower = doc.lower()
            vec = np.zeros(len(self._KEYWORDS) + 4, dtype=np.float32)
            for i, kw in enumerate(self._KEYWORDS):
                vec[i] = float(lower.count(kw) * 2 + (1 if kw in lower else 0))
            vec[-4] = float((sum(ord(ch) for ch in lower) % 17) + 1) * 0.05
            vec[-3] = float(len(lower) % 13) * 0.03
            yield vec

    def query_embed(self, query: str | Iterable[str], **_kwargs: Any) -> Iterable[np.ndarray]:
        return self.embed(query)


# ============================================================================
# 1. RETRIEVAL & CHUNKING TESTS (Isolated from Answer Generation)
# ============================================================================

def test_split_markdown_preserves_source_and_sections() -> None:
    """Chunker must split markdown by headings while keeping source name on every fragment."""
    sample_md = (
        "# Sample Document\n\n"
        "## First Section\n"
        "First paragraph about protein intake 1.6-2.2 g/kg.\n\n"
        "## Second Section\n"
        "Second paragraph about creatine 3-5 g daily.\n"
    )
    chunks = split_markdown_document("test_doc.md", sample_md, max_chars=250, overlap_chars=40)
    assert len(chunks) >= 2
    assert all(c.source == "test_doc.md" for c in chunks)
    assert chunks[0].chunk_id == "test_doc.md#chunk-0"
    assert "First Section" in chunks[0].section
    assert "Second Section" in chunks[1].section


def test_local_rag_index_build_save_load_and_search(tmp_path: Path) -> None:
    """Index builds deterministically, persists to disk, reloads, and ranks relevant chunks first."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "protein.md").write_text(
        "# Protein\n\n## Strength\nDaily protein intake for strength athletes is 1.6-2.2 g/kg.",
        encoding="utf-8",
    )
    (docs_dir / "hydration.md").write_text(
        "# Hydration\n\n## Sodium\nDuring long exercise, sodium and hydration replacement is required.",
        encoding="utf-8",
    )

    index_dir = tmp_path / "rag_index"
    cache_dir = tmp_path / ".cache"
    mock_emb = DeterministicMockEmbedder()

    idx = build_or_load_index(
        docs_dir=docs_dir,
        index_dir=index_dir,
        cache_dir=cache_dir,
        embedder=mock_emb,
    )
    assert len(idx.chunks) == 2
    assert (index_dir / "chunks.json").exists()
    assert (index_dir / "embeddings.npy").exists()
    assert (index_dir / "manifest.json").exists()

    reloaded = LocalRAGIndex.load(index_dir=index_dir, cache_dir=cache_dir, embedder=mock_emb)
    hits = reloaded.search("How much protein do I need?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["source"] == "protein.md"
    assert hits[0]["score"] >= hits[1]["score"]


def test_project_docs_chunking_coverage() -> None:
    """Verify all 5 domain knowledge documents exist and produce clean tagged fragments."""
    chunks = load_and_chunk_documents()
    sources = {c.source for c in chunks}
    assert len(sources) >= 5
    assert "protein_and_macros.md" in sources
    assert "hydration_and_electrolytes.md" in sources
    assert "energy_expenditure_and_met.md" in sources
    assert "sports_supplementation.md" in sources
    assert "macrotrack_logging_procedures.md" in sources
    assert all(c.chunk_id.startswith(c.source) for c in chunks)


# ============================================================================
# 2. CITATION VERIFICATION TESTS (Isolated Deterministic Code Check)
# ============================================================================

def test_citation_verifier_accepts_retrieved_and_rejects_fabricated() -> None:
    """Code gate must approve retrieved sources/tools and block unretrieved citations."""
    retrieved = [
        {
            "chunk_id": "protein_and_macros.md#chunk-0",
            "source": "protein_and_macros.md",
            "score": 0.85,
            "text": "Strength training: 1.6-2.2 g/kg protein.",
        }
    ]
    tools = [{"tool_name": "read_daily_log", "status": "success", "result": {}}]

    valid = verify_answer_citations(
        "Recommended protein is 1.6-2.2 g/kg [protein_and_macros.md#chunk-0], "
        "and your log shows 100g [tool:read_daily_log].",
        retrieved,
        tools,
    )
    assert valid["is_valid"] is True
    assert "protein_and_macros.md#chunk-0" in valid["verified_citations"]
    assert "tool:read_daily_log" in valid["verified_citations"]
    assert valid["rejected_citations"] == []

    fake = verify_answer_citations(
        "Studies recommend 3 g/kg [fabricated_paper_2026.md].",
        retrieved,
        tools,
    )
    assert fake["is_valid"] is False
    assert "fabricated_paper_2026.md" in fake["rejected_citations"]
    assert "fabricated_paper_2026.md" not in fake["sanitized_answer"]

    no_cit = verify_answer_citations("Recommended protein is 1.6-2.2 g/kg.", retrieved, tools)
    assert no_cit["is_valid"] is False
    assert no_cit["has_any_citation"] is False


# ============================================================================
# 3. LANGGRAPH EXECUTION GRAPH TESTS (All Required Decision Paths)
# ============================================================================

def _make_test_index(tmp_path: Path) -> LocalRAGIndex:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "protein_and_macros.md").write_text(
        "# Protein Guidelines\n\n## Strength\nStrength training requires 1.6-2.2 g/kg protein daily.\n\n"
        "## Window\nThe anabolic window lasts 4-6 hours.\n\n"
        "## Fats\nMinimum dietary fat is 0.6-0.7 g/kg body weight.",
        encoding="utf-8",
    )
    (docs_dir / "hydration_and_electrolytes.md").write_text(
        "# Hydration\n\n## Electrolytes\nIsotonic drinks provide 400-800 mg sodium per liter.",
        encoding="utf-8",
    )
    (docs_dir / "sports_supplementation.md").write_text(
        "# Supplementation\n\n## Creatine\nCreatine monohydrate dosing is 3-5 g daily without loading.\n\n"
        "## Vitamin D3\nVitamin D3 supports immunity during autumn and winter.",
        encoding="utf-8",
    )
    return build_or_load_index(
        docs_dir=docs_dir,
        index_dir=tmp_path / "idx",
        cache_dir=tmp_path / ".cache",
        embedder=DeterministicMockEmbedder(),
    )


def test_graph_mermaid_contains_all_nodes(tmp_path: Path) -> None:
    """Explicit state graph must expose all decision, tool, search, and citation nodes."""
    idx = _make_test_index(tmp_path)
    mermaid = export_graph_mermaid(rag_index=idx)
    for node in [
        "retrieve",
        "assess_evidence",
        "bounded_search",
        "execute_domain_tool",
        "generate_answer",
        "verify_citations",
        "repair_or_abstain",
        "ask_clarification",
        "abstain",
    ]:
        assert node in mermaid


def test_graph_path_search_again_then_answer_with_citations(tmp_path: Path) -> None:
    """First search insufficient -> bounded_search finds new chunk -> answer verified with citation."""
    idx = _make_test_index(tmp_path)
    calls = {"assess": 0}

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        calls["assess"] += 1
        if calls["assess"] == 1:
            return {
                "action": "search_again",
                "reason": "First query did not match the exact creatine dose.",
                "refined_query": "creatine monohydrate dosing",
            }
        return {
            "action": "answer",
            "reason": "Secondary search found the exact creatine dosage.",
        }

    def mock_answerer(state: Dict[str, Any], _repair: bool) -> Dict[str, Any]:
        target_chunk = next(
            (c["chunk_id"] for c in state["retrieved_chunks"] if "supplementation" in c["source"]),
            state["retrieved_chunks"][0]["chunk_id"],
        )
        return {"answer": f"Creatine maintenance dose is 3-5 g daily [{target_chunk}]."}

    graph = build_rag_graph(
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=mock_answerer,
        top_k=2,
    )
    final_state = graph.invoke(
        {
            "user_query": "How much protein and how to take supplement?",
            "target_date": "04-12-2026",
            "active_query": "How much protein and how to take supplement?",
            "retrieved_chunks": [],
            "last_search_new_count": 0,
            "search_count": 0,
            "max_searches": 3,
            "tool_observations": [],
            "tool_calls_count": 0,
            "max_tool_calls": 2,
            "repair_attempted": False,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "step_trace": [],
        }
    )
    assert final_state["outcome_status"] == "ANSWERED_WITH_CITATIONS"
    assert final_state["search_count"] == 2
    assert final_state["citation_valid"] is True
    assert len(final_state["verified_citations"]) == 1
    assert any(s["node"] == "bounded_search" for s in final_state["step_trace"])


def test_graph_path_bounded_search_no_new_evidence_abstains(tmp_path: Path) -> None:
    """When secondary search finds no new chunks above threshold, graph must transition to abstain."""
    idx = _make_test_index(tmp_path)

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "action": "search_again",
            "reason": "Missing insulin guidelines; trying one more query.",
            "refined_query": "insulin type 1 diabetes half marathon",
        }

    final_state = run_rag_graph(
        user_query="How to dose insulin in diabetes?",
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=lambda _s, _r: {"answer": ""},
    )
    assert final_state["outcome_status"] == "ABSTAINED"
    assert "abstention" in final_state["final_answer"].lower()
    assert final_state["verified_citations"] == []


def test_graph_path_ask_clarification(tmp_path: Path) -> None:
    """Ambiguous user query routes to ask_clarification node."""
    idx = _make_test_index(tmp_path)

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "action": "ask_user",
            "reason": "Goal and training type are unspecified.",
            "clarification_question": "Are you doing strength training or endurance exercise?",
        }

    final_state = run_rag_graph(
        user_query="How much should I eat?",
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=lambda _s, _r: {"answer": ""},
    )
    assert final_state["outcome_status"] == "NEEDS_CLARIFICATION"
    assert "Are you doing strength training or endurance exercise?" in final_state["final_answer"]


def test_graph_path_domain_tool_plus_rag_answer(tmp_path: Path) -> None:
    """Agent chooses use_tool -> executes MacroTrack tool -> returns to assess -> grounded answer."""
    idx = _make_test_index(tmp_path)
    calls = {"assess": 0}

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        calls["assess"] += 1
        if calls["assess"] == 1:
            return {
                "action": "use_tool",
                "reason": "Need to calculate calories burned for running.",
                "tool_name": "estimate_burned_calories",
                "tool_args": {"activity": "running", "duration_minutes": 30},
            }
        return {"action": "answer", "reason": "We have both tool and document evidence."}

    def mock_answerer(state: Dict[str, Any], _repair: bool) -> Dict[str, Any]:
        chunk_id = state["retrieved_chunks"][0]["chunk_id"]
        burned = state["tool_observations"][0]["result"]["burned_calories"]
        return {
            "answer": (
                f"Burned {burned} kcal [tool:estimate_burned_calories], "
                f"and keep protein at 1.6-2.2 g/kg [{chunk_id}]."
            )
        }

    final_state = run_rag_graph(
        user_query="How much did I burn in a 30 min run and how much protein do I need?",
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=mock_answerer,
    )
    assert final_state["outcome_status"] == "ANSWERED_WITH_CITATIONS"
    assert final_state["tool_calls_count"] == 1
    assert "tool:estimate_burned_calories" in final_state["verified_citations"]


def test_graph_citation_gate_blocks_hallucinated_source(tmp_path: Path) -> None:
    """If answerer hallucinates a fake citation even after repair, Python forces abstention."""
    idx = _make_test_index(tmp_path)

    final_state = run_rag_graph(
        user_query="How much protein?",
        rag_index=idx,
        decide_fn=lambda _s: {"action": "answer", "reason": "Fragment retrieved."},
        answer_fn=lambda _s, _repair: {"answer": "Eat 2g/kg [fabricated_pdf_2026.pdf]."},
    )
    assert final_state["outcome_status"] == "ABSTAINED"
    assert final_state["citation_valid"] is False
    assert final_state["verified_citations"] == []


def test_citation_years_and_graph_unknown_action_and_failed_repair_accounting(
    tmp_path: Path,
) -> None:
    """Year tags like [2026] are ignored; unknown action logs real name; failed repair counts tokens."""
    retrieved = [
        {"chunk_id": "protein_and_macros.md#chunk-0", "source": "protein_and_macros.md", "score": 0.9, "text": "x"}
    ]
    res = verify_answer_citations(
        "Updated in [2026]: eat 1.6-2.2 g/kg [protein_and_macros.md#chunk-0].",
        retrieved,
    )
    assert res["is_valid"] is True
    assert res["rejected_citations"] == []

    idx = _make_test_index(tmp_path)
    unknown_state = run_rag_graph(
        user_query="Test unknown action",
        rag_index=idx,
        decide_fn=lambda _s: {"action": "teleport_now", "reason": "invalid"},
        answer_fn=lambda _s, _r: {"answer": ""},
    )
    assert unknown_state["outcome_status"] == "ABSTAINED"
    assert "teleport_now" in unknown_state["missing_evidence"]

    calls = {"n": 0}

    def bad_repair_answerer(_s: Dict[str, Any], is_repair: bool) -> Dict[str, Any]:
        calls["n"] += 1
        fake = "fake_first.md" if not is_repair else "fake_second.md"
        return {"answer": f"Claim [{fake}].", "prompt_tokens": 111, "completion_tokens": 22}

    rep_state = run_rag_graph(
        user_query="How much protein?",
        rag_index=idx,
        decide_fn=lambda _s: {"action": "answer", "reason": "ok", "prompt_tokens": 10, "completion_tokens": 5},
        answer_fn=bad_repair_answerer,
    )
    assert calls["n"] == 2
    assert rep_state["outcome_status"] == "ABSTAINED"
    assert "fake_second.md" in rep_state["rejected_citations"]
    assert "fake_second.md" in rep_state["final_answer"]
    assert rep_state["total_prompt_tokens"] == 10 + 111 + 111
    assert rep_state["total_completion_tokens"] == 5 + 22 + 22
