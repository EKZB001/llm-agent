"""Stage 3 tests: document chunking, local RAG search, citation checks, and LangGraph transitions."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List
import numpy as np
import pytest

from agent_project.citations import verify_answer_citations
from agent_project.graph_agent import build_rag_graph, export_graph_mermaid, run_rag_graph
from agent_project.rag_index import (
    DocumentChunk,
    LocalRAGIndex,
    build_or_load_index,
    load_and_chunk_documents,
    split_markdown_document,
)


class DeterministicMockEmbedder:
    """Fast deterministic bag-of-characters/keywords embedder for offline unit tests."""

    _KEYWORDS = [
        "białk",
        "kreatyn",
        "nawodn",
        "sód",
        "met",
        "biegan",
        "ryż",
        "deficyt",
        "kofein",
        "tłuszcz",
        "bezpieczeństw",
        "usuw",
        "elektrolit",
        "witamin",
    ]

    def embed(self, documents: str | Iterable[str], **_kwargs: Any) -> Iterable[np.ndarray]:
        docs = [documents] if isinstance(documents, str) else list(documents)
        for doc in docs:
            lower = doc.lower()
            vec = np.zeros(len(self._KEYWORDS) + 4, dtype=np.float32)
            for i, kw in enumerate(self._KEYWORDS):
                vec[i] = float(lower.count(kw) * 2 + (1 if kw in lower else 0))
            # Small deterministic fallback signature so even unseen text has non-zero norm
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
        "# Przykładowy Dokument\n\n"
        "## Sekcja Pierwsza\n"
        "Pierwszy akapit o białku 1.6-2.2 g/kg.\n\n"
        "## Sekcja Druga\n"
        "Drugi akapit o kreatynie 3-5 g dziennie.\n"
    )
    chunks = split_markdown_document("test_doc.md", sample_md, max_chars=250, overlap_chars=40)
    assert len(chunks) >= 2
    assert all(c.source == "test_doc.md" for c in chunks)
    assert chunks[0].chunk_id == "test_doc.md#chunk-0"
    assert "Sekcja Pierwsza" in chunks[0].section
    assert "Sekcja Druga" in chunks[1].section


def test_local_rag_index_build_save_load_and_search(tmp_path: Path) -> None:
    """Index builds deterministically, persists to disk, reloads, and ranks relevant chunks first."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "bialko.md").write_text(
        "# Białko\n\n## Siła\nSpożycie białka dla sportowca siłowego to 1.6-2.2 g/kg.",
        encoding="utf-8",
    )
    (docs_dir / "nawodnienie.md").write_text(
        "# Nawodnienie\n\n## Sód\nW trakcie długiego wysiłku potrzebny jest sód i nawodnienie.",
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

    # Reload from disk and verify search ranks bialko first
    reloaded = LocalRAGIndex.load(index_dir=index_dir, cache_dir=cache_dir, embedder=mock_emb)
    hits = reloaded.search("Ile białka potrzebuję?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["source"] == "bialko.md"
    assert hits[0]["score"] >= hits[1]["score"]


def test_project_docs_chunking_coverage() -> None:
    """Verify all 5 domain knowledge documents exist and produce clean tagged fragments."""
    chunks = load_and_chunk_documents()
    sources = {c.source for c in chunks}
    assert len(sources) >= 5
    assert "wytyczne_bialko_i_makroskladniki.md" in sources
    assert "nawodnienie_i_elektrolity.md" in sources
    assert "wydatek_energetyczny_i_met.md" in sources
    assert "suplementacja_sportowa.md" in sources
    assert "procedury_rejestrowania_macrotrack.md" in sources
    assert all(c.chunk_id.startswith(c.source) for c in chunks)


# ============================================================================
# 2. CITATION VERIFICATION TESTS (Isolated Deterministic Code Check)
# ============================================================================

def test_citation_verifier_accepts_retrieved_and_rejects_fabricated() -> None:
    """Code gate must approve retrieved sources/tools and block unretrieved citations."""
    retrieved = [
        {
            "chunk_id": "wytyczne_bialko_i_makroskladniki.md#chunk-0",
            "source": "wytyczne_bialko_i_makroskladniki.md",
            "score": 0.85,
            "text": "Trening siłowy: 1.6-2.2 g/kg białka.",
        }
    ]
    tools = [{"tool_name": "read_daily_log", "status": "success", "result": {}}]

    # Valid citations
    valid = verify_answer_citations(
        "Zalecane białko to 1.6-2.2 g/kg [wytyczne_bialko_i_makroskladniki.md#chunk-0], "
        "a w dzienniku masz 100g [tool:read_daily_log].",
        retrieved,
        tools,
    )
    assert valid["is_valid"] is True
    assert "wytyczne_bialko_i_makroskladniki.md#chunk-0" in valid["verified_citations"]
    assert "tool:read_daily_log" in valid["verified_citations"]
    assert valid["rejected_citations"] == []

    # Fabricated citation
    fake = verify_answer_citations(
        "Według badań należy jeść 3 g/kg [wymyslony_artykul_2026.md].",
        retrieved,
        tools,
    )
    assert fake["is_valid"] is False
    assert "wymyslony_artykul_2026.md" in fake["rejected_citations"]
    assert "wymyslony_artykul_2026.md" not in fake["sanitized_answer"]

    # Missing any citation
    no_cit = verify_answer_citations("Zalecane białko to 1.6-2.2 g/kg.", retrieved, tools)
    assert no_cit["is_valid"] is False
    assert no_cit["has_any_citation"] is False


# ============================================================================
# 3. LANGGRAPH EXECUTION GRAPH TESTS (All Required Decision Paths)
# ============================================================================

def _make_test_index(tmp_path: Path) -> LocalRAGIndex:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "wytyczne_bialko_i_makroskladniki.md").write_text(
        "# Wytyczne Białko\n\n## Siła\nTrening siłowy wymaga 1.6-2.2 g/kg białka dziennie.\n\n"
        "## Okno\nOkno anaboliczne trwa 4-6 godzin.\n\n"
        "## Tłuszcze\nMinimalna podaż tłuszczów to 0.6-0.7 g/kg masy ciała.",
        encoding="utf-8",
    )
    (docs_dir / "nawodnienie_i_elektrolity.md").write_text(
        "# Nawodnienie\n\n## Elektrolity\nNapój izotoniczny dostarcza 400-800 mg sodu na litr.",
        encoding="utf-8",
    )
    (docs_dir / "suplementacja_sportowa.md").write_text(
        "# Suplementacja\n\n## Kreatyna\nMonohydrat kreatyny stosuj w dawce 3-5 g dziennie bez fazy ładowania.\n\n"
        "## Witamina D3\nWitamina D3 wspiera odporność w okresie jesienno-zimowym.",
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

    def mock_decider(state: Dict[str, Any]) -> Dict[str, Any]:
        calls["assess"] += 1
        if calls["assess"] == 1:
            return {
                "action": "search_again",
                "reason": "Pierwsze zapytanie nie trafiło w dokładną dawkę kreatyny.",
                "refined_query": "monohydrat kreatyny dawka",
            }
        return {
            "action": "answer",
            "reason": "Wtórne wyszukiwanie dostarczyło dokładną dawkę kreatyny.",
        }

    def mock_answerer(state: Dict[str, Any], _repair: bool) -> Dict[str, Any]:
        target_chunk = next(
            (c["chunk_id"] for c in state["retrieved_chunks"] if "suplementacja" in c["source"]),
            state["retrieved_chunks"][0]["chunk_id"],
        )
        return {"answer": f"Dawka kreatyny to 3-5 g dziennie [{target_chunk}]."}

    graph = build_rag_graph(
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=mock_answerer,
        top_k=2,
    )
    final_state = graph.invoke(
        {
            "user_query": "Ile białka i jak stosować suplement?",
            "target_date": "04-12-2026",
            "active_query": "Ile białka i jak stosować suplement?",
            "retrieved_chunks": [],
            "last_search_new_count": 0,
            "search_count": 0,
            "max_searches": 2,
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
            "reason": "Brak danych o insulinie, spróbuj innego zapytania.",
            "refined_query": "insulina cukrzyca typu 1 półmaraton",
        }

    # Pre-populate search with top_k=2 so no unseen chunks remain
    final_state = run_rag_graph(
        user_query="Jak dawkować insulinę w cukrzycy?",
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=lambda _s, _r: {"answer": ""},
    )
    assert final_state["outcome_status"] == "ABSTAINED"
    assert "wstrzymanie odpowiedzi" in final_state["final_answer"].lower()
    assert final_state["verified_citations"] == []


def test_graph_path_ask_clarification(tmp_path: Path) -> None:
    """Ambiguous user query routes to ask_clarification node."""
    idx = _make_test_index(tmp_path)

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "action": "ask_user",
            "reason": "Pytanie nie określa celu ani rodzaju aktywności.",
            "clarification_question": "Czy trenujesz siłowo czy wytrzymałościowo?",
        }

    final_state = run_rag_graph(
        user_query="Ile mam jeść?",
        rag_index=idx,
        decide_fn=mock_decider,
        answer_fn=lambda _s, _r: {"answer": ""},
    )
    assert final_state["outcome_status"] == "NEEDS_CLARIFICATION"
    assert "Czy trenujesz siłowo czy wytrzymałościowo?" in final_state["final_answer"]


def test_graph_path_domain_tool_plus_rag_answer(tmp_path: Path) -> None:
    """Agent chooses use_tool -> executes MacroTrack tool -> returns to assess -> grounded answer."""
    idx = _make_test_index(tmp_path)
    calls = {"assess": 0}

    def mock_decider(_state: Dict[str, Any]) -> Dict[str, Any]:
        calls["assess"] += 1
        if calls["assess"] == 1:
            return {
                "action": "use_tool",
                "reason": "Muszę obliczyć spalone kalorie dla biegu.",
                "tool_name": "estimate_burned_calories",
                "tool_args": {"activity": "bieganie", "duration_minutes": 30},
            }
        return {"action": "answer", "reason": "Mam dane z narzędzia i dokumentów."}

    def mock_answerer(state: Dict[str, Any], _repair: bool) -> Dict[str, Any]:
        chunk_id = state["retrieved_chunks"][0]["chunk_id"]
        burned = state["tool_observations"][0]["result"]["burned_calories"]
        return {
            "answer": (
                f"Spalono {burned} kcal [tool:estimate_burned_calories], "
                f"a białko ustaw na 1.6-2.2 g/kg [{chunk_id}]."
            )
        }

    final_state = run_rag_graph(
        user_query="Ile spaliłem w 30 min biegu i ile białka potrzebuję?",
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
        user_query="Ile białka?",
        rag_index=idx,
        decide_fn=lambda _s: {"action": "answer", "reason": "Mamy fragment."},
        answer_fn=lambda _s, _repair: {"answer": "Jedz 2g/kg [zmyslony_pdf_2026.pdf]."},
    )
    assert final_state["outcome_status"] == "ABSTAINED"
    assert final_state["citation_valid"] is False
    assert final_state["verified_citations"] == []
