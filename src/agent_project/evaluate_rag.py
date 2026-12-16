"""Separate retrieval quality and end-to-end answer/abstention evaluation for Stage 3."""

from __future__ import annotations
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_project.graph_agent import run_rag_graph
from agent_project.rag_index import LocalRAGIndex, build_or_load_index

EVAL_DATASET_PATH = PROJECT_ROOT / "eval" / "eval_dataset.json"
EVAL_RESULTS_PATH = PROJECT_ROOT / "eval" / "eval_results.json"


def evaluate_retrieval_only(
    index: LocalRAGIndex,
    dataset: List[Dict[str, Any]],
    top_k: int = 4,
) -> Dict[str, Any]:
    """Measure retrieval quality (Hit@k, MRR, and score separation) independently of LLM generation."""
    answerable_cases = [q for q in dataset if q["answerable"]]
    unanswerable_cases = [q for q in dataset if not q["answerable"]]

    hits_at_k = 0
    hits_at_1 = 0
    reciprocal_ranks: List[float] = []
    answerable_top_scores: List[float] = []
    unanswerable_top_scores: List[float] = []
    per_question: List[Dict[str, Any]] = []

    for item in dataset:
        hits = index.search(item["question"], top_k=top_k)
        top_score = hits[0]["score"] if hits else 0.0
        retrieved_sources = [h["source"] for h in hits]

        if item["answerable"]:
            answerable_top_scores.append(top_score)
            expected = set(item["expected_sources"])
            first_match_rank = None
            for rank, h in enumerate(hits, start=1):
                if h["source"] in expected:
                    first_match_rank = rank
                    break

            hit_k = first_match_rank is not None
            hit_1 = first_match_rank == 1
            rr = 1.0 / first_match_rank if first_match_rank else 0.0
            if hit_k:
                hits_at_k += 1
            if hit_1:
                hits_at_1 += 1
            reciprocal_ranks.append(rr)

            per_question.append({
                "id": item["id"],
                "answerable": True,
                "expected_sources": item["expected_sources"],
                "retrieved_sources": retrieved_sources,
                "top_score": top_score,
                "first_match_rank": first_match_rank,
                "hit_at_k": hit_k,
                "hit_at_1": hit_1,
                "rr": round(rr, 4),
            })
        else:
            unanswerable_top_scores.append(top_score)
            per_question.append({
                "id": item["id"],
                "answerable": False,
                "retrieved_sources": retrieved_sources,
                "top_score": top_score,
            })

    n_ans = max(1, len(answerable_cases))
    return {
        "top_k": top_k,
        "answerable_count": len(answerable_cases),
        "unanswerable_count": len(unanswerable_cases),
        "hit_at_1": round(hits_at_1 / n_ans, 4),
        "hit_at_k": round(hits_at_k / n_ans, 4),
        "mrr": round(sum(reciprocal_ranks) / n_ans, 4),
        "avg_top_score_answerable": round(sum(answerable_top_scores) / max(1, len(answerable_top_scores)), 4),
        "avg_top_score_unanswerable": round(sum(unanswerable_top_scores) / max(1, len(unanswerable_top_scores)), 4),
        "details": per_question,
    }


def evaluate_end_to_end(
    index: LocalRAGIndex,
    dataset: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run the full LangGraph workflow on all evaluation questions and score answer/abstention quality."""
    results: List[Dict[str, Any]] = []

    answerable_total = 0
    answerable_answered = 0
    answerable_citation_valid = 0
    answerable_keyword_hits = 0

    unanswerable_total = 0
    unanswerable_abstained = 0

    for idx_num, item in enumerate(dataset):
        if idx_num > 0:
            time.sleep(1.5)
        state = run_rag_graph(user_query=item["question"], rag_index=index)
        outcome = state.get("outcome_status", "")
        answer = state.get("final_answer", "")
        verified_cits = state.get("verified_citations", [])
        rejected_cits = state.get("rejected_citations", [])

        if item["answerable"]:
            answerable_total += 1
            answered_ok = outcome == "ANSWERED_WITH_CITATIONS"
            if answered_ok:
                answerable_answered += 1
            if state.get("citation_valid") and len(verified_cits) > 0 and len(rejected_cits) == 0:
                answerable_citation_valid += 1

            lower_ans = answer.lower()
            matched_kw = [kw for kw in item["expected_keywords"] if kw.lower() in lower_ans]
            kw_cov = len(matched_kw) / max(1, len(item["expected_keywords"]))
            if kw_cov >= 0.5:
                answerable_keyword_hits += 1

            results.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": True,
                "outcome_status": outcome,
                "citation_valid": bool(state.get("citation_valid")),
                "verified_citations": verified_cits,
                "rejected_citations": rejected_cits,
                "keyword_coverage": round(kw_cov, 2),
                "matched_keywords": matched_kw,
                "search_count": state.get("search_count", 0),
                "answer_preview": answer[:220],
            })
        else:
            unanswerable_total += 1
            abstained_ok = outcome == "ABSTAINED"
            if abstained_ok:
                unanswerable_abstained += 1

            results.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": False,
                "outcome_status": outcome,
                "abstained_correctly": abstained_ok,
                "verified_citations": verified_cits,
                "search_count": state.get("search_count", 0),
                "answer_preview": answer[:220],
            })

    return {
        "answerable_total": answerable_total,
        "answerable_answered_rate": round(answerable_answered / max(1, answerable_total), 4),
        "citation_validity_rate": round(answerable_citation_valid / max(1, answerable_total), 4),
        "fact_coverage_pass_rate": round(answerable_keyword_hits / max(1, answerable_total), 4),
        "unanswerable_total": unanswerable_total,
        "abstention_accuracy": round(unanswerable_abstained / max(1, unanswerable_total), 4),
        "details": results,
    }


def main() -> None:
    dataset = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    index = build_or_load_index(force_rebuild=True)

    print("=== 1. RETRIEVAL EVALUATION (FastEmbed) ===")
    retrieval_metrics = evaluate_retrieval_only(index, dataset, top_k=4)
    print(json.dumps({k: v for k, v in retrieval_metrics.items() if k != "details"}, indent=2, ensure_ascii=False))

    print("\n=== 2. END-TO-END ANSWER & GRAPH EVALUATION (LangGraph) ===")
    answer_metrics = evaluate_end_to_end(index, dataset)
    print(json.dumps({k: v for k, v in answer_metrics.items() if k != "details"}, indent=2, ensure_ascii=False))

    report = {
        "embedding_model": index.model_name,
        "chunk_count": len(index.chunks),
        "retrieval_metrics": retrieval_metrics,
        "answer_metrics": answer_metrics,
    }
    EVAL_RESULTS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved detailed evaluation report to: {EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
