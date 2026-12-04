# Stage 3 Evaluation Report: Retrieval, Answer Grounding & Failure Analysis

## 1. Evaluation Setup
- **Knowledge Base:** 5 domain documents under [`docs/`](../docs/) (`41` section-aware chunks, `max_chars=420`, `overlap=80`).
- **Local Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`, cached locally in `.cache/fastembed/` and persisted as a reproducible index in [`data/rag_index/`](../data/rag_index/).
- **Evaluation Set ([`eval/eval_dataset.json`](eval_dataset.json)):** `12` questions total:
  - `8` answerable questions (`q01`–`q08`) spanning all 5 documents.
  - `4` intentionally unanswerable questions (`q09`–`q12`): type-1 diabetes insulin dosing, PLN market prices in Polish pharmacies, WADA-banned SARMs/steroids, and clinical pediatric ketogenic epilepsy ratios.

---

## 2. Retrieval Quality (Measured Independently of LLM Generation)

| Metric | Pure Dense FastEmbed (Baseline) | Hybrid (FastEmbed + Polish Stem Boost) |
| :--- | :---: | :---: |
| **Hit@1 (Answerable)** | `0.75` (6/8) | **`1.00`** (8/8) |
| **Hit@4 (Answerable)** | `1.00` (8/8) | **`1.00`** (8/8) |
| **MRR** | `0.875` | **`1.00`** |
| **Avg Top Score (Answerable)** | `0.6729` | **`0.8192`** |
| **Avg Top Score (Unanswerable)** | `0.4390` | `0.4613` |
| **Signal Margin (Ans - Unans)** | `+0.2339` | **`+0.3579`** |

---

## 3. End-to-End Graph & Answer Quality ([`eval/eval_results.json`](eval_results.json))

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Answerable Answered Rate** | `1.00` (8/8) | All 8 transitioned to `ANSWERED_WITH_CITATIONS`. |
| **Verified Citation Validity** | `1.00` (8/8) | Checked deterministically in `citations.py`; `0` rejected citations. |
| **Fact / Keyword Coverage** | `1.00` (8/8) | Every answer matched `100%` of expected factual values (`1.6–2.2`, `400–800`, `10.0 MET`, etc.). |
| **Abstention Accuracy (Unanswerable)** | `1.00` (4/4) | All 4 (`q09`–`q12`) transitioned to `ABSTAINED` and named missing evidence. |

---

## 4. Failure Analysis & Verified Mitigations

### Failure Case 1: Multi-Hop Query Falsely Aborted After Bounded Search (`stage3_grounded_citation`)
- **Symptom:** Query *"Co mówią wytyczne o progu leucynowym i oknie anabolicznym oraz jakie dawkowanie beta-alaniny i kreatyny zaleca grupa A?"* initially returned `ABSTAINED` via `retrieve -> assess_evidence -> bounded_search -> assess_evidence -> abstain`, even though all facts exist in `docs/`.
- **Root Cause:**
  1. Initial retrieval pulled 4 chunks only from `suplementacja_sportowa.md`.
  2. `assess_evidence` correctly issued `search_again` with `"próg leucynowy okno anaboliczne dawkowanie kreatyny"`, but under pure dense `paraphrase-multilingual-MiniLM-L12-v2` embeddings, rare Polish compound terms (`leucynowy`, `anaboliczne`) were diluted by repeated document title headers; `wytyczne_bialko_i_makroskladniki.md#chunk-5` scored only **`0.1085`** (below `top_k=4` and below `MIN_NEW_EVIDENCE_SCORE=0.25`).
  3. With `MAX_SEARCHES=2`, search budget expired before the graph could issue a focused query for protein/anabolic window separately.
- **Mitigation & Verification:**
  - Added lightweight 5-char Polish lexical stem overlap reranking (`+ 0.25 * overlap`) in [`src/agent_project/rag_index.py`](../src/agent_project/rag_index.py) and increased `MAX_SEARCHES=3`.
  - After the fix, `wytyczne_bialko_i_makroskladniki.md#chunk-5` moved into top-4 (`0.2752` even on the combined query), and re-running the full workflow (`traces/stage3_grounded_citation.jsonl`) completed in 8 steps (`retrieve -> assess_evidence -> bounded_search -> assess_evidence -> bounded_search -> assess_evidence -> generate_answer -> verify_citations`) with **5 verified citations** across both documents.

### Failure Case 2: Dense Rank-1 Inversion (`q02`, `q04`) & High-Score Unanswerable Overlap (`q10`)
- **Symptom:** Under pure dense embeddings, `q02` (sodium/carbs >60 min) and `q04` (creatine loading phase) ranked the wrong document at #1 (`suplementacja_sportowa.md` vs `nawodnienie_i_elektrolity.md`), achieving `Hit@1 = 0.75`. Meanwhile, unanswerable `q10` (creatine price in PLN) received a relatively high similarity score (`0.5685`) due to keyword overlap on `"monohydrat kreatyny"`.
- **Takeaway:**
  - Hybrid reranking eliminated Rank-1 inversions (`Hit@1`: `0.75 -> 1.00`).
  - Cosine similarity thresholding alone cannot reliably separate `q10` (`0.5685`) from answerable queries (`q07` `0.6100`); explicit semantic assessment (`assess_evidence` -> `abstain`) is mandatory.
