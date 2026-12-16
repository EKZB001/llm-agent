# Stage 3 Evaluation Report: Retrieval, Answer Grounding & Failure Analysis

## 1. Evaluation Setup
- **Knowledge Base:** 5 English domain documents under [`docs/`](../docs/) (`40` section-aware chunks, `max_chars=420`, `overlap=80`).
- **Local Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`, cached locally in `.cache/fastembed/` and persisted as a reproducible index in [`data/rag_index/`](../data/rag_index/).
- **Evaluation Set ([`eval/eval_dataset.json`](eval_dataset.json)):** `12` questions total:
  - `8` answerable questions (`q01`–`q08`) spanning all 5 documents.
  - `4` intentionally unanswerable questions (`q09`–`q12`): type-1 diabetes insulin dosing, PLN market prices in Polish pharmacies, WADA-banned SARMs/steroids, and clinical pediatric ketogenic epilepsy ratios.

---

## 2. Retrieval Quality (Measured Independently of LLM Generation)

| Metric | Pure Dense Baseline (Initial) | Hybrid (FastEmbed + Lexical Stem Boost, English Corpus) |
| :--- | :---: | :---: |
| **Hit@1 (Answerable)** | `0.75` (6/8) | **`1.00`** (8/8) |
| **Hit@4 (Answerable)** | `1.00` (8/8) | **`1.00`** (8/8) |
| **MRR** | `0.875` | **`1.00`** |
| **Avg Top Score (Answerable)** | `0.6729` | **`0.8623`** |
| **Avg Top Score (Unanswerable)** | `0.4390` | `0.4805` |
| **Signal Margin (Ans - Unans)** | `+0.2339` | **`+0.3818`** |

---

## 3. End-to-End Graph & Answer Quality ([`eval/eval_results.json`](eval_results.json))

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Answerable Answered Rate** | `1.00` (8/8) | All 8 transitioned to `ANSWERED_WITH_CITATIONS`. |
| **Verified Citation Validity** | `1.00` (8/8) | Checked deterministically in `citations.py`; `0` rejected citations. |
| **Fact / Keyword Coverage** | `1.00` (8/8) | Every answer matched expected factual values (`1.6–2.2`, `400–800`, `10.0 MET`, etc.). |
| **Abstention Accuracy (Unanswerable)** | `1.00` (4/4) | All 4 (`q09`–`q12`) transitioned to `ABSTAINED` and named missing evidence. |

---

## 4. Failure Analysis & Verified Mitigations

### Failure Case 1: Multi-Hop Query Falsely Aborted After Bounded Search
- **Symptom:** A multi-topic query combining leucine threshold, anabolic window, beta-alanine, and creatine initially returned `ABSTAINED` via `retrieve -> assess_evidence -> bounded_search -> assess_evidence -> abstain`, even though all facts existed in `docs/`.
- **Root Cause:**
  1. Initial retrieval pulled 4 chunks only from `sports_supplementation.md`.
  2. `assess_evidence` issued `search_again`, but under pure dense embeddings, rare domain terms (`leucine`, `anabolic`) were diluted by repeated document title headers, keeping the target chunk below `top_k=4` and `MIN_NEW_EVIDENCE_SCORE`.
  3. With `MAX_SEARCHES=2`, search budget expired before the graph could issue a focused follow-up query for protein/anabolic window separately.
- **Mitigation & Verification:**
  - Added lightweight 5-char lexical stem overlap reranking (`+ 0.25 * overlap`) in [`src/agent_project/rag_index.py`](../src/agent_project/rag_index.py) and increased `MAX_SEARCHES=3`.
  - After the fix, multi-hop queries routinely succeed across multiple `bounded_search` steps with verified citations from both documents.

### Failure Case 2: Dense Rank-1 Inversion & High-Score Unanswerable Overlap (`q10`)
- **Symptom:** Under pure dense embeddings, baseline queries showed Rank-1 inversions (`Hit@1 = 0.75`). Meanwhile, unanswerable `q10` (creatine price in PLN) still receives moderate cosine similarity (`~0.57`) due to entity overlap on `"creatine monohydrate"`.
- **Takeaway:**
  - Hybrid stem reranking eliminated Rank-1 inversions (`Hit@1`: `0.75 -> 1.00`).
  - Cosine similarity thresholding alone cannot reliably separate `q10` from answerable queries; explicit semantic assessment (`assess_evidence` -> `abstain`) is mandatory.
