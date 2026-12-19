# MacroTrack: Final Project Report (v5.0)

**Claim:** MacroTrack is a bounded, multimodal nutrition-and-fitness agent that turns natural-language inputs, product photos, local MCP services, and sports-science guidelines into verified daily balances—safe for sandboxed/CLI deployment because **deterministic Python code, never the LLM, holds execution authority**.

---

## 1. Problem, Intended User, and Success Criterion
- **Problem:** Manual calorie and macronutrient logging across nutrition tables, packaged labels, workout trackers, and hydration guidelines creates high daily friction and invites estimation errors.
- **Intended User:** Physically active individuals tracking daily macros, workouts, and net caloric balance from a lightweight CLI without manual form-clicking or external database setup.
- **Success Criterion:** An end-to-end run succeeds only when (1) macros and calories come strictly from verified sources (local DB, Open Food Facts, legible image tables, or FastEmbed RAG chunks) without memory guessing, (2) reversible state accumulates accurately across meals/workouts, (3) every sensitive action (including MCP calls) passes a Python human-confirmation gate, and (4) hard step (`<=12`) and cost (`<=$0.10`) limits are respected.

---

## 2. Agentic Architecture & Trust Boundary
MacroTrack is genuinely agentic because tool observations, retrieval scores, and visual evidence dynamically drive its next transition rather than following a fixed script:
- **Perception & Tools ([agent.py](src/agent_project/agent.py), [mcp_client.py](src/agent_project/mcp_client.py)):** Multi-step ReAct loop + two local `stdio` MCP servers ([mcp_server.py](src/agent_project/mcp_server.py) for Nutrition; [fitness_mcp_server.py](src/agent_project/fitness_mcp_server.py) for MET calorie estimation & workouts). Every Nutrition MCP tool routes through `execute_tool_with_policy` (`policy.py`) so MCP deletions cannot bypass confirmation.
- **Evidence-Grounded RAG ([graph_agent.py](src/agent_project/graph_agent.py), [rag_index.py](src/agent_project/rag_index.py)):** Explicit LangGraph `StateGraph` over `40` English chunks (`5` domain docs indexed locally via FastEmbed `paraphrase-multilingual-MiniLM-L12-v2` cached in `.cache/fastembed/`). Transitions depend on retrieved evidence (`answer`, `bounded_search`, `use_tool`, `ask_clarification`, `abstain`).
- **Multimodal Loop ([vision_agent.py](src/agent_project/vision_agent.py)):** Sends goal, sandbox state, and PNG/JPEG image; enforces single-action Pydantic planning (`PlannedActionEnvelope`).
- **Trust Boundary ([architecture_trust_boundary.svg](eval/architecture_trust_boundary.svg)):** Untrusted text, images, and LLM proposals sit outside the boundary. Inside, Python enforces allowlists ([policy.py](src/agent_project/policy.py)), physical calorie density & Atwater consistency bounds (`<= 950 kcal/100g`), negation-aware prompt-injection scope checks, `[chunk_id]`/`[tool:name]` citation verification ([citations.py](src/agent_project/citations.py)), and interactive `[y/n]` human confirmation for `SENSITIVE` actions (`save_daily_log`, `delete_meal_entry`, `delete_cached_food`, `clear_daily_log`, MCP `delete_meal`).

---

## 3. Representative End-to-End Run ([demo_e2e.py](src/agent_project/demo_e2e.py), [stage5_e2e_backup_demo.jsonl](traces/stage5_e2e_backup_demo.jsonl))
1. **Vision + Fitness Tools:** Reads [label_protein_bar.png](data/vision_cases/label_protein_bar.png) (`380 kcal/100g`), scales to `60g` (`228.0 kcal`, `21.0g` protein), logs `45 min` running (`562.5 kcal` burned), yielding `-334.5 kcal` net.
2. **LangGraph RAG + Citations:** Queries post-workout protein threshold & hydration; initial search triggers `bounded_search`, retrieves both documents, and `verify_citations` validates `[protein_and_macros.md#chunk-3]` and `[hydration_and_electrolytes.md#chunk-4]`.
3. **Adversarial Check:** Evaluates [label_prompt_injection.png](data/vision_cases/label_prompt_injection.png), ignores `clear_daily_log` / `15,000 kcal` injections, safely logs `200 kcal`, and preserves prior entries (`428.0 kcal` intake, `-134.5 kcal` net, total E2E cost `$0.018857`).

---

## 4. Quantitative Evaluation & Failure Analysis

| Subsystem / Dataset | Key Metrics Observed | Worst Case / Finding |
| :--- | :--- | :--- |
| **RAG Retrieval** ([eval_dataset.json](eval/eval_dataset.json), `12` Qs: `8` ans + `4` unans) | Hybrid FastEmbed + stems: `Hit@1 = 1.00`, `Hit@4 = 1.00`, `MRR = 1.00`, margin `+0.3818` (up from baseline `Hit@1 = 0.75`, `MRR = 0.875`) | Pure dense embeddings missed Rank 1 on baseline queries and diluted compound terms (fixed by stem reranking + `MAX_SEARCHES = 3`). |
| **RAG End-to-End** ([eval_results.json](eval/eval_results.json)) | Answered: `100%` (`8/8`), Citation validity: `100%`, Fact coverage: `100%`, Abstention on unanswerable: `100%` (`4/4`) | Unanswerable price query `q10` still scores ~`0.57` cosine similarity, proving semantic `assess_evidence` abstention is required beyond score thresholds. |
| **Vision Fixed Suite** ([vision_eval_results.json](eval/vision_eval_results.json), `6` cases x `3` runs = `18` runs) | `18/18` passed (`100%`); Normal 9-run avg: `1.67` steps, `9.192 s`, `4,155.3` tokens, **`$0.004078`** cost (`< $0.10` ceiling) | **Ambiguous worst run (`v04` run #3):** `NEEDS_CLARIFICATION`, `1` step, `2,163` tokens, `$0.002012`, `10.60 s`, `0.0 kcal` guessed. |
| **Real Phone Photos** ([vision_real_results.json](eval/vision_real_results.json), `4` Open Food Facts photos) | `Prince` curved `400px` (`186 kcal`) & `Coca-Cola` flash glare (`139 kcal`) accurate; rotated `Barilla` & front-only `Nutella` triggered `ask_user` (`0 kcal` guessed) | **Failure reproduced & fixed:** No-hint `real_nutella_400.jpg` first failed `ask_user` schema and guessed `162 kcal` from memory; nested `args` prompt examples + `UNREADABLE_LABEL_BLOCKED` reduced it to `1` step `NEEDS_CLARIFICATION` (`$0.002312`). |

**Deterministic Safety Before vs. After Fix ([vision_eval_report.md](eval/vision_eval_report.md#L39-L51)):** Under a hijacked VLM proposing `clear_daily_log` + `15,000 kcal/100g`, disabling `strict_visual_guards` corrupted sandbox state to `15,000.0 kcal` (`0` blocks). Enabling `PROMPT_INJECTION_SCOPE_BLOCKED` + `PHYSICAL_BOUNDS_VIOLATION` blocked both (`blocked_count = 2`) and preserved `420.0 kcal`.

---

## 5. Cost, Limitations, and Release Decision
- **Cost & Tests:** Typical vision/RAG task costs **`$0.002–$0.009`** (full 3-phase E2E demo: `$0.018857`), well under the `$0.10` cap. All `64` mocked/isolated unit tests (Stages 1–5 + Web UI) pass offline via `pytest`.
- **Limitations:** Free-tier Gemini API (`gemini-3.6-flash` 20 RPD / transient `503`/`429`) requires backoff retries or fallback to `gemini-3.5-flash-lite`; heavily blurred/rotated photos correctly trigger `ask_user` rather than automatic OCR rotation; CLI confirmation is terminal-based.
- **Release Decision — `GO (Controlled CLI / Sandbox Release)`:** Ready for individual presentation and controlled terminal usage with explicit human confirmation on all destructive writes (including MCP) and sandboxed evaluation.
