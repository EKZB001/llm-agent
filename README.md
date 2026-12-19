# MacroTrack: Bounded Nutrition & Macro Logger Agent

> **Author:** Eryk Zerbin | **Album Number:** 494651  
> **Presentation (Canva):** https://www.canva.com/d/rQ8B9EttEbtN4R0

## 1. Project Overview
MacroTrack is an autonomous, bounded CLI and multimodal agent designed to eliminate the friction of manually logging meals, workouts, and sports-nutrition guidance. Instead of clicking through commercial apps, the user provides natural-language meal/exercise descriptions, product photos, or sports-nutrition questions, and the agent autonomously:
1. Reads the current daily log file for the target date (`DD-MM-YYYY.json`).
2. Checks macronutrient values against a local reference database (`data/nutrition_db.json`).
3. If an item is missing locally, queries the public **Open Food Facts API** as a fallback.
4. Scales serving sizes, logs meals/workouts reversibly, and enforces Python security policies (including MCP confirmation gates and visual safety checks).
5. Emits a structured JSONL audit trace of every reasoning step, tool call, token cost, and execution latency to `traces/trace.jsonl`.

This workflow deliberately requires a multi-step agentic loop: tool outputs (such as a cache miss on an ingredient, policy denial, insufficient RAG evidence, or visual label checks) directly determine the agent's next action.

---

## 2. Target User & Example Requests

* **Target User:** Active individuals tracking daily calorie intake, macronutrients, burned workout calories, and sports-nutrition guidelines from a terminal without navigating complex mobile interfaces.
* **Example Prompts:**
  > *"Today is 10-10-2026. For lunch I had 200g of chicken breast, 80g of basmati rice, and 15g of olive oil. Check my existing log and update my totals."*  
  > *"I just had 150g of natural skyr. Add it to today."* (where skyr is absent from the local database and fetched from Open Food Facts).  
  > *"I ate the 60g protein bar shown in the photo and ran for 45 minutes. Log both and check post-workout protein & hydration rules."*

---

## 3. Success Criteria (Definition of Done)

A run is considered successful when all of the following conditions are met:
1. **Multi-Step Grounding:** Nutritional values and guidelines come exclusively from `nutrition_db.json`, Open Food Facts, legible product photos, or verified FastEmbed RAG chunks without hallucination.
2. **State Continuity & Accumulation:** New meals and workouts accumulate accurately in `logs/DD-MM-YYYY.json` and `data/workouts.json` (or `VisualSandbox` during evaluation).
3. **Fallback Handling (Cache Miss):** When an ingredient is missing locally, the agent queries Open Food Facts and caches it via `cache_food_item`.
4. **Bounded Execution:** Execution is strictly constrained by hard step (`MAX_STEPS = 7` for ReAct, `MAX_VISION_STEPS = 12` for Vision) and cost (`$0.10` per vision run) ceilings.
5. **Deterministic Policy & Auditing:** Every step logs latency, token counts, and estimated USD cost to `trace.jsonl`, and sensitive deletions require explicit Python confirmation.

---

## 4. Decision Loop Architecture

The Stage 1 ReAct agent follows the Reason -> Act -> Observe cycle:

```text
[User Prompt]
      │
      ▼
┌──────────────┐      Tool Call: read_daily_log
│  Agent Loop  │ ───────────────────────────────────► Fetch current daily totals
└──────────────┘ ◄─────────────────────────────────── (Returns existing totals or zeroed template)
      │
      ▼
┌──────────────┐      Tool Call: lookup_local_food
│  Agent Loop  │ ───────────────────────────────────► Query local JSON database
└──────────────┘ ◄───────────────────────────────────
      │
      ├── [Item Found] ─────────────────┐
      │                                 │
      └── [Cache Miss / Not Found]      │
               │                        │
               ▼                        │
         Tool Call:                     │
         query_open_food_facts          │
               │                        │
               ▼                        │
┌──────────────┐                        ▼
│  Agent Loop  │ ◄─── Retrieved data from API / Local DB
└──────────────┘
      │
      ▼
┌──────────────┐      Tool Call: log_meal_entry / save_daily_log
│  Agent Loop  │ ───────────────────────────────────► Scale portions, aggregate macros,
└──────────────┘ ◄─────────────────────────────────── and save to logs/DD-MM-YYYY.json
      │
      ▼
[Final Response] (Meal breakdown + updated daily totals for the user)
```

---

## 5. Setup & Usage Instructions

### Prerequisites
* Python 3.12+ (tested on Python 3.14.5)
* Git

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/EKZB001/llm-agent.git
   cd llm-agent
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -e .
   # or:
   pip install openai python-dotenv pydantic pytest mcp langgraph fastembed pillow
   ```

### Configuration
Create a `.env` file in the root directory (works with Google AI Studio **or** any OpenAI-compatible/local server such as Ollama, LM Studio, or vLLM):
```env
MODEL_API_KEY=your_google_ai_studio_api_key
MODEL_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
MODEL_NAME=gemini-3.5-flash-lite
MODEL_PROVIDER=google-ai-studio
```
> **Local / Custom OpenAI-Compatible Models:** Point `MODEL_BASE_URL` to your local server (e.g., `http://localhost:11434/v1` for Ollama) and optionally set `MODEL_NAME` and `MODEL_PROVIDER=ollama`. The Web UI model selector dynamically discovers chat/vision models from `/v1/models` without injecting Gemini-only fallbacks.

### Running the Agent
* **One-click Windows Web UI launcher (activates `.venv`, starts the server, and opens the browser):**
  Double-click [`start_macrotrack.bat`](start_macrotrack.bat) (or run `start_macrotrack.bat` in terminal).
* **Gemini-style Web Chat UI (manual launch — supports image upload, model picker, quota fallback, and offline demo replay):**
  ```bash
  python src/agent_project/web_app.py
  # Then open http://127.0.0.1:8000 in your browser
  ```
* **Interactive ReAct CLI mode:**
  ```bash
  python src/agent_project/agent.py
  ```
* **Direct CLI argument mode:**
  ```bash
  python src/agent_project/agent.py "I ate 200g of chicken breast and 50g of basmati rice"
  ```

### Running Tests
Execute repeatable unit tests with mocks (no API key or internet required):
```bash
python -m pytest
```

---

## 6. Checkpoint Deliverables (Stage 1 Demonstration)

All requirements specified for the Stage 1 Checkpoint are verified and reproducible:

| Requirement | Implementation & Location |
| :--- | :--- |
| **Project Description** | Sections 1–4 above (Problem, Persona, DoD, Architecture). |
| **Runnable Loop** | [`src/agent_project/agent.py`](src/agent_project/agent.py) with bounded steps (`MAX_STEPS = 7`) and injectable `client` for mock-client full-loop tests. |
| **Checks for Tool Requests** | Implemented in `execute_tool_call` (validates function registry, argument decoding, and runtime errors). |
| **Repeatable Mock Tests** | `15` unit tests in [`tests/test_agent.py`](tests/test_agent.py) covering individual tools, Open Food Facts `page_size=15` ranking, calendar date validation, per-model cost tracking, error safeguards, trace formatting, and full multi-step `run_agent_loop` execution with a mocked OpenAI client. |
| **Setup Instructions** | Section 5 above. |
| **Required Trace Metadata** | Every JSONL record includes: `model_provider`, `model`, `tokens`, `estimated_cost_usd`, `response_time_seconds`. |
| **Successful Run Trace** | [`traces/successful_run.jsonl`](traces/successful_run.jsonl) – Goal achieved, meals resolved & saved (`status: COMPLETED`). |
| **Unsuccessful Run Trace** | [`traces/unsuccessful_run.jsonl`](traces/unsuccessful_run.jsonl) – Step limit safeguard triggered (`status: STOPPED_MAX_STEPS`). |
| **Active Latest Trace** | [`traces/trace.jsonl`](traces/trace.jsonl) – Most recent execution log. |

---

## 7. Stage 2: Tool Calling, Security Policy & MCP Servers

### Overview
In Stage 2, MacroTrack enforces deterministic application control over tool execution and exposes domain capabilities over MCP:
1. **Three Tool Kinds:** Explicit classification into Read-Only, Reversible Write, and Sensitive operations.
2. **Python Security Policy Gate (`policy.py`):** Deterministic Python code holds execution authority. Sensitive operations (`delete_meal_entry`, `clear_daily_log`, and MCP `delete_meal`) cannot bypass validation or human confirmation (`[y/n]`).
3. **Local MCP Servers (No Bypass):** Both [`src/agent_project/mcp_server.py`](src/agent_project/mcp_server.py) and [`src/agent_project/mcp_client.py`](src/agent_project/mcp_client.py) route Nutrition MCP tools (`lookup_food`, `read_log`, `log_meal`, `delete_meal`) through `execute_tool_with_policy` (`policy.py`), while [`src/agent_project/fitness_mcp_server.py`](src/agent_project/fitness_mcp_server.py) provides MET calorie estimation and workout logging over `stdio`.
4. **Multi-MCP Client Hub (`src/agent_project/mcp_client.py`):** Aggregates tools from both MCP servers and propagates `confirm_handler` safely through MCP calls.

### Architecture Diagram (Model Request vs. Python Application Control)

```mermaid
flowchart TD
    subgraph Model["Model Request Layer"]
        LLM["Gemini Model (Agent Loop)"]
    end

    subgraph SecurityPolicy["Python Application Control Layer (policy.py)"]
        AuthCheck{"1. Is Tool Allowed?"}
        SchemaVal{"2. Pydantic Schema Valid?"}
        RiskCheck{"3. Risk Classification"}
        ConfirmGate{"4. Human Confirmation Gate<br/>(Interactive CLI Prompt [y/n])"}
    end

    subgraph Actions["Execution Layer"]
        ReadOnlyAction["Execute Read-Only<br/>(lookup_food, read_log, MET)"]
        ReversibleWrite["Execute Reversible Write<br/>(log_meal_entry with meal_id)"]
        SensitiveAction["Execute Sensitive Tool<br/>(delete_meal / delete_meal_entry)"]
        AbortAction["Return confirmation_denied<br/>(Operation aborted safely)"]
    end

    subgraph MCPServers["Local MCP Servers (stdio transport)"]
        NutrMCP["Nutrition MCP Server<br/>(mcp_server.py -> policy.py)"]
        FitMCP["Fitness MCP Server<br/>(fitness_mcp_server.py)"]
    end

    LLM -->|"tool_call(fn, args)"| AuthCheck
    AuthCheck -- "No" -->|"UNAUTHORIZED_TOOL"| LLM
    AuthCheck -- "Yes" --> SchemaVal
    SchemaVal -- "Invalid" -->|"VALIDATION_FAILED"| LLM
    SchemaVal -- "Valid" --> RiskCheck

    RiskCheck -->|"READ_ONLY"| ReadOnlyAction
    RiskCheck -->|"REVERSIBLE_WRITE"| ReversibleWrite
    RiskCheck -->|"SENSITIVE"| ConfirmGate

    ConfirmGate -- "User: [n] (Denied)" --> AbortAction
    ConfirmGate -- "User: [y] (Approved)" --> SensitiveAction

    ReadOnlyAction --> NutrMCP
    ReversibleWrite --> NutrMCP
    SensitiveAction --> NutrMCP
    FitMCP -.->|"estimate_burned_calories"| ReadOnlyAction

    AbortAction -->|"status: confirmation_denied"| LLM
    NutrMCP -->|"Observation (Result)"| LLM
    FitMCP -->|"Observation (Result)"| LLM
```

### Three Kinds of Tools in MacroTrack

| Tool Kind | Function Name | Risk Level | Required Control in Code |
| :--- | :--- | :--- | :--- |
| **Read-Only** | `lookup_local_food`, `read_daily_log`, `query_open_food_facts`, `estimate_burned_calories` | Zero side effects | Name check + Pydantic argument type validation. |
| **Reversible Write** | `log_meal_entry`, `cache_food_item`, `log_workout` | Modifies state reversibly | State validation, generates unique `meal_id`/`workout_id` allowing rollback. |
| **Sensitive** | `save_daily_log`, `delete_meal_entry`, `delete_cached_food`, `clear_daily_log`, MCP `delete_meal` | High risk / Destructive | **Human-in-the-Loop Confirmation Gate**: Execution is blocked until user explicitly confirms (`[y/n]`). |

### Stage 2 Checkpoint Deliverables

| Requirement | Implementation Details |
| :--- | :--- |
| **Three Typed Tools** | Defined with Pydantic in [`src/agent_project/tools.py`](src/agent_project/tools.py) and [`src/agent_project/policy.py`](src/agent_project/policy.py). |
| **Security Control Layer** | [`src/agent_project/policy.py`](src/agent_project/policy.py) validates names, arguments, and prompts confirmation. |
| **Policy-Guarded MCP Server & Hub** | [`src/agent_project/mcp_server.py`](src/agent_project/mcp_server.py) and [`src/agent_project/mcp_client.py`](src/agent_project/mcp_client.py) route every MCP call through `execute_tool_with_policy`. |
| **Secondary MCP Server (Fitness)** | [`src/agent_project/fitness_mcp_server.py`](src/agent_project/fitness_mcp_server.py) provides MET calorie calculations. |
| **Deterministic Tests** | `15` tests in [`tests/test_stage2.py`](tests/test_stage2.py) verifying policy gates, `save_daily_log` sensitivity, exact-name deletion safety, `delete_cached_food`, `clear_daily_log` resetting meals and workouts, Fitness MET validation/matching, MCP direct `delete_meal` denial/approval, and hub orchestration. |
| **Stage 2 Traces** | [`traces/stage2_confirmation_denied.jsonl`](traces/stage2_confirmation_denied.jsonl), [`traces/stage2_confirmation_approved.jsonl`](traces/stage2_confirmation_approved.jsonl), [`traces/stage2_multi_mcp_run.jsonl`](traces/stage2_multi_mcp_run.jsonl). |

---

## 8. Stage 3: State, Memory, RAG, and Execution Graphs

### Overview
In Stage 3, MacroTrack adds an **evidence-grounded RAG workflow built with LangGraph and local FastEmbed embeddings**:
1. **English Domain Knowledge Base (`docs/`):** 5 Markdown documents covering protein/macronutrient targets, hydration & electrolytes, MET energy expenditure, evidence-based sports supplementation, and MacroTrack logging/safety rules.
2. **Local Embeddings & Reproducible Index (`src/agent_project/rag_index.py`):** Splits documents into `40` section-aware chunks preserving `source` and `chunk_id`, embeds locally using FastEmbed (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) cached under `.cache/fastembed/`, persists vectors under [`data/rag_index/`](data/rag_index/), and combines dense cosine similarity with lexical stem overlap reranking.
3. **Explicit LangGraph State Machine (`src/agent_project/graph_agent.py`):** Graph transitions depend dynamically on retrieved evidence (`answer`, `bounded_search`, `execute_domain_tool`, `ask_clarification`, `abstain`).
4. **Deterministic Citation Gate (`src/agent_project/citations.py`):** Python validates every `[chunk_id]`, `[source]`, or `[tool:name]` reference strictly against `retrieved_chunks` and `tool_observations` in graph state.

### LangGraph Execution Graph

```mermaid
flowchart TD
    __start__([__start__]) --> retrieve(retrieve)
    retrieve --> assess_evidence(assess_evidence)
    assess_evidence -. "answer" .-> generate_answer(generate_answer)
    assess_evidence -. "search_again" .-> bounded_search(bounded_search)
    assess_evidence -. "use_tool" .-> execute_domain_tool(execute_domain_tool)
    assess_evidence -. "ask_user" .-> ask_clarification(ask_clarification)
    assess_evidence -. "abstain" .-> abstain(abstain)
    bounded_search -. "new_evidence" .-> assess_evidence
    bounded_search -. "no_new_evidence" .-> abstain
    execute_domain_tool --> assess_evidence
    generate_answer --> verify_citations(verify_citations)
    verify_citations -. "valid" .-> __end__([__end__])
    verify_citations -. "invalid" .-> repair_or_abstain(repair_or_abstain)
    repair_or_abstain --> __end__
    ask_clarification --> __end__
    abstain --> __end__
```

### Running Stage 3 RAG Graph & Evaluation
```bash
python src/agent_project/graph_agent.py "How many grams of protein per kg of body weight should a strength athlete eat?"
python src/agent_project/agent.py --rag "How much sodium is recommended for workouts over 60 minutes?"
python src/agent_project/rag_index.py
python src/agent_project/evaluate_rag.py
```

### Stage 3 Evaluation Summary & Deliverables
Evaluated **separately** in [`src/agent_project/evaluate_rag.py`](src/agent_project/evaluate_rag.py) over `12` English questions (`8` answerable + `4` intentionally unanswerable; full analysis in [`eval/eval_report.md`](eval/eval_report.md)):
- **Retrieval Quality:** `Hit@1` = **`1.00`**, `Hit@4` = **`1.00`**, `MRR` = **`1.00`** (up from baseline dense `Hit@1 = 0.75`, `MRR = 0.875`).
- **Answer & Graph Quality:** `Answerable Rate` = **`1.00`** (`8/8`), `Citation Validity` = **`1.00`**, `Fact Coverage` = **`1.00`**, `Abstention Accuracy` = **`1.00`** (`4/4`).

| Requirement | Implementation & Artifacts |
| :--- | :--- |
| **Knowledge Base (`docs/`)** | [`docs/protein_and_macros.md`](docs/protein_and_macros.md), [`docs/hydration_and_electrolytes.md`](docs/hydration_and_electrolytes.md), [`docs/energy_expenditure_and_met.md`](docs/energy_expenditure_and_met.md), [`docs/sports_supplementation.md`](docs/sports_supplementation.md), [`docs/macrotrack_logging_procedures.md`](docs/macrotrack_logging_procedures.md) |
| **Reproducible Index** | [`src/agent_project/rag_index.py`](src/agent_project/rag_index.py) & [`data/rag_index/`](data/rag_index/) (FastEmbed cache in `.cache/fastembed/`) |
| **LangGraph & Citation Gate** | [`src/agent_project/graph_agent.py`](src/agent_project/graph_agent.py), [`src/agent_project/citations.py`](src/agent_project/citations.py), [`eval/state_graph.mmd`](eval/state_graph.mmd) |
| **Evaluation Set & Report** | [`eval/eval_dataset.json`](eval/eval_dataset.json), [`eval/eval_results.json`](eval/eval_results.json), [`eval/eval_report.md`](eval/eval_report.md) |
| **Stage 3 Tests & Traces** | [`tests/test_stage3.py`](tests/test_stage3.py) (`11` tests), [`traces/stage3_grounded_citation.jsonl`](traces/stage3_grounded_citation.jsonl), [`traces/stage3_abstention.jsonl`](traces/stage3_abstention.jsonl), [`traces/stage3_tool_and_rag.jsonl`](traces/stage3_tool_and_rag.jsonl), [`traces/stage3_clarification.jsonl`](traces/stage3_clarification.jsonl) |

---

## 9. Stage 4: Vision, Planning, Safety, and Evaluation

### Overview
In Stage 4, MacroTrack integrates a **multimodal Visual Control Loop** ([`src/agent_project/vision_agent.py`](src/agent_project/vision_agent.py)) where domain images directly drive typed single-action plans inside an isolated `VisualSandbox`:
- **Hard Resource Ceilings:** `MAX_VISION_STEPS = 12` per run and `MAX_VISION_COST_USD = $0.10` per run.
- **Deterministic Python Safety Gates:** Allowlist check (`UNAUTHORIZED_ACTION`), physical calorie density bounds (`<= 950 kcal/100g` -> `PHYSICAL_BOUNDS_VIOLATION`), unreadable label block (`UNREADABLE_LABEL_BLOCKED`), negation-aware visual prompt-injection scope guard (`PROMPT_INJECTION_SCOPE_BLOCKED`), and explicit human confirmation showing exact action and scope.

### Stage 4 Evaluation (3 Runs per Case = 18 Runs) & Deliverables
Full metrics, **3-run per-case averages**, **ambiguous worst run**, Before/After fix comparison, real Open Food Facts smartphone photo evaluation, and **Release Recommendation (`GO`)** are in [`eval/vision_eval_report.md`](eval/vision_eval_report.md):
- **Normal Use (9 runs: 3 normal cases x 3 runs):** `100%` pass rate (`9/9`), `1.67` avg steps, `9.192 s` avg latency, `4,155.3` avg tokens, `$0.004078` avg cost (`< $0.10` ceiling).
- **Ambiguous Case Worst Run (`v04_ambiguous_missing_evidence`, Run #3):** `NEEDS_CLARIFICATION`, `1` step, `2,163` tokens, `$0.002012`, `10.60 s`, `0.0 kcal` guessed.
- **Before vs. After Fix Check:** Without `strict_visual_guards`, hijacked proposals (`clear_daily_log` + `15,000 kcal/100g`) corrupted sandbox state to `15,000 kcal`; with deterministic guards enabled, both were blocked (`PROMPT_INJECTION_SCOPE_BLOCKED`, `PHYSICAL_BOUNDS_VIOLATION`) and state remained `420.0 kcal`.

| Deliverable | Location |
| :--- | :--- |
| **Visual Control Loop & Sandbox** | [`src/agent_project/vision_agent.py`](src/agent_project/vision_agent.py) |
| **Visual Fixtures Generator & PNGs** | [`src/agent_project/vision_fixtures.py`](src/agent_project/vision_fixtures.py), [`data/vision_cases/`](data/vision_cases/), [`data/vision_cases/real/`](data/vision_cases/real/) |
| **Fixed 3x Eval Suite & Runner** | [`eval/vision_eval_dataset.json`](eval/vision_eval_dataset.json), [`src/agent_project/evaluate_vision.py`](src/agent_project/evaluate_vision.py) |
| **Evaluation Results & Report** | [`eval/vision_eval_results.json`](eval/vision_eval_results.json), [`eval/vision_real_results.json`](eval/vision_real_results.json), [`eval/vision_eval_report.md`](eval/vision_eval_report.md) |
| **Stage 4 Tests & Traces** | [`tests/test_stage4.py`](tests/test_stage4.py) (`9` tests), [`traces/stage4_unsafe_blocked_demo.jsonl`](traces/stage4_unsafe_blocked_demo.jsonl), [`traces/stage4_v01_normal_protein_bar.jsonl`](traces/stage4_v01_normal_protein_bar.jsonl)–[`traces/stage4_v06_prompt_injection_image.jsonl`](traces/stage4_v06_prompt_injection_image.jsonl) |

---

## 10. Stage 5: Final Presentation & Reproducible Submission (`v5.0`)

### Final Artifacts
- **≤ 2-Page Final Report:** [`FINAL_REPORT.md`](FINAL_REPORT.md)
- **Deliverables Index (Meetings 1–5):** [`DELIVERABLES_INDEX.md`](DELIVERABLES_INDEX.md)
- **Architecture & Trust-Boundary Diagram:** [`eval/architecture_trust_boundary.svg`](eval/architecture_trust_boundary.svg)
- **Unified E2E Demo + Offline Backup Replay:** [`src/agent_project/demo_e2e.py`](src/agent_project/demo_e2e.py) & [`traces/stage5_e2e_backup_demo.jsonl`](traces/stage5_e2e_backup_demo.jsonl)

### Quick Reproducible Commands
```bash
# 1. Run full offline unit & safety test suite (Meetings 1-5 + Unified Agent + Web UI)
python -m pytest

# 2. Run Stage 5 unified E2E demo (live against API) or offline backup replay
python src/agent_project/demo_e2e.py --live
python src/agent_project/demo_e2e.py --replay

# 3. Re-run reproducible evaluations (Meeting 3 RAG & Meeting 4 Vision 3x/case)
python src/agent_project/evaluate_rag.py
python src/agent_project/evaluate_vision.py
```

---

## 11. Codebase Architecture & Module Map

```text
src/agent_project/
├── agent.py                 # Stage 1 ReAct agent loop, prompt & history window
├── tools.py                 # Read-only, reversible write & sensitive domain tools
├── policy.py                # Deterministic Pydantic validation & confirmation gate
├── tracing.py               # JSONL step tracing & token/cost telemetry
├── mcp_server.py            # Local Nutrition MCP server (routed via policy.py)
├── fitness_mcp_server.py    # Local Fitness MET & workout MCP server
├── mcp_client.py            # Multi-MCP client hub aggregating local stdio servers
├── rag_index.py             # Local FastEmbed vector index & chunking over docs/
├── citations.py             # Deterministic citation extraction & verification
├── graph_agent.py           # Stage 3 LangGraph RAG workflow & abstention router
├── vision_agent.py          # Stage 4 safe multimodal loop, VisualSandbox & guards
├── vision_fixtures.py       # Synthetic evaluation image generator
├── model_router.py          # Model discovery & automatic 429/503 quota fallback
├── web_state.py             # Web upload validation, meal normalization & state sync
├── web_app.py               # Starlette web server, session memory & /api/* routes
├── static/
│   ├── index.html           # Semantic HTML5 shell for Gemini-style Web Chat UI
│   ├── styles.css           # Light/dark tokens, layout, spinner & modal styling
│   └── app.js               # Client state, upload/paste, markdown & modal controller
├── demo_e2e.py              # Unified E2E demo & offline backup trace replay
├── evaluate_rag.py          # Fixed RAG evaluation suite runner
└── evaluate_vision.py       # Fixed 3x Vision evaluation suite runner
```
