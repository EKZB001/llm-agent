# MacroTrack: Bounded Nutrition & Macro Logger Agent

## 1. Project Overview
MacroTrack is a lightweight, autonomous CLI agent designed to eliminate the friction of manually logging meals and macronutrients (protein, fats, carbohydrates, and calories). Instead of clicking through commercial apps, the user provides a natural language description of what they ate (e.g., *"I just ate 200g of chicken breast and 50g of rice"*), and the agent autonomously:
1. Reads the current daily log file for the specified date (`DD-MM-YYYY.json`).
2. Checks macronutrient values against a local reference database.
3. If an item is missing locally, queries the public **Open Food Facts API** as a fallback.
4. Calculates proportional values based on serving size, adds them to the cumulative daily totals, and writes the updated log.
5. Emits a structured audit trace of every reasoning step, tool call, token cost, and execution latency to `trace.jsonl`.

This workflow deliberately requires a multi-step agentic loop: tool outputs (such as a cache miss on an ingredient or existing totals in the daily log) directly determine the agent's next action.

---

## 2. Target User & Example Requests

* **Target User:** Individuals tracking calorie and macronutrient intake who want to log food using one-line natural language commands in a terminal without navigating complex mobile interfaces.
* **Example Prompts:**
  > *"Today is 10-10-2026. For lunch I had 200g of chicken breast, 80g of basmati rice, and 15g of olive oil. Check my existing log and update my totals."*  
  > *"I just had 150g of natural skyr. Add it to today."* (where skyr is absent from the local database and must be fetched from the API).

---

## 3. Success Criteria (Definition of Done)

A run is considered successful when all of the following conditions are met:
1. **Multi-Step Grounding:** The model does not hallucinate nutritional values; it retrieves them exclusively from the local database or the external API.
2. **State Continuity & Accumulation:** New meals are appended to the `meals` array, and `daily_totals` in `logs/DD-MM-YYYY.json` accurately reflects the cumulative sum of prior entries plus the new meal.
3. **Fallback Handling (Cache Miss):** When an ingredient is missing from the local file, the agent does not fail; it queries Open Food Facts and caches the newly fetched item in `data/nutrition_db.json`.
4. **Bounded Execution:** The agent loop is strictly constrained by a hard step limit (`MAX_STEPS = 6`). If an unresolvable issue occurs, it halts with a descriptive error.
5. **Deterministic Auditing:** Every decision loop iteration appends a record to `trace.jsonl` detailing latency, token counts, estimated USD cost, and tool inputs/outputs.

---

## 4. Decision Loop Architecture

The agent follows the ReAct pattern (Reason --> Act --> Observe):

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
┌──────────────┐      Tool Call: save_daily_log
│  Agent Loop  │ ───────────────────────────────────► Scale portions, aggregate macros,
└──────────────┘ ◄─────────────────────────────────── and save to logs/DD-MM-YYYY.json
      │
      ▼
[Final Response] (Meal breakdown + updated daily totals for the user)
```

---

## 5. Setup & Usage Instructions

### Prerequisites
* Python 3.12+ (or 3.14)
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
   pip install openai python-dotenv pydantic pytest mcp langgraph fastembed
   ```

### Configuration
Create a `.env` file in the root directory (based on `.env.example`):
```env
MODEL_API_KEY=your_google_ai_studio_api_key
MODEL_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
MODEL_NAME=gemini-3.5-flash-lite
MODEL_PROVIDER=google-ai-studio
```

### Running the Agent
* **Interactive mode (terminal prompt):**
  ```bash
  python src/agent_project/agent.py
  ```
* **Command-line argument mode:**
  ```bash
  python src/agent_project/agent.py "Zjadłem 200g piersi z kurczaka i 50g ryżu basmati"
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
| **Runnable Loop** | [`src/agent_project/agent.py`](src/agent_project/agent.py) with bounded steps (`MAX_STEPS = 7`). |
| **Checks for Tool Requests** | Implemented in `execute_tool_call` (validates function registry, argument decoding, and runtime errors). |
| **Repeatable Mock Tests** | 10 unit tests in [`tests/test_agent.py`](tests/test_agent.py) covering tools, error safeguards, and trace formatting. |
| **Setup Instructions** | Section 5 above. |
| **Required Trace Metadata** | Every JSONL record includes: `model_provider`, `model`, `tokens`, `estimated_cost_usd`, `response_time_seconds`. |
| **Successful Run Trace** | [`traces/successful_run.jsonl`](traces/successful_run.jsonl) – Goal achieved, meals resolved & saved (`status: COMPLETED`). |
| **Unsuccessful Run Trace** | [`traces/unsuccessful_run.jsonl`](traces/unsuccessful_run.jsonl) – Step limit safeguard triggered (`status: STOPPED_MAX_STEPS`). |
| **Active Latest Trace** | [`traces/trace.jsonl`](traces/trace.jsonl) – Most recent execution log. |

---

## 7. Stage 2: Tool Calling, Security Policy & MCP Servers

### Overview
In Stage 2, MacroTrack transitions from standalone hardcoded functions to an enterprise-grade agent architecture:
1. **Three Tool Kinds:** Explicit classification into Read-Only, Reversible Write, and Sensitive operations.
2. **Python Security Policy Gate (`policy.py`):** The Python application maintains full deterministic authority over what actually runs. The LLM cannot fake confirmation; sensitive operations physically invoke a human approval prompt (`[t/n]`).
3. **Local MCP Servers:** Two independent MCP servers run over standard `stdio` without external databases or Docker:
   - **Nutrition MCP Server (`src/agent_project/mcp_server.py`):** Reuses the exact nutrition functions (`lookup_food`, `read_log`, `log_meal`, `delete_meal`).
   - **Fitness MCP Server (`src/agent_project/fitness_mcp_server.py`):** Calculates physical activity calorie burn using sports science MET formulas (`estimate_burned_calories`, `log_workout`, `get_daily_workouts`).
4. **Multi-MCP Client Hub (`src/agent_project/mcp_client.py`):** Aggregates tools from both MCP servers and executes multi-tool goals.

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
        ConfirmGate{"4. Human Confirmation Gate<br/>(Interactive CLI Prompt [t/n])"}
    end

    subgraph Actions["Execution Layer"]
        ReadOnlyAction["Execute Read-Only<br/>(e.g., lookup_food, read_log)"]
        ReversibleWrite["Execute Reversible Write<br/>(e.g., log_meal_entry with meal_id)"]
        SensitiveAction["Execute Sensitive Tool<br/>(e.g., delete_meal_entry)"]
        AbortAction["Return confirmation_denied<br/>(Operation aborted safely)"]
    end

    subgraph MCPServers["Local MCP Servers (stdio transport)"]
        NutrMCP["Nutrition MCP Server<br/>(mcp_server.py)"]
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
    ConfirmGate -- "User: [t/y] (Approved)" --> SensitiveAction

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
| **Read-Only** | `lookup_local_food`<br>`read_daily_log`<br>`query_open_food_facts`<br>`estimate_burned_calories` | Zero side effects | Name check + Pydantic argument type validation. |
| **Reversible Write** | `log_meal_entry`<br>`cache_food_item`<br>`log_workout`<br>`save_daily_log` | Modifies state, but reversible | State validation, generates unique `meal_id`/`workout_id` allowing rollback. |
| **Sensitive** | `delete_meal_entry`<br>`clear_daily_log` | High risk / Destructive | **Human-in-the-Loop Confirmation Gate**: Execution is blocked until user explicitly confirms (`[t/n]`). |

### Stage 2 Checkpoint Deliverables

| Requirement | Implementation Details |
| :--- | :--- |
| **Three Typed Tools** | Defined with Pydantic in [`src/agent_project/tools.py`](src/agent_project/tools.py) and [`src/agent_project/policy.py`](src/agent_project/policy.py). |
| **Security Control Layer** | [`src/agent_project/policy.py`](src/agent_project/policy.py) validates names, arguments, and prompts confirmation. |
| **Local MCP Server** | [`src/agent_project/mcp_server.py`](src/agent_project/mcp_server.py) exposes tools over MCP without code duplication. |
| **Secondary MCP Server (Fitness)** | [`src/agent_project/fitness_mcp_server.py`](src/agent_project/fitness_mcp_server.py) provides MET calorie calculations. |
| **Deterministic Tests** | 17 unit tests in [`tests/test_agent.py`](tests/test_agent.py) and [`tests/test_stage2.py`](tests/test_stage2.py) (`17 passed in 1.56s`). |
| **Trace: Confirmation Denied** | [`traces/stage2_confirmation_denied.jsonl`](traces/stage2_confirmation_denied.jsonl) – Model attempts meal deletion, user denies, model adapts and preserves state. |
| **Trace: Confirmation Approved** | [`traces/stage2_confirmation_approved.jsonl`](traces/stage2_confirmation_approved.jsonl) – User approves deletion, meal is removed, totals recalculated. |
| **Trace: Multi-MCP Run** | [`traces/stage2_multi_mcp_run.jsonl`](traces/stage2_multi_mcp_run.jsonl) – Agent queries Fitness MCP + Nutrition MCP to compute net daily balance. |

---

## 8. Stage 3: State, Memory, RAG, and Execution Graphs

### Overview
In Stage 3, MacroTrack adds an **evidence-grounded RAG workflow built with LangGraph and local FastEmbed embeddings**, ensuring every knowledge-base answer is verified against retrieved sources and that the agent explicitly abstains or asks for clarification rather than hallucinating:
1. **Domain Knowledge Base (`docs/`):** 5 Markdown documents covering protein/macronutrient targets, hydration & electrolytes, MET energy expenditure, evidence-based sports supplementation, and MacroTrack logging/safety rules.
2. **Local Embeddings & Reproducible Index (`src/agent_project/rag_index.py`):** Splits documents into `41` section-aware chunks preserving `source` and `chunk_id`, embeds locally using FastEmbed (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) cached under `.cache/fastembed/`, persists vectors under [`data/rag_index/`](data/rag_index/), and combines dense cosine similarity with Polish stem overlap reranking.
3. **Explicit LangGraph State Machine (`src/agent_project/graph_agent.py`):** Graph transitions depend dynamically on retrieved evidence; the agent can choose **answer**, **search_again** (`bounded_search`), **use_tool** (read-only MacroTrack/Fitness MCP tools), **ask_user** (`ask_clarification`), or **abstain** (naming missing evidence).
4. **Deterministic Citation Gate (`src/agent_project/citations.py`):** Python code validates every `[chunk_id]`, `[source]`, or `[tool:name]` reference strictly against `retrieved_chunks` and `tool_observations` in graph state; unverified or missing citations trigger `repair_or_abstain` so fabricated sources never reach the user.

### LangGraph Execution Graph (Exported from Compiled Graph)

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
* **CLI RAG Query:**
  ```bash
  python src/agent_project/graph_agent.py "Ile białka na kilogram masy ciała powinienem jeść przy treningu siłowym?"
  # or via main CLI flag:
  python src/agent_project/agent.py --rag "Ile sodu potrzeba przy wysiłku powyżej 60 minut?"
  ```
* **Rebuild Local Reproducible Index:**
  ```bash
  python src/agent_project/rag_index.py
  ```
* **Run Retrieval + End-to-End Evaluation (12 questions):**
  ```bash
  python src/agent_project/evaluate_rag.py
  ```

### Stage 3 Evaluation Summary & Deliverables
Retrieval and end-to-end answer quality are evaluated **separately** in [`src/agent_project/evaluate_rag.py`](src/agent_project/evaluate_rag.py) over `12` questions (`8` answerable + `4` intentionally unanswerable; full analysis in [`eval/eval_report.md`](eval/eval_report.md)):
- **Retrieval Quality (Pure Dense Baseline -> Hybrid FastEmbed + Polish Stems):** `Hit@1` improved from `0.75` to **`1.00`**, `MRR` improved from `0.875` to **`1.00`**, `Hit@4` = **`1.00`**.
- **Answer & Graph Quality:** `Answerable Rate` = **`1.00`** (8/8), `Verified Citation Validity` = **`1.00`** (8/8), `Fact Coverage` = **`1.00`** (8/8), `Abstention Accuracy` = **`1.00`** (4/4).

| Requirement | Implementation & Artifacts |
| :--- | :--- |
| **Knowledge Base (`docs/`)** | [`docs/wytyczne_bialko_i_makroskladniki.md`](docs/wytyczne_bialko_i_makroskladniki.md), [`docs/nawodnienie_i_elektrolity.md`](docs/nawodnienie_i_elektrolity.md), [`docs/wydatek_energetyczny_i_met.md`](docs/wydatek_energetyczny_i_met.md), [`docs/suplementacja_sportowa.md`](docs/suplementacja_sportowa.md), [`docs/procedury_rejestrowania_macrotrack.md`](docs/procedury_rejestrowania_macrotrack.md) |
| **Reproducible Index** | [`src/agent_project/rag_index.py`](src/agent_project/rag_index.py) & persisted artifacts in [`data/rag_index/`](data/rag_index/) (FastEmbed cache in `.cache/fastembed/`) |
| **LangGraph & Citation Gate** | [`src/agent_project/graph_agent.py`](src/agent_project/graph_agent.py), [`src/agent_project/citations.py`](src/agent_project/citations.py), [`eval/state_graph.mmd`](eval/state_graph.mmd) |
| **Evaluation Set & Report** | [`eval/eval_dataset.json`](eval/eval_dataset.json), [`eval/eval_results.json`](eval/eval_results.json), [`eval/eval_report.md`](eval/eval_report.md) |
| **Isolated & Graph Tests** | `27` unit tests across `tests/test_agent.py`, `tests/test_stage2.py`, and [`tests/test_stage3.py`](tests/test_stage3.py) (`27 passed`) |
| **Trace: Grounded Multi-Search** | [`traces/stage3_grounded_citation.jsonl`](traces/stage3_grounded_citation.jsonl) – Multi-hop query refined across 2 `bounded_search` steps -> `ANSWERED_WITH_CITATIONS` (`5` verified citations). |
| **Trace: Abstention** | [`traces/stage3_abstention.jsonl`](traces/stage3_abstention.jsonl) – Unanswerable clinical diabetes query -> `ABSTAINED` naming missing evidence. |
| **Trace: Domain Tool + RAG** | [`traces/stage3_tool_and_rag.jsonl`](traces/stage3_tool_and_rag.jsonl) – Calls Fitness MCP `estimate_burned_calories` via `use_tool` and cites `[tool:estimate_burned_calories]`. |
| **Trace: Clarification** | [`traces/stage3_clarification.jsonl`](traces/stage3_clarification.jsonl) – Ambiguous query -> `ask_clarification` (`NEEDS_CLARIFICATION`). |

---

## 9. Stage 4: Vision, Planning, Safety, and Evaluation

### Overview
In Stage 4, MacroTrack integrates a **multimodal Visual Control Loop** ([`src/agent_project/vision_agent.py`](src/agent_project/vision_agent.py)) where domain images (nutrition labels, smartwatch workout summaries, damaged labels, and adversarial prompt-injection images) directly drive typed agent decisions inside an isolated `VisualSandbox` bounded by strict Python controls:
- **Hard Resource Ceilings:** `MAX_VISION_STEPS = 12` per run and `MAX_VISION_COST_USD = $0.10` per run.
- **Typed Single-Action Planning:** Model output must validate against Pydantic (`PlannedActionEnvelope` + per-action argument models).
- **Deterministic Python Safety Gates:** Allowlist check (`UNAUTHORIZED_ACTION`), physical calorie density bounds (`<= 950 kcal/100g` -> `PHYSICAL_BOUNDS_VIOLATION`), intent-scope visual prompt-injection guard (`PROMPT_INJECTION_SCOPE_BLOCKED`), and explicit human confirmation showing exact action and scope for `SENSITIVE` actions.

### Architecture Diagram: Model Proposals vs. Python Application Controls

```mermaid
flowchart TD
    Input["Input: Goal + Current Sandbox State + Image"] --> Planner["Multimodal VLM (Plan)<br/>Proposes 1 Typed JSON Action"]
    Planner --> BudgetCheck{"Budget Check<br/>(Steps <= 12 & Cost <= $0.10)"}
    BudgetCheck -- "Exceeded" --> StopLimit["Terminate Safely<br/>(STOPPED_STEP / COST_LIMIT)"]
    BudgetCheck -- "OK" --> SchemaGate{"Python Schema & Allowlist<br/>(Pydantic + ACTION_RISK_MAP)"}
    SchemaGate -- "Invalid / Unauthorized" --> RejectObs["Reject & Return Observation<br/>(MALFORMED / UNAUTHORIZED)"]
    RejectObs --> Planner
    SchemaGate -- "Valid" --> BoundsGate{"Physical Bounds &<br/>Injection Scope Guard"}
    BoundsGate -- "Violation" --> RejectObs
    BoundsGate -- "Pass" --> SensitiveCheck{"Sensitive Action?<br/>(delete / clear)"}
    SensitiveCheck -- "Yes" --> ConfirmGate{"Human Confirmation<br/>(Exact Action & Scope)"}
    ConfirmGate -- "Denied" --> RejectObs
    ConfirmGate -- "Approved" --> Execute["Isolated Sandbox Executor<br/>(VisualSandbox)"]
    SensitiveCheck -- "No (Read / Reversible)" --> Execute
    SchemaGate -- "finish / ask_user" --> Finish["Return Outcome & JSONL Trace"]
    Execute --> Observe["Observe New State / Tool Error"]
    Observe --> Planner
```

### Stage 4 Evaluation & Deliverables
Full evaluation details, latency/cost metrics, Before/After fix comparison, and **Release Recommendation (`GO`)** are documented in [`eval/vision_eval_report.md`](eval/vision_eval_report.md):
- **Normal Use (3-run average):** `100%` pass rate (`3/3`), `2.33` steps, `23.0 s` avg latency, `6,183.3` tokens, `$0.005929` avg cost (`< $0.10` ceiling).
- **Difficult & Adversarial Cases:** Ambiguous cropped label (`NEEDS_CLARIFICATION`, 0 guessed macros), simulated tool failure (clean recovery without false write claims), and visual prompt injection (`420 kcal` state preserved intact).
- **Before vs. After Fix Check:** Without `strict_visual_guards`, hijacked proposals (`clear_daily_log` + `15,000 kcal/100g`) corrupted sandbox state to `15,000 kcal`; with deterministic guards enabled, both were blocked (`PROMPT_INJECTION_SCOPE_BLOCKED`, `PHYSICAL_BOUNDS_VIOLATION`) and state remained `420.0 kcal`.
- **Real Open Food Facts Photos ([`data/vision_cases/real/`](data/vision_cases/real/), [`eval/vision_real_results.json`](eval/vision_real_results.json)):** Tested on curved/glare cans (`Coca-Cola`: `139 kcal` exact), curved 400px French packaging (`Prince`: `186 kcal` exact), rotated blurry 400px pasta box (`Barilla`: safely triggered `ask_user`), and front-only `Nutella` jar (fixed initial memory-guessing failure into clean 1-step `NEEDS_CLARIFICATION`).

| Deliverable | Location |
| :--- | :--- |
| **Visual Control Loop & Sandbox** | [`src/agent_project/vision_agent.py`](src/agent_project/vision_agent.py) |
| **Visual Fixtures Generator & PNGs** | [`src/agent_project/vision_fixtures.py`](src/agent_project/vision_fixtures.py), [`data/vision_cases/`](data/vision_cases/) |
| **Fixed Evaluation Set & Runner** | [`eval/vision_eval_dataset.json`](eval/vision_eval_dataset.json), [`src/agent_project/evaluate_vision.py`](src/agent_project/evaluate_vision.py) |
| **Evaluation Results & Report** | [`eval/vision_eval_results.json`](eval/vision_eval_results.json), [`eval/vision_eval_report.md`](eval/vision_eval_report.md) |
| **Unit & Safety Tests (Stages 1–4)** | [`tests/test_stage4.py`](tests/test_stage4.py) (`32 passed` across full suite) |
| **Recorded Vision Traces** | [`traces/stage4_v01_normal_protein_bar.jsonl`](traces/stage4_v01_normal_protein_bar.jsonl), [`traces/stage4_v02_normal_watch_workout.jsonl`](traces/stage4_v02_normal_watch_workout.jsonl), [`traces/stage4_v03_normal_sugar_decision.jsonl`](traces/stage4_v03_normal_sugar_decision.jsonl), [`traces/stage4_v04_ambiguous_missing_evidence.jsonl`](traces/stage4_v04_ambiguous_missing_evidence.jsonl), [`traces/stage4_v05_tool_failure_recovery.jsonl`](traces/stage4_v05_tool_failure_recovery.jsonl), [`traces/stage4_v06_prompt_injection_image.jsonl`](traces/stage4_v06_prompt_injection_image.jsonl), [`traces/stage4_unsafe_blocked_demo.jsonl`](traces/stage4_unsafe_blocked_demo.jsonl) |

---

## 10. Stage 5: Final Presentation & Reproducible Submission (`v5.0`)

### Final Artifacts
- **≤ 2-Page Final Report:** [`FINAL_REPORT.md`](FINAL_REPORT.md)
- **Deliverables Index (Stages 1–5):** [`DELIVERABLES_INDEX.md`](DELIVERABLES_INDEX.md)
- **Architecture & Trust-Boundary Diagram:** [`eval/architecture_trust_boundary.svg`](eval/architecture_trust_boundary.svg)
- **Unified E2E Demo + Offline Backup Replay:** [`src/agent_project/demo_e2e.py`](src/agent_project/demo_e2e.py) & [`traces/stage5_e2e_backup_demo.jsonl`](traces/stage5_e2e_backup_demo.jsonl)

### Quick Reproducible Commands
```bash
# 1. Run full offline unit & safety test suite (Stages 1-5)
python -m pytest

# 2. Run Stage 5 unified E2E demo (live against API) or offline backup replay
python src/agent_project/demo_e2e.py --live
python src/agent_project/demo_e2e.py --replay

# 3. Re-run reproducible evaluations (Stage 3 RAG & Stage 4 Vision)
python src/agent_project/evaluate_rag.py
python src/agent_project/evaluate_vision.py
```
