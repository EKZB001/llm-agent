# MacroTrack Meal Logging Procedures and Security Policy

## 1. Weighing Food: Raw vs. Cooked Weight
- Dry grains and staples such as basmati rice, groats, pasta, and rolled oats must be logged in MacroTrack **before cooking (dry weight)**, because cooking absorbs water (`2.5–3x` weight gain) without changing total calories.
- For example, `100 g` of dry basmati rice provides `350 kcal` and `77 g` of carbohydrates (`nutrition_db.json`). After boiling it weighs ~`280–300 g`, yet still contains `350 kcal`.
- Meat (e.g., chicken breast) in `nutrition_db.json` is likewise specified for **raw weight** (`165 kcal / 100 g`, `31 g` protein). Cooking removes ~`20–25%` water weight.

## 2. Handling Unknown Foods (Cache Miss Procedure)
1. First, the agent queries local `data/nutrition_db.json` using `lookup_local_food`.
2. If the ingredient is missing, the agent calls `query_open_food_facts` to fetch real manufacturer nutrition values.
3. Once valid macros are obtained, `cache_food_item` persists the product locally for faster reuse and fewer external HTTP requests.

## 3. Security Policy and Destructive Operations
- All deletion and reset operations (`delete_meal_entry`, `clear_daily_log`, and MCP `delete_meal`) are classified as **SENSITIVE**.
- Final execution authority belongs **exclusively to deterministic Python policy code** (`policy.py`), which enforces explicit human confirmation (`[y/n]`).
- The language model cannot bypass the confirmation gate or fabricate approval. If the user denies confirmation (`confirmation_denied`), the log must remain untouched.
- Every meal logged via `log_meal_entry` receives a unique `meal_id` (e.g., `meal_001`), enabling reversible single-entry rollback without losing the rest of the day's log.
