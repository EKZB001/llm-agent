# Energy Expenditure, MET, and Caloric Balance (MacroTrack Knowledge Base)

## 1. MET Values and Burned Calorie Estimation
- **MET (Metabolic Equivalent of Task):** standard intensity ratio where `1 MET` equals resting oxygen uptake, approximately `1 kcal / kg body weight / hour`.
- **Standard MacroTrack formula (Fitness MCP Server):**
  $$\text{Burned kcal} = \text{MET} \times \text{body weight (kg)} \times \frac{\text{duration (min)}}{60}$$
- Default reference body weight in MacroTrack when user weight is unspecified is `75 kg`.
- Example MET values in the local exercise database (`exercise_db.json`):
  - `walking`: `3.8 MET`
  - `strength training`: `5.5 MET`
  - `cycling` (moderate): `7.5 MET`
  - `running` (~10 km/h): `10.0 MET`
  - `jump rope`: `11.0 MET`
- If an activity is absent from the local database, the Fitness MCP server applies an **intensity fallback**: `low` = `3.5 MET`, `moderate` = `6.0 MET`, `high` = `10.0 MET`.

## 2. Safe Caloric Deficit and Surplus Limits
- **Fat loss (cutting):** a safe, sustainable deficit is `300–500 kcal` below Total Daily Energy Expenditure (TDEE), yielding approx. `0.5%–1.0%` body weight loss per week.
- **Excessively aggressive deficit (>750–1000 kcal or intake below BMR):** increases risk of lean muscle loss, chronic fatigue, and metabolic adaptation (drop in NEAT).
- **Muscle building (lean bulk):** safe surplus is `200–350 kcal` above TDEE for experienced lifters and `300–500 kcal` for beginners.

## 3. Net Daily Balance in MacroTrack Reports
- MacroTrack reports distinguish **calories consumed** (Nutrition MCP / `logs/DD-MM-YYYY.json`) from **exercise calories burned** (Fitness MCP / `data/workouts.json`).
- **Net daily balance** is defined as: $\text{Net balance} = \text{Calories consumed} - \text{Workout calories burned}$.
- Non-Exercise Activity Thermogenesis (**NEAT** — walking stairs, chores, fidgeting) accounts for `15–30%` of daily expenditure and is not logged as structured exercise in `workouts.json`.
