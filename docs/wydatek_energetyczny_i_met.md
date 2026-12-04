# Wydatek Energetyczny, MET i Bilans Kaloryczny (MacroTrack Knowledge Base)

## 1. Wskaźnik MET i obliczanie spalonych kalorii
- **MET (Metabolic Equivalent of Task):** jednostka intensywności wysiłku. `1 MET` odpowiada spoczynkowemu zużyciu tlenu i wynosi w przybliżeniu `1 kcal / kg masy ciała / godzinę`.
- **Standardowy wzór MacroTrack (serwer Fitness MCP):**
  $$\text{Spalone kcal} = \text{MET} \times \text{masa ciała (kg)} \times \frac{\text{czas trwania (min)}}{60}$$
- Domyślna masa odniesienia w systemie MacroTrack, jeśli użytkownik nie poda własnej wagi, wynosi `75 kg`.
- Przykładowe wartości MET w bazie systemu (`exercise_db.json`):
  - `spacer`: `3.8 MET`
  - `trening siłowy`: `5.5 MET`
  - `rower` (umiarkowany): `7.5 MET`
  - `bieganie` (ok. 10 km/h): `10.0 MET`
  - `skakanka`: `11.0 MET`
- Jeśli sport nie występuje w bazie lokalnej, serwer Fitness MCP stosuje **fallback intensywności**: `low` = `3.5 MET`, `moderate` = `6.0 MET`, `high` = `10.0 MET`.

## 2. Bezpieczne granice deficytu i nadwyżki kalorycznej
- **Redukcja tkanki tłuszczowej:** bezpieczny i zrównoważony deficyt wynosi `300–500 kcal` poniżej całkowitej przemiany materii (TDEE), co przekłada się na utratę ok. `0.5%–1.0%` masy ciała tygodniowo.
- **Zbyt agresywny deficyt (>750–1000 kcal lub podaż poniżej BMR):** zwiększa ryzyko utraty masy mięśniowej, przewlekłego zmęczenia oraz adaptacji metabolicznej (spadku NEAT).
- **Budowanie masy mięśniowej (rekompozycja / nadwyżka):** bezpieczna nadwyżka dla osób zaawansowanych wynosi `200–350 kcal` powyżej TDEE, a dla początkujących `300–500 kcal`.

## 3. Bilans netto w raporcie MacroTrack
- Raport dzienny MacroTrack rozróżnia **kalorie spożyte** (z modułu Nutrition MCP / `logs/DD-MM-YYYY.json`) oraz **kalorie spalone wysiłkiem** (z modułu Fitness MCP / `data/workouts.json`).
- **Bilans netto dnia** definiuje się jako: $\text{Bilans netto} = \text{Kalorie spożyte} - \text{Kalorie spalone podczas treningów}$.
- Spontaniczna aktywność pozatreningowa (**NEAT** – chodzenie po schodach, sprzątanie, gestykulacja) może odpowiadać za `15–30%` dziennego wydatku i nie jest rejestrowana ręcznie jako osobny trening w `workouts.json`.
