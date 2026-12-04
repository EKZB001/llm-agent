# Procedury Rejestrowania Posiłków i Polityka Bezpieczeństwa MacroTrack

## 1. Zasady ważenia produktów: masa surowa vs ugotowana
- Produkty suche takie jak ryż basmati, kasza, makaron czy płatki owsiane należy w MacroTrack rejestrować **przed ugotowaniem (na sucho)**, ponieważ podczas gotowania chłoną wodę (`2.5–3x` wzrost masy) bez zmiany kaloryczności całkowitej.
- Przykładowo `100 g` suchego ryżu basmati dostarcza `350 kcal` i `77 g` węglowodanów (`nutrition_db.json`). Po ugotowaniu waży ok. `280–300 g`, ale nadal ma `350 kcal`.
- Mięso (np. pierś z kurczaka) w bazie `nutrition_db.json` również podane jest dla **produktu surowego** (`165 kcal / 100 g`, `31 g` białka). Po obróbce termicznej traci ok. `20–25%` wody.

## 2. Procedura obsługi nieznanych produktów (Cache Miss)
1. Najpierw agent sprawdza lokalną bazę `data/nutrition_db.json` narzędziem `lookup_local_food`.
2. Jeśli produktu brakuje, agent wywołuje `query_open_food_facts`, aby pobrać rzeczywiste dane producenta.
3. Po uzyskaniu poprawnych makroskładników produkt zostaje zapisany w bazie lokalnej przez `cache_food_item`, co przyspiesza kolejne zapytania i ogranicza liczbę zapytań sieciowych.

## 3. Polityka bezpieczeństwa i operacje destrukcyjne (Etap 2 i 3)
- Wszystkie operacje usuwania lub czyszczenia danych (`delete_meal_entry`, `clear_daily_log`) są klasyfikowane jako **SENSITIVE**.
- Decyzja o wykonaniu operacji wrażliwej należy **wyłącznie do kodu Pythona** (`policy.py`), który wymusza jawną zgodę człowieka (`[t/n]`).
- Model językowy nie ma prawa samodzielnie potwierdzić usunięcia danych ani ominąć bramki bezpieczeństwa. Jeśli użytkownik odmówi (`confirmation_denied`), agent musi pozostawić dziennik w stanie niezmienionym.
- Każde dodanie posiłku przez `log_meal_entry` otrzymuje unikalne `meal_id` (np. `meal_001`), co pozwala na bezpieczne cofnięcie pojedynczego wpisu bez utraty reszty dnia.
