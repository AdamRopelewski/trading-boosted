# Prompt wykonawczy: Interaktywny przewodnik do nauki projektu `trading-boosted` (`learning_guide.html`)

> **Instrukcja dla użytkownika:** Przekaż **wyłącznie ten jeden plik** agentowi, który ma zbudować interaktywną stronę HTML. Agent **nie potrzebuje dostępu do repozytorium ani żadnych plików CSV** — cały prawdziwy kod, wzory, mechanizmy algorytmów oraz zweryfikowane liczby ze wszystkich 5 eksperymentów są osadzone poniżej.

---

## 1. Zadanie i cel

Stwórz **pojedynczy, w pełni samowystarczalny, działający w 100% offline plik HTML** (`learning_guide.html`), który służy autorowi projektu jako **interaktywny kurs i symulator zrozumienia** projektu zaliczeniowego na przedmiot **Algorytmy Uczące Się (SGGW)**:

> **Tytuł projektu:** *Porównanie algorytmów uczenia nadzorowanego (GBDT) i ze wzmocnieniem (RL) w symulacji inwestycji giełdowych*

**Dla kogo i po co to budujesz:**
Użytkownik (student) chce **naprawdę zrozumieć**, jak działają wszystkie zastosowane algorytmy, czym się od siebie różnią pod maską, jak dokładnie są zaimplementowane w jego własnym kodzie oraz skąd wzięły się konkretne wyniki — tak, aby swobodnie i z pełnym zrozumieniem zaprezentować projekt oraz odpowiedzieć na każde pytanie prowadzącego.

**Zasady dydaktyczne:**
- Tłumacz **konkretnie i intuicyjnie po polsku**, bez akademickiego lania wody i bez pustych ogólników.
- Każdą koncepcję łącz bezpośrednio z **prawdziwym kodem z projektu** (osadzonym w sekcji 4) oraz z **prawdziwymi liczbami z eksperymentów** (osadzonymi w sekcji 5).
- Nie ograniczaj się do statycznego tekstu — każdy z 6 modułów musi zawierać **działające, interaktywne narzędzie** (suwaki, symulator kroku, przełączniki, wykresy SVG/Canvas, klikalne adnotacje kodu lub quiz).
- **Nie wymyślaj żadnych liczb** ani nazw plików spoza tego dokumentu.

---

## 2. Wymagania techniczne i styl (`r0pel-design`)

- **Jeden plik `learning_guide.html`:** cały CSS i JavaScript inline. **Zero** zewnętrznych bibliotek, CDN-ów, Google Fonts ani obrazków z sieci — plik musi działać identycznie bez internetu.
- **Motyw:** ciemny domyślnie + działający przełącznik `Jasny / Ciemny` w górnym pasku (`localStorage`):
  - **Ciemny (`r0pel-design`):** tło `#111318`, panel `#181B22`, podwyższenie `#20242E`, ramka `#2A2F3D`, tekst `#ECEEF2`, pomocniczy `#9BA1B0`, akcent miętowy `#4CA684`, zysk `#4CAF6A`, strata `#E05A66`, PPO `#B07AD1`, CatBoost `#D9A13B`.
  - **Jasny (`r0pel-design`):** tło `#F7F7F7`, panel `#FFFFFF`, podwyższenie `#EEF1F0`, ramka `#E2E4E8`, tekst `#1A1B23`, pomocniczy `#5C5F72`, akcent miętowy `#27765B`, zysk `#2E6332`, strata `#9C2F3A`, PPO `#8F4AAD`, CatBoost `#9D7016`.
- **Typografia:** `system-ui, -apple-system, "Segoe UI", Roboto, sans-serif` oraz `ui-monospace, "JetBrains Mono", "Fira Code", monospace` dla kodu i liczb (`font-variant-numeric: tabular-nums`).
- **Układ:**
  - Lewy pasek nawigacji (na mobile górny pasek / zwijane menu) z listą **6 modułów** + wskaźnik postępu nauki (ile modułów oznaczono jako „Rozumiem” + wynik quizu, zapisywane w `localStorage`).
  - Brak „kafelkozy” — przejrzysta hierarchia, dużo oddechu, bloki kodu z numerami linii i **klikalnymi znacznikami (adnotacjami)**, po kliknięciu których pojawia się jasne wyjaśnienie „co robi ta linia i dlaczego jest kluczowa”.
  - Responsywność: działa wygodnie na desktopie (`1280px`) i na telefonie (`390px`).

---

## 3. Architektura 6 interaktywnych modułów nauki

### MODUŁ 1: Cztery rodziny algorytmów — czym naprawdę się różnią?
**Cel dydaktyczny:** Student po tym module potrafi w 60 sekund wytłumaczyć różnicę między Baseline, modelem liniowym, GBDT (LightGBM vs CatBoost) oraz RL (PPO).

**Treść do wbudowania:**
1. **Zasadnicza oś podziału:**
   - **Baselines (`Buy & Hold`, `SMA20 > SMA50`):** nie uczą się z danych; zero wag, zero optymalizacji. Służą jako punkt odniesienia, czy złożony ML w ogóle ma sens.
   - **Uczenie nadzorowane (`LogisticRegression`, `Ridge`, `LightGBM`, `CatBoost`):**
     - Cel uczenia: minimalizacja błędu predykcji jutra (`log_loss` dla klasyfikacji kierunku `Close_{t+1} > Close_t` albo `RMSE` dla regresji log-zwrotu).
     - **Ślepota portfelowa:** w trakcie treningu model **nie wie**, czy aktualnie trzymasz akcje, ani że zmiana decyzji kosztuje `0.19%` prowizji. Każdy dzień `t` ocenia niezależnie (i.i.d.).
     - Różnice **wewnątrz** Supervised ML:
       - `LogisticRegression` (`C=0.001` + `StandardScaler`): jedna liniowa kombinacja 46 cech przepuszczona przez funkcję sigmoidalną $\sigma(w^T x + b)$. Silna regularyzacja L2 (`C=0.001`) mocno ściska wagi ku zeru, dzięki czemu model nie przeucza się na giełdowym szumie.
       - `LightGBM` (GBDT, **leaf-wise**): buduje sekwencję płytkich drzew decyzyjnych (`max_depth` 2–5, `num_leaves` 4–24); każde kolejne drzewo poprawia błędy (gradienty funkcji straty) poprzednich. Rozbija zawsze ten liść, który daje największy spadek straty (**leaf-wise**). W naszym projekcie early stopping zatrzymał go już po **5 drzewach** (`best_iter = 5`) — na zaszumionych danych bardzo szybko pojawia się overfitting!
       - `CatBoost` (GBDT, **oblivious / symetryczne drzewa**): na każdym poziomie drzewa stosuje **ten sam warunek podziału** dla wszystkich węzłów. Działa jak regularna tabela decyzyjna, co naturalnie regularyzuje model (`best_iter = 61`). W naszym teście wypadł jednak najsłabiej (`AUC 0.5036`, `IC -0.0094`).
   - **Uczenie ze wzmocnieniem (`PPO` — Proximal Policy Optimization):**
     - **Nie przewiduje jutrzejszej ceny!** Uczy się bezpośrednio **polityki decyzyjnej** $\pi_\theta(a_t \mid s_t)$ — mapowania stanu rynku i portfela bezpośrednio na akcję `0` (gotówka) lub `1` (akcje).
     - **Świadomość portfela i kosztów:** w wektorze stanu dostaje 46 cech + 2 cechy portfela (`pos`, `unrealized_return`), a prowizja `0.19%` od razu obniża jego nagrodę w `env.step()`.
     - **Architektura Actor-Critic:** sieć neuronowa MLP `[64, 64]` ma dwie „głowy” — **Actor** proponuje prawdopodobieństwa akcji `{0, 1}`, a **Critic** szacuje wartość stanu $V(s_t)$, by policzyć przewagę (*Advantage*, GAE `λ=0.95`).
     - **Clipping (`clip_range=0.2`):** kluczowy pomysł PPO — ogranicza zmianę polityki w jednym kroku aktualizacji, żeby pojedyncza szalona sesja giełdowa nie rozbiła wyuczonej strategii.

2. **Interaktywne narzędzia w Module 1:**
   - **Klikalna macierz porównawcza 4 rodzin** (przełącznik kryteriów: *Co optymalizuje?*, *Czy widzi prowizję w treningu?*, *Czy pamięta obecną pozycję?*, *Jak tworzy decyzję?*, *Główna wada*, *Wynik w projekcie*).
   - **Symulator „Ten sam dzień `t` oczami 4 algorytmów”:** użytkownik wybiera jeden z 3 scenariuszy dnia na WIG20TR (np. *A: Silny wzrost + niski VIX*, *B: Niepewna sesja wokół progu τ*, *C: Nagły skok VIX i spadek*) i widzi krok po kroku, co robią `SMA`, `LogisticRegression`, `LightGBM` (przykładowa ścieżka w drzewie), i `PPO` (stan `obs[48]` → Actor → akcja + nagroda).

---

### MODUŁ 2: Dane, cechy stacjonarne i zero przecieku (No Data Leakage)
**Cel dydaktyczny:** Student rozumie, dlaczego na giełdzie nie podaje się surowej ceny, skąd się bierze przeciek stref czasowych i jak 7 testów `pytest` udowadnia poprawność metodologii.

**Treść do wbudowania:**
1. **Audyt danych `WIG20TR`:**
   - Dlaczego **WIG20TR (Total Return)**, a nie zwykły WIG20? Bo zawiera reinwestowane dywidendy — bez tego w sezonie dywidendowym wykres miałby sztuczne spadki.
   - `5 483` surowe wiersze → `−1 991` płaskich świec sprzed `2012-12-03` (`Open = High = Low = Close`, bo GPW policzyło historię wstecz tylko z cen zamknięcia) → `+3` brakujące wolumeny z `2019–2020` uzupełnione z `wig20_d.csv` → `−199` dni rozgrzewki na `SMA200` → **`3 293` czyste sesje** (`2013-09-24 → 2026-11-27`, `0` braków).
2. **Stacjonarność (46 cech w grupach A–F):**
   - Indeks urósł z `~2 500 pkt` (2013) do `>9 400 pkt` (2026). Drzewa decyzyjne (LightGBM, CatBoost) robią podziały typu `x > próg` — jeśli w treningu maksimum to `5 000 pkt`, na teście przy `9 000 pkt` drzewo wpada zawsze w ten sam skrajny liść (brak ekstrapolacji). Dlatego wszystkie 46 cech to log-zwroty, stosunki do średnich (`Close/SMA - 1`), znormalizowane zakresy świec i odchylenia.
3. **Przeciek stref czasowych i podział chronologiczny:**
   - GPW zamyka się o `17:00 CET`, Xetra (DAX) o `17:30 CET`, USA (S&P 500, VIX) o `22:00 CET`.
   - Dlatego w `src/data.py` łączymy makro przez `pd.merge_asof(..., direction="backward", allow_exact_matches=False)` — wyłącznie dni ściśle wcześniejsze (`Date_macro < Date_wig`).
   - Podział bez tasowania: `Train` `2013–2021` (`2 064` sesji) → `Val` `2022–2023` (`501` sesji) → `Test` `2024–2026` (`728` sesji).
   - **7 testów `pytest` (`tests/test_no_leakage.py`):** Future Perturbation (psuje ceny po dacie `T` i sprawdza co do bita, czy cechy przed `T` są identyczne), Same-Day Macro Leakage, Next-Open Execution, Belka Tax, Hysteresis, `min_hold`, PPO `drawdown_penalty`.

**Interaktywne narzędzia w Module 2:**
- **Interaktywna oś stref czasowych (`16:00 → 23:00 CET`):** przełącznik `allow_exact_matches = False (BEZPIECZNE)` vs `True (PRZECIEK!)` pokazujący wizualnie, czy o `17:00` w Warszawie model „podgląda przyszłość” z Nowego Jorku o `22:00`.
- **Interaktywny wykres „Dlaczego drzewa nie ekstrapolują?”:** przełącznik `Surowa cena WIG20TR` vs `Stacjonarna cecha (Close/SMA20 - 1)` pokazujący na SVG zakres treningu (`2013–2021`) i testu (`2024–2026`).
- **Komentowany podgląd kodu** `merge_wig_and_macro` (`src/data.py`) i `build_features` (`src/features.py`) z klikalnymi adnotacjami.

---

### MODUŁ 3: Supervised ML — Klasyfikacja vs Regresja, Histereza vs `min_hold`
**Cel dydaktyczny:** Student rozumie, dlaczego klasyfikacja pobiła regresję, skąd się wziął overtrading (`106` transakcji `LightGBM`) oraz dlaczego **histereza** pokonała **`min_hold`** na wszystkich 3 modelach.

**Treść do wbudowania:**
1. **Klasyfikacja vs Regresja:**
   - Dzienne zwroty giełdowe mają bardzo niski stosunek sygnału do szumu. Próba przewidzenia dokładnej liczby `log(Close_{t+1}/Close_t)` daje ujemne $R^2$ w każdym z 3 modeli (`Ridge -0.0155`, `LightGBM -0.0090`, `CatBoost -0.0045`), a regresyjny LightGBM spadł do `6 262 PLN` (`Max DD -38.78%`).
   - Klasyfikacja kierunku (`1` jeśli jutro wzrośnie) daje dodatnią korelację rangową `IC` (`+0.0624` LogReg, `+0.0637` LightGBM) i wyższy kapitał w 3/3 par.
2. **Problem pojedynczego progu `τ` (Overtrading):**
   - Bez prowizji (`0%`) `LightGBM` zarabia **`22 126 PLN`** (bije `Buy & Hold 20 173 PLN`!).
   - Ale gdy `P(up)` oscyluje codziennie wokół progu `τ = 0.485` (np. `0.486 → 0.483 → 0.487`), model ciągle kupuje i sprzedaje (`106` pełnych cykli), tracąc **`-7 364 PLN`** na prowizji `0.19%` i utraconym procencie składanym.
3. **Eksperyment 4 — Dwa lekarstwa (strojone wyłącznie na `Val`):**
   - **Histereza `[τ − δ, τ + δ]`:** środek zamrożony na `base_tau`, bufor `δ ∈ [0.15σ, 0.65σ]`. Kupujesz dopiero gdy `P(up) > τ + δ`, sprzedajesz gdy `P(up) < τ − δ`, w pasmie pomiędzy **nic nie zmieniasz**.
   - **`min_hold` (`N ∈ {3, 5, 7, 10}` dni):** po kupnie nie wolno sprzedać przez `N` sesji.
   - **Dlaczego histereza wygrała 3/3?** Obie metody zmniejszają liczbę transakcji i podnoszą zysk, ale `min_hold` **związuje ręce w trakcie krachu** (pogorszył `Max DD` LightGBM z `-13.39%` do `-17.28%` i CatBoost z `-14.67%` do `-17.49%`). Histereza natychmiast ucieka do gotówki, gdy sygnał spadnie poniżej `τ − δ`, więc jednocześnie **zwiększa zysk i obniża `Max DD`** we wszystkich 3 modelach!

**Interaktywne narzędzia w Module 3:**
- **Interaktywna piaskownica Histerezy vs `min_hold` (GWIAZDA MODUŁU!):**
  - Wbudowany realistyczny 60-dniowy szereg syntetyczny `(cena, P(up))` zawierający oscylacje wokół `τ = 0.485` ORAZ gwałtowny 5-dniowy spadek w połowie okna.
  - Suwaki: `Próg bazowy τ`, `Bufor histerezy δ (0.000 → 0.040)` oraz `min_hold (1 → 10 dni)`.
  - Dwa zsynchronizowane wykresy SVG (górny: `P(up)` z pasmem `[τ−δ, τ+δ]`, dolny: cena z punktami `KUP / SPRZEDAJ`) + live porównanie 3 trybów (`Próg τ` vs `Histereza` vs `min_hold`): liczba transakcji, koszt prowizji, kapitał końcowy i `Max DD`!
- **Komentowany podgląd kodu** `apply_hysteresis_signals`, `_select_hysteresis_on_val` oraz pętli Optuny `LGBMClassifier` (`src/models_supervised.py`).

---

### MODUŁ 4: Reinforcement Learning (`PPO`) i środowisko `TradingEnv`
**Cel dydaktyczny:** Student rozumie mechanikę MDP w `TradingEnv`, wie jak dokładnie liczona jest nagroda (`log_return` vs `drawdown_penalty`), dlaczego `PPO` ma dużą wariancję między seedami i jak `drawdown_penalty` ograniczył `Max DD`.

**Treść do wbudowania:**
1. **Formalizacja MDP w `src/env_rl.py`:**
   - **Stan `s_t` (`shape=(48,)`):** 46 przeskalowanych (`StandardScaler` z `Train`, przycięte do `[-10, 10]`) cech rynkowych + `pos` (`0` lub `1`) + `unrealized_return` (bieżący zysk/strata pozycji przycięta do `[-0.5, 0.5]`).
   - **Akcja `a_t` (`Discrete(2)`):** `0` = bądź w gotówce, `1` = bądź w akcjach.
   - **Przejście i egzekucja:** zmiana pozycji następuje po cenie `Open_{t+1}` z odjęciem prowizji `0.19%`.
   - **Funkcja nagrody (Eksperyment 5):**
     - Wariant 1 (`log_return`): $r_t = 100 \cdot \ln\left(\frac{E_{t+1}}{E_t}\right)$
     - Wariant 2 (`drawdown_penalty`): $r_t = 100 \cdot \left(\ln\left(\frac{E_{t+1}}{E_t}\right) - 0.5 \cdot \Delta DD_t\right)$, gdzie $\Delta DD_t = \max(0, DD_{t+1} - DD_t)$ to **pogłębienie obsunięcia** względem dotychczasowego szczytu kapitału (`peak_equity`).
   - **Trening (`src/models_rl.py`):** `60 000` kroków, losowe okna `max_episode_steps = 504` (~2 lata giełdowe) w obrębie `Train`, `gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `ent_coef = 0.02` (zachęta do eksploracji), sieć `[64, 64]`, **5 niezależnych seedów** `(42, 123, 777, 1024, 2025)`.
   - **Ewaluacja:** `model.predict(obs, deterministic=True)` na pełnym `Val` (wybór najlepszego seeda po `Val Sharpe`) i na `Test`.
2. **Co pokazał Eksperyment 5 (5 seedów):**
   - `PPO (log_return)`: duży rozrzut (`Sharpe` od `0.441` do `1.140`, `Max DD` od `-7.78%` do `-18.24%`), średnio `13 687 ± 1 992 PLN`, `Max DD -15.37 ± 4.46%`, `68.2` transakcji.
   - `PPO (drawdown_penalty)`: obniżyło średni `Max DD` z `-15.37%` do **`-11.92 ± 3.16%`** (poprawa na **4 z 5 seedów**!), zmniejszyło obrót do **`50.4`** transakcji, a wybrany na walidacji `seed 123` pokonał bazowy `seed 1024` na teście (`13 361 PLN` vs `13 002 PLN`, `Sharpe 0.728` vs `0.625`, `45` vs `79` transakcji).

**Interaktywne narzędzia w Module 4:**
- **Interaktywny symulator `TradingEnv.step(action)`:** użytkownik wciela się w agenta PPO przez 10 przykładowych sesji giełdowych — klika `Akcja 0 (Gotówka)` lub `Akcja 1 (WIG20TR)`, ustawia `dd_penalty_coef` (`0.0` vs `0.5` vs `1.0`), i po każdym kroku widzi dokładnie policzone zmienne z `src/env_rl.py`: `exec_price`, `commission`, `equity`, `peak_equity`, `dd_increase`, `log_ret`, `reward`!
- **Interaktywny wykres 5 seedów (`log_return` vs `drawdown_penalty`):** przełącznik metryki (`Kapitał brutto [PLN]` / `Sharpe` / `Max DD [%]` / `Transakcje`) z zaznaczonym seedem wybranym uczciwie na walidacji (`*`).
- **Komentowany podgląd kodu** `TradingEnv._get_obs` + `TradingEnv.step` (`src/env_rl.py`) oraz konfiguracji `PPO(...)` (`src/models_rl.py`).

---

### MODUŁ 5: Symulator portfela — Prowizje `0.19%`, Belka `19%` i Luka nocna
**Cel dydaktyczny:** Student rozumie, jak działa `src/backtest.py`, dlaczego `Buy & Hold` korzysta z odroczenia podatku Belki oraz dlaczego egzekucja po `Open_{t+1}` działa asymetrycznie na różne modele.

**Treść do wbudowania:**
1. **Egzekucja `Open_{t+1}` vs `Close_t` (Eksperyment 3):**
   - Aby policzyć wskaźniki dnia `t` (np. `RSI`, `hl_range`), sesja musi się zakończyć o `17:00`. Zlecenie można wysłać najwcześniej na otwarcie kolejnej sesji `Open_{t+1}` — po drodze pojawia się luka nocna.
   - Efekt jest asymetryczny: `LightGBM` stracił `-888 PLN`, `CatBoost -333 PLN` (ich krótkoterminowy sygnał częściowo „uciekł” już na otwarciu), natomiast `LogisticRegression` zyskała `+992 PLN`, `SMA +497 PLN`, `PPO +14 PLN`.
2. **Podatek Belki `19%` (PIT-38) i efekt procentu składanego:**
   - W aktywnej strategii zyski zrealizowane w roku kalendarzowym są opodatkowane `19%` na koniec każdego roku (zmniejszając kapitał pracujący w kolejnym roku).
   - `Buy & Hold` nic nie sprzedaje w trakcie 2024–2026 — płaci podatek jednorazowo przy likwidacji na końcu testu, zachowując pełny procent składany po drodze.
   - Zakup w kodzie: `notional = cash / (1.0 + commission_rate)` (prowizja kupna powiększa koszt uzyskania przychodu `cost_basis` zgodnie z PIT-38).

**Interaktywne narzędzia w Module 5:**
- **Interaktywny kalkulator tarcia rynkowego:** suwak liczby pełnych transakcji (`0 → 120`), stawka prowizji (`0%`, `0.10%`, `0.19%`, `0.39%`), przełącznik podatku Belki (`Brak` / `Rozliczany rocznie` / `Odroczenie jak B&H`) — pokazuje ile PLN pochłaniają prowizje i utracony procent składany, z presetami jednym kliknięciem dla prawdziwych strategii z projektu (`LightGBM`, `LogReg`, `PPO`, `SMA`, `Buy & Hold`).
- **Komentowany podgląd kodu** `_simulate_ledger` (`src/backtest.py` — linie 59–125).

---

### MODUŁ 6: Trening obrony projektu (Quiz + Fiszki + Ściągawka 60s)
**Cel dydaktyczny:** Student sprawdza wiedzę przed wystąpieniem i ćwiczy odpowiedzi na trudne pytania prowadzącego.

**Interaktywne narzędzia w Module 6:**
1. **Interaktywny Quiz (12 pytań wielokrotnego wyboru)** z natychmiastowym feedbackiem, punktacją i wyjaśnieniem (w tym odwołaniem do konkretnego pliku `src/*.py` i wyniku eksperymentu). Zakres pytań:
   - Q1: Dlaczego `WIG20TR` zamiast `WIG20`?
   - Q2: Dlaczego odcięto `1 991` dni sprzed `2012-12-03`?
   - Q3: Dlaczego nie podajemy surowego kursu zamknięcia do `LightGBM` / `CatBoost`?
   - Q4: Jak działa `merge_asof(..., allow_exact_matches=False)` i czemu jest krytyczne dla `S&P 500` / `VIX`?
   - Q5: Co dokładnie testuje *Future Perturbation Test*?
   - Q6: Dlaczego klasyfikacja kierunku pobiła regresję log-zwrotów (`R² < 0`)?
   - Q7: Czym różni się `LightGBM` (*leaf-wise*) od `CatBoost` (*oblivious trees*)?
   - Q8: Dlaczego `LightGBM` miał `22 126 PLN` przy `0%` prowizji, a tylko `14 762 PLN` przy `0.19%`?
   - Q9: Dlaczego histereza wygrała z `min_hold` pod względem `Max DD`?
   - Q10: Co dokładnie znajduje się w wektorze obserwacji `obs` (48 liczb) agenta `PPO` i czym to się różni od `GBDT`?
   - Q11: Jak działa `drawdown_penalty` (`-0.5 · ΔDD`) i co zmienił na 5 seedach?
   - Q12: Dlaczego model wyuczony raz na `2013–2021` nadal dostaje codziennie nowe dane na teście `2024–2026` (predykcja 1 dzień do przodu vs zamrożone wagi vs walk-forward)?
2. **Interaktywne fiszki (flip-cards)** z 8 najczęstszymi pytaniami prowadzącego: przód = pytanie z sali, tył = gotowa, zwięzła odpowiedź w 2–3 zdaniach.
3. **Zakładka „Ściągawka 60 sekund”:** 1 ekran zbierający najważniejsze liczby projektu do rzucenia okiem tuż przed prezentacją.

---

## 4. Prawdziwe fragmenty kodu z projektu (do osadzenia w przewodniku)

Użyj **dokładnie tych fragmentów kodu** (z zachowaniem nazw plików i numerów linii) jako bloków z klikalnymi adnotacjami:

### 4.1. `src/data.py` (linie 171–187) — Łączenie makro bez przecieku stref czasowych
```python
def merge_wig_and_macro(
    wig_df: pd.DataFrame, macro_dfs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Align strictly prior macro observations (Date_macro < Date_wig) via merge_asof."""
    merged = wig_df.sort_values("Date").reset_index(drop=True).copy()
    macro_feats = compute_macro_features(macro_dfs)

    for key in ["spx", "dax", "usdpln", "vix"]:
        mdf = macro_feats[key].sort_values("Date").reset_index(drop=True)
        merged = pd.merge_asof(
            merged,
            mdf,
            on="Date",
            direction="backward",
            allow_exact_matches=False,  # kluczowe: wyłącznie dni ściśle wcześniejsze (< t)
        )
    return merged
```

### 4.2. `src/features.py` (linie 80–109) — Stacjonarne cechy (log-zwroty, średnie, RSI)
```python
# A. Lagged log-returns (stacjonarne zwroty zamiast surowej ceny)
ret_1d = np.log(close_p / close_p.shift(1))
out["ret_1d"] = ret_1d
for k in (2, 3, 5, 10, 20):
    out[f"ret_{k}d"] = np.log(close_p / close_p.shift(k))

# B. Trend & momentum (względne odchylenia od średnich)
sma_20 = close_p.rolling(20).mean()
sma_50 = close_p.rolling(50).mean()
sma_200 = close_p.rolling(200).mean()

out["close_to_sma_20"] = close_p / sma_20 - 1.0
out["close_to_sma_50"] = close_p / sma_50 - 1.0
out["close_to_sma_200"] = close_p / sma_200 - 1.0
out["sma20_to_sma50"] = sma_20 / sma_50 - 1.0
```

### 4.3. `src/models_supervised.py` (linie 78–90 oraz 299–308, 350–374) — Histereza, LogisticRegression i Optuna LightGBM
```python
def apply_hysteresis_signals(
    scores: np.ndarray, buy_tau: float, sell_tau: float
) -> np.ndarray:
    """Deadband hysteresis: enter Long when score > buy_tau, exit to Cash when score < sell_tau."""
    out = np.zeros(len(scores), dtype=int)
    pos = 0
    for i, s in enumerate(scores):
        if pos == 0 and s > buy_tau:
            pos = 1
        elif pos == 1 and s < sell_tau:
            pos = 0
        out[i] = pos
    return out
```
```python
# LogisticRegression z L2 (StandardScaler dopasowany wyłącznie na Train!)
for c_val in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c_val, max_iter=2000, random_state=seed)),
    ])
    pipe.fit(X_tr, y_tr)
    val_p = pipe.predict_proba(X_va)[:, 1]
    ll = float(log_loss(y_va, val_p))  # selekcja po log_loss na Val
```
```python
# LightGBM: płytkie drzewa + silna regularyzacja + early stopping na Val
params = {
    "n_estimators": trial.suggest_int("n_estimators", 100, 600),
    "max_depth": trial.suggest_int("max_depth", 2, 5),
    "num_leaves": trial.suggest_int("num_leaves", 4, 24),
    "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
    "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
}
clf.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va,
        callbacks=[early_stopping(stopping_rounds=40, verbose=False)])
```

### 4.4. `src/env_rl.py` (linie 65–72 oraz 93–128) — Stan agenta PPO i funkcja nagrody
```python
def _get_obs(self) -> np.ndarray:
    if self.pos == 1 and self.entry_price > 0.0:
        unrealized = float(np.clip(self.closes[self.t] / self.entry_price - 1.0, -0.5, 0.5))
    else:
        unrealized = 0.0
    portfolio_state = np.array([float(self.pos), unrealized], dtype=np.float32)
    return np.concatenate([self.X_scaled[self.t], portfolio_state])  # 46 + 2 = 48 cech
```
```python
def step(self, action: int):
    target_pos = int(action)
    prev_equity = self.equity
    prev_dd = max(0.0, 1.0 - prev_equity / max(self.peak_equity, 1e-8))
    next_t = self.t + 1
    exec_price = float(self.opens[next_t])  # egzekucja na otwarciu następnego dnia

    if target_pos != self.pos:
        if target_pos == 1:
            notional = self.cash / (1.0 + self.commission_rate)  # prowizja 0.19% w nagrodzie!
            self.units = notional / exec_price
            self.cash, self.entry_price, self.pos = 0.0, exec_price, 1
        else:
            self.cash = self.units * exec_price * (1.0 - self.commission_rate)
            self.units, self.entry_price, self.pos = 0.0, 0.0, 0

    self.t = next_t
    new_equity = float(self.cash + self.units * self.closes[self.t])
    self.peak_equity = max(self.peak_equity, new_equity)
    new_dd = max(0.0, 1.0 - new_equity / max(self.peak_equity, 1e-8))
    dd_increase = max(0.0, new_dd - prev_dd)

    log_ret = float(np.log(max(new_equity, 1e-8) / max(prev_equity, 1e-8)))
    if self.reward_mode == "drawdown_penalty":
        reward = float(self.reward_scale * (log_ret - self.dd_penalty_coef * dd_increase))
    else:
        reward = float(self.reward_scale * log_ret)
    self.equity = new_equity
    return self._get_obs(), reward, bool(self.t >= self.end_t), False, {"equity": self.equity}
```

### 4.5. `src/models_rl.py` (linie 120–136) — Konfiguracja PPO (Stable-Baselines3)
```python
model = PPO(
    policy="MlpPolicy",
    env=env,
    device="cpu",
    seed=seed,                   # 5 seedów: (42, 123, 777, 1024, 2025)
    learning_rate=3e-4,
    n_steps=512,                 # długość bufora rollout przed aktualizacją
    batch_size=64,
    n_epochs=10,                 # liczba epok SGD na zebranym buforze
    gamma=0.99,                  # współczynnik dyskontowania przyszłych nagród
    gae_lambda=0.95,             # Generalized Advantage Estimation
    clip_range=0.2,              # przycinanie zmiany polityki (klucz PPO)
    ent_coef=0.02,               # bonus za entropię (zapobiega zbyt szybkiemu zastygnięciu)
    policy_kwargs={"net_arch": [64, 64]},
)
model.learn(total_timesteps=60_000)
```

### 4.6. `src/backtest.py` (linie 59–122) — Symulator portfela (prowizja + roczny podatek Belki)
```python
for i in range(1, n_rows):
    target_pos = int(signals[i - 1])  # decyzja z zamknięcia dnia t-1
    exec_price = float(opens[i]) if execution == "next_open" else float(closes[i - 1])

    if target_pos != pos:
        if target_pos == 1:  # KUPNO
            notional = cash / (1.0 + commission_rate)
            fee = cash - notional
            units = notional / exec_price
            cost_basis = cash  # koszt uzyskania przychodu wg PIT-38 zawiera prowizję
            cash, pos = 0.0, 1
        else:                # SPRZEDAŻ
            gross_proceeds = units * exec_price
            fee = gross_proceeds * commission_rate
            net_proceeds = gross_proceeds - fee
            realized_pnl_year += (net_proceeds - cost_basis)
            cash, units, cost_basis, pos = net_proceeds, 0.0, 0.0, 0

    # Rozliczenie podatku Belki (19%) na przełomie roku kalendarzowego
    if belka_tax_rate > 0.0 and i < n_rows - 1 and dates[i + 1].year > dates[i].year:
        if realized_pnl_year > 0.0:
            tax = min(belka_tax_rate * realized_pnl_year, port_value)
            # pobranie podatku z gotówki lub proporcjonalnie z jednostek
```

---

## 5. Kompletna baza zweryfikowanych liczb z projektu (Ground Truth)

### Eksperyment 1 — Główny benchmark (`Test 2024-01-02 → 2026-11-27`, `728` sesji, `10 000 PLN`, `Open_{t+1}`, prowizja `0.19%`)
| Strategia | Brutto [PLN] | Netto Belka [PLN] | CAGR | Sharpe | Sortino | Max DD | Calmar | Transakcje | Ekspozycja | Win Rate | Prowizje [PLN] | Belka [PLN] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Buy & Hold** | 20 134.39 | 18 177.87 | 27.27% | 1.276 | 1.885 | -15.58% | 1.750 | 1 kupno (0 cykli) | 100.0% | — | 18.96 | 1 918.27 |
| **SMA20 > SMA50** | 16 414.94 | 14 985.02 | 18.62% | 1.036 | 1.484 | -13.18% | 1.413 | 9 | 74.7% | 66.7% | 389.12 | 1 307.38 |
| **LogisticRegression** | 14 729.79 | 13 529.11 | 14.31% | 0.785 | 1.132 | -16.76% | 0.854 | 70 | 86.0% | 65.7% | 3 150.09 | 1 049.57 |
| **LightGBM** | 14 761.83 | 13 643.80 | 14.39% | 0.808 | 1.158 | -13.39% | 1.075 | 106 | 77.8% | 60.4% | 4 609.95 | 986.56 |
| **CatBoost** | 11 617.72 | 11 204.23 | 5.32% | 0.373 | 0.517 | -14.67% | 0.363 | 103 | 77.3% | 57.3% | 4 091.46 | 377.11 |
| **PPO (`log_return`, seed 1024)** | 13 001.71 | 12 295.90 | 9.47% | 0.625 | 0.896 | -14.91% | 0.635 | 79 | 61.0% | 62.0% | 3 226.35 | 635.91 |

### Klasyfikacja vs Regresja (Test `2024–2026`, `Open_{t+1}`, `0.19%`)
- `LogisticRegression` (Klas.): `AUC 0.5322`, `BalAcc 0.5099`, `IC +0.0624` → `14 730 PLN` (`Sharpe 0.785`, `Max DD -16.76%`)
- `Ridge` (Regr.): `RMSE 0.01311`, `R² -0.0155`, `IC +0.0071` → `10 536 PLN` (`Sharpe 0.190`, `Max DD -24.73%`)
- `LightGBM` (Klas.): `AUC 0.5192`, `BalAcc 0.5240`, `IC +0.0637` → `14 762 PLN` (`Sharpe 0.808`, `Max DD -13.39%`)
- `LightGBM` (Regr.): `RMSE 0.01307`, `R² -0.0090`, `IC -0.0923` → `6 262 PLN` (`Sharpe -1.725`, `Max DD -38.78%`)
- `CatBoost` (Klas.): `AUC 0.5036`, `BalAcc 0.5146`, `IC -0.0094` → `11 618 PLN` (`Sharpe 0.373`, `Max DD -14.67%`)
- `CatBoost` (Regr.): `RMSE 0.01304`, `R² -0.0045`, `IC +0.0465` → `11 468 PLN` (`Sharpe 0.788`, `Max DD -9.57%`)

### Eksperyment 2 — Prowizje (`0% / 0.10% / 0.19%`) i podatek Belki
| Strategia | `0%` brutto | `0.10%` brutto | `0.19%` brutto | `0.19%` + Belka | Ubytek `0% → 0.19%` | Sharpe `0% → 0.19%` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Buy & Hold** | 20 172.64 | 20 152.49 | 20 134.39 | 18 177.87 | -38.25 PLN | 1.279 → 1.276 |
| **SMA20 > SMA50** | 16 986.04 | 16 683.03 | 16 414.94 | 14 985.02 | -571.10 PLN | 1.101 → 1.036 |
| **LogisticRegression** | 19 254.99 | 16 722.76 | 14 729.79 | 13 529.11 | -4 525.20 PLN | 1.264 → 0.785 |
| **LightGBM** | **22 125.77** | **17 881.09** | 14 761.83 | 13 643.80 | **-7 363.94 PLN** | 1.556 → 0.808 |
| **CatBoost** | 17 215.85 | 13 996.83 | 11 617.72 | 11 204.23 | -5 598.13 PLN | 1.113 → 0.373 |
| **PPO (seed 1024)** | 17 587.34 | 15 001.94 | 13 001.71 | 12 295.90 | -4 585.63 PLN | 1.249 → 0.625 |

### Eksperyment 3 — Luka nocna (`Close_t` vs `Open_{t+1}`, prowizja `0.19%`)
- `LogisticRegression`: `Close_t 13 738` → `Open_{t+1} 14 730` (`+992 PLN` na korzyść `Open_{t+1}`, Sharpe `0.657 → 0.785`)
- `SMA20 > SMA50`: `15 917` → `16 415` (`+497 PLN`, Sharpe `0.977 → 1.036`)
- `PPO (seed 1024)`: `12 987` → `13 002` (`+14 PLN`, Sharpe `0.615 → 0.625`)
- `Buy & Hold`: `20 144` → `20 134` (`-10 PLN`, Sharpe `1.277 → 1.276`)
- `CatBoost`: `11 951` → `11 618` (`-333 PLN`, Sharpe `0.427 → 0.373`)
- `LightGBM`: `15 649` → `14 762` (`-888 PLN`, Sharpe `0.910 → 0.808`)

### Eksperyment 4 — Histereza vs `min_hold` (`Open_{t+1}`, `0.19%`)
- `LogisticRegression` (`base_tau=0.475`, `δ=0.0072`, `min_hold=7d`):
  - Próg `τ`: `14 730 PLN` brutto (`13 529` netto), `Sharpe 0.785`, `Max DD -16.76%`, `70` cykli
  - **Histereza:** **`18 207 PLN`** brutto (`16 428` netto), **`Sharpe 1.150`**, **`Max DD -16.00%`**, **`39` cykli** (`+3 478 PLN`)
  - `min_hold`: `16 922 PLN` brutto (`15 394` netto), `Sharpe 1.009`, `Max DD -16.43%`, `41` cykli
- `LightGBM` (`base_tau=0.485`, `δ=0.0063`, `min_hold=10d`):
  - Próg `τ`: `14 762 PLN` brutto (`13 644` netto), `Sharpe 0.808`, `Max DD -13.39%`, `106` cykli
  - **Histereza:** **`18 101 PLN`** brutto (`16 325` netto), **`Sharpe 1.157`**, **`Max DD -13.18%`**, `57` cykli (`+3 339 PLN`)
  - `min_hold`: `17 034 PLN` brutto (`15 534` netto), `Sharpe 1.019`, `Max DD -17.28%`, `41` cykli
- `CatBoost` (`base_tau=0.4469`, `δ=0.0097`, `min_hold=3d`):
  - Próg `τ`: `11 618 PLN` brutto (`11 204` netto), `Sharpe 0.373`, `Max DD -14.67%`, `103` cykli
  - **Histereza:** **`13 558 PLN`** brutto (`12 841` netto), **`Sharpe 0.656`**, **`Max DD -14.25%`**, **`79` cykli** (`+1 940 PLN`)
  - `min_hold`: `12 646 PLN` brutto (`11 955` netto), `Sharpe 0.523`, `Max DD -17.49%`, `83` cykli

### Eksperyment 5 — PPO: 5 seedów i funkcja nagrody (`log_return` vs `drawdown_penalty`)
- **`PPO (log_return)` — 5 seedów (średnia: `13 687 ± 1 992 PLN`, `Sharpe 0.807 ± 0.307`, `Max DD -15.37 ± 4.46%`, `Exp 49.4%`, `68.2` transakcji):**
  - Seed `42`: Test `11 576 PLN`, `Sharpe 0.441`, `Max DD -17.72%`
  - Seed `123`: Test `13 591 PLN`, `Sharpe 0.718`, `Max DD -18.24%`
  - Seed `777`: Test `13 295 PLN`, `Sharpe 1.109`, `Max DD -7.78%`
  - Seed `1024*` *(najlepszy na Val: `Val Sharpe 0.621`)*: Test `13 002 PLN`, `Sharpe 0.625`, `Max DD -14.91%`, `79` transakcji
  - Seed `2025`: Test `16 971 PLN`, `Sharpe 1.140`, `Max DD -18.20%`
- **`PPO (drawdown_penalty, -0.5·ΔDD)` — 5 seedów (średnia: `12 787 ± 2 035 PLN`, `Sharpe 0.676 ± 0.313`, `Max DD -11.92 ± 3.16%`, `Exp 34.3%`, `50.4` transakcji):**
  - Seed `42`: Test `10 442 PLN`, `Sharpe 0.198`, `Max DD -14.71%`
  - Seed `123*` *(najlepszy na Val: `Val Sharpe 0.227`)*: Test **`13 361 PLN`**, **`Sharpe 0.728`**, **`Max DD -14.59%`**, `45` transakcji
  - Seed `777`: Test `11 589 PLN`, `Sharpe 0.576`, `Max DD -9.26%`
  - Seed `1024`: Test `15 835 PLN`, `Sharpe 1.018`, `Max DD -13.18%`
  - Seed `2025`: Test `12 709 PLN`, `Sharpe 0.859`, `Max DD -7.88%`

### Top 10 cech (`LightGBM` + `CatBoost`)
`hl_range (8.85%)`, `lower_shadow (7.53%)`, `vix_level (6.03%)`, `co_return (4.99%)`, `ret_1d_lag2 (4.32%)`, `spx_ret_1d (3.56%)`, `atr_14_norm (3.47%)`, `ret_1d (3.37%)`, `usdpln_ret_1d (3.10%)`, `ret_1d_lag1 (3.09%)`.

---

## 6. Checklista jakości gotowego `learning_guide.html`

- [ ] Pojedynczy, samowystarczalny plik HTML (zero zewnętrznych skryptów, fontów ani obrazów; zero błędów w konsoli JS).
- [ ] Wszystkie 6 modułów działają płynnie i mają **prawdziwą interaktywność** (nie statyczne opisy):
  - Moduł 1: macierz porównawcza + symulator dnia `t` oczami 4 algorytmów.
  - Moduł 2: oś stref czasowych (`allow_exact_matches` toggle) + demonstracja stacjonarności/ekstrapolacji drzew.
  - Moduł 3: interaktywna piaskownica Histerezy (`τ`, `δ`) vs `min_hold` z wykresem SVG i przeliczaniem `Max DD` na żywo.
  - Moduł 4: interaktywny stepper `TradingEnv.step(action)` + wykres 5 seedów PPO (`log_return` vs `drawdown_penalty`).
  - Moduł 5: interaktywny kalkulator prowizji `0.19%` i podatku Belki `19%`.
  - Moduł 6: quiz 12 pytań + 8 fiszek do obrony + ściągawka 60s.
- [ ] Prawdziwe fragmenty kodu z sekcji 4 mają czytelne podświetlanie składni (prosty inline highlighter) i **klikalne adnotacje** tłumaczące kluczowe linie.
- [ ] Działa przełącznik `Ciemny / Jasny` oraz zapis postępu w `localStorage`.
- [ ] Zero lania wody, zero placeholderów typu „TODO”, wszystkie liczby zgodne co do grosza z sekcją 5.
