# Notatki do raportu i prezentacji projektu

> Zbiór faktów, liczb z audytu danych, wyników eksperymentów 1–4, wniosków oraz pytań na test. Struktura odpowiada kryteriom przedmiotu **Algorytmy Uczące Się (SGGW)**.

---

## 1. Streszczenie projektu (max 100 słów)

Projekt porównuje algorytmy uczenia nadzorowanego (`LogisticRegression`/`Ridge`, `LightGBM`, `CatBoost`) i uczenia ze wzmocnieniem (`PPO`) w symulacji dziennego inwestowania **10 000 PLN** na indeksie **WIG20TR** (`2013–2026`). Dane oczyszczono z `1 991` płaskich świec sprzed `2012-12-03`, uzupełniono `3` braki wolumenu z `WIG20` i zsynchronizowano zmienne makro bez przecieku stref czasowych. Na okresie testowym (`2024–2026`, `Open_{t+1}`, prowizja `0.19%`, podatek Belki `19%`) najwyższy kapitał uzyskał `Buy & Hold` (`20 134 PLN`), histereza podniosła wszystkie 3 modele nadzorowane (`LogReg 18 207 PLN`, `LightGBM 18 101 PLN / Sharpe 1.157`), a kara za drawdown w PPO obniżyła średnie obsunięcie z `-15.37%` do `-11.92%` (5 seedów).

---

## 2. Cel projektu

- **Tytuł:** *Porównanie algorytmów uczenia nadzorowanego (GBDT) i ze wzmocnieniem (RL) w symulacji inwestycji giełdowych*
- **Cel:** Zestawienie algorytmów liniowych, drzew wzmacnianych gradientowo (GBDT) oraz uczenia ze wzmocnieniem (RL) w jednym środowisku symulacji portfela **10 000 PLN** na indeksie **WIG20TR** (dane dzienne `1d`, strategia Long-Only).
- **Ewaluacja:** Połączenie metryk ML (`ROC-AUC`, `Balanced Accuracy`, `RMSE`, `R²`, `IC`) z metrykami finansowymi uwzględniającymi lukę nocną (`Open_{t+1}`), prowizję GPW (`0.19%`) i podatek Belki (`19%`).

---

## 3. Opis danych i preprocesingu

### 3.1. Źródła danych (`data/raw/`)

| Plik | Instrument | Źródło | Zakres surowy | Sesje | Rola |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `wig20tr_d.csv` | **WIG20TR** (Total Return) | Stooq | `2004-12-31` → `2026-11-27` | 5 483 | Główny instrument (z dywidendami) |
| `wig20_d.csv` | **WIG20** (cenowy) | Stooq | `1991-04-16` → `2026-11-27` | 8 460 | Uzupełnienie 3 brakujących wolumenów |
| `spx_d.csv` | **S&P 500 (`^GSPC`)** | Yahoo Finance | `2010-01-04` → `2026-11-25` | 4 251 | Kontekst makro USA |
| `dax_d.csv` | **DAX (`^GDAXI`)** | Yahoo Finance | `2010-01-04` → `2026-11-27` | 4 292 | Kontekst makro Europa |
| `usdpln_d.csv` | **USD/PLN (`PLN=X`)** | Yahoo Finance | `2010-01-01` → `2026-11-27` | 4 401 | Kontekst walutowy |
| `vix_d.csv` | **VIX (`^VIX`)** | Yahoo Finance | `2010-01-04` → `2026-11-27` | 4 255 | Indeks zmienności USA |

### 3.2. Czyszczenie danych i inżynieria cech

1. **Wybór `WIG20TR`:** indeks dochodowy uwzględnia reinwestowane dywidendy i eliminuje sztuczne spadki kursu w dniach odcięcia dywidend obecne w cenowym `WIG20`.
2. **Odcięcie `1 991` płaskich świec sprzed `2012-12-03`:**
   - W `wig20tr_d.csv` pierwsze `1 991` dni (`2004-12-31` → `2012-11-30`) mają równe wartości `Otwarcie == Najwyższy == Najniższy == Zamknięcie` (dane rekonstruowane wstecz przed startem publikacji indeksu w grudniu 2012 r.).
   - Po odcięciu okresu sprzed `2012-12-03` pozostało **3 492 czyste sesje OHLC** (`2012-12-03` → `2026-11-27`, `0` płaskich świec).
3. **Imputacja `3` brakujących wolumenów z `wig20_d.csv`:**
   - Uzupełniono dokładnie 3 braki w `wig20tr_d.csv` wartościami z `wig20_d.csv` (identyczny koszyk 20 spółek):
     - `2019-02-26`: `18 129 776`
     - `2019-03-15`: `70 608 206`
     - `2020-03-10`: `39 334 266`
4. **Synchronizacja danych makro bez przecieku przyszłości:**
   - GPW zamyka się o `17:00 CET`, Xetra (DAX) o `17:30 CET`, a USA (`S&P 500`, `VIX`) o `22:00 CET`.
   - Cechy makro liczone są na natywnych kalendarzach poszczególnych rynków, a następnie łączone z `WIG20TR` funkcją `pd.merge_asof(..., direction="backward", allow_exact_matches=False)`. Każda sesja GPW dnia $t$ korzysta wyłącznie z obserwacji makro z dni ściśle wcześniejszych ($< t$).
5. **Stacjonarne cechy i rozgrzewka (`warm-up`):**
   - Wygenerowano **46 cech** w 6 grupach: opóźnione log-zwroty (A), trend/momentum `SMA`/`EMA`/`RSI`/`MACD`/`Bollinger` (B), zmienność i budowa świec `ATR`/`hl_range`/`overnight_gap`/cienie (C), stacjonarny wolumen i `OBV - SMA20(OBV)` (D), cykliczny kalendarz `sin/cos` (E), kontekst makro (F).
   - Odrzucono początkowe **199 sesji** rozgrzewkowych dla `SMA200`. Zbiór końcowy liczy **3 293 sesje** (`2013-09-24` → `2026-11-27`, `0` wartości `NaN` i `inf`).
   - **Weryfikacja (`tests/test_no_leakage.py`):** `7/7` testów `pytest` zaliczonych (*Future Perturbation*, *Same-Day Macro*, księgowość prowizji/Belki, luka nocna, histereza, `min_hold`, kara za drawdown w RL).

### 3.3. Chronologiczny podział zbioru

| Podzbiór | Zakres dat | Sesje (backtest / RL) | Próbki (Supervised z 1-dniowym purge) | Rola |
| :--- | :--- | ---: | ---: | :--- |
| **Train** | `2013-09-24` → `2021-12-30` | 2 064 | 2 063 | Trening modeli, skalera `StandardScaler`, agenta PPO |
| **Validation** | `2022-01-03` → `2023-12-29` | 502 *(+1 dzień decyzji)* | 500 | Strojenie `Optuna`, dobór progu $\tau$, histerezy $\delta$ i seeda PPO |
| **Test** | `2024-01-02` → `2026-11-27` | 729 *(728 dni handlu)* | 727 | Końcowa symulacja `10 000 PLN` |

---

## 4. Algorytmy i parametry symulacji

- **Portfel:** `10 000 PLN`, `Long-Only` (`0` = gotówka, `1` = `100%` w WIG20TR).
- **Egzekucja:** decyzja po `Close_t`, realizacja następnego ranka po `Open_{t+1}`.
- **Koszty:** prowizja GPW `0.19%` od każdej transakcji + podatek Belki `19%` naliczany na koniec roku kalendarzowego od zrealizowanego zysku netto (rok stratny = `0 PLN` podatku) oraz przy likwidacji końcowej.
- **Konfiguracje modeli (dobrane na Validation):**
  - `LogisticRegression`: `C = 0.001`, $\tau = 0.475$.
  - `LightGBM`: `Optuna` (25 prób), `max_depth=5`, `num_leaves=18`, `min_child_samples=118`, `lr=0.0497`, `reg_lambda=1.57`, `best_iteration=5`, $\tau = 0.485$.
  - `CatBoost`: `Optuna` (20 prób), `depth=5`, `l2_leaf_reg=12.38`, `lr=0.0714`, `best_iteration=61`, $\tau = 0.4469$.
  - `PPO` (`Stable-Baselines3` + `Gymnasium TradingEnv`): sieć MLP `[64, 64]`, nagroda `100 * ln(V_{t+1}/V_t)` z prowizją `0.19%` (oraz wariant z karą za drawdown `-0.5 * ΔDD`), okna startowe `504` dni, `60 000` kroków, **5 seedów (`42, 123, 777, 1024, 2025`)**. Seed `1024` wygrał walidację dla `log_return` (`Val Sharpe = 0.621`), a seed `123` dla `drawdown_penalty` (`Val Sharpe = 0.227`).

---

## 5. Wyniki eksperymentów (`2024-01-02` → `2026-11-27`)

### 5.1. Eksperyment 1 — Benchmark 6 strategii (`Open_{t+1}`, prowizja `0.19%`)

| Strategia | Brutto [PLN] | Zwrot brutto | Netto Belka [PLN] | CAGR | Sharpe | Sortino | Max DD | Calmar | Transakcje | Ekspozycja | Win Rate | Prowizje [PLN] | Belka [PLN] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Buy & Hold** | **20 134.40** | +101.34% | **18 177.90** | 27.27% | **1.276** | **1.885** | -15.58% | **1.750** | 0 *(1 kupno)* | 100.0% | — | 18.96 | 1 918.27 |
| **SMA20 > SMA50** | 16 414.90 | +64.15% | 14 985.00 | 18.62% | 1.036 | 1.514 | -13.18% | 1.413 | 9 | 74.7% | 66.7% | 389.12 | 1 307.38 |
| **LogisticRegression** | 14 729.80 | +47.30% | 13 529.10 | 14.28% | 0.785 | 1.138 | -16.76% | 0.852 | 70 | 86.0% | 65.7% | 3 150.09 | 1 049.57 |
| **LightGBM** | 14 761.80 | +47.62% | 13 643.80 | 14.36% | 0.808 | 1.192 | -13.39% | 1.072 | 106 | 77.8% | 60.4% | 4 609.95 | 986.56 |
| **CatBoost** | 11 617.70 | +16.18% | 11 204.20 | 5.30% | 0.373 | 0.524 | -14.67% | 0.361 | 103 | 77.3% | 57.3% | 4 091.46 | 377.11 |
| **PPO (seed 1024)** | 13 001.71 | +30.02% | 12 295.90 | 9.47% | 0.625 | 0.896 | -14.91% | 0.635 | 79 | 61.0% | 62.0% | 3 226.35 | 635.91 |

- **PPO `log_return` (5 seedów: `42, 123, 777, 1024, 2025`):**
  - Seed `42`: `11 576 PLN` brutto (`Sharpe 0.441`, `Max DD -17.72%`, `83` transakcje).
  - Seed `123`: `13 591 PLN` brutto (`Sharpe 0.718`, `Max DD -18.24%`, `65` transakcji).
  - Seed `777`: `13 295 PLN` brutto (`Sharpe 1.109`, `Max DD -7.78%`, `52` transakcje).
  - Seed `1024` *(wybrany na Val, Val Sharpe `0.621`)*: `13 002 PLN` brutto (`Sharpe 0.625`, `Max DD -14.91%`, `79` transakcji).
  - Seed `2025`: `16 971 PLN` brutto (`Sharpe 1.140`, `Max DD -18.20%`, `62` transakcje).
  - **Średnia ± odch. std. (5 seedów):** brutto `13 686.74 ± 1 991.85 PLN`, netto `12 757.57 PLN`, Sharpe `0.807 ± 0.307`, Max DD `-15.37 ± 4.46%`.

### 5.2. Metryki ML: Klasyfikacja vs Regresja

| Rodzina | Zadanie | Metryka ML (Test) | IC (Spearman) | Brutto [PLN] | Netto Belka [PLN] | Sharpe | Max DD |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LogisticRegression** | Klasyfikacja | `AUC = 0.5322`, `BalAcc = 0.5099` | +0.0624 | 14 729.80 | 13 529.10 | 0.785 | -16.76% |
| **LightGBM** | Klasyfikacja | `AUC = 0.5192`, `BalAcc = 0.5240` | +0.0637 | 14 761.80 | 13 643.80 | 0.808 | -13.39% |
| **CatBoost** | Klasyfikacja | `AUC = 0.5036`, `BalAcc = 0.5146` | -0.0094 | 11 617.70 | 11 204.20 | 0.373 | -14.67% |
| **Ridge** | Regresja | `RMSE = 0.01311`, `R² = -0.0155` | +0.0071 | 10 536.40 | 9 991.30 | 0.190 | -24.73% |
| **LightGBM** | Regresja | `RMSE = 0.01307`, `R² = -0.0090` | -0.0923 | 6 261.88 | 6 261.88 | -1.725 | -38.78% |
| **CatBoost** | Regresja | `RMSE = 0.01304`, `R² = -0.0045` | +0.0465 | 11 467.60 | 11 040.10 | 0.788 | -9.57% |

### 5.3. Eksperyment 2 — Prowizje (`0% / 0.10% / 0.19%`) i podatek Belki (`19%`)

| Strategia | `0%` brutto | `0.10%` brutto | `0.19%` brutto | `0.19%` + Belka | Ubytek `0% → 0.19%` | Sharpe `0% → 0.19%` | Transakcje |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Buy & Hold** | 20 172.60 | 20 152.50 | 20 134.40 | 18 177.90 | -38.25 PLN | 1.279 → 1.276 | 0 |
| **SMA20 > SMA50** | 16 986.00 | 16 683.00 | 16 414.90 | 14 985.00 | -571.10 PLN | 1.101 → 1.036 | 9 |
| **LogisticRegression** | 19 255.00 | 16 722.80 | 14 729.80 | 13 529.10 | -4 525.20 PLN | 1.264 → 0.785 | 70 |
| **LightGBM** | **22 125.80** | **17 881.10** | 14 761.80 | 13 643.80 | **-7 363.94 PLN** | 1.556 → 0.808 | 106 |
| **CatBoost** | 17 215.80 | 13 996.80 | 11 617.70 | 11 204.20 | -5 598.13 PLN | 1.113 → 0.373 | 103 |
| **PPO** | 17 587.30 | 15 001.90 | 13 001.70 | 12 295.90 | -4 585.63 PLN | 1.249 → 0.625 | 79 |

### 5.4. Eksperyment 3 — Luka nocna (`Close_t` vs `Open_{t+1}`, prowizja `0.19%`)

| Strategia | `Close_t` brutto | `Open_{t+1}` brutto | Różnica (`Close - Open`) | Sharpe `Close_t → Open_{t+1}` |
| :--- | ---: | ---: | ---: | ---: |
| **Buy & Hold** | 20 143.90 | 20 134.40 | +9.55 PLN | 1.277 → 1.276 |
| **SMA20 > SMA50** | 15 917.50 | 16 414.90 | -497.45 PLN | 0.977 → 1.036 |
| **LogisticRegression** | 13 738.00 | 14 729.80 | -991.80 PLN | 0.657 → 0.785 |
| **LightGBM** | 15 649.30 | 14 761.80 | +887.50 PLN | 0.910 → 0.808 |
| **CatBoost** | 11 951.20 | 11 617.70 | +333.45 PLN | 0.427 → 0.373 |
| **PPO** | 12 987.50 | 13 001.70 | -14.22 PLN | 0.615 → 0.625 |

### 5.5. Eksperyment 4 — Redukcja nadmiernego obrotu (Histereza vs `min_hold`)

**Motywacja:**
Eksperyment 2 wykazał, że modele nadzorowane generują silny sygnał bez kosztów (`LightGBM`: `22 126 PLN`, `LogisticRegression`: `19 255 PLN`), a spadek wyniku po włączeniu prowizji `0.19%` wynikał z częstych zmian pozycji (`70–106` pełnych transakcji) wywołanych wahaniami prawdopodobieństwa wokół pojedynczego progu $\tau$.

**Przetestowane mechanizmy (dobierane wyłącznie na zbiorze walidacyjnym `2022–2023`):**
1. **Histereza (`[τ − δ, τ + δ]`):** zamrożony środek na bazowym progu $\tau$ i umiarkowany bufor $\delta \in [0.15\sigma, 0.65\sigma]$ — wejście powyżej $\tau + \delta$, wyjście poniżej $\tau - \delta$, utrzymanie pozycji wewnątrz pasma.
2. **Minimalny czas trzymania (`min_hold`):** po wejściu na rynek pozycja utrzymywana jest przez co najmniej $N \in \{3, 5, 7, 10\}$ sesji zanim model może ją zamknąć.

| Model | Parametry (Val) | Brutto: próg → histereza → `min_hold` [PLN] | Netto Belka: próg → histereza → `min_hold` [PLN] | Sharpe: próg → histereza → `min_hold` | Max DD: próg → histereza → `min_hold` | Transakcje: próg → histereza → `min_hold` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LogisticRegression** | `δ = 0.0072`, `min_hold = 7d` | 14 730 → **18 207** (+3 478) → 16 922 (+2 193) | 13 529 → **16 428** → 15 394 | 0.785 → **1.150** → 1.009 | -16.76% → **-16.00%** → -16.43% | 70 → **39** → 41 |
| **LightGBM** | `δ = 0.0063`, `min_hold = 10d` | 14 762 → **18 101** (+3 339) → 17 034 (+2 273) | 13 644 → **16 325** → 15 534 | 0.808 → **1.157** → 1.019 | -13.39% → **-13.18%** → -17.28% | 106 → 57 → **41** |
| **CatBoost** | `δ = 0.0097`, `min_hold = 3d` | 11 618 → **13 558** (+1 940) → 12 646 (+1 028) | 11 204 → **12 841** → 11 955 | 0.373 → **0.656** → 0.523 | -14.67% → **-14.25%** → -17.49% | 103 → **79** → 83 |

**Rezultaty ablacji:**
- **Obie metody poprawiły wynik wszystkich 3 modeli (3/3)** pod względem kapitału brutto, netto po podatku Belki oraz Sharpe Ratio.
- **Histereza wygrała z `min_hold` na każdym modelu** zarówno zyskiem, jak i kontrolą obsunięć: `min_hold` blokuje wyjście w trakcie gwałtownego spadku (zwiększając Max DD `LightGBM` z `-13.39%` do `-17.28%` oraz `CatBoost` z `-14.67%` do `-17.49%`), podczas gdy histereza zamyka pozycję natychmiast po wyraźnym spadku $P(\text{up}) < \tau - \delta$ (obniżając Max DD we wszystkich 3 modelach).
- Po dodaniu histerezy **`LogisticRegression` (`18 207 PLN`, `Sharpe 1.150`)** i **`LightGBM` (`18 101 PLN`, `Sharpe 1.157`)** wyraźnie pokonały regułę `SMA20 > SMA50` (`16 415 PLN`, `Sharpe 1.036`) oraz bazowe `PPO` (`13 002 PLN`, `Sharpe 0.625`).

### 5.6. Eksperyment 5 — Funkcja nagrody w PPO (`log_return` vs `drawdown_penalty`, 5 seedów)

| Wariant nagrody | Śr. brutto [PLN] | Śr. netto Belka [PLN] | Śr. Sharpe | Śr. Max DD | Śr. ekspozycja | Śr. transakcje | Najlepszy na Val (Test brutto / Sharpe / Max DD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **PPO (`log_return`)** | **13 687 ± 1 992** | **12 758** | **0.807 ± 0.307** | -15.37 ± 4.46% | 49.4% | 68.2 | seed `1024`: `13 002 PLN` / `0.625` / `-14.91%` |
| **PPO (`drawdown_penalty`)** | 12 787 ± 2 035 | 12 137 | 0.676 ± 0.313 | **-11.92 ± 3.16%** | 34.3% | **50.4** | seed `123`: **`13 361 PLN`** / **`0.728`** / **`-14.59%`** |

- Dodanie kary za pogłębianie obsunięcia (`-0.5 · ΔDD`) zmniejszyło średni `Max DD` z `-15.37%` do **`-11.92%`** (poprawa na 4 z 5 seedów), obniżyło średnią liczbę transakcji z `68.2` do **`50.4`** i dało lepszy wynik modelu wybranego na walidacji (`13 361 PLN`, `Sharpe 0.728`).

### 5.7. Top 10 cech (`LightGBM` + `CatBoost`)

`hl_range` (`8.85%`), `lower_shadow` (`7.53%`), `vix_level` (`6.03%`), `co_return` (`4.99%`), `ret_1d_lag2` (`4.32%`), `spx_ret_1d` (`3.56%`), `atr_14_norm` (`3.47%`), `ret_1d` (`3.37%`), `usdpln_ret_1d` (`3.10%`), `ret_1d_lag1` (`3.09%`).

---

## 6. Wnioski

1. **Koszty transakcyjne determinują wynik aktywnego ML:** przy `0%` prowizji `LightGBM` (`22 126 PLN`) przewyższył `Buy & Hold` (`20 173 PLN`). Doliczenie prowizji `0.19%` obniżyło wynik `LightGBM` o `7 364 PLN` przy `106` transakcjach.
2. **Histereza skutecznie naprawia nadmierny obrót we wszystkich 3 modelach nadzorowanych:** zamrożenie środka na $\tau$ i dodanie umiarkowanego bufora $\pm\delta$ zwiększyło zysk i Sharpe dla `LogisticRegression` (`+3 478 PLN`, `18 207 PLN`, `Sharpe 1.150`), `LightGBM` (`+3 339 PLN`, `18 101 PLN`, `Sharpe 1.157`) i `CatBoost` (`+1 940 PLN`, `13 558 PLN`, `Sharpe 0.656`), przewyższając metodę `min_hold` pod względem zysku, Sharpe i Max DD.
3. **Wariancja i sterowanie ryzykiem w `PPO`:** na 5 seedach rozrzut `PPO (log_return)` jest duży (`Sharpe` od `0.441` do `1.140`, `Max DD` od `-7.78%` do `-18.24%`), co potwierdza konieczność wielokrotnych uruchomień w RL. Dodanie kary za obsunięcie (`drawdown_penalty`, `-0.5 · ΔDD`) obniżyło średni `Max DD` z `-15.37%` do **`-11.92%`** (poprawa na 4/5 seedów) oraz ograniczyło średnią liczbę transakcji z `68.2` do **`50.4`**.
4. **Klasyfikacja przewyższa regresję na dziennych zwrotach:** bezpośrednia regresja log-zwrotu uzyskała ujemne $R^2$ (`-0.0045` do `-0.0155`), natomiast klasyfikacja kierunku osiągnęła dodatnie `IC` (`+0.062` do `+0.064`) i wyraźnie lepsze wyniki finansowe.
5. **Efekt podatkowy:** pasywne `Buy & Hold` płaci podatek Belki jednorazowo przy likwidacji, zachowując pełny procent składany przez cały okres `2024–2026`.

---

## 7. Przykładowe pytania na test

1. **Dlaczego prognozowano log-zwroty i kierunek zamiast surowego kursu WIG20TR?**
   - Szereg cenowy jest niestacjonarny (wzrost z ~2 500 pkt w 2013 r. do >9 400 pkt w 2026 r.). Modele drzewiaste (LightGBM, CatBoost) nie ekstrapolują poza zakres wartości ze zbioru treningowego.
2. **Dlaczego odcięto dane `WIG20TR` sprzed `2012-12-03`?**
   - Wcześniejsze `1 991` dni składało się z płaskich świec (`Open = High = Low = Close`), co zniekształcało wskaźniki zmienności świec oraz symulację egzekucji po `Open_{t+1}`.
3. **W jaki sposób wyeliminowano przeciek stref czasowych między GPW a rynkami USA/DAX?**
   - Wskaźniki makro obliczono na natywnych kalendarzach poszczególnych rynków i dołączono do GPW przez `merge_asof(..., allow_exact_matches=False)`, dopuszczając wyłącznie dni ściśle wcześniejsze (`< t`). Brak przecieku zweryfikowano testem *Future Perturbation*.
4. **Jak działa histereza progu decyzyjnego i dlaczego wypadła lepiej niż `min_hold`?**
   - Histereza wymaga przekroczenia $\tau + \delta$ do wejścia i spadku poniżej $\tau - \delta$ do wyjścia, co poprawiło wszystkie 3 modele (`LogisticRegression` `+3 478 PLN`, `LightGBM` `+3 339 PLN`, `CatBoost` `+1 940 PLN`) i obniżyło Max DD. `min_hold` również poprawił zysk, ale blokując sprzedaż w trakcie gwałtownych spadków pogorszył Max DD (`LightGBM` `-17.28%`, `CatBoost` `-17.49%`).
5. **Czym różni się podejście GBDT od `PPO` w kwestii kosztów transakcyjnych i ryzyka?**
   - GBDT optymalizuje funkcję straty predykcji kierunku bez uwzględnienia prowizji, więc wymaga zewnętrznego mechanizmu ograniczania obrotu (histerezy). `PPO` optymalizuje politykę bezpośrednio na nagrodzie wewnątrz środowiska `TradingEnv` — uwzględniając prowizję `0.19%` oraz (w wariancie `drawdown_penalty`) karę za pogłębianie obsunięcia `-0.5 · ΔDD`, co obniżyło średni `Max DD` z `-15.37%` do `-11.92%`.

---

## 8. Literatura

1. Ke, G., Meng, Q., Finley, T. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 30.
2. Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). *CatBoost: unbiased boosting with categorical features*. NeurIPS 31.
3. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
4. Liu, X.-Y., Yang, H., Chen, Q. et al. (2020). *FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance*. NeurIPS Deep RL Workshop.
5. López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

---

## 9. Artefakty wizualne

- Interaktywny dashboard offline: `results/dashboard.html`
- Wykresy PNG (300 DPI) w `results/plots/`:
  - `01_equity_curves.png` — krzywe kapitału 6 strategii + pasmo 5 seedów PPO
  - `02_drawdowns.png` — obsunięcia kapitału (Drawdown %)
  - `03_costs_and_belka.png` — wrażliwość na prowizje i podatek Belki
  - `04_execution_gap.png` — porównanie `Close_t` vs `Open_{t+1}`
  - `05_feature_importance.png` — Top 15 cech (`LightGBM` vs `CatBoost`)
  - `06_trades_overlay.png` — sygnały `KUP / SPRZEDAJ` na WIG20TR
  - `07_hysteresis_ablation.png` — ablacja histerezy i `min_hold` (kapitał + liczba transakcji)
  - `08_ppo_reward_ablation.png` — funkcja nagrody w PPO (`log_return` vs `drawdown_penalty`, 5 seedów)
