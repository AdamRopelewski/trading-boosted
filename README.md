# trading-boosted

Benchmark porównujący algorytmy **uczenia nadzorowanego (`LogisticRegression`/`Ridge`, `LightGBM`, `CatBoost`)** oraz **uczenia ze wzmocnieniem (`PPO`)** w dziennej symulacji inwestowania **10 000 PLN** na indeksie **WIG20TR**.

> Projekt realizowany w ramach przedmiotu **Algorytmy Uczące Się (SGGW)**.  
> Pełne zestawienie wyników, audytu danych, wniosków i pytań na test znajduje się w [docs/PRESENTATION_NOTES.md](docs/PRESENTATION_NOTES.md).

---

## Kluczowe założenia

- **Instrument główny:** `WIG20TR` (indeks dochodowy *Total Return*, Stooq), pełne świece OHLC od `2012-12-03` do `2026-11-27` (`3 492` sesje po odcięciu `1 991` płaskich świec oraz uzupełnieniu `3` braków wolumenu z `wig20_d.csv`).
- **Kontekst makro:** `S&P 500`, `DAX`, `USD/PLN`, `VIX` (Yahoo Finance), wyrównane przez `pd.merge_asof(..., direction="backward", allow_exact_matches=False)` — wyłącznie obserwacje z dni ściśle wcześniejszych.
- **Podział chronologiczny:**
  - `Train`: `2013-09-24` → `2021-12-30` (`2 064` sesje),
  - `Validation`: `2022-01-03` → `2023-12-29` (`501` sesji — Optuna, progi $\tau$, histereza $\delta$, `min_hold`, seed PPO),
  - `Test`: `2024-01-02` → `2026-11-27` (`728` sesji — końcowa symulacja `10 000 PLN`).
- **Symulacja portfela:** `Long-Only` (`0` = gotówka, `1` = `100%` WIG20TR), egzekucja `Close_t → Open_{t+1}`, prowizja GPW `0.19%`, podatek Belki `19%`.
- **Eksperymenty (1–5):** główny benchmark 6 strategii, wrażliwość na prowizję i podatek Belki, luka nocna (`Close_t` vs `Open_{t+1}`), redukcja overtradingu (histereza vs `min_hold`), funkcja nagrody w PPO (`log_return` vs `drawdown_penalty` na 5 seedach).

---

## Struktura projektu

```text
trading-boosted/
├── data/
│   ├── raw/                  # surowe CSV (Stooq + Yahoo Finance)
│   └── processed/            # dataset.parquet + audit_stats.json
├── docs/
│   └── PRESENTATION_NOTES.md # kompletne notatki pod raport i prezentację
├── src/
│   ├── data.py               # czyszczenie WIG20TR i łączenie makro bez przecieku
│   ├── features.py           # 46 stacjonarnych cech (A–F) i podział chronologiczny
│   ├── backtest.py           # symulator 10 000 PLN, prowizje, podatek Belki, metryki
│   ├── models_supervised.py  # Baselines, LogReg/Ridge, LightGBM, CatBoost, histereza, min_hold
│   ├── env_rl.py             # środowisko Gymnasium (TradingEnv)
│   ├── models_rl.py          # trening i ewaluacja PPO (Stable-Baselines3, 3 seedy)
│   ├── experiments.py        # runner Eksperymentów 1–4
│   └── visualize.py          # 7 wykresów PNG (300 DPI) + offline dashboard.html
├── tests/
│   └── test_no_leakage.py    # testy anty-leakage, księgowości, histerezy i min_hold
└── results/
    ├── tables/               # tabele wyników (CSV)
    ├── plots/                # 7 wykresów PNG (300 DPI)
    ├── models/               # zapisane modele PPO (3 seedy)
    └── dashboard.html        # interaktywny dashboard Plotly (działa offline)
```

---

## Uruchomienie (wymaga `uv`)

```bash
# 1. Instalacja zależności
uv sync

# 2. Testy jednostkowe i anty-leakage
uv run pytest -v

# 3. Trening modeli i uruchomienie Eksperymentów 1–4
uv run python -m src.experiments

# 4. Generacja wykresów PNG i dashboard.html
uv run python -m src.visualize
```

Otwórz [results/dashboard.html](results/dashboard.html) w przeglądarce lub przejrzyj wykresy w [results/plots/](results/plots/).
