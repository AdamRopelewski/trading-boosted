# Prompt wykonawczy: przebudowa prezentacji `WIG20TR_ML_vs_RL.pptx`

> **Plik w 100% samowystarczalny:** przekaż agentowi wyłącznie stary plik `.pptx` oraz ten plik `.md`. Wszystkie zweryfikowane liczby, kolory, układ 15 slajdów i pełny teleprompter znajdują się poniżej — bez żadnych zewnętrznych odniesień.

---

## 1. Zadanie i pliki

Przebuduj istniejącą 26-slajdową prezentację `trading-boosted-prezentacja.pptx` w **zwartą, wizualną 15-slajdową prezentację (14 slajdów głównych + 1 slajd Załącznik/Backup na końcu)** na zaliczenie przedmiotu **Algorytmy Uczące Się (SGGW)**.

- **Plik wejściowy (jako materiał bazowy / źródło wykresów wektorowych):** przekazany plik `trading-boosted-prezentacja.pptx`.
- **Plik docelowy (utwórz):** `WIG20TR_ML_vs_RL.pptx`.
- **Zasada absolutna dla liczb:** nie wymyślaj żadnych liczb — używaj **wyłącznie** zweryfikowanych wartości z sekcji 5 poniżej.

---

## 2. Zasady nadrzędne (`less is more` + teleprompter)

1. **Slajd ≠ dokument tekstowy:** maksymalnie 1 główna myśl na slajd. Duży wykres, czysta tabela albo prosty schemat. Zero akapitów, zero powtarzania tych samych liczb na 3 różnych slajdach.
2. **Zero AI-dopisków i disclaimerów:**
   - Usuń wszystkie szare stopki wyjaśniające pod wykresami i tabelami (*„Wyróżnienie: najlepsza wartość w kolumnie...”*, *„Close_t to wariant idealny...”*, *„Ważność = znormalizowany udział...”*).
   - Usuń asekuracyjne wtrącenia (*„to tylko eksperyment akademicki...”*) i sztuczne kontrasty.
   - Usuń puste slajdy-rozdzielniki (`01 Dane i metoda`, `02 Wyniki`, `03 Wnioski`) oraz duplikat podsumowania (`Slajd 2: Wynik w skrócie`).
3. **Speaker Notes = prawdziwy teleprompter:**
   - W polu **Notatki prelegenta (Speaker Notes)** każdego slajdu wklej dokładnie przygotowany poniżej tekst mówiony.
   - Prowadzący **nie czyta ze slajdu** — slajd pokazuje liczby/wykres, a notatki dają naturalną narrację, kontekst „dlaczego tak wyszło” i płynne przejście do kolejnego slajdu.

---

## 3. Specyfikacja designu: `r0pel-design` (wariant JASNY pod rzutnik)

Zastosuj jasny wariant systemu `r0pel-design` (celowo dobrany pod rzutnik na sali wykładowej):

### Paleta kolorów (dokładne wartości HEX)

| Rola | HEX | Zastosowanie |
| :--- | :--- | :--- |
| **Tło slajdu (Canvas)** | `#F7F7F7` | Jednolite tło każdego slajdu (bez gradientów i grafik w tle) |
| **Powierzchnia (Panel)** | `#FBFBFB` | Tło tabel lub lekkiego wyróżnienia (używać oszczędnie!) |
| **Wyróżnienie wiersza (Raised)** | `#EEF1F0` | Nagłówek tabeli / subtelny pas |
| **Wnętrze pola (Field)** | `#FFFFFF` | Komórki tabeli |
| **Tekst główny** | `#1A1B23` | Tytuły slajdów, główne liczby, nazwy strategii |
| **Tekst drugorzędny** | `#3B3D4C` | Etykiety, treść pomocnicza |
| **Tekst pomocniczy (Muted)** | `#5C5F72` | Kicker nad tytułem, opisy osi wykresów |
| **Tekst dyskretny (Dim)** | `#767B85` | Tylko numer slajdu w prawym dolnym rogu |
| **Cienka linia (Border)** | `#E2E4E8` | Linie siatki wykresów, cienkie separatory `1pt` |
| **Akcent miętowy (główny)** | `#27765B` / `#4CA684` | Aktywny wyróżnik, kluczowa liczba, `LightGBM`, histereza |
| **Miętowy wash** | `#E9F3EF` | Subtelne podświetlenie wygrywającej komórki lub pasma |
| **Pozytywne / KUP** | `#2E6332` | Zysk, poprawa, sygnał KUP |
| **Negatywne / Strata / Max DD** | `#9C2F3A` | Obsunięcie, koszt, sygnał SPRZEDAJ |

### Kolory serii na wykresach (spójne w całej prezentacji)
- `Buy & Hold`: `#3B3D4C` (linia przerywana)
- `SMA20 > SMA50`: `#767B85` (linia kropkowana)
- `LogisticRegression`: `#1F7A6D`
- `LightGBM`: `#27765B` (słupki: `#4CA684`)
- `CatBoost`: `#9D7016`
- `PPO (log_return)`: `#8F4AAD`
- `PPO (drawdown_penalty)`: `#27765B` (lub `#5B8FB9` w zestawieniu 1:1 z `PPO log_return`)

### Reguły układu i typografii
- **Format:** `16:9` (`13.333 × 7.5 in`), marginesy boczne min. `0.65 in`, dolny `0.45 in`.
- **Font:** `Inter` (fallback: `DejaVu Sans` / `Arial`).
  - Kicker (góra lewo): `10–11 pt`, regular, `#5C5F72`.
  - Tytuł slajdu (1 linia, teza): `24–26 pt`, bold, `#1A1B23`.
  - Etykiety i tabela: `11–13 pt`, liczby wyrównane do prawej.
  - Numer slajdu: `9 pt`, `#767B85`, prawy dolny róg (bez stopki tekstowej na dole — nie powtarzać `trading-boosted · WIG20TR · ML vs RL` na każdym slajdzie!).
- **Zakaz „kafelkozy”:** w starym pliku niemal każda liczba była zamknięta w osobnym zaokrąglonym prostokącie z obramowaniem. Zastąp karty otwartą kompozycją: czyste kolumny rozdzielone **światłem (whitespace)** i pojedynczą cienką linią `1pt` (`#E2E4E8`).
- **Poprawki bugów graficznych ze starego PPTX:**
  1. W legendach wykresów (stare slajdy 14 i 21) okrągłe znaczniki miały uciętą lewą krawędź — użyj prostych małych kwadratów (`8×8 px`) lub krótkich poziomych kresek bez obramowania.
  2. Na osi godzin zamknięcia (Slajd 4) etykieta `17:00 GPW` ma być **nad osią**, a `17:30 Xetra (DAX)` **pod osią**, aby się nie stykały.

---

## 4. Mapa zmian względem starego 26-slajdowego PPTX

- **Usuń całkowicie:** Slajdy `2` (*Wynik w skrócie*), `3` (*01 rozdzielnik*), `11` (*gęsta tabela hiperparametrów*), `12` (*02 rozdzielnik*), `15` (*dubel wykresów ryzyka*), `23` (*03 rozdzielnik*).
- **Połącz i zaktualizuj:** `5+6` → nowy Slajd 3; `7+9` → nowy Slajd 4 (popraw na **`7/7` testów pytest**!); `8+10` → nowy Slajd 5; `16` (stare 3 seedy) → przebuduj na nowy Slajd 8 (**5 seedów PPO + Eksperyment 5 `drawdown_penalty`**); `20+21` → nowy Slajd 12; `24+26` → nowy Slajd 14.
- **Przenieś na koniec jako Załącznik:** stary Slajd `25` → nowy Slajd 15 (*Załącznik: Pytania na test*).

---

## 5. Dokładna specyfikacja wszystkich 15 slajdów + Teleprompter

---

### SLAJD 1 — Tytuł
- **Kicker:** `Algorytmy Uczące Się · SGGW`
- **Tytuł (34–38 pt, bold, max 3 linie):** `Porównanie algorytmów uczenia nadzorowanego (GBDT) i ze wzmocnieniem (RL) w symulacji inwestycji giełdowych`
- **Podtytuł (14 pt, `#5C5F72`):** `WIG20TR · 10 000 PLN · test 2024–2026 · Long-Only`
- **Element wizualny:** pojedyncza cienka linia akcentowa (`#27765B`, szerokość `1.2 in`, grubość `2.5 pt`) nad tytułem. **Bez** listy 6 strategii na slajdzie tytułowym.
- **Speaker Notes (teleprompter):**
  > Cześć! W moim projekcie sprawdziłem, jak różne rodziny algorytmów uczących się radzą sobie w realistycznej symulacji inwestowania na polskiej giełdzie. Zamiast oceniać modele wyłącznie po dokładności na suchych tabelkach, dałem każdemu z nich dokładnie dziesięć tysięcy złotych na indeksie WIG20TR i sprawdziłem, ile zostanie w portfelu po prawie trzech latach — już po odjęciu realnych prowizji maklerskich i podatku Belki. Przejdźmy od razu do tego, jakie metody zestawiliśmy.

---

### SLAJD 2 — Problem i porównywane metody
- **Kicker:** `Zakres badania`
- **Tytuł:** `Cztery rodziny metod w jednym symulatorze portfela`
- **Układ:** 4 równe kolumny oddzielone cienkimi pionowymi liniami `1pt` (`#E2E4E8`), bez ramek wokół boksów:
  1. **Baselines** — `Buy & Hold`, `SMA20 > SMA50` *(pasywne trzymanie i prosta reguła trendu)*
  2. **Liniowe** — `LogisticRegression`, `Ridge` *(zregularyzowany punkt odniesienia)*
  3. **GBDT** — `LightGBM`, `CatBoost` *(drzewa wzmacniane gradientowo, strojenie Optuna)*
  4. **RL** — `PPO` *(Stable-Baselines3, środowisko Gymnasium, 5 seedów, 2 funkcje nagrody)*
- **Dół slajdu:** 1 cienka linia pozioma i 2 krótkie etykiety obok siebie:
  - `Ocena ML:` `ROC-AUC · Balanced Accuracy · RMSE · R² · IC`
  - `Ocena finansowa:` `Brutto/Netto PLN · Sharpe · Max DD · Win Rate`
- **Speaker Notes (teleprompter):**
  > Chciałem porównać dwa zupełnie różne podejścia do problemu. Pierwsze to klasyczne uczenie nadzorowane — model liniowy oraz dwa popularne algorytmy gradient boostingu, czyli LightGBM i CatBoost. One odpowiadają codziennie na proste pytanie: czy jutro rynek urośnie? Drugie podejście to uczenie ze wzmocnieniem, konkretnie algorytm PPO uruchamiany na pięciu niezależnych seedach. On w ogóle nie przewiduje jutrzejszej ceny — dostaje portfel i uczy się bezpośrednio decyzji kup albo sprzedaj, mając prowizję oraz ryzyko obsunięcia wpisane prosto w funkcję nagrody. Wszystko to zestawiamy z pasywnym Buy & Hold oraz prostym przecięciem średnich SMA20 i SMA50. Zobaczmy najpierw, na jakich danych pracowaliśmy.

---

### SLAJD 3 — Dane i czyszczenie
- **Kicker:** `Dane i preprocessing`
- **Tytuł:** `Audyt WIG20TR: z 5 483 surowych sesji zostało 3 293`
- **Układ (góra — poziomy lejek 4 kroków z dużymi liczbami, bez ciężkich ramek):**
  - `5 483` → surowe sesje WIG20TR (`2004–2026`, Stooq)
  - `−1 991` → płaskie świece sprzed `2012-12-03` (`O = H = L = C`)
  - `+3` → brakujące wolumeny uzupełnione z `WIG20` (`2019–2020`)
  - `−199` → rozgrzewka dla `SMA200`
  - **Wynik wyróżniony na miętowo (`#E9F3EF` tło, `#27765B` tekst):** `3 293 czyste sesje · 2013-09-24 → 2026-11-27 · 0 braków`
- **Dół slajdu (1 czysta linia pozioma + 4 krótkie kolumny kontekstu makro z Yahoo Finance):**
  - `S&P 500 (^GSPC)` · `DAX (^GDAXI)` · `USD/PLN (PLN=X)` · `VIX (^VIX)`
- **Speaker Notes (teleprompter):**
  > Głównym instrumentem jest WIG20TR ze Stooq, czyli indeks dochodowy. Wybrałem wersję Total Return zamiast zwykłego WIG20, bo uwzględnia reinwestowane dywidendy — dzięki temu nie ma w danych sztucznych spadków w sezonie dywidendowym. Już na etapie audytu surowego pliku wyszła bardzo ważna rzecz: przed trzecim grudnia dwa tysiące dwunastego roku prawie dwa tysiące świec było całkowicie płaskich, bo GPW policzyło historię wstecz tylko z cen zamknięcia. Musieliśmy ten okres odciąć, żeby nie zepsuć wskaźników zmienności ani cen otwarcia. Do tego uzupełniliśmy trzy brakujące wolumeny z bliźniaczego pliku WIG20 i odrzuciliśmy sto dziewięćdziesiąt dziewięć dni na rozgrzewkę dwustudniowej średniej. Oprócz samego WIG20TR dołączyliśmy cztery rynki makro z Yahoo Finance: S&P 500, DAX, kurs dolara i indeks strachu VIX. A jak połączyliśmy te rynki bez podglądania przyszłości? O tym na kolejnym slajdzie.

---

### SLAJD 4 — Brak przecieku danych i podział czasowy
- **Kicker:** `Metodologia · No Data Leakage`
- **Tytuł:** `Strefy czasowe, podział chronologiczny i 7 testów`
- **Układ (2 poziome pasy oddzielone cienką linią):**
  - **Góra (Strefy czasowe CET):** czysta oś od `16:00` do `23:00`:
    - NAD osią przy `17:00`: `17:00 GPW (WIG20TR)` (kropka `#27765B`)
    - POD osią przy `17:30`: `17:30 Xetra (DAX)` (kropka `#5C5F72`)
    - NAD osią przy `22:00`: `22:00 USA (S&P 500, VIX)` (kropka `#9D7016`)
    - Obok osi krótka reguła w monospace: `merge_asof(..., allow_exact_matches=False)` → wyłącznie makro z dni `< t`.
  - **Dół (Podział chronologiczny — proporcjonalny pasek + 3 podpisy pod spodem):**
    - `Train (2 064 sesje · 2013–2021)` — trening modeli, skalera i PPO
    - `Validation (501 sesji · 2022–2023)` — Optuna, progi τ/δ, wybór seeda PPO
    - `Test (728 sesji · 2024–2026)` — końcowa symulacja 10 000 PLN
  - **Prawy dolny akcent (mały czysty badge `#E9F3EF` / `#27765B`):** `7/7 testów pytest (Future Perturbation · Makro · Belka · Luka · Histereza · min_hold · PPO DD)`
- **Speaker Notes (teleprompter):**
  > W danych giełdowych najłatwiej nieświadomie zepsuć eksperyment przeciekiem z przyszłości. Zwróćcie uwagę na godziny zamknięcia: Warszawa kończy sesję o siedemnastej, Frankfurt pół godziny później, a giełda w Stanach dopiero o dwudziestej drugiej. Gdybyśmy połączyli je po tej samej dacie, model na GPW znałby przyszłe zamknięcie w USA. Dlatego wskaźniki makro liczymy osobno na ich własnych kalendarzach, a potem łączymy przez merge_asof z flagą wyłącznie dni ściśle wcześniejszych. Zamiast wierzyć na słowo, napisałem siedem automatycznych testów w pytest — w tym test zaburzenia przyszłości, który psuje wszystkie ceny po dacie odcięcia i sprawdza co do bita, czy wcześniejsze cechy pozostały identyczne. Podział czasowy jest w pełni chronologiczny: dziewięć lat na trening, dwa lata na walidację i dobór wszystkich parametrów, oraz prawie trzy lata całkowicie niewidzianego testu z lat dwa tysiące dwadzieścia cztery – dwa tysiące dwadzieścia sześć. Zobaczmy jeszcze cechy i zasady samej symulacji.

---

### SLAJD 5 — Cechy i zasady symulacji
- **Kicker:** `Cechy i symulator`
- **Tytuł:** `46 stacjonarnych cech i realistyczna egzekucja Open_{t+1}`
- **Układ (2 sekcje góra / dół):**
  - **Góra (6 krótkich etykiet w 2 rzędach po 3, bez ramek, tylko literka A–F w `#27765B` + nazwa + 2 przykłady):**
    - `A` **Log-zwroty** (`1d..20d`, lagi) · `B` **Trend i momentum** (`SMA/EMA`, `RSI`, `MACD`, `BB`) · `C` **Świeca i zmienność** (`ATR`, `hl_range`, cienie)
    - `D` **Wolumen** (`vol_rel`, `OBV − SMA20`) · `E` **Kalendarz** (`sin/cos`) · `F` **Makro** (`SPX`, `DAX`, `USD/PLN`, `VIX`)
  - **Dół (schemat egzekucji po lewej + 4 liczby po prawej):**
    - Lewa: `[Dzień t · Close_t: decyzja]` ── `luka nocna` ──▶ `[Dzień t+1 · Open_{t+1}: transakcja]`
    - Prawa (4 zwięzłe liczby w rzędzie): `10 000 PLN` (start) · `0 / 1` (Long-Only) · `0.19%` (prowizja GPW) · `19%` (Belka rocznie)
- **Speaker Notes (teleprompter):**
  > Wszystkie czterdzieści sześć cech ma postać stacjonarną — nie podajemy surowej ceny indeksu, bo WIG20TR urósł w badanym okresie z dwóch i pół tysiąca do ponad dziewięciu tysięcy punktów, a modele drzewiaste nie potrafią ekstrapolować poza zakres widziany w treningu. Z tego samego powodu zamiast surowego OBV bierzemy jego odchylenie od średniej. Drugi kluczowy detal to moment realizacji zlecenia. Aby policzyć wskaźniki z dnia t, sesja musi się najpierw zamknąć — więc w rzeczywistości nie kupimy już po cenie zamknięcia, tylko dopiero następnego ranka na otwarciu, mierząc się z luką nocną. Każda strategia startuje z dziesięcioma tysiącami złotych w trybie Long-Only, płaci typową prowizję GPW zero przecinek dziewiętnaście procent w każdą stronę oraz podatek Belki dziewiętnaście procent od zrealizowanych zysków na koniec roku. Przejdźmy do wyników na okresie testowym.

---

### SLAJD 6 — Eksperyment 1: Krzywe kapitału
- **Kicker:** `Eksperyment 1 · krzywe kapitału`
- **Tytuł:** `Buy & Hold podwoił kapitał, aktywne ML wyhamowały prowizje`
- **Układ:** **Jeden duży, czysty wykres krzywych kapitału na ~85% szerokości slajdu** (`2024-01 → 2026-11`, start `10 000 PLN`, `Open_{t+1}`, `0.19%` prowizji), z pasmem rozrzutu 5 seedów PPO w tle (`11 576 – 16 971 PLN`) i końcowymi kwotami bezpośrednio przy prawej krawędzi linii (lub czystą poziomą legendą u góry z prostokątnymi znacznikami):
  - `Buy & Hold: 20 134 PLN`
  - `SMA20 > SMA50: 16 415 PLN`
  - `LightGBM: 14 762 PLN`
  - `LogisticRegression: 14 730 PLN`
  - `PPO (seed 1024): 13 002 PLN`
  - `CatBoost: 11 618 PLN`
- **Usunąć** osobną prawą ramkę powtarzającą tabelę!
- **Speaker Notes (teleprompter):**
  > Tak wygląda walka sześciu strategii na nieznanych latach dwa tysiące dwadzieścia cztery – dwa tysiące dwadzieścia sześć. Od razu widać tło rynkowe: to była bardzo silna hossa, w której indeks ponad dwukrotnie zwiększył wartość, więc pasywne Buy & Hold dobiło do dwudziestu tysięcy stu trzydziestu czterech złotych. Reguła przecięcia średnich SMA20 i SMA50 skończyła na drugim miejscu. Modele LightGBM i LogisticRegression szły niemal łeb w łeb w okolicach czternastu tysięcy siedmiuset złotych, PPO wybrane na walidacji dobiło do trzynastu tysięcy, a CatBoost wyraźnie odstawał. Zwróćcie też uwagę na jasnofioletowe pasmo w tle — to rozrzut pięciu niezależnych uruchomień PPO. Zobaczmy dokładne liczby i ryzyko w tabeli.

---

### SLAJD 7 — Eksperyment 1: Tabela wyników
- **Kicker:** `Eksperyment 1 · metryki finansowe`
- **Tytuł:** `Buy & Hold wygrywa zyskiem, SMA i LightGBM mają najniższy Max DD`
- **Układ:** Jedna czysta, oddychająca tabela (7 kluczowych kolumn + nazwa strategii):
  - Kolumny: `Strategia` | `Brutto [PLN]` | `Netto Belka` | `Sharpe` | `Max DD` | `Transakcje` | `Ekspozycja` | `Win Rate`
  - Wiersze (dokładne zweryfikowane liczby):
    - `Buy & Hold` | **20 134** | **18 178** | **1.276** | `-15.58%` | `1 kupno` | `100.0%` | `—`
    - `SMA20 > SMA50` | `16 415` | `14 985` | `1.036` | **`-13.18%`** | `9` | `74.7%` | **`66.7%`**
    - `LogisticRegression` | `14 730` | `13 529` | `0.785` | `-16.76%` | `70` | `86.0%` | `65.7%`
    - `LightGBM` | `14 762` | `13 644` | `0.808` | `-13.39%` | `106` | `77.8%` | `60.4%`
    - `CatBoost` | `11 618` | `11 204` | `0.373` | `-14.67%` | `103` | `77.3%` | `57.3%`
    - `PPO (seed 1024)` | `13 002` | `12 296` | `0.625` | `-14.91%` | `79` | `61.0%` | `62.0%`
  - Podświetlenie miętowym tłem `#E9F3EF` i boldem `#27765B` wyłącznie dla najlepszej wartości w kolumnie. **Zero** długiej stopki pod tabelą!
- **Speaker Notes (teleprompter):**
  > W tabeli od razu rzuca się w oczy kluczowa zagadka tego projektu. Spójrzcie na kolumnę Transakcje: średnie kroczące SMA zrobiły zaledwie dziewięć pełnych cykli kupno–sprzedaż w prawie trzy lata. Tymczasem wszystkie modele uczące się handlowały niemal dziesięciokrotnie częściej: od siedemdziesięciu transakcji dla regresji logistycznej, przez siedemdziesiąt dziewięć dla PPO, aż po sto sześć dla LightGBM. Każda taka transakcja kosztuje prowizję w obie strony. Za chwilę sprawdzimy, co się dzieje, gdy wyłączymy prowizje i jak naprawić ten nadmierny obrót — ale wcześniej zajrzyjmy głębiej w zachowanie PPO na pięciu seedach i w Eksperyment piąty z funkcją nagrody.

---

### SLAJD 8 — Eksperyment 5: PPO — 5 seedów i funkcja nagrody
- **Kicker:** `Eksperyment 5 · PPO (5 seedów · funkcja nagrody)`
- **Tytuł:** `Kara za obsunięcie (−0.5·ΔDD) obniżyła średni Max DD z −15.4% do −11.9%`
- **Układ:**
  - **Lewa strona (60%):** zgrupowany wykres słupkowy `Max DD [%]` (wartość bezwzględna lub ujemna w dół) dla 5 seedów (`42`, `123`, `777`, `1024`, `2025`), porównujący 2 warianty nagrody:
    - `PPO (log_return)` (`#8F4AAD`): `42: -17.72%`, `123: -18.24%`, `777: -7.78%`, `1024*: -14.91%`, `2025: -18.20%`
    - `PPO (drawdown_penalty)` (`#27765B`): `42: -14.71%`, `123*: -14.59%`, `777: -9.26%`, `1024: -13.18%`, `2025: -7.88%`
  - **Prawa strona (36%):** 4 zwięzłe metryki porównawcze (bez ramek, oddzielone cienkimi liniami poziomymi):
    - `Śr. Max DD (5 seedów):` **`−15.37%` → `−11.92%`** *(poprawa na 4/5 seedów)*
    - `Śr. transakcje:` **`68.2` → `50.4`** *(mniejszy obrót)*
    - `Śr. brutto / Sharpe:` `13 687 PLN (0.807)` vs `12 787 PLN (0.676)`
    - `Najlepszy na Val (Test):` `seed 123 (DD)`: **`13 361 PLN · Sharpe 0.728`** vs `seed 1024 (log)`: `13 002 PLN · 0.625`
- **Speaker Notes (teleprompter):**
  > W uczeniu ze wzmocnieniem pojedynczy trening potrafi być kwestią losowego seeda, dlatego uruchomiłem PPO aż na pięciu niezależnych seedach — i do tego porównałem dwie funkcje nagrody. W wariancie bazowym agent dostaje sam log-zwrot portfela i widać ogromny rozrzut: od minus siedmiu przecinek ośmiu procent obsunięcia na seedzie siedemset siedemdziesiąt siedem aż po ponad osiemnaście procent na innych. W Eksperymencie piątym dopisałem do nagrody karę za pogłębianie obsunięcia, czyli minus pół razy przyrost drawdownu. Efekt jest wyraźny: średnie obsunięcie spadło na czterech z pięciu seedów z minus piętnastu przecinek cztery do minus jedenastu przecinek dziewięć procent, liczba transakcji spadła z sześćdziesięciu ośmiu do pięćdziesięciu, a model wybrany uczciwie na walidacji okazał się na teście zarówno bardziej zyskowny, jak i stabilniejszy od bazowego PPO.

---

### SLAJD 9 — Klasyfikacja vs Regresja
- **Kicker:** `Definicja celu (Supervised ML)`
- **Tytuł:** `Klasyfikacja kierunku przewyższa regresję zwrotów`
- **Układ:**
  - **Lewa strona (58%):** zgrupowany wykres słupkowy kapitału brutto dla 3 par (`LogReg 14 730` vs `Ridge 10 536`; `LightGBM 14 762` vs `6 262`; `CatBoost 11 618` vs `11 468`).
  - **Prawa strona (38%):** 3 zwięzłe fakty (duże liczby, zero powielonej tabeli):
    - **Regresja `R²`:** od `−0.0155` do `−0.0045` *(ujemne we wszystkich 3 modelach)*
    - **Klasyfikacja `IC`:** `+0.0624` (`LogReg`) i `+0.0637` (`LightGBM`)
    - **Klasyfikacja `AUC`:** `0.532` (`LogReg`), `0.519` (`LightGBM`), `0.504` (`CatBoost`)
- **Speaker Notes (teleprompter):**
  > Sprawdziłem też, jak lepiej sformułować zadanie dla modeli nadzorowanych: czy przewidywać dokładną wartość jutrzejszego zwrotu, czyli regresję, czy sam kierunek góra–dół, czyli klasyfikację. Wynik jest jednoznaczny. Na dziennych danych giełdowych szum jest tak duży, że każda z trzech regresji ma ujemne R kwadrat — a regresyjny LightGBM wręcz stracił prawie cztery tysiące złotych. Tymczasem klasyfikacja kierunku daje dodatnią korelację rangową IC powyżej sześciu setnych dla regresji logistycznej oraz LightGBM i wyższy kapitał końcowy w każdej z trzech par.

---

### SLAJD 10 — Eksperyment 2: Prowizje i podatek Belki
- **Kicker:** `Eksperyment 2 · koszty transakcyjne`
- **Tytuł:** `Bez prowizji LightGBM bije rynek — 0.19% zabiera mu 7 364 PLN`
- **Układ:**
  - **Główny element (góra, 75% wysokości):** czysty zgrupowany wykres słupkowy dla 6 strategii przy `0%`, `0.10%`, `0.19%` (brutto) i `0.19% + Belka` (netto):
    - `Buy & Hold`: `20 173 / 20 152 / 20 134 / 18 178`
    - `SMA20 > SMA50`: `16 986 / 16 683 / 16 415 / 14 985`
    - `LogisticRegression`: `19 255 / 16 723 / 14 730 / 13 529`
    - `LightGBM`: **`22 126`** `/ 17 881 / 14 762 / 13 644`
    - `CatBoost`: `17 216 / 13 997 / 11 618 / 11 204`
    - `PPO (seed 1024)`: `17 587 / 15 002 / 13 002 / 12 296`
  - **Dół (1 cienki pasek z 2 kontrastowymi liczbami — bez 3 ramek!):**
    - `LightGBM:` **`22 126 PLN`** (`0%`) → **`14 762 PLN`** (`0.19%`) · **`−7 364 PLN`** (`106` transakcji)
    - `Buy & Hold:` **`20 173 PLN`** (`0%`) → **`20 134 PLN`** (`0.19%`) · **`−38 PLN`** (`1` kupno)
- **Speaker Notes (teleprompter):**
  > To jest prawdopodobnie najważniejszy wykres całej prezentacji. Kiedy wyłączymy prowizje, LightGBM kończy z wynikiem dwadzieścia dwa tysiące sto dwadzieścia sześć złotych — czyli realnie pokonuje Buy & Hold i osiąga Sharpe jeden pięćdziesiąt sześć. To dowodzi, że model faktycznie znalazł w danych użyteczny sygnał. Dlaczego więc w Eksperymencie pierwszym był dopiero trzeci? Bo przy stu sześciu transakcjach prowizja zero dziewiętnaście procent i utrata procentu składanego zjadają mu aż siedem tysięcy trzysta sześćdziesiąt cztery złote. Dla porównania Buy & Hold płaci prowizję raz — trzydzieści osiem złotych różnicy — i dodatkowo odracza podatek Belki do samego końca. Ta obserwacja dała nam od razu pomysł na Eksperyment czwarty, ale wcześniej spójrzmy krótko na wpływ luki nocnej.

---

### SLAJD 11 — Eksperyment 3: Luka nocna (`Close_t` vs `Open_{t+1}`)
- **Kicker:** `Eksperyment 3 · realizm egzekucji`
- **Tytuł:** `Luka nocna działa asymetrycznie na różne strategie`
- **Układ:** Jeden czysty poziomy wykres rozbieżny (diverging bar chart) różnicy `Open_{t+1} − Close_t` w PLN:
  - Na plus (otwarcie korzystniejsze, `#2E6332`): `LogisticRegression (+992 PLN · 0.657→0.785)`, `SMA20 > SMA50 (+497 PLN · 0.977→1.036)`, `PPO (+14 PLN · 0.615→0.625)`
  - Na minus (luka zabrała zysk, `#9C2F3A`): `LightGBM (−888 PLN · 0.910→0.808)`, `CatBoost (−333 PLN · 0.427→0.373)`, `Buy & Hold (−10 PLN · 1.277→1.276)`
  - **Usunąć** osobną pełną tabelę Sharpe z prawej strony i dolny disclaimer!
- **Speaker Notes (teleprompter):**
  > Sprawdziliśmy również, ile kosztuje nas realizm, czyli przesunięcie transakcji z zamknięcia dnia na otwarcie następnego ranka. Wynik okazał się ciekawszy niż intuicyjne założenie, że opóźnienie zawsze szkodzi. Drzewa LightGBM i CatBoost faktycznie straciły — LightGBM prawie dziewięćset złotych — bo ich krótkoterminowy sygnał częściowo realizował się już na porannym otwarciu. Natomiast regresja logistyczna i średnie kroczące zyskały na porannych cenach kilkaset złotych, a dla PPO efekt był niemal neutralny. Wniosek praktyczny: przy ocenie strategii dziennych założenie egzekucji po zamknięciu potrafi istotnie przekłamać kolejność modeli.

---

### SLAJD 12 — Eksperyment 4: Histereza vs `min_hold` (KULMINACJA!)
- **Kicker:** `Eksperyment 4 · redukcja nadmiernego obrotu`
- **Tytuł:** `Histereza podniosła zysk i Sharpe wszystkich 3 modeli ML`
- **Układ:**
  - **Góra (kompaktowy pasek-schemat, wys. ~1.1 in):** prosty rysunek 3 poziomów: `P(up) > τ + δ → KUP` | `[τ − δ, τ + δ] → TRZYMAJ` | `P(up) < τ − δ → SPRZEDAJ` + z boku krótka etykieta: `vs min_hold (3 / 7 / 10 dni)`.
  - **Dół (2 wykresy słupkowe obok siebie — 3 warianty: `Próg τ`, `Histereza`, `min_hold`):**
    - Lewy: **Kapitał brutto [PLN]** (`LogReg: 14 730 → 18 207 / 16 922`; `LightGBM: 14 762 → 18 101 / 17 034`; `CatBoost: 11 618 → 13 558 / 12 646`)
    - Prawy: **Liczba pełnych transakcji** (`LogReg: 70 → 39 / 41`; `LightGBM: 106 → 57 / 41`; `CatBoost: 103 → 79 / 83`)
  - **Zero** długiego akapitu o Max DD na dole slajdu (to mówimy w teleprompterze!).
- **Speaker Notes (teleprompter):**
  > Skoro w Eksperymencie drugim zobaczyliśmy, że modele nadzorowane tracą przewagę przez ciągłe przełączanie pozycji wokół pojedynczego progu, postanowiłem to naprawić i porównać dwa rozwiązania — oba strojone wyłącznie na walidacji. Pierwsze to histereza, czyli pasmo nieczułości wokół bazowego progu tau: kupujemy dopiero wyraźnie powyżej progu, sprzedajemy wyraźnie poniżej, a w środku nic nie robimy. Drugie to sztywny minimalny czas trzymania pozycji od trzech do dziesięciu dni. Efekt widać na słupkach: obie metody poprawiły wynik każdego z trzech modeli, ale histereza wygrała na całej linii. Regresja logistyczna zyskała prawie trzy i pół tysiąca złotych, dobijając do osiemnastu tysięcy dwustu siedmiu złotych, a LightGBM skoczył do osiemnastu tysięcy stu jeden złotych i uzyskał najwyższy wskaźnik Sharpe ze wszystkich strategii aktywnych — jeden przecinek sto pięćdziesiąt siedem — wyraźnie wyprzedzając regułę SMA oraz bazowe PPO. Dlaczego histereza pobiła sztywny czas trzymania? Bo min_hold blokuje sprzedaż w trakcie gwałtownego spadku i pogorszył obsunięcie LightGBM do ponad siedemnastu procent, podczas gdy histereza pozwala natychmiast uciec do gotówki, obniżając ryzyko we wszystkich trzech modelach.

---

### SLAJD 13 — Ważność cech (`Feature Importance`)
- **Kicker:** `Interpretowalność GBDT`
- **Tytuł:** `Najsilniejsze cechy: struktura świecy i indeks strachu VIX`
- **Układ:** **Jeden czysty poziomy wykres słupkowy Top 10 cech** (średnia ważność z `LightGBM` i `CatBoost`), zajmujący ~80% szerokości slajdu:
  - Top 3 wyróżnione miętą `#27765B`: `hl_range (8.85%)`, `lower_shadow (7.53%)`, `vix_level (6.03%)`
  - Pozostałe 7 w neutralnym `#767B85`: `co_return (4.99%)`, `ret_1d_lag2 (4.32%)`, `spx_ret_1d (3.56%)`, `atr_14_norm (3.47%)`, `ret_1d (3.37%)`, `usdpln_ret_1d (3.10%)`, `ret_1d_lag1 (3.09%)`.
  - **Usunąć** całą prawą kolumnę tekstowych dopisków ze starego slajdu 22!
- **Speaker Notes (teleprompter):**
  > Na koniec wyników spójrzmy do wnętrza modeli drzewiastych, żeby zobaczyć, z czego właściwie korzystały. W pierwszej trójce najważniejszych cech nie ma klasycznych średnich kroczących — dominują miary zmienności i budowy świecy, czyli dzienna rozpiętość kursu i dolny cień, a zaraz za nimi amerykański indeks strachu VIX z poprzedniego dnia. Co ciekawe, aż trzy z dziesięciu najważniejszych cech to kontekst zewnętrzny: VIX, S&P 500 i kurs dolara. To potwierdza, że dla polskiego rynku kluczowy jest nie tylko lokalny trend, ale też globalny apetyt na ryzyko.

---

### SLAJD 14 — Wnioski i literatura
- **Kicker:** `Podsumowanie`
- **Tytuł:** `Cztery główne wnioski`
- **Układ (góra: 4 zwięzłe punkty po 1 linijce z numerem `01–04` w `#27765B`, bez ramek):**
  - `01` **Koszty decydują o opłacalności ML:** bez prowizji `LightGBM` (`22 126 PLN`) pokonał `Buy & Hold`; przy `0.19%` stracił `7 364 PLN` na nadmiernym obrocie.
  - `02` **Histereza naprawia overtrading (3/3 modeli):** `LogReg 18 207 PLN` i `LightGBM 18 101 PLN` (`Sharpe 1.157`), przewyższając `min_hold` w zysku i ryzyku.
  - `03` **PPO wymaga wielu seedów, ale nagroda steruje ryzykiem:** kara `−0.5·ΔDD` ścięła średni `Max DD` z `−15.4%` do `−11.9%` (4/5 seedów) i obrót do `50.4` cykli.
  - `04` **Klasyfikacja > regresja na danych dziennych:** regresja daje `R² < 0`, a klasyfikacja kierunku zachowuje dodatnie `IC` (`+0.06`).
- **Dół (oddzielony cienką linią `1pt`, czcionka `8.5–9 pt`, `#5C5F72`):**
  - **Literatura:** Ke et al. (2017) *LightGBM*, NeurIPS · Prokhorenkova et al. (2018) *CatBoost*, NeurIPS · Schulman et al. (2017) *PPO*, arXiv · Liu et al. (2020) *FinRL*, NeurIPS Workshop · López de Prado (2018) *Advances in Financial ML*, Wiley.
  - **Kod i dashboard:** `github.com/AdamRopelewski/trading-boosted`
- **Speaker Notes (teleprompter):**
  > Podsumowując cały projekt w czterech zdaniach. Po pierwsze: w aktywnym uczeniu maszynowym na giełdzie nie wystarczy sam sygnał — LightGBM bez prowizji pobił rynek, ale realne koszty szybko weryfikują zbyt częste transakcje. Po drugie: prosta histereza progu skutecznie rozwiązała ten problem we wszystkich trzech modelach nadzorowanych i okazała się bezpieczniejsza niż sztywny czas trzymania pozycji. Po trzecie: algorytm RL, czyli PPO, ma dużą wariancję między seedami, ale pozwala bezpośrednio kształtować funkcję nagrody — kara za obsunięcie ograniczyła średni drawdown na czterech z pięciu seedów. I po czwarte: przy dziennym szumie giełdowym znacznie lepiej sprawdza się klasyfikacja kierunku niż bezpośrednia regresja zwrotów. Dziękuję za uwagę — chętnie odpowiem na pytania, a w razie czego mam też przygotowany interaktywny dashboard z podglądem pojedynczych transakcji.

---

### SLAJD 15 (ZAŁĄCZNIK / BACKUP) — Pytania na test
- **Kicker:** `Załącznik · pytania na test`
- **Tytuł:** `Pięć kluczowych pytań z projektu`
- **Układ:** Zwięzła lista `Q1–Q5` (krótkie pytanie bold + max 1 linijka odpowiedzi, czyste poziome separatory `1pt` zamiast 5 kart):
  - `Q1` **Dlaczego log-zwroty zamiast surowej ceny?** Kurs jest niestacjonarny (`2 500 → 9 400 pkt`), a drzewa nie ekstrapolują poza zakres treningu.
  - `Q2` **Dlaczego odcięto dane sprzed `2012-12-03`?** `1 991` płaskich świec (`O=H=L=C`) psuło cechy zmienności i egzekucję `Open_{t+1}`.
  - `Q3` **Jak usunięto przeciek stref czasowych?** `merge_asof(..., allow_exact_matches=False)` (`< t`), zweryfikowane testem *Future Perturbation*.
  - `Q4` **Dlaczego histereza > `min_hold`?** Obie tną obrót, ale `min_hold` blokuje sprzedaż w krachu (`Max DD −17.3%`), a histereza wychodzi poniżej `τ − δ`.
  - `Q5` **Różnica GBDT vs PPO w kosztach i ryzyku?** GBDT uczy się bez prowizji (wymaga histerezy); PPO ma prowizję `0.19%` i karę `−0.5·ΔDD` w nagrodzie środowiska.
- **Speaker Notes (teleprompter):**
  > Slajd zapasowy — nie pokazywać w głównym wystąpieniu, przejść tu tylko w razie pytań z sali lub na prośbę prowadzącego o propozycję pytania testowego.

---

## 6. Checklista przed oddaniem gotowego `.pptx`

- [ ] Plik zapisany jako `WIG20TR_ML_vs_RL.pptx`.
- [ ] Dokładnie **15 slajdów** (14 głównych + 1 Załącznik), **zero** pustych rozdzielników i **zero** powtarzających się slajdów z wynikami.
- [ ] Jasny motyw `r0pel-design` (`#F7F7F7`, `#1A1B23`, akcent `#27765B` / `#4CA684`), brak zbędnych zaokrąglonych kart wokół każdego elementu.
- [ ] Na Slajdzie 4 widnieje **`7/7 testów pytest`** i etykiety `17:00 GPW` / `17:30 Xetra` nie nachodzą na siebie.
- [ ] Slajd 8 pokazuje **5 seedów PPO** oraz porównanie `log_return` vs `drawdown_penalty` (`−15.37% → −11.92%`).
- [ ] W legendach wykresów brak uciętych kropek (użyte czyste kwadraty/kreski).
- [ ] Każdy z 15 slajdów ma wklejony pełny teleprompter w **Speaker Notes**.
- [ ] Wyeksportuj gotowy plik do podglądu (PDF/PNG) i wizualnie sprawdź, czy żaden tekst nie wychodzi poza ramki i nie zachodzi na wykresy.
