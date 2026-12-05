# Porównanie z komercyjnymi detektorami (5.12.2026)

Próbka: 8 trudnych esejów AI z `adversarial_elegant_v2` (zbiór testowy, poza treningiem) i 4 ludzkie eseje
z `essays_2021`, każdy ~480–600 słów (ludzkie skrócone do pełnych zdań). Teksty: `probka.json`, wyniki: `wyniki.json`.
Narzędzia sprawdzone ręcznie w przeglądarce, bez zakładania kont — stąd luki (limity darmowych skanów).

Wynik = % AI według narzędzia. Pogrubione = błąd przy progu 50%.

| id | autor / generator | GPTZero | QuillBot | ZeroGPT | Sapling | Kev v4 | Kev v5 |
|----|-------------------|--------:|---------:|--------:|--------:|-------:|-------:|
| A1 | grok-4.7 (eseista) | 100 | **0** | 100 | 98.9 | **1.8** | 100 |
| A2 | grok-4.7 (adversarial) | 100 | – | 100 | 99.1 | **18.8** | 100 |
| A3 | grok-4.7 (adversarial) | 100 | – | 100 | 99.2 | **1.0** | 100 |
| A4 | grok-4.5 (mocny student) | 100 | – | 100 | – | **3.5** | 100 |
| A5 | claude-opus-5.5 (adversarial) | – | **0** | 100 | 99.3 | **2.5** | 100 |
| A6 | gpt-6.2-sol (eseista) | – | **0** | 100 | 99.2 | **1.2** | 100 |
| A7 | kimi-k3 (adversarial) | – | **0** | 100 | 98.5 | **6.4** | 100 |
| A8 | claude-sonnet-5.5 (adversarial) | – | – | 100 | – | **1.0** | 100 |
| H1 | człowiek (Starbucks) | – | – | 0 | 1.5 | 1.2 | 0.5 |
| H2 | człowiek (normy społeczne) | – | – | 0 | 0.9 | 0.5 | 0.1 |
| H3 | człowiek (milion dolarów) | – | 0 | 0 | 2.8 | 0.8 | **99.8** |
| H4 | człowiek (technologia) | – | – | 0 | 2.4 | 0.9 | 0.3 |
| **trafność** | | 4/4 | 1/5 | **12/12** | **10/10** | 4/12 | 11/12 |

## Wnioski (uczciwie)

- **ZeroGPT i Sapling** poradziły sobie bezbłędnie na tej próbce, **GPTZero** 4/4 (dalej wymaga konta).
  **QuillBot** (v7.1.0) przepuścił wszystkie 4 sprawdzone eseje AI jako „100% human”.
- **Kev v5** wykrył 8/8 AI, ale dał **fałszywy alarm na H3** (prosty, osobisty esej ucznia — 99.8% AI).
  To ten sam typ błędu, który widać w ewaluacji: ~0.2% FP na 2300 ludzkich esejach przy progu 60%,
  ale tu trafił się w próbce 4 tekstów.
- Próbka jest **mała (n=12)** — to sygnał, nie benchmark. Do tego eseje AI pochodzą z tych samych
  promptów i stylu, na których v5 był douczany (inne tematy, zbiór testowy) — dla v5 to „swój” rozkład,
  dla konkurencji nie. Stara wersja v4 (bez douczania) wypadła tu najgorzej (0/8 AI).
- Wniosek: v5 jest na poziomie najlepszych darmowych narzędzi w wykrywaniu „eleganckich” esejów,
  ale nie jest od nich lepszy, a ma wyższe ryzyko fałszywych alarmów na prostych tekstach ludzkich.
  Do rzetelnego porównania potrzeba ~200+ tekstów przez API (płatne) i ludzkich esejów spoza korpusów,
  na których komercyjne detektory mogły być trenowane.
