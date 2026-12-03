# Pipeline detektora (pull i odpal z innego kompa)

```text
git pull
pip install -r requirements.txt
```

Klucz OpenRouter jest w `.env` (`OPENROUTER_API_KEY`).

Dane:
```text
data/essays/human/*.txt
data/essays/ai/<model>/*.txt
```

---

## 1. Pobranie esejow ludzkich

StudyCorgi + ASAP + PERSUADE + IvyPanda (dopisuje do istniejacych, nie kasuje):

```text
python scraper/continue_collect.py
```

Albo osobno:
```text
python scraper/import_datasets.py
python scraper/download_essays.py
```

---

## 2. Pobranie gotowych esejow AI (bez generacji)

Z HuggingFace / publicznych korpusow, rozrzuca do `data/essays/ai/<model>/`:

```text
python generator/import_ai_datasets.py
```

---

## 3. Generacja esejow AI (OpenRouter) — oszczednie

Nie generuj GPT/Claude/Llamy itd. — to juz jest w kroku 2.
OpenRouter tylko na braki: **Grok** + **Gemini Flash** (aktualne ID w `generator/helpers.py`).
Limit: `PER_MODEL = 50` na model w `generator/generate_essays.py`.
Stan wznowienia: `generator/state/`.

```text
python generator/generate_essays.py
```

---

## 4. Trening Kev-0.8B

Raz (klon vendora):
```text
git clone --depth 1 https://github.com/jaredpalmer/kev.git detektor/vendor/kev
```

Trening:
```text
python -m detektor.train.s1.train
```

Wymaga GPU, `data/essays/human` i `data/essays/ai/<model>`.
Adapter: `detektor/models/kev-0.8b-essay/`.

---

## Kolejnosc

1 -> 2 -> (opcjonalnie 3) -> 4
