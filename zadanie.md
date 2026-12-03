# Pipeline detektora (pull i odpal z innego kompa)

```text
git pull
pip install -r requirements.txt
```

Dane (lokalnie, **nie w gicie** — pobierasz skryptami):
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

## 2. Pobranie gotowych esejow AI

Z HuggingFace / publicznych korpusow, rozrzuca do `data/essays/ai/<model>/`:

```text
python generator/import_ai_datasets.py
```

Bez generowania przez API — tylko gotowe dane z internetu.

---

## 3. Trening Kev-0.8B

Zasady GPU (Parsec / 6 GB / ~60% duty): `GPU/gpu.md`. Ogranicznik wlacza sie sam przy treningu.

Raz (klon vendora):
```text
git clone --depth 1 https://github.com/jaredpalmer/kev.git detektor/vendor/kev
```

Przed startem: jedno zadanie GPU (`nvidia-smi`).

Trening:
```text
python -m detektor.train.s1.train
```

Wymaga GPU, `data/essays/human` i `data/essays/ai/<model>`.
Adapter: `detektor/models/kev-0.8b-essay/`.

---

## Kolejnosc

1 -> 2 -> 3

