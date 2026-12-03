# Projekt badawczy — detekcja tekstu AI

Pelny pipeline (ludzie / AI / generacja / trening): **`zadanie.md`**.

Wszystko zwiazane z detektorem siedzi w **`detektor/`**:

```
detektor/
  app/       # UI + serwer lokalny
  train/     # trening / spike Kev
  models/    # wagi lokalne (Kev)
```

Korpus esejow (**poza gitem**, sciagany skryptami — patrz `zadanie.md`):

```
data/essays/
  human/                 # ludzie: jeden esej = jeden .txt
  ai/{model_slug}/       # AI: folder na model, jeden esej = jeden .txt
  samples_review/        # po 1 przykladzie z kazdego zrodla do recznego checku
```

## Uruchomienie aplikacji

```text
python detektor/app/server.py
```

albo okno WebView2:

```text
python detektor/app/desktop.py
```

Build EXE (ląduje w `detektor/app/DetektorAI/`):

```text
powershell -ExecutionPolicy Bypass -File detektor\app\build_exe.ps1
```

Docelowy model: lokalny **Kev-0.8B** (System One). Stary DistilBERT / DeBERTa / statystyka usuniete.

## Scraper ludzi

```text
python scraper/download_essays.py
python scraper/import_datasets.py
```

## Trening Kev-0.8B (Lightning)

Wymaga `data/essays/human/*.txt` oraz `data/essays/ai/<model>/*.txt`, GPU i paczki z `requirements.txt`.
Kev klonujemy do `detektor/vendor/kev` (raz).

Zasady uzycia karty (Parsec, limit 6 GB, ~60% duty): **`GPU/gpu.md`**. Pakiet `GPU` wlacza ogranicznik przy imporcie / treningu.

```text
git clone --depth 1 https://github.com/jaredpalmer/kev.git detektor/vendor/kev
python -m detektor.train.s1.train
```

Adapter trafia do `detektor/models/kev-0.8b-essay/`.

