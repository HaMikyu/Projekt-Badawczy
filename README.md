# Projekt badawczy — detekcja tekstu AI

Wszystko zwiazane z detektorem siedzi w **`detektor/`**:

```
detektor/
  app/       # UI + serwer lokalny
  train/     # trening / spike Kev
  models/    # wagi lokalne (Kev)
```

Korpus esejow (osobno, bo ciezkie dane):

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
