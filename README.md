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

Model: **Kev-0.8B v5** (System One douczony na esejach, wagi w `detektor/models/kev-0.8b-essay-v5/` - poza gitem;
bez nich aplikacja bierze v4 z `kev-0.8b-essay/`). Wymaga GPU NVIDIA (NF4). Werdykt dla calego eseju = srednia p(AI)
z okien po <= 330 slow: AI od 60%, czlowiek ponizej 30%, pomiedzy NIEPEWNE (wyniki v5: `data/test_frontier/README.md`).

### Telefon z Androidem

APK (`android-client/`, ~5 MB) to klient: model liczy sie na komputerze, telefon laczy sie przez Wi-Fi.

```text
python detektor/app/server.py --lan        # wypisze adresy, np. http://192.168.1.20:8000
cd android-client && gradlew.bat assembleRelease   # -> app/build/outputs/apk/release/app-release.apk
```

W aplikacji wpisz adres serwera. Zapora Windows musi przepuszczac przychodzace TCP 8000 w sieci prywatnej.
Tekst mozna tez "Udostepnic" do Detektora z innej aplikacji. Zamknac serwer mozna tylko z komputera (Ctrl+C).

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

