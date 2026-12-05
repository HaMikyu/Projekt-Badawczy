# Projekt badawczy — detekcja tekstu AI

Pelny pipeline (ludzie / AI / generacja / trening): **`zadanie.md`**.

```
detektor/
  app/              # UI + serwer lokalny, build EXE
  train/s1/         # trening, ewaluacja i eksport Kev-0.8B (export_mobile.py -> Android)
  models/           # wagi lokalne (Kev v4/v5, poza gitem)
android-client/     # aplikacja Android (Kev v5 na telefonie), instrukcja: EKSPORT_MODELU.md
data/test_frontier/ # testy na esejach najnowszych modeli + porownanie z GPTZero/ZeroGPT/... (porownanie/)
scraper/            # pobieranie esejow ludzi
generator/          # import esejow AI
GPU/                # ogranicznik karty (gpu.md)
Dokumentacja/       # LaTeX
```

Lokalnie (poza gitem): `essays_2021/` (test koncowy), `dist/` (EXE, APK), `archiwum/` (stara apka DeBERTa, stare runy).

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

APK (`android-client/`, ~890 MB) liczy Kev-0.8B v5 **na telefonie**, bez sieci: ONNX, wagi 8 bit (onnxruntime-android,
CPU), tokenizer BPE i czyszczenie/okna przepisane 1:1 do Kotlina (`app/src/main/java/.../kev/`). Interfejs: Jetpack
Compose (wynik, fragmenty, historia, "Udostepnij" z innych aplikacji). Tylko arm64 (telefony) i x86_64 (emulator).

```text
python -m detektor.train.s1.export_mobile export   # ONNX fp32 -> 8 bit do android-client/app/src/main/assets
python -m detektor.train.s1.export_mobile meta     # slownik, scalenia BPE, stale galezi pytania + wektory testowe
cd android-client
gradlew.bat testReleaseUnitTest                    # Kotlin == Python (tokenizer, okna, ids) na wektorach testowych
gradlew.bat assembleRelease                        # -> app/build/outputs/apk/release/app-release.apk
```

Model (`*.onnx`, ~846 MB) jest poza gitem - przed budowaniem trzeba go wyeksportowac. Pelna instrukcja, pulapki
i porownanie kwantyzacji: **`android-client/EKSPORT_MODELU.md`**.

Stary tryb "klient serwera" (`python detektor/app/server.py --lan`) dziala dalej dla przegladarki w sieci Wi-Fi.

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

