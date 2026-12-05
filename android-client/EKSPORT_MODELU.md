# Eksport Kev-0.8B do aplikacji na Androida — instrukcja

Aplikacja (`android-client/`) liczy model **na telefonie** (onnxruntime-android, CPU, bez sieci).
Do APK trafiają 4 pliki w `app/src/main/assets/`:

| plik | skąd | rozmiar |
|------|------|---------|
| `kev_v5.onnx` | `export_mobile export` | ~846 MB (poza gitem, `*.onnx`) |
| `vocab.txt`, `merges.txt` | `export_mobile meta` | ~3,5 MB każdy |
| `kev_meta.json` | `export_mobile meta` | prefiks/gałąź pytania, progi, tokeny dodane |
| `przyklad.txt` | ręcznie (esej AI z `data/test_frontier/porownanie/probka.json`, A5) | przycisk „Przykład” |

Wszystkie polecenia uruchamia się z katalogu głównego projektu, w `.venv` (tam jest torch, peft, bitsandbytes,
onnx, onnxruntime, onnx-ir).

## 1. Eksport modelu (ok. 3 min, krótko GPU, potem CPU)

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe -m detektor.train.s1.export_mobile check    # opcjonalnie: CPU-fp32 vs GPU-NF4 (mają być równe do ~1e-4)
.venv\Scripts\python.exe -m detektor.train.s1.export_mobile export   # ONNX fp32 -> 8 bit (MatMulNBits) do assets + golden.json
.venv\Scripts\python.exe -m detektor.train.s1.export_mobile meta     # słownik, scalenia, kev_meta.json + wektory testowe
.venv\Scripts\python.exe -m detektor.train.s1.export_mobile bench    # opcjonalnie: szybkość i zgodność z fp32 na CPU
.venv\Scripts\python.exe -m detektor.train.s1.export_mobile evalint8 # opcjonalnie, ~1 h CPU: pełne zbiory vs wyniki GPU
```

Inny adapter (np. przyszłe v6): zmień `ADAPTER` na górze `detektor/train/s1/export_mobile.py`
(teraz `detektor/models/kev-0.8b-essay-v5`). Pliki robocze lądują w `detektor/train/runs/export_mobile/`.

## 2. Test zgodności Kotlin == Python (sekundy)

```powershell
cd android-client
$env:Path = "C:\WINDOWS\system32;C:\WINDOWS"   # patrz pułapka nr 5
.\gradlew.bat testReleaseUnitTest
```

`PipelineTest` sprawdza na wektorach z kroku 1: tokenizer (18 trudnych napisów: polskie znaki, emoji, egzotyczne
spacje, `<|im_end|>`, `<think>`), czyszczenie tekstu, podział na okna i identyczne `input_ids`/`readout`.
**Jeśli test nie przechodzi — nie budować APK**, model dostałby inne wejście niż w treningu.

## 3. Budowanie APK

```powershell
.\gradlew.bat assembleRelease      # -> app/build/outputs/apk/release/app-release.apk (~830 MB)
```

Podpis kluczem debug (instalacja ręczna). Test na emulatorze: AVD `Medium_Phone_API_36.0`, uruchamiać z większą
pamięcią: `emulator -avd Medium_Phone_API_36.0 -memory 6144 -cores 4` (domyślne 2 GB to za mało), potem
`adb install -r app-release.apk`.

## Jak działa model w aplikacji (żeby wiedzieć, co musi się zgadzać)

1. `EssayText.windowsForApp` = Python `clean_essay` → `essay_windows` (okna ≤ 330 słów z pełnych zdań).
2. `KevEncoder`: `[<|fim_prefix|>] + user_tokens("genre: student_essay\ntext: " + okno) + [stała gałąź pytania, 68 tokenów]`,
   dopełnione do 576 ostatnim id (model przyczynowy, dopełnienie na końcu nic nie zmienia).
   `readout` = 3 pozycje (`<decide>`, koniec opcji „false”, koniec opcji „true”) z `kev_meta.json`.
3. ONNX: wejścia `input_ids [1,576] int64`, `readout [3] int64` → `probs [2]`; p(AI) = `probs[1]`.
4. Wynik eseju = średnia p z okien; AI ≥ 60%, człowiek < 30%, pomiędzy — niepewne (`kev_meta.json`).

## Pułapki (każda już raz ugryzła)

1. **Baza NF4, nie fp32.** LoRA trenowano na bazie skwantyzowanej NF4 (QLoRA). Scalenie LoRA z oryginalnymi wagami
   fp32 daje inny model (na granicznych ludzkich esejach |Δp| ≈ 0,1). `load_fp32()` ładuje więc bazę przez
   bitsandbytes, dekwantyzuje NF4 (`nf4_base_state`) i dopiero na tym scala LoRA. Wymaga GPU na ~1 min.
2. **Tracer ONNX.** Qwen3.5 (Gated DeltaNet) ma `causal_conv1d` z paddingiem liczonym z kształtu wag i
   `torch.linalg.solve_triangular`, którego nie ma w ONNX — `_patch_for_tracing()` podmienia oba (splot ze stałym
   paddingiem, blokowa odwrotność macierzy trójkątnej). Szereg Neumanna dawał NaN — nie wracać do niego.
3. **Stała długość 576.** Gałąź pytania ma 68 tokenów, więc stan na telefonie ≤ 507 tokenów (trening ≤ 511).
   Python `prepare()` i Kotlin `KevEncoder` przycinają tak samo (zdejmują całe zdania z końca).
4. **Regex na Androidzie = ICU.** `Pattern.UNICODE_CHARACTER_CLASS` wywala aplikację przy starcie. `\s` jest
   wypisane jawnie jako klasa znaków (w `EssayText` = Python `str.isspace`, w tokenizerze = Unicode White_Space).
5. **Gradle i PATH.** Wpis PyCharm z cudzysłowem w PATH psuje start JVM testów
   („Could not find or load main class Files\JetBrains\PyCharm”) — uruchamiać Gradle z krótkim PATH.
6. **Model w APK bez kompresji** (`noCompress += "onnx"`): aplikacja mapuje go prosto z APK (`openFd` + `FileChannel.map`),
   bez kopiowania 0,8 GB do pamięci telefonu. Przy kompresji spada na kopiowanie do `filesDir`.
7. **Wersja onnxruntime**: aplikacja `onnxruntime-android:1.32.0` = ta sama co `onnxruntime` w `.venv`
   (wyniki na PC przenoszą się 1:1 na telefon).

## Kwantyzacja — co sprawdzono (5.12.2026)

Porównanie z modelem na GPU (NF4, tak jak ewaluacja v5) na 40 ludzkich esejach z `essays_2021` o najwyższym p
(najtrudniejsze dla progu), średnia p z okien, onnxruntime 1.32 CPU, 4 wątki:

| wariant | śr. \|p − GPU\| | maks. | czas / okno (PC) | rozmiar |
|---------|----------------:|------:|-----------------:|--------:|
| int8 dynamiczne (MatMulInteger, per-tensor) | 0,062 | 0,65 | 0,47 s | 784 MB |
| int8 dynamiczne per-kanał | 0,039 | 0,47 | 0,49 s | 786 MB |
| 4 bit tylko wagi (MatMulNBits, blok 32) | 0,063 | 0,85 | 0,98 s | 597 MB |
| 8 bit tylko wagi | **0,004** | 0,02 | 1,40 s | 846 MB |
| **8 bit tylko wagi, accuracy_level 4 (wybrany)** | **0,006** | 0,04 | 0,96 s | 846 MB |

Wcześniej (baza fp32 zamiast NF4) nawet 8 bit dawało śr. 0,14 — to był błąd bazy, nie kwantyzacji (pułapka 1).
Emulator x86_64 (4 rdzenie): esej 543 słowa = 2 fragmenty ≈ 13 s; wczytanie modelu ≈ 25–45 s przy starcie.
Na telefonie ARM czas zależy od procesora (rzędu kilku–kilkunastu sekund na esej).
