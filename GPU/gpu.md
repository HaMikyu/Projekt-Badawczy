# Zasady używania GPU

Komputer z kartą (RTX 3070 Ti, 8 GB) bywa używany zdalnie (Parsec). Karta trzymana długo na 100% albo
z wentylatorami na pełnych obrotach może zawiesić maszynę i zerwać sesję. Dlatego **żadne obliczenia projektu nie
zajmują karty w pełni** — pilnuje tego `GPU/gpu.py`, włączany przy imporcie pakietu `GPU` oraz przy starcie
treningu / ewaluacji w `detektor/`.

## Co jest ograniczane

| | limit | jak |
|---|---|---|
| pamięć | **6 GB na proces** | `torch.cuda.set_per_process_memory_fraction` przy starcie CUDA; więcej = błąd braku pamięci, a nie zapchana karta |
| obciążenie | karta liczy najwyżej **~60% czasu** | po każdym kroku optymalizatora (każdy trening), w Lightning po każdej paczce (`gpu.callback()`, też przy akumulacji gradientu) i po każdej paczce bez optymalizatora `gpu.tick()`; przerwa zawsze proporcjonalna do pracy (pomijana tylko po > 30 s bez ticku) |
| temperatura / wentylator | sygnał, **nie sterujemy wentylatorami** | `nvidia-smi` co 5 s: wentylator ≥ 65% albo ≥ 78°C → tryb chłodzenia (~35% czasu) do spadku do ≤ 55% i ≤ 72°C; ≥ 84°C albo wentylator ≥ 85% → pauza do 72°C |

## Jak pisać kod liczący na GPU

- Trening Lightning (`detektor.train.s1.train`): hak optymalizatora + `callbacks=[gpu.callback()]` — nic ekstra.
- Skrypt bez importu `GPU`: `import GPU; GPU.install()` albo `from GPU import gpu; gpu.install()`.
- Pętla bez optymalizatora (smoke, zeroshot): `gpu.tick()` po każdej paczce / eseju.
- **Jedno zadanie GPU naraz.** Limit 6 GB jest na proces — dwa procesy to dwa razy więcej. Przed startem długiego
  zadania sprawdzić `nvidia-smi`, czy nic innego nie liczy.
- Nie zmieniać ustawień karty (limit mocy, krzywa wentylatora) — tylko odczyt czujników.

## Ustawienia

Zmienne środowiskowe (domyślne wartości są celowo ostrożne; podnosić tylko po uzgodnieniu):

    LIGA_GPU_DUTY=0.6      # udział czasu pracy karty (1.0 = bez przerw)
    LIGA_GPU_MEM_GB=6      # limit pamięci na proces (0 = bez limitu)

Progi temperatury i wentylatora: stałe na górze `GPU/gpu.py`. Komunikaty o zmianie trybu (`[gpu] tryb
chłodzenia…`, `[gpu] pauza…`) idą na stderr.
