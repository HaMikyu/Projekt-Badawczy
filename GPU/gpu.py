"""
Ogranicznik GPU — zasady w GPU/gpu.md. Komputer bywa uzywany zdalnie (Parsec): karta liczaca dlugo na 100%
albo z wentylatorami na pelnych obrotach potrafi zawiesic sesje. Trzy zabezpieczenia, wszystkie automatyczne:

  1. pamiec: najwyzej MEM_GB (6 GB) na proces — torch.cuda.set_per_process_memory_fraction przy starcie CUDA;
  2. obciazenie: po kazdym kroku na GPU przerwa, zeby karta liczyla srednio najwyzej DUTY (60%) czasu;
  3. czujniki (nvidia-smi co SENSE_S s): temperatura i obroty wentylatora sa SYGNALEM, nie sa zmieniane —
     wentylator >= FAN_HOT % albo temperatura >= TEMP_HOT -> tryb chlodzenia (DUTY_COOL) do spadku ponizej
     FAN_OK / TEMP_OK; temperatura >= TEMP_STOP albo wentylator >= FAN_STOP -> pauza do TEMP_OK.

Kazdy krok optymalizatora torch (kazdy trening, tez Lightning) jest objety automatycznie: install() przy imporcie
pakietu `GPU` / starcie detektor.train. W petlach bez optymalizatora: gpu.tick();
Lightning predict / walidacja: callbacks=[gpu.callback()].
Zmienne srodowiskowe: LIGA_GPU_DUTY, LIGA_GPU_MEM_GB (1.0 / 0 = bez ograniczenia).
"""

import os
import subprocess
import sys
import time

DUTY = float(os.environ.get("LIGA_GPU_DUTY", "0.6"))
DUTY_COOL = 0.35
MEM_GB = float(os.environ.get("LIGA_GPU_MEM_GB", "6"))
SENSE_S = 5.0
FAN_HOT, TEMP_HOT = 65, 78               # wlacz tryb chlodzenia
FAN_OK, TEMP_OK = 55, 72                 # wylacz tryb chlodzenia / koniec pauzy
FAN_STOP, TEMP_STOP = 85, 84             # pauza
MAX_WORK = 30.0                          # s — dluzsza przerwa miedzy tickami to nie praca GPU (wczytywanie modelu itp.)

_last = None
_installed = False
_state = {"mode": "normal", "sensed": 0.0, "mem_set": False}


def _log(msg):
    print(f"[gpu] {msg}", file=sys.stderr, flush=True)


def sensors():
    """-> dict temp (C), fan (%), util (%), mem_used (MB) albo None (brak nvidia-smi)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        temp, fan, util, mem = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"temp": temp, "fan": fan, "util": util, "mem_used": mem}
    except Exception:                                 # noqa: BLE001 — brak czujnikow nie moze przerwac obliczen
        return None


def _limit_memory():
    if _state["mem_set"] or MEM_GB <= 0:
        return
    try:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, MEM_GB / total), 0)
        _state["mem_set"] = True
    except Exception:                                 # noqa: BLE001
        pass


def _check_sensors():
    """Co SENSE_S s: tryb normal / chlodzenie / pauza na podstawie temperatury i wentylatora."""
    now = time.time()
    if now - _state["sensed"] < SENSE_S:
        return
    _state["sensed"] = now
    s = sensors()
    if s is None:
        return
    mode = _state["mode"]
    if s["temp"] >= TEMP_STOP or s["fan"] >= FAN_STOP:
        _log(f"pauza: {s['temp']:.0f} C, wentylator {s['fan']:.0f}% — czekam na <= {TEMP_OK} C")
        while True:
            time.sleep(SENSE_S)
            s = sensors()
            if s is None or s["temp"] <= TEMP_OK:
                break
        _state["mode"] = "cool"
        _state["sensed"] = time.time()
        return
    if s["fan"] >= FAN_HOT or s["temp"] >= TEMP_HOT:
        new = "cool"
    elif s["fan"] <= FAN_OK and s["temp"] <= TEMP_OK:
        new = "normal"
    else:
        new = mode                                    # histereza
    if new != mode:
        _log(f"tryb {'chlodzenia' if new == 'cool' else 'normalny'}: {s['temp']:.0f} C, wentylator {s['fan']:.0f}%")
    _state["mode"] = new


def tick():
    """Przerwa po kroku na GPU: praca od poprzedniego ticku * (1 / duty - 1); duty zalezy od czujnikow."""
    global _last
    if DUTY >= 1.0:
        return
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            _limit_memory()
            torch.cuda.synchronize()                  # prawdziwy czas pracy karty, nie tylko kolejkowania
    except Exception:                                 # noqa: BLE001
        pass
    _check_sensors()
    duty = DUTY_COOL if _state["mode"] == "cool" else DUTY
    now = time.perf_counter()
    if _last is not None:
        work = now - _last
        # Wczesniej: pauza tylko gdy work < MAX_PAUSE * duty / (1 - duty) (= 3 s przy 60%, 1.1 s w trybie chlodzenia).
        # Przy accumulate_grad_batches=8 krok optymalizatora to ~2.5 s pracy, wiec w trybie chlodzenia (i przy dluzszych
        # krokach) przerwy znikaly calkiem - karta liczyla bez ograniczenia akurat wtedy, gdy byla goraca.
        if work < MAX_WORK:
            time.sleep(work * (1.0 / duty - 1.0))
    _last = time.perf_counter()


def install():
    """Raz na proces: limit pamieci przy starcie CUDA + tick() po kazdym kroku kazdego optymalizatora torch."""
    global _installed
    if _installed:
        return
    try:
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook
    except Exception:                                 # noqa: BLE001 — brak torch: nic do ograniczania
        return
    try:
        torch.cuda._lazy_call(_limit_memory)          # wykona sie przy inicjalizacji CUDA (przed pierwsza alokacja)
    except Exception:                                 # noqa: BLE001
        pass
    if DUTY < 1.0:
        register_optimizer_step_post_hook(lambda opt, args, kwargs: tick())
    _installed = True


def callback():
    """Callback Lightning: tick() po kazdej paczce treningu / predict / walidacji."""
    import lightning as L

    class _Throttle(L.Callback):
        def on_train_batch_end(self, *a, **k):      # kazda paczka (takze miedzy krokami optymalizatora przy akumulacji)
            tick()

        def on_predict_batch_end(self, *a, **k):
            tick()

        def on_validation_batch_end(self, *a, **k):
            tick()

    return _Throttle()
