"""Czeka, az Grok w Cursorze odpowiada (nieudane wywolania sa darmowe), potem generuje wywolania Groka z zakresu.

    python -m detektor.train.s1.grok_wait <od> <do> [workers]
"""
import subprocess
import sys
import time

from detektor.train.s1.gen_elegant import ask, job_batch, plan_batch
from concurrent.futures import ThreadPoolExecutor


def kill_hung():
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'cursor_ws_empty' } | "
                    "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"],
                   capture_output=True)


def grok_up():
    try:
        return ask("grok-4.7-low", "Reply with the single word: ok", timeout=120).strip().lower().startswith("ok")
    except subprocess.TimeoutExpired:
        kill_hung()
        return False


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    while not grok_up():
        print(time.strftime("%H:%M"), "Grok nie odpowiada - czekam 10 min", flush=True)
        time.sleep(600)
    jobs = [j for j in plan_batch(b)[a:b] if "grok" in j[0]]
    print(time.strftime("%H:%M"), f"Grok dziala - {len(jobs)} wywolan", flush=True)
    bad = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(lambda j: job_batch(*j), jobs):
            if res != "pomijam":
                print(res, flush=True)
            bad += res.startswith("BLAD")
    print(f"GOTOWE ({bad} bledow)", flush=True)


if __name__ == "__main__":
    main()
