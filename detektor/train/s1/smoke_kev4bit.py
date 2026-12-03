"""Smoke: czy Kev-0.8B dziala lokalnie na esejach z data/essays/human.

    .venv-s1\\Scripts\\python.exe -m detektor.train.s1.smoke_kev4bit [run]
"""
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from detektor.train.helpers import ensure_kev_on_path, gpu_tick, list_human_essays, read_essay  # noqa: E402

ensure_kev_on_path()

from kev.api import SystemOneRequest, to_answers, to_record  # noqa: E402
from detektor.train.s1.kev4bit import load_kev, memory_report  # noqa: E402
from detektor.train.s1.questions import ESSAY_Q  # noqa: E402


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "jaredpalmer/kev-0.8b"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tok, model = load_kev(run)
    print(f"wczytanie {time.time() - t0:.0f} s", memory_report("po wczytaniu"), flush=True)
    sample = list_human_essays()[:6]
    for path in sample:
        text = read_essay(path)
        req = SystemOneRequest(state={"genre": "student_essay", "text": text}, questions=ESSAY_Q)
        rec, meta = to_record(req)
        enc = model.encode(tok, rec, max_state=8192, max_branch=8192 + 1024)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.time()
        probs = model.probs(enc)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ans = to_answers([p.tolist() for p in probs], meta)
        print(f"{path.name} tokeny={enc['state_tokens']:5d} czas={time.time() - t:5.2f} s "
              f"noul={ans['ai_generated']['noul']:.3f} origin={ans['origin']['probabilities']}", flush=True)
        gpu_tick()
    print(memory_report("szczyt"), flush=True)


if __name__ == "__main__":
    main()
