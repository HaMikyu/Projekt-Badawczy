"""Zero-shot Kev na data/essays/human (i opcjonalnie ai/{model}).

    .venv-s1\\Scripts\\python.exe -m detektor.train.s1.zeroshot_eval [run] [--limit N]
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from kev.api import SystemOneRequest, to_record  # noqa: E402
from detektor.train.helpers import gpu_tick, list_ai_models, list_human_essays, read_essay  # noqa: E402
from detektor.train.s1.kev4bit import load_kev, memory_report  # noqa: E402
from detektor.train.s1.smoke_kev4bit import ESSAY_Q  # noqa: E402

MAX_STATE = 8192


def load_human(limit=None):
    rows = []
    for p in list_human_essays():
        rows.append({"text": read_essay(p), "generated": 0, "source": "human", "file": p.name})
        if limit and len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def load_ai(limit_per_model=None):
    rows = []
    for folder in list_ai_models():
        files = sorted(folder.glob("*.txt"))
        if limit_per_model:
            files = files[:limit_per_model]
        for p in files:
            rows.append({"text": read_essay(p), "generated": 1, "source": folder.name, "file": p.name})
    return pd.DataFrame(rows)


def score_df(tok, model, df, out_csv):
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["i", "p", "state_tokens", "truncated", "sec"])
    have = set(done.i.astype(int))
    rows = done.to_dict("records")
    qs = {"ai_generated": ESSAY_Q["ai_generated"]}
    for i, text in enumerate(df.text):
        if i in have:
            continue
        rec, _ = to_record(SystemOneRequest(state={"genre": "student_essay", "text": str(text)}, questions=qs))
        t = time.time()
        truncated = False
        out = None
        for max_state in (MAX_STATE, 4096, 2048):
            enc = model.encode(tok, rec, max_state=max_state, max_branch=max_state + 1024)
            try:
                with torch.no_grad():
                    out = model.probs(enc)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                truncated = True
        if out is None:
            raise RuntimeError(f"brak wyniku dla i={i}")
        p = float(out["ai_generated"][True])
        rows.append({"i": i, "p": p, "state_tokens": int(enc["state_tokens"]), "truncated": int(truncated), "sec": time.time() - t})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        gpu_tick()
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(df)} mean_p={np.mean([r['p'] for r in rows]):.3f}")
    return pd.DataFrame(rows)


def main():
    run = "jaredpalmer/kev-0.8b"
    limit = None
    args = sys.argv[1:]
    if args and not args[0].startswith("--"):
        run = args[0]
        args = args[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])

    out_dir = ROOT / "detektor" / "train" / "runs" / "s1_spike" / f"zeroshot_{run.replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = load_kev(run)
    print(memory_report())

    summary = {}
    human = load_human(limit)
    print(f"human n={len(human)}")
    if len(human):
        scores = score_df(tok, model, human, out_dir / "human.csv")
        summary["human"] = {
            "n": int(len(scores)),
            "mean_p_ai": float(scores.p.mean()),
            "fp_at_0.5": float((scores.p >= 0.5).mean()),
        }

    ai = load_ai(limit)
    print(f"ai n={len(ai)}")
    if len(ai):
        scores = score_df(tok, model, ai, out_dir / "ai.csv")
        merged = ai.copy()
        merged["p"] = scores.p.values
        summary["ai"] = {
            "n": int(len(scores)),
            "mean_p_ai": float(scores.p.mean()),
            "tpr_at_0.5": float((scores.p >= 0.5).mean()),
            "by_source": {
                str(k): {"count": int(v["count"]), "mean": float(v["mean"])}
                for k, v in merged.groupby("source")["p"].agg(["count", "mean"]).to_dict("index").items()
            },
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(memory_report())


if __name__ == "__main__":
    main()
