"""Ewaluacja douczonego detektora (po treningu; jedno zadanie GPU naraz - patrz GPU/gpu.md).

    python -m detektor.train.s1.evaluate [--adapter detektor/models/kev-0.8b-essay] [--limit N]

Zestawy:
  essays_2021   300 ludzkich esejow, ktorych nie bylo w treningu (test koncowy) - cale eseje, ciete jak w aplikacji
                (essay_windows: caly esej albo okna z pelnych zdan, srednia p_ai);
  test_okna     odlozony test z treningu (pary czlowiek-AI, te same okna co w treningu);
  test_cale     te same eseje testowe, ale CALE (essay_windows) - tak, jak zobaczy je aplikacja.
Wyniki: <adapter>/eval.json i podsumowanie na stdout.
"""
import argparse
import json
import time
from collections import defaultdict

import torch

from detektor.train.helpers import FINAL_TEST_DIR, MODELS_DIR, clean_essay, essay_windows, gpu_tick, read_essay, row_text
from detektor.train.s1.datamodule import EssayDataModule, build_record, model_text
from detektor.train.s1.kev4bit import load_trained
from detektor.train.s1.train import MAX_BRANCH, MAX_STATE, TEST_PAIRS, VAL_PAIRS

AI_T, HUMAN_T = 0.5, 0.3


@torch.no_grad()
def p_ai(tok, model, text):
    rec, _, _ = build_record(text, tok, MAX_STATE)
    enc = model.encode(tok, rec, max_state=MAX_STATE, max_branch=MAX_BRANCH, strict=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        p = model.probs(enc)[0]
    gpu_tick()
    return float(p[1])                      # opcje noul: ["false", "true"]


def p_essay(tok, model, text):
    ps = [p_ai(tok, model, w) for w in essay_windows(text)]
    return sum(ps) / len(ps), len(ps)


def auc(ys, ps):
    pos = [p for y, p in zip(ys, ps) if y == 1]
    neg = [p for y, p in zip(ys, ps) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def summary(items):
    ys = [it["y"] for it in items]
    ps = [it["p"] for it in items]
    acc = sum((p >= AI_T) == (y == 1) for y, p in zip(ys, ps)) / max(1, len(ys))
    by = defaultdict(list)
    for it in items:
        by[it["source"]].append(it["p"] >= AI_T)
    return {
        "n": len(items), "acc@0.5": round(acc, 4), "auc": None if auc(ys, ps) is None else round(auc(ys, ps), 4),
        "ludzie_oznaczeni_AI": round(sum(p >= AI_T for y, p in zip(ys, ps) if y == 0) / max(1, ys.count(0)), 4),
        "ludzie_HUMAN(<0.3)": round(sum(p < HUMAN_T for y, p in zip(ys, ps) if y == 0) / max(1, ys.count(0)), 4),
        "AI_wykryte": round(sum(p >= AI_T for y, p in zip(ys, ps) if y == 1) / max(1, ys.count(1)), 4),
        "procent_AI_wg_zrodla": {k: round(sum(v) / len(v), 3) for k, v in sorted(by.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(MODELS_DIR / "kev-0.8b-essay"))
    ap.add_argument("--limit", type=int, default=None, help="najwyzej N esejow na zestaw (szybki test)")
    args = ap.parse_args()

    tok, model, meta = load_trained(args.adapter)
    print("model:", args.adapter, "| T =", model.head.temperature, flush=True)
    out = {}

    t = time.time()
    items = []
    for f in sorted(FINAL_TEST_DIR.glob("*.txt"))[: args.limit]:
        p, n = p_essay(tok, model, clean_essay(read_essay(f)))
        items.append({"file": f.name, "y": 0, "source": "essays_2021", "p": p, "okna": n})
    out["essays_2021"] = {"summary": summary(items), "items": items}
    print("essays_2021:", json.dumps(out["essays_2021"]["summary"], ensure_ascii=False), f"({time.time() - t:.0f} s)", flush=True)

    dm = EssayDataModule(tok, max_state=MAX_STATE, val_pairs=VAL_PAIRS, test_pairs=TEST_PAIRS)
    dm.setup()
    rows = dm.test_rows[: args.limit]
    for name, fn in (("test_okna", lambda r: (p_ai(tok, model, model_text(r)), 1)),
                     ("test_cale", lambda r: p_essay(tok, model, row_text(r)))):
        t = time.time()
        items = []
        for r in rows:
            p, n = fn(r)
            items.append({"file": r["file"], "y": r["generated"], "source": r["source"], "p": p, "okna": n})
        out[name] = {"summary": summary(items), "items": items}
        print(f"{name}:", json.dumps(out[name]["summary"], ensure_ascii=False), f"({time.time() - t:.0f} s)", flush=True)

    path = f"{args.adapter}/eval.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("zapisano", path)


if __name__ == "__main__":
    main()
