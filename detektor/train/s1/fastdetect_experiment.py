"""Eksperyment: czy sygnal statystyczny niezalezny od tematu (Fast-DetectGPT, wersja analityczna) lapie eseje,
ktore v4 przepuscil? Bez treningu. Baza Kev (Qwen3.5-0.8B-Base, NF4) BEZ adaptera, z glowica slownika.

    python -m detektor.train.s1.fastdetect_experiment [--max-tokens 1024] [--humans-extra 200]

Dla kazdej pozycji t: ll_t = log p(x_t | x_<t); mu_t = E_{x~p}[log p(x)] = -entropia; s2_t = Var_{x~p}[log p(x)].
Wynik Fast-DetectGPT: D = (sum ll - sum mu) / sqrt(sum s2) - "o ile tekst jest przewidywalniejszy, niz model sam by
sie spodziewal W TYM MIEJSCU". Wyzej = bardziej AI. Normalizacja przez rozklad modelu w danym kontekscie znosi
(w duzej mierze) trudnosc tematu, ktora psuje zwykla perplexity.
Grupy: ludzie (essays_2021 + eseje humanistyczne z testu v4), AI z test_frontier (+ ai_elegant), wynik v4 obok.
"""
import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from detektor.train.helpers import (
    ESSAYS_DIR, FINAL_TEST_DIR, MODELS_DIR, PROJECT_DIR, RUNS_DIR, clean_essay, ensure_kev_on_path, flatten, gpu_tick,
    load_essay_rows, read_essay, split_essay_rows,
)


def load_base(device="cuda"):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    ensure_kev_on_path()
    from kev.checkpoint import Checkpoint
    from kev.model import load_tokenizer
    meta = Checkpoint("jaredpalmer/kev-0.8b").meta
    tok = load_tokenizer(meta.base, revision=meta.base_revision)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    lm = AutoModelForCausalLM.from_pretrained(meta.base, revision=meta.base_revision, quantization_config=bnb,
                                              dtype=torch.bfloat16, device_map={"": device})
    lm.eval()
    return tok, lm


@torch.no_grad()
def stats(tok, lm, text, max_tokens=1024, chunk=128):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_tokens].to(lm.device)
    h = lm.model(input_ids=ids).last_hidden_state[0, :-1]          # pozycja t przewiduje token t+1
    tgt = ids[0, 1:]
    ll, mu, s2, ent, top1, lrank = [], [], [], [], [], []
    for a in range(0, h.shape[0], chunk):
        lp = F.log_softmax(lm.lm_head(h[a:a + chunk]).float(), dim=-1)
        p = lp.exp()
        y = tgt[a:a + chunk]
        l = lp.gather(1, y[:, None])[:, 0]
        m = (p * lp).sum(-1)
        ll.append(l)
        mu.append(m)
        s2.append((p * lp * lp).sum(-1) - m * m)
        ent.append(-m)
        top1.append((lp.argmax(-1) == y).float())
        lrank.append(torch.log1p((lp > l[:, None]).sum(-1).float()))
    ll, mu, s2, ent, top1, lrank = (torch.cat(x) for x in (ll, mu, s2, ent, top1, lrank))
    gpu_tick()
    n = ll.numel()
    return {
        "tokens": n,
        "fastdetect": float((ll.sum() - mu.sum()) / s2.sum().sqrt()),
        "fastdetect_norm": float((ll.sum() - mu.sum()) / s2.sum().sqrt() / math.sqrt(n)),   # niezalezne od dlugosci
        "logppl": float(-ll.mean()),             # zwykla perplexity (log) - punkt odniesienia, zalezy od tematu
        "entropy": float(ent.mean()),
        "top1": float(top1.mean()),
        "logrank": float(lrank.mean()),
    }


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--humans-extra", type=int, default=200)
    ap.add_argument("--out", default=str(RUNS_DIR / "fastdetect_experiment.json"))
    args = ap.parse_args()

    # v4: p(AI) dla tych samych tekstow (z ewaluacji i oceny test_frontier)
    v4 = {}
    ev = json.loads((MODELS_DIR / "kev-0.8b-essay" / "eval.json").read_text(encoding="utf-8"))
    for it in ev["essays_2021"]["items"]:
        v4[("essays_2021", it["file"])] = it["p"]
    for it in ev["test_cale"]["items"]:
        v4[("test", it["file"])] = it["p"]
    fr = Path(MODELS_DIR / "kev-0.8b-essay" / "frontier.json")
    if fr.exists():
        for d, items in json.loads(fr.read_text(encoding="utf-8")).items():
            for it in items:
                v4[(d, it["file"])] = it["p"]

    groups = []                                   # (grupa, y, klucz v4, sciezka)
    for f in sorted(FINAL_TEST_DIR.glob("*.txt")):
        groups.append(("ludzie: essays_2021", 0, ("essays_2021", f.name), f))
    from detektor.train.s1.train_v5 import humanities
    rows = [r for r in load_essay_rows() if r["generated"] == 0]
    _, _, test_h = split_essay_rows(rows)
    hum = [r for r in test_h if humanities(r)]
    random.Random(0).shuffle(hum)
    for r in hum[: args.humans_extra]:
        groups.append(("ludzie: humanistyka (test)", 0, ("test", r["file"]), Path(r["path"])))
    root = PROJECT_DIR / "data" / "test_frontier"
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.txt")):
            groups.append((f"AI: {d.name}", 1, (d.name, f.name), f))
    for f in sorted((ESSAYS_DIR / "ai_elegant").glob("*/*.txt")):
        groups.append(("AI: ai_elegant (trening v5)", 1, None, f))

    tok, lm = load_base()
    res = []
    for i, (g, y, key, path) in enumerate(groups):
        text = flatten(clean_essay(read_essay(path)))
        s = stats(tok, lm, text, args.max_tokens)
        res.append({"group": g, "y": y, "file": path.name, "v4": v4.get(key) if key else None, **s})
        if i % 50 == 0:
            print(f"{i}/{len(groups)}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

    hum_all = [r for r in res if r["y"] == 0]
    for feat in ("fastdetect_norm", "logppl"):
        sign = -1 if feat == "logppl" else 1                 # nizsza perplexity = bardziej AI
        hs = sorted(sign * r[feat] for r in hum_all)
        thr = hs[int(0.99 * len(hs)) - 1]                    # prog: ~1% ludzi powyzej
        print(f"\n=== {feat}  (prog przy ~1% falszywych alarmow na {len(hs)} ludziach: {sign * thr:.3f})")
        for g in dict.fromkeys(r["group"] for r in res):
            xs = [sign * r[feat] for r in res if r["group"] == g]
            line = f"{g:34} n={len(xs):3}  srednia {sign * sum(xs) / len(xs):7.3f}"
            if g.startswith("AI"):
                line += f"  AUC vs ludzie {auc(xs, hs):.3f}  wykryte@1%FP {sum(x > thr for x in xs) / len(xs):.0%}"
            else:
                line += f"  powyzej progu {sum(x > thr for x in xs) / len(xs):.1%}"
            print(line)

    print("\n=== eseje, ktore v4 przepuscil (p<0.5) - czy fastdetect je lapie?")
    hs = sorted(r["fastdetect_norm"] for r in hum_all)
    thr = hs[int(0.99 * len(hs)) - 1]
    for r in res:
        if r["y"] == 1 and r["v4"] is not None and r["v4"] < 0.5:
            pct = sum(h < r["fastdetect_norm"] for h in hs) / len(hs)
            print(f"{r['file']:48} v4 {r['v4']:.3f}  fastdetect {r['fastdetect_norm']:6.3f}  "
                  f"(wyzej niz {pct:.0%} ludzi) {'LAPIE' if r['fastdetect_norm'] > thr else '-'}")


if __name__ == "__main__":
    main()
