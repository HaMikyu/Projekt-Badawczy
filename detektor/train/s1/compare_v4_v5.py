"""Porownanie v4 i v5 przy STALYM odsetku falszywych alarmow (FPR), z przedzialami ufnosci Wilsona.

    python -m detektor.train.s1.compare_v4_v5

Prog kazdego modelu = taki, przy ktorym na ludziach z testu v4 (cale eseje, 2000) + essays_2021 (300) najwyzej
1% (i osobno 0.5%) jest oznaczonych jako AI. Potem wykrywalnosc test_frontier na tym progu - per folder i per model.
Osobno FPR na ludziach z esejami humanistycznymi (po nazwie pliku), bo v5 uczyl sie na humanistycznych AI.
Wymaga: <adapter>/eval.json (evaluate.py) i <adapter>/frontier.json (score_frontier.py) dla obu adapterow.
"""
import json
import math
from collections import defaultdict

from detektor.train.helpers import MODELS_DIR
from detektor.train.s1.train_v5 import humanities

ADAPTERS = {"v4": MODELS_DIR / "kev-0.8b-essay", "v5": MODELS_DIR / "kev-0.8b-essay-v5"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k:3d}/{n:<3d} {k / n:5.0%} [{lo:.0%}-{hi:.0%}]"


def threshold(ps, fpr):
    ps = sorted(ps, reverse=True)
    k = int(math.floor(fpr * len(ps)))          # najwyzej k ludzi powyzej progu
    return ps[k] + 1e-9 if k < len(ps) else 0.0


def main():
    data = {}
    for name, d in ADAPTERS.items():
        ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
        fr = json.loads((d / "frontier.json").read_text(encoding="utf-8"))
        humans = [it for it in ev["test_cale"]["items"] if it["y"] == 0] + ev["essays_2021"]["items"]
        data[name] = (humans, fr, ev)

    for name, (humans, fr, ev) in data.items():
        hum = [h for h in humans if humanities({"file": h["file"]})]
        print(f"\n=== {name}: ludzie {len(humans)} (humanistyczni {len(hum)}); test AUC okna "
              f"{ev['test_okna']['summary']['auc']}, cale {ev['test_cale']['summary']['auc']}")
        for fpr in (0.01, 0.005):
            t = threshold([h["p"] for h in humans], fpr)
            fp_h = sum(h["p"] >= t for h in hum)
            print(f"  FPR {fpr:.1%}: prog p >= {t:.4f}; FP humanistyczni {fmt(fp_h, len(hum))}; "
                  f"FP przy 0.5: wszyscy {fmt(sum(h['p'] >= 0.5 for h in humans), len(humans))}")
            for folder, items in fr.items():
                print(f"    {folder:24} {fmt(sum(i['p'] >= t for i in items), len(items))}")
            if fpr == 0.01:
                by = defaultdict(list)
                for i in fr.get("adversarial_elegant_v2", []):
                    by[i["file"].split("__")[0]].append(i["p"] >= t)
                for m, v in sorted(by.items()):
                    print(f"      v2 {m:28} {fmt(sum(v), len(v))}")


if __name__ == "__main__":
    main()
