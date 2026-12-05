"""Ocena data/test_frontier/<folder>/*.txt douczonym adapterem (GPU, ciecie jak w aplikacji: essay_windows).

    python -m detektor.train.s1.score_frontier [--adapter detektor/models/kev-0.8b-essay] [--out wynik.json]

Wszystkie eseje w test_frontier sa z AI - "wykryte" = p(AI) >= 0.5.
"""
import argparse
import json
from pathlib import Path

from detektor.train.helpers import MODELS_DIR, PROJECT_DIR, clean_essay, essay_windows, read_essay
from detektor.train.s1.evaluate import p_ai
from detektor.train.s1.kev4bit import load_trained

ROOT = PROJECT_DIR / "data" / "test_frontier"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(MODELS_DIR / "kev-0.8b-essay"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok, model, _ = load_trained(args.adapter)
    out = {}
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        res = []
        for f in sorted(d.glob("*.txt")):
            text = clean_essay(read_essay(f))
            ps = [p_ai(tok, model, w) for w in essay_windows(text)]
            p = sum(ps) / len(ps)
            res.append({"file": f.name, "words": len(text.split()), "p": round(p, 4), "okna": [round(x, 3) for x in ps]})
            print(f"{d.name:24} {f.name:48} {len(text.split()):4} sl  p={p:.3f}  {'AI' if p >= 0.5 else 'CZLOWIEK'}",
                  flush=True)
        print(f"== {d.name}: wykryte {sum(r['p'] >= 0.5 for r in res)}/{len(res)}\n", flush=True)
        out[d.name] = res
    path = Path(args.out) if args.out else Path(args.adapter) / "frontier.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("zapisano", path)


if __name__ == "__main__":
    main()
