"""Eksperyment: decyzja wspomagana wyszukiwaniem (retrieval) - bez trenowania sieci.

    python -m detektor.train.s1.retrieval_experiment [--k 10 30 100]

Wektor tematu: srednia stanow ukrytych warstwy ~2/3 bazowego Kev (Qwen3.5-0.8B-Base, BEZ adaptera) z pierwszych
512 tokenow - "o czym jest tekst", niezalezny od detektora. Wynik detektora: logit p(AI) z v4 (caly esej, okna).
  baseline  logit v4, jeden prog dla wszystkich
  B         z-score logitu wzgledem k najblizszych tematycznie LUDZKICH esejow (mediana / MAD)
  C         lokalny prog: srodek miedzy mediana logitow k najblizszych ludzi i k najblizszych AI
Baza: ludzie = 2000 ludzkich esejow z testu v4; AI = 2000 esejow AI z testu v4 + data/essays/ai_elegant (trening v5).
Zapytanie nigdy nie widzi samego siebie (leave-one-out). Prog kazdej metody: ~1% falszywych alarmow na ludziach
z testu v4; sprawdzenie na NIEZALEZNYCH ludziach z essays_2021 i na AI z test_frontier.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from detektor.train.helpers import (
    ESSAYS_DIR, FINAL_TEST_DIR, MODELS_DIR, PROJECT_DIR, RUNS_DIR, clean_essay, essay_windows, flatten, gpu_tick,
    load_essay_rows, read_essay,
)

OUT = RUNS_DIR / "retrieval"


@torch.no_grad()
def embed_all(items, max_tokens=512):
    from detektor.train.s1.fastdetect_experiment import load_base
    tok, lm = load_base()
    layers = lm.config.get_text_config().num_hidden_layers
    li = round(layers * 2 / 3)
    vecs = []
    for i, it in enumerate(items):
        text = flatten(clean_essay(read_essay(Path(it["path"]))))
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_tokens].to(lm.device)
        hs = lm.model(input_ids=ids, output_hidden_states=True).hidden_states[li][0]
        vecs.append(hs.float().mean(0).cpu().numpy())
        gpu_tick()
        if i % 250 == 0:
            print(f"wektory {i}/{len(items)}", flush=True)
    del lm
    torch.cuda.empty_cache()
    return np.stack(vecs)


def score_v4(items):
    from detektor.train.s1.evaluate import p_essay
    from detektor.train.s1.kev4bit import load_trained
    tok, model, _ = load_trained(str(MODELS_DIR / "kev-0.8b-essay"))
    for it in items:
        it["p"], _ = p_essay(tok, model, clean_essay(read_essay(Path(it["path"]))))
    del model
    torch.cuda.empty_cache()


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def collect():
    ev = json.loads((MODELS_DIR / "kev-0.8b-essay" / "eval.json").read_text(encoding="utf-8"))
    paths = {(r["source"], r["file"]): r["path"] for r in load_essay_rows()}
    items = []
    for it in ev["test_cale"]["items"]:
        items.append({"set": "test_ludzie" if it["y"] == 0 else "test_ai", "y": it["y"], "source": it["source"],
                      "file": it["file"], "path": paths[(it["source"], it["file"])], "p": it["p"]})
    for it in ev["essays_2021"]["items"]:
        items.append({"set": "essays_2021", "y": 0, "source": "essays_2021", "file": it["file"],
                      "path": str(FINAL_TEST_DIR / it["file"]), "p": it["p"]})
    fr = json.loads((MODELS_DIR / "kev-0.8b-essay" / "frontier.json").read_text(encoding="utf-8"))
    for d, its in fr.items():
        for it in its:
            items.append({"set": f"frontier/{d}", "y": 1, "source": d, "file": it["file"],
                          "path": str(PROJECT_DIR / "data" / "test_frontier" / d / it["file"]), "p": it["p"]})
    el = [{"set": "ai_elegant", "y": 1, "source": "elegant-" + p.parent.name, "file": p.name, "path": str(p), "p": None}
          for p in sorted((ESSAYS_DIR / "ai_elegant").glob("*/*.txt"))]
    return items + el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[10, 30, 100])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    items = collect()
    cache = OUT / "items.json"
    if cache.exists():                          # wektory i wyniki v4 liczone raz
        old = {it["path"]: it for it in json.loads(cache.read_text(encoding="utf-8"))}
        for it in items:
            if it["p"] is None and it["path"] in old:
                it["p"] = old[it["path"]]["p"]
    todo = [it for it in items if it["p"] is None]
    if todo:
        print(f"v4 ocenia {len(todo)} esejow ai_elegant", flush=True)
        score_v4(todo)
    emb_file = OUT / "emb.npz"
    if emb_file.exists() and list(np.load(emb_file)["paths"]) == [it["path"] for it in items]:
        E = np.load(emb_file)["E"]
    else:
        E = embed_all(items)
        np.savez(emb_file, E=E, paths=np.array([it["path"] for it in items]))
    cache.write_text(json.dumps(items, indent=0), encoding="utf-8")

    sets = np.array([it["set"] for it in items])
    L = np.array([logit(it["p"]) for it in items])
    is_h = sets == "test_ludzie"
    is_a = (sets == "test_ai") | (sets == "ai_elegant")
    E = E - E[is_h | is_a].mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T                                         # podobienstwo kosinusowe (n x n, ~4.5k^2 - ok)
    np.fill_diagonal(S, -np.inf)                        # leave-one-out
    H, A = np.where(is_h)[0], np.where(is_a)[0]

    # Sanity: czy sasiedzi to ten sam temat?
    print("\n=== sasiedzi tematyczni (3 najblizsze ludzkie eseje)")
    for name in ("claude-opus-5-5-medium__hume.txt", "grok-4.7-medium__ishiguro.txt", "kimi-k3-high__forgery.txt"):
        q = next((i for i, it in enumerate(items) if it["file"] == name), None)
        if q is not None:
            nn = H[np.argsort(-S[q, H])[:3]]
            print(f"{name:40} -> " + " | ".join(items[j]["file"][:50] for j in nn))

    def nearest(q, pool, k):
        idx = np.argpartition(-S[q, pool], k)[:k]
        return pool[idx]

    def score_B(q, k):
        h = L[nearest(q, H, k)]
        med = np.median(h)
        mad = np.median(np.abs(h - med)) * 1.4826 + 0.25
        return (L[q] - med) / mad

    def score_C(q, k):
        # Lokalny prog: srodek miedzy mediana logitow k najblizszych ludzi i k najblizszych AI. Monotoniczny w L[q]
        # (pierwsza wersja - iloraz dwoch Gaussow o roznych wariancjach - nie byla: bardzo pewne AI dostawaly mniej).
        mh, ma = np.median(L[nearest(q, H, k)]), np.median(L[nearest(q, A, k)])
        return L[q] - (mh + ma) / 2

    methods = {"v4 (bez retrieval)": lambda q: L[q]}
    for k in args.k:
        methods[f"B k={k}"] = lambda q, k=k: score_B(q, k)
        methods[f"C k={k}"] = lambda q, k=k: score_C(q, k)

    report = ["test_ludzie", "essays_2021", "test_ai", "frontier/standard", "frontier/student_style",
              "frontier/claude_wlasne", "frontier/adversarial_elegant"]
    results = {}
    for name, fn in methods.items():
        sc = np.array([fn(q) if sets[q] in report else np.nan for q in range(len(items))])
        hs = np.sort(sc[is_h])
        thr = hs[int(np.ceil(0.99 * len(hs))) - 1]      # 1% ludzi z testu powyzej progu
        row = {}
        for s in report:
            x = sc[sets == s]
            row[s] = float((x > thr).mean())
        results[name] = row
        miss = [items[q]["file"] for q in np.where(sets == "frontier/adversarial_elegant")[0] if sc[q] > thr]
        row["_adversarial_wykryte"] = miss

    print("\n=== odsetek oznaczonych jako AI (prog: 1% falszywych alarmow na ludziach z testu v4)")
    head = f"{'metoda':20}" + "".join(f"{s.replace('frontier/', ''):>22}" for s in report)
    print(head)
    for name, row in results.items():
        print(f"{name:20}" + "".join(f"{row[s]:>22.1%}" for s in report))
    print("\nkolumny ludzi (test_ludzie, essays_2021) = falszywe alarmy; reszta = wykryte AI")
    for name, row in results.items():
        if name.startswith(("B", "C")) and row["_adversarial_wykryte"]:
            print(f"{name}: adversarial wykryte -> {', '.join(f.replace('.txt', '') for f in row['_adversarial_wykryte'])}")
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
