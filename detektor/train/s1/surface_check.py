"""Kontrola skrotow w danych v5: czy proste cechy powierzchowne (dlugosc, interpunkcja, cyfry, dlugosc zdan...)
odrozniaja AI od ludzi w NOWYCH parach v5 (to, co widzi model: model_text z oknem pary).

    python -m detektor.train.s1.surface_check

Regresja logistyczna na cechach, uczona na parach treningowych v5, AUC na walidacji. Same cechy dlugosci powinny
dawac ~0.5 (pary sa wyrownane); pozostale cechy to styl (AI naprawde inaczej interpunkuje), ale wynik bliski 1.0
oznaczalby trywialny skrot (np. artefakt formatu jednej klasy), ktory trzeba usunac przed treningiem.
"""
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detektor.train.helpers import ensure_kev_on_path
from detektor.train.s1.datamodule import model_text

SENT = re.compile(r"(?<=[.!?])\s+")
LENGTH = ["slowa"]                  # "znaki" = slowa x dl. slowa (styl slownictwa, nie dlugosc)


def feats(t):
    w = t.split()
    n = max(1, len(w))
    sl = [len(s.split()) for s in SENT.split(t) if s.strip()] or [0]
    c = lambda pat: len(re.findall(pat, t)) / n
    return {
        "slowa": len(w), "znaki": len(t),
        "dl. zdania": float(np.mean(sl)), "odch. dl. zdania": float(np.std(sl)),
        "dl. slowa": sum(map(len, w)) / n, "TTR": len({x.lower() for x in w}) / n,
        ",": c(r","), ";": c(r";"), ":": c(r":"), "--/-": c(r" - |--"), "()": c(r"\("), '"': c(r'"'),
        "'": c(r"'"), "?": c(r"\?"), "!": c(r"!"), "cyfry": c(r"\d"), "WIELKIE": c(r"\b[A-Z]{2,}\b"),
        "akapity": t.count("\n\n") / n, "* / •": c(r"(^|\s)[*•]\s"),
    }


def matrix(rows):
    fs = [feats(model_text(r)) for r in rows]
    names = list(fs[0])
    return np.array([[f[k] for k in names] for f in fs]), np.array([r["generated"] for r in rows]), names


def auc_of(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    return roc_auc_score(yva, clf.predict_proba(sc.transform(Xva))[:, 1]), clf.coef_[0]


def main():
    from detektor.train.s1.train import RUN, load_tokenizer
    from detektor.train.s1.train_v5 import build

    ensure_kev_on_path()
    train, vals, _, _ = build(load_tokenizer(RUN))
    new_tr = [r for r in train if not isinstance(r["pair"], int)]       # nowe pary v5 (powtorka ma int)
    Xtr, ytr, names = matrix(new_tr)
    Xva, yva, _ = matrix(vals[1])
    li = [names.index(k) for k in LENGTH]
    a_len, _ = auc_of(Xtr[:, li], ytr, Xva[:, li], yva)
    a_all, coef = auc_of(Xtr, ytr, Xva, yva)
    print(f"pary v5: train {len(new_tr) // 2}, val trudny {len(vals[1]) // 2}")
    print(f"AUC same dlugosci: {a_len:.3f}   (oczekiwane ~0.5)")
    print(f"AUC wszystkie cechy powierzchowne: {a_all:.3f}")
    for k, w in sorted(zip(names, coef), key=lambda x: -abs(x[1]))[:8]:
        print(f"  {k:18} {w:+.2f}   (dodatnie = AI)")
    for k in names:
        i = names.index(k)
        h, a = Xtr[ytr == 0, i].mean(), Xtr[ytr == 1, i].mean()
        print(f"  {k:18} ludzie {h:9.4f}   AI {a:9.4f}")
    # Grok osobno: czy ma wlasny skrot
    src = [r for r in train if r["generated"] == 1 and "grok" in r["source"] and not isinstance(r["pair"], int)]
    if src:
        Xg, _, _ = matrix(src)
        print(f"Grok ({len(src)}): srednie dl. zdania {Xg[:, names.index('dl. zdania')].mean():.1f}, "
              f"slowa {Xg[:, 0].mean():.0f}")


if __name__ == "__main__":
    main()
