"""Import data/ivypanda_llm (AI na tytulach IvyPanda; HF artfultom/ivypanda-llm-generated-essays) jako pary z
dokladnie tym ludzkim esejem, ktorego tytul dostal model.

    python -m detektor.train.s1.import_ivypanda_llm

Wynik: data/essays/ai_ivypanda/<model>/<n>.txt + <n>.json {title, human, variant, model, split, overlap}.
Folder NIE jest czytany przez load_essay_rows (trening v4 i jego test zostaja bez zmian) - czyta go train_v5.
Odrzucane: brak ludzkiego eseju o tym tytule; czlowiek w essays_2021 / wykluczony przez audyt / w TESCIE v4 (para
na temat eseju testowego zawyzalaby falszywe alarmy na tescie); tytuly bliskie tematom testow; odmowy i wstepy
("Certainly!...", "Here is..."); duplikaty; < 150 slow; kopiowanie z czlowieka (>= 30% 8-gramow wspolnych z
dopasowanym esejem albo - wariant 3, few-shot - z esejem z poprzedniego wiersza, ktory byl przykladem).
Linie "Title: ..." (Mistral, 3,7% esejow; u ludzi 0%) sa usuwane - inaczej trywialny skrot.
"""
import collections
import csv
import glob
import json
import re
from pathlib import Path

from detektor.train.helpers import (
    ESSAYS_DIR, PROJECT_DIR, _bucket, clean_essay, final_test_slugs, list_human_essays, load_audit, read_essay,
)

csv.field_size_limit(10**9)
SRC = PROJECT_DIR / "data" / "ivypanda_llm"
OUT = ESSAYS_DIR / "ai_ivypanda"
TEST_KW = re.compile(r"pascal|ivan ilyich|ilych|tolstoy|socrates|tempest|\benvy\b|silence|hume|induction|ishiguro|"
                     r"remains of the day|enlightenment|idea of progress|forger|montaigne", re.I)
TYPES = (r"(essay|research paper|report|term paper|case study|coursework|thesis|dissertation|proposal|"
         r"annotated bibliography|book review|literature review|critical writing|article|speech|assessment|"
         r"admission essay|reflective essay|creative essay|movie review|article review|essay \(.*?\))")
META = re.compile(r"^\s*(Certainly|Sure|Here is|Here's|I can.?t|I cannot|I'm sorry|Sorry|As an AI)", re.I)
TITLE_LINE = re.compile(r"^\s*(\*\*)?\s*(Title|Essay)\s*:.*$", re.I | re.M)
MAX_OVERLAP = 0.30


def slug(t):
    t = t.replace("�", "").replace("’", "").replace("'", "").lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")


def title_keys(title):
    t = re.sub(r"\s*\(.*?\)\s*$", "", title.strip())
    base = re.sub(rf"\s+{TYPES}\s*$", "", t, flags=re.I)
    out = []
    for x in (title, t, base):
        s = slug(x)
        out += [s, s + "-essay", re.sub(r"-essay$", "", s)]
    return out


def grams(text, n=8):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap(ai, human):
    a = grams(ai)
    return len(a & grams(human)) / max(1, len(a))


def main():
    human = {}
    for p in list_human_essays():
        s = p.stem[len("ivypanda_"):] if p.stem.startswith("ivypanda_") else p.stem
        human.setdefault(s, p)
        human.setdefault(re.sub(r"-\d+$", "", s), p)
    banned = final_test_slugs()
    excluded, _ = load_audit()

    def match(title):
        return next((human[k] for k in title_keys(title) if k in human), None)

    stats = collections.Counter()
    seen = set()
    hcache = {}

    def htext(p):
        if p not in hcache:
            hcache[p] = clean_essay(read_essay(p))
        return hcache[p]

    n_out = collections.Counter()
    for f in sorted(glob.glob(str(SRC / "*.csv"))):
        m = re.match(r"(\w+)_essays_(\d)", Path(f).stem)
        model, variant = m.group(1), int(m.group(2))
        prev_h = None
        for r in csv.DictReader(open(f, encoding="utf-8")):
            title, text = r["title"], (r.get("text") or "")
            h = match(title)
            example_h, prev_h = prev_h, h            # wariant 3: przykladem byl esej z poprzedniego wiersza
            if h is None:
                stats["brak czlowieka"] += 1
                continue
            stem = h.stem[len("ivypanda_"):] if h.stem.startswith("ivypanda_") else h.stem
            rel = h.relative_to(ESSAYS_DIR).as_posix()
            split = _bucket(f"human/{h.name}")
            if stem in banned:
                stats["czlowiek w essays_2021"] += 1
                continue
            if rel in excluded:
                stats["czlowiek wykluczony przez audyt"] += 1
                continue
            if split == "test":
                stats["czlowiek w tescie v4"] += 1
                continue
            if TEST_KW.search(title):
                stats["temat bliski testom"] += 1
                continue
            if not text.strip() or META.match(text):
                stats["odmowa / wstep"] += 1
                continue
            text = TITLE_LINE.sub("", text).strip()
            key = re.sub(r"\s+", " ", text[:300])
            if key in seen:
                stats["duplikat"] += 1
                continue
            seen.add(key)
            clean = clean_essay(text)
            if len(clean.split()) < 150:
                stats["< 150 slow"] += 1
                continue
            ov = overlap(clean, htext(h))
            if variant == 3 and example_h is not None and example_h != h:
                ov = max(ov, overlap(clean, htext(example_h)))
            if ov >= MAX_OVERLAP:
                stats["kopiowanie z czlowieka"] += 1
                continue
            k = n_out[model]
            n_out[model] += 1
            d = OUT / model
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{k:05d}.txt").write_text(text + "\n", encoding="utf-8")
            (d / f"{k:05d}.json").write_text(json.dumps({
                "title": title, "human": rel, "variant": variant, "model": model, "split": split,
                "overlap": round(ov, 3)}), encoding="utf-8")
            stats[f"zapisano ({split})"] += 1
    print(json.dumps(dict(stats), indent=1, ensure_ascii=False))
    print("modele:", dict(n_out))


if __name__ == "__main__":
    main()
