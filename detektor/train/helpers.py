import hashlib
import random
import re
import sys
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
ESSAYS_DIR = PROJECT_DIR / "data" / "essays"
HUMAN_DIR = ESSAYS_DIR / "human"
AI_DIR = ESSAYS_DIR / "ai"
SAMPLES_DIR = ESSAYS_DIR / "samples_review"
MODELS_DIR = PACKAGE_DIR / "models"
VENDOR_KEV = PACKAGE_DIR / "vendor" / "kev"
RUNS_DIR = Path(__file__).resolve().parent / "runs"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

try:
    import GPU.gpu as gpu

    gpu.install()
except Exception:
    gpu = None


def ensure_kev_on_path():
    if VENDOR_KEV.is_dir() and str(VENDOR_KEV) not in sys.path:
        sys.path.insert(0, str(VENDOR_KEV))


def gpu_tick():
    if gpu is not None:
        gpu.tick()


def gpu_callback():
    if gpu is None:
        return None
    return gpu.callback()



def model_slug_to_dir(model_slug: str) -> str:
    return model_slug.replace("/", "__")


def list_human_essays():
    if not HUMAN_DIR.is_dir():
        return []
    return sorted(HUMAN_DIR.glob("*.txt"))


def list_ai_models():
    if not AI_DIR.is_dir():
        return []
    return sorted([p for p in AI_DIR.iterdir() if p.is_dir()])


def list_ai_essays(model_slug: str = None):
    if model_slug is None:
        files = []
        for folder in list_ai_models():
            files.extend(sorted(folder.glob("*.txt")))
        return files
    folder = AI_DIR / model_slug_to_dir(model_slug)
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.txt"))


def read_essay(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


FINAL_TEST_DIR = PROJECT_DIR / "essays_2021"

# Typografia, ktora w korpusie odroznia ZRODLO (IvyPanda: ’ “ ” —), a nie autora (czlowiek / AI).
_TYPO = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "–": "-", "—": "-", "−": "-", "…": "...",
    " ": " ", " ": " ", " ": " ", "​": "", "﻿": "",
})
_REFS = re.compile(r"^\s*(references?|reference list|works cited|bibliography|works consulted|sources)\s*:?\s*$",
                   re.I | re.M)
_SENT_END = re.compile(r"[.!?][\"')\]]*$")
_SENT_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")


def clean_essay(text: str) -> str:
    """Usuwa artefakty zrodla, zeby model uczyl sie stylu, a nie formatu strony: typografia -> ASCII, markdown,
    naglowki / tytul ("... Essay", "**Prelude**", "Introduction"), bibliografia na koncu, puste linie."""
    t = text.translate(_TYPO)
    t = re.sub(r"\*\*|__", "", t)
    t = re.sub(r"^\s*#+\s*", "", t, flags=re.M)
    m = _REFS.search(t)
    if m and m.start() > len(t) * 0.3:
        t = t[: m.start()]
    paras = []
    for line in t.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue
        if len(line.split()) <= 12 and not _SENT_END.search(line):
            continue                                   # naglowek / tytul, nie zdanie
        paras.append(line)
    if paras and not _SENT_END.search(paras[-1]):      # urwane ostatnie zdanie (np. generacja ucieta limitem tokenow)
        sents = _SENT_SPLIT.split(paras[-1])[:-1]
        paras[-1] = " ".join(sents)
        if not paras[-1]:
            paras.pop()
    return "\n\n".join(paras)


def final_test_slugs():
    """Slugi esejow z essays_2021 (test koncowy) - te eseje nie moga trafic do treningu."""
    if not FINAL_TEST_DIR.is_dir():
        return set()
    return {re.sub(r"^\d+_", "", p.stem) for p in FINAL_TEST_DIR.glob("*.txt")}


AUDIT_FILE = ESSAYS_DIR / ".audit.json"      # python -m detektor.train.s1.audit_data


def load_audit():
    """-> (wykluczone sciezki wzgledne, grupa podzialu dla parafraz). Bez pliku: ostrzezenie i puste."""
    import json

    if not AUDIT_FILE.exists():
        print(f"[dane] UWAGA: brak {AUDIT_FILE.name} - uruchom python -m detektor.train.s1.audit_data", file=sys.stderr)
        return {}, {}
    data = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    return data.get("excluded", {}), data.get("group", {})


def load_essay_rows(min_words=80, exclude_final_test=True, use_audit=True):
    rows = []
    banned = final_test_slugs() if exclude_final_test else set()
    excluded, group = load_audit() if use_audit else ({}, {})

    def add(path, generated, source):
        key = path.relative_to(ESSAYS_DIR).as_posix()
        if key in excluded:
            return
        rows.append({
            "generated": generated,
            "source": source,
            "file": path.name,
            "path": str(path),
            "min_words": min_words,
            "group": group.get(key),
        })

    for path in list_human_essays():
        stem = path.stem[len("ivypanda_"):] if path.stem.startswith("ivypanda_") else path.stem
        if stem not in banned:
            add(path, 0, "human")
    for folder in list_ai_models():
        for path in sorted(folder.glob("*.txt")):
            add(path, 1, folder.name)
    return rows


def row_text(row, clean=True):
    text = row["text"] if row.get("text") else read_essay(Path(row["path"]))
    return clean_essay(text) if clean else text


# ---------------------------------------------------------------------------------------------------------------
# Dlugosc bez skrotow: czlowiek i AI w parze maja podobna dlugosc CALEGO eseju (+-20%). Krotkie pary ida w calosci,
# dlugie jako okno z PELNYCH zdan o tej samej dlugosci i z tego samego wzglednego miejsca w obu esejach - zadna klasa
# nie jest czesciej "urwana", "niedokonczona" ani dluzsza. Tak samo ma ciac aplikacja (essay_windows).
# ---------------------------------------------------------------------------------------------------------------
FULL_MAX_WORDS = 330          # ~450 tokenow - miesci sie w max_state=512 razem z naglowkiem stanu
WINDOW_MIN_WORDS = 150
LENGTH_TOL = 1.2              # para: dluzszy esej najwyzej 1.2x krotszy
LENGTHS_CACHE = ESSAYS_DIR / ".lengths_v2.json"   # zmiana clean_essay -> nowa nazwa


def split_units(text):
    """-> lista akapitow, kazdy to lista zdan."""
    return [[s for s in _SENT_SPLIT.split(p) if s.strip()] for p in text.split("\n\n") if p.strip()]


def join_units(units):
    """Tekst dla modelu jest jednym blokiem: podzial na akapity zalezy od zrodla / wklejania, nie od autora."""
    return " ".join(" ".join(p) for p in units if p)


def flatten(text):
    return re.sub(r"\s*\n+\s*", " ", text).strip()


def window_text(text, target_words, rel_start):
    """Okno z pelnych zdan, najwyzej target_words slow, start w miejscu rel_start (0..1) eseju. Krotszy esej -> caly."""
    flat = [(pi, s, len(s.split())) for pi, para in enumerate(split_units(text)) for s in para]
    total = sum(n for _, _, n in flat)
    if total <= target_words:
        return text
    want = rel_start * (total - target_words)
    acc, i0 = 0, 0
    for i, (_, _, n) in enumerate(flat):
        if acc + n / 2 >= want:
            i0 = i
            break
        acc += n
    out, used = [], 0
    for pi, s, n in flat[i0:]:
        if out and used + n > target_words:
            break
        out.append((pi, s))
        used += n
    return _assemble(out)


def _assemble(pairs):
    """(nr akapitu, zdanie) -> tekst z zachowanymi granicami akapitow."""
    units, last = [], None
    for pi, s in pairs:
        if pi != last:
            units.append([])
            last = pi
        units[-1].append(s)
    return join_units(units)


def drop_last_sentence(text):
    units = split_units(text)
    if not units:
        return text
    units[-1] = units[-1][:-1]
    return join_units([p for p in units if p])


def essay_windows(text, max_words=FULL_MAX_WORDS):
    """Inferencja (aplikacja): caly esej, jesli sie miesci; inaczej kolejne okna z pelnych zdan po <= max_words."""
    flat = [(pi, s) for pi, para in enumerate(split_units(text)) for s in para]
    if sum(len(s.split()) for _, s in flat) <= max_words:
        return [flatten(text)]
    wins, cur, n = [], [], 0
    for pi, s in flat:
        k = len(s.split())
        if cur and n + k > max_words:
            wins.append(_assemble(cur))
            cur, n = [], 0
        cur.append((pi, s))
        n += k
    if cur:
        wins.append(_assemble(cur))
    return wins


def essay_lengths(rows, workers=8):
    """Liczba slow po clean_essay dla kazdego wiersza (cache w data/essays/.lengths.json, klucz: sciezka + mtime)."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    cache = {}
    if LENGTHS_CACHE.exists():
        try:
            cache = json.loads(LENGTHS_CACHE.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}

    def one(row):
        p = row["path"]
        mt = int(Path(p).stat().st_mtime)
        hit = cache.get(p)
        if hit and hit[0] == mt:
            return p, hit
        return p, [mt, len(row_text(row).split())]

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, rows, chunksize=500))
    if res != {k: cache.get(k) for k in res}:
        LENGTHS_CACHE.write_text(json.dumps(res), encoding="utf-8")
    return {p: v[1] for p, v in res.items()}


def pair_by_length(rows, lengths, n_pairs=None, seed=0, tol=LENGTH_TOL, min_words=80):
    """Kazdy esej AI dostaje czlowieka o dlugosci w [L/tol, L*tol] (bez powtorzen; polowa prob najpierw spoza IvyPanda).
    Para dostaje wspolne okno: obie <= FULL_MAX_WORDS -> cale; inaczej ta sama dlugosc i to samo miejsce startu,
    krotsze niz krotszy esej (oba sa fragmentami). -> lista wierszy (kopie) z polem "window" albo None."""
    import bisect

    rng = random.Random(seed)
    ai = [r for r in rows if r["generated"] == 1 and lengths[r["path"]] >= min_words]
    rng.shuffle(ai)
    pools = {}
    for g in ("other", "ivypanda"):
        hs = sorted((lengths[r["path"]], i, r) for i, r in enumerate(rows)
                    if r["generated"] == 0 and human_group(r) == g and lengths[r["path"]] >= min_words)
        pools[g] = ([h[0] for h in hs], [h[2] for h in hs], set())

    def take(pool, lo, hi):
        lens, rs, used = pool
        a, b = bisect.bisect_left(lens, lo), bisect.bisect_right(lens, hi)
        if a >= b:
            return None
        for _ in range(20):
            j = rng.randrange(a, b)
            if j not in used:
                used.add(j)
                return rs[j]
        free = [j for j in range(a, b) if j not in used]
        if not free:
            return None
        j = rng.choice(free)
        used.add(j)
        return rs[j]

    out = []
    for a_row in ai:
        if n_pairs is not None and len(out) // 2 >= n_pairs:
            break
        la = lengths[a_row["path"]]
        lo, hi = la / tol, la * tol
        order = ("other", "ivypanda") if rng.random() < 0.5 else ("ivypanda", "other")
        h_row = take(pools[order[0]], lo, hi) or take(pools[order[1]], lo, hi)
        if h_row is None:
            continue
        lh = lengths[h_row["path"]]
        if max(la, lh) <= FULL_MAX_WORDS:
            win = None
        else:
            top = min(FULL_MAX_WORDS, int(0.9 * min(la, lh)))
            win = (rng.randint(min(WINDOW_MIN_WORDS, top), top), rng.random())
        k = len(out) // 2                   # numer pary (np. powtorka par przy douczaniu)
        out.append({**a_row, "window": win, "words": la, "pair": k})
        out.append({**h_row, "window": win, "words": lh, "pair": k})
    rng.shuffle(out)
    return out


def human_group(row):
    """Podgrupa ludzi do balansowania: IvyPanda dominuje korpus (~82%)."""
    return "ivypanda" if row["file"].startswith("ivypanda_") else "other"


def _bucket(key: str):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "val"
    return "test"


def split_essay_rows(rows, seed=0):
    train, val, test = [], [], []
    for row in rows:
        key = row.get("group") or f"{row['source']}/{row['file']}"     # parafraza AI -> podzial jej oryginalu
        part = _bucket(key)
        if part == "train":
            train.append(row)
        elif part == "val":
            val.append(row)
        else:
            test.append(row)
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def corpus_counts(rows=None):
    rows = rows if rows is not None else load_essay_rows()
    n_human = sum(1 for r in rows if r["generated"] == 0)
    n_ai = sum(1 for r in rows if r["generated"] == 1)
    by_source = {}
    for r in rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    return {"total": len(rows), "human": n_human, "ai": n_ai, "by_source": by_source}
