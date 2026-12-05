"""Audyt korpusu data/essays przed treningiem -> data/essays/.audit.json (czyta go load_essay_rows).

    python -m detektor.train.s1.audit_data

Wyklucza:
  - AI, ktore jest kopia ludzkiego eseju (>= 50% 8-gramow w jednym eseju ludzkim) - np. ludzka czesc BiScope
    zapisana jako biscope_essay_0..999, parafrazy prawie bez zmian;
  - duplikaty tresci (ten sam esej pod dwiema nazwami / w dwoch folderach) - zostaje pierwszy;
  - eseje pokrywajace sie z essays_2021 (test koncowy) w >= 30% 8-gramow (slug wylapuje tylko te same nazwy).
Grupuje:
  - parafrazy AI (20-50% 8-gramow z jednym esejem ludzkim) z ich oryginalem, zeby trafily do tego samego podzialu
    train/val/test.
8-gramy sa probkowane po hashu (niezaleznie od przesuniecia tekstu), wiec udzialy sa przyblizone.
"""
import hashlib
import json
import re
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from detektor.train.helpers import AUDIT_FILE, ESSAYS_DIR, FINAL_TEST_DIR, clean_essay, load_essay_rows, read_essay, row_text

COPY_AI = 0.5
PARAPHRASE_AI = 0.2
FINAL_TEST = 0.3
SAMPLE = 4                    # zostawiamy 8-gramy z hashem % SAMPLE == 0


def words(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).split()


def grams(ws):
    out = set()
    for i in range(max(1, len(ws) - 7)):
        h = zlib.crc32(" ".join(ws[i:i + 8]).encode())
        if h % SAMPLE == 0:
            out.add(h)
    return out


def rel(row):
    from pathlib import Path
    return Path(row["path"]).relative_to(ESSAYS_DIR).as_posix()


def main():
    t0 = time.time()
    rows = load_essay_rows(use_audit=False)
    print(f"wierszy: {len(rows)}", flush=True)

    def sig(row):
        ws = words(row_text(row))
        return hashlib.md5(" ".join(ws[:120]).encode()).hexdigest() if len(ws) >= 40 else None, grams(ws)

    excluded, group = {}, {}
    final = [grams(words(clean_essay(read_essay(p)))) for p in sorted(FINAL_TEST_DIR.glob("*.txt"))]
    fidx = defaultdict(list)
    for k, g in enumerate(final):
        for h in g:
            fidx[h].append(k)
    seen = {}

    def common(row, head, g):
        if head is not None:                                   # 1) duplikat tresci w tej samej klasie (pierwsze 120 slow);
            head = (row["generated"], head)                    #    ta sama tresc czlowiek/AI -> regula kopia_czlowieka (wylatuje AI)
            if head in seen:
                excluded[rel(row)] = f"duplikat:{seen[head]}"
            else:
                seen[head] = rel(row)
        c = Counter(k for h in g for k in fidx.get(h, ()))     # 2) essays_2021
        if c:
            k, n = c.most_common(1)[0]
            if n / max(1, len(final[k])) >= FINAL_TEST or n / max(1, len(g)) >= FINAL_TEST:
                excluded.setdefault(rel(row), f"essays_2021:{k}")

    # przebieg 1: AI (sygnatury zostaja w pamieci)
    ai = [r for r in rows if r["generated"] == 1]
    with ThreadPoolExecutor(8) as ex:
        ai_sigs = list(ex.map(sig, ai, chunksize=300))
    aidx = defaultdict(list)
    for i, (row, (head, g)) in enumerate(zip(ai, ai_sigs)):
        common(row, head, g)
        for h in g:
            aidx[h].append(i)
    print(f"AI: {len(ai)} ({time.time() - t0:.0f} s)", flush=True)

    # przebieg 2: ludzie strumieniem (3) AI vs ludzie
    hum = [r for r in rows if r["generated"] == 0]
    best = {}
    with ThreadPoolExecutor(8) as ex:
        for j, (row, (head, g)) in enumerate(zip(hum, ex.map(sig, hum, chunksize=500))):
            common(row, head, g)
            c = Counter(i for h in g for i in aidx.get(h, ()))
            for i, n in c.items():
                frac = n / max(1, len(ai_sigs[i][1]))
                if frac > best.get(i, (0, None))[0]:
                    best[i] = (frac, j)
            if (j + 1) % 40000 == 0:
                print(f"  ludzie {j + 1}/{len(hum)} ({time.time() - t0:.0f} s)", flush=True)
    n_para = 0
    for i, (frac, j) in best.items():
        if frac >= COPY_AI:
            excluded.setdefault(rel(ai[i]), f"kopia_czlowieka:{rel(hum[j])}:{frac:.2f}")
        elif frac >= PARAPHRASE_AI:
            group[rel(ai[i])] = f"{hum[j]['source']}/{hum[j]['file']}"
            n_para += 1

    reasons = Counter(v.split(":")[0] for v in excluded.values())
    by_src = Counter(r["source"] for r in rows if rel(r) in excluded)
    out = {"version": 1, "excluded": excluded, "group": group,
           "summary": {"rows": len(rows), "excluded": dict(reasons), "excluded_by_source": dict(by_src),
                       "paraphrase_groups": n_para}}
    AUDIT_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))
    print(f"zapisano {AUDIT_FILE} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
