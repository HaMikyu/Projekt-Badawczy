"""Douczanie v5: start z adaptera v4, trudne eseje AI (Grok, Claude Opus, eleganckie) + pary tematyczne + powtorka.

    python -m detektor.train.s1.train_v5 --dry      # tylko sklad danych (bez GPU)
    python -m detektor.train.s1.train_v5 --score    # GPU: v4 ocenia nowe eseje AI -> v4_scores.json (trudne przyklady)
    python -m detektor.train.s1.train_v5            # trening (start albo wznowienie od last.ckpt)
    python -m detektor.train.s1.train_v5 --fresh

Po co: v4 przepuszczal eleganckie eseje humanistyczne nieznanych rodzin (Grok 4.7: 1/17, adversarial_elegant 9/20).
Dane treningu:
  - ai_elegant (gen_elegant.py; Grok 4.6/4.7, Claude Opus, wczesniej inne): eseje "i...." pisane na tytul ludzkiego
    eseju IvyPanda -> para z DOKLADNIE tym esejem (ten sam temat, roznica tylko w autorze), dalsze powtorki z innymi
    ludzmi humanistycznymi; eseje "t..." (100 tematow) -> ludzie humanistyczni; podzial train/val: tytuly IvyPanda
    po podziale czlowieka (v4), tematy "t" po temacie (VAL_TOPICS odlozonych);
  - ai_ivypanda (import_ivypanda_llm.py; chatgpt/deepseek/llama/mistral na tytulach IvyPanda): IVY_TRAIN par z
    dokladnym czlowiekiem, llama czesciej, najwyzej IVY_PER_HUMAN par na czlowieka;
  - trudne przyklady: esej, ktory v4 przepuszcza (p < 0.5 w v4_scores.json), wchodzi czesciej;
  - powtorka: REPLAY_PAIRS par z treningu v4 (ten sam podzial i pary co v4), slabe zrodla czesciej.
Walidacja: DWA zbiory - walidacja v4 (nie zepsuc starego) i trudny (eleganckie z odlozonych tematow/tytulow + pary
ivypanda val); val_loss = srednia obu, z niej wybor checkpointu i early stopping. Test: test v4 (evaluate.py) +
data/test_frontier (score_frontier.py; adversarial_elegant_v2 ma tematy i modele spoza treningu).
Adapter v4 zostaje bez zmian; v5 zapisuje sie do detektor/models/kev-0.8b-essay-v5.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from detektor.train.helpers import (
    ESSAYS_DIR, FULL_MAX_WORDS, MODELS_DIR, RUNS_DIR, WINDOW_MIN_WORDS, corpus_counts, ensure_kev_on_path,
    essay_lengths, gpu_callback, load_essay_rows, pair_by_length, split_essay_rows,
)
from detektor.train.s1.datamodule import EssayDataModule
from detektor.train.s1.gen_elegant import ELEGANT_DIR, TEST_KW, TOPICS, topic_id
from detektor.train.s1.module import KevEssayModule
from detektor.train.s1.train import (
    ACCUMULATE, BATCH_SIZE, MAX_BRANCH, MAX_STATE, RUN, SAVE_EVERY_STEPS, TEST_PAIRS, VAL_PAIRS, Progress,
    load_tokenizer,
)

RUN_NAME = "kev08_essay_v5"
INIT_ADAPTER = MODELS_DIR / "kev-0.8b-essay"          # v4
OUT_ADAPTER = MODELS_DIR / "kev-0.8b-essay-v5"
IVY_DIR = ESSAYS_DIR / "ai_ivypanda"
LR = 1e-5                     # douczanie: polowa LR z v4
REPLAY_PAIRS = 7000
WEAK_SOURCES = {"llama": 2.5, "claude-sonnet": 2.5}   # waga losowania par powtorki (reszta 1.0)
IVY_TRAIN, IVY_VAL = 1500, 60      # v4 lapie 100% z nich (stare modele) - tylko kontrola tematu, nie rozwadniac
IVY_WEIGHT = {"llama": 2.5}
IVY_PER_HUMAN = 2             # tytulow w train jest tylko ~2,4 tys. - najwyzej 2 eseje AI (rozne) na czlowieka
REPEAT_MISSED, REPEAT_CAUGHT, REPEAT_UNKNOWN = 3, 1, 2     # eleganckie: ile par (v4 przepuscil / zlapal / brak oceny)
IVY_REPEAT_MISSED = 2
VAL_TOPICS = 15               # tyle tematow "t" (ze 100) tylko do walidacji
VAL_EVERY_STEPS = 700
SEED = 5

HUMANITIES = re.compile(
    r"\b(?:philosoph|ethic|moral|kant|plato|aristotle|socrat|nietzsche|descartes|hegel|marx|rousseau|locke|hobbes|"
    r"existential|metaphys|epistem|aesthetic|beauty|virtue|justice|freedom|liberty|truth|conscious|"
    r"literat|novel|poem|poet|shakespeare|hamlet|tragedy|comedy|narrat|fiction|story|stories|"
    r"author|writer|dickens|austen|orwell|kafka|tolstoy|dostoevsk|homer|odyssey|iliad|dante|milton|chaucer|"
    r"painting|painter|music|symphony|opera|film|cinema|architect|theat|drama|myth|religio|faith|church|"
    r"bible|christian|islam|buddh|histor|ancient|medieval|renaissance|enlightenment|revolution|"
    r"empire|roman|greek|civilization|culture|language|linguist|identity|democra)"
    r"|\b(?:art|arts|artist|artists|war|wars|god|gods|mind|minds|soul|love|death)\b"
)


def humanities(row):
    stem = row["file"][:-4]
    stem = stem[len("ivypanda_"):] if stem.startswith("ivypanda_") else stem
    return bool(HUMANITIES.search(stem.replace("-", " ").replace("_", " ")))


def rel(path):
    return Path(path).relative_to(ESSAYS_DIR).as_posix()


def _row(path, source, **kw):
    return {"generated": 1, "source": source, "file": path.name, "path": str(path), "min_words": 80, "group": None, **kw}


def load_elegant_rows(val_topics):
    """ai_elegant -> wiersze z polami split (train/val) i human (sciezka wzgledna dokladnego czlowieka albo None)."""
    rows = []
    for path in sorted(ELEGANT_DIR.glob("*/*.txt")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        t = topic_id(path)
        split = meta.get("split") or ("val" if t in val_topics else "train")
        rows.append(_row(path, "elegant-" + path.parent.name, topic=t, split=split, human=meta.get("human")))
    return rows


def load_ivy_rows():
    rows = []
    for path in sorted(IVY_DIR.glob("*/*.txt")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if TEST_KW.search(meta["title"]):
            continue
        rows.append(_row(path, "ivy-" + meta["model"], split=meta["split"], human=meta["human"]))
    return rows


def weighted_order(items, weight, rng):
    return sorted(items, key=lambda x: -rng.random() ** (1.0 / weight(x)))      # Efraimidis-Spirakis


def ivy_sample(rows, split, n, seed):
    """n esejow z czesci split, wazone po modelu, najwyzej IVY_PER_HUMAN na czlowieka (deterministycznie)."""
    rng = random.Random(seed)
    cand = [r for r in rows if r["split"] == split]
    out, used = [], Counter()
    for r in weighted_order(cand, lambda r: IVY_WEIGHT.get(r["source"][4:], 1.0), rng):
        if used[r["human"]] < IVY_PER_HUMAN:
            used[r["human"]] += 1
            out.append(r)
            if len(out) == n:
                break
    return out


def score_pool(ivy_rows=None):
    """Nowe eseje AI, ktore v4 ocenia przed treningiem (trudne przyklady)."""
    ivy_rows = load_ivy_rows() if ivy_rows is None else ivy_rows
    val_topics = set(random.Random(SEED).sample(range(len(TOPICS)), VAL_TOPICS))
    return (load_elegant_rows(val_topics) + ivy_sample(ivy_rows, "train", IVY_TRAIN, SEED)
            + ivy_sample(ivy_rows, "val", IVY_VAL, SEED + 1))


def by_pair(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    return [p for p in pairs.values() if len(p) == 2]


def replay(train_rows, n, rng):
    def w(p):
        ai = next(r for r in p if r["generated"] == 1)
        return WEAK_SOURCES.get(ai["source"], 1.0)
    keyed = weighted_order(by_pair(train_rows), w, rng)
    return [r for p in keyed[:n] for r in p]


def exact_pair(ai, human, lengths, rng, tag):
    """Para z dokladnym czlowiekiem (dlugosci moga sie roznic): obie <= FULL_MAX_WORDS i +-20% -> cale; inaczej obie
    jako okno tej samej dlugosci (< krotszego eseju, wiec oba sa fragmentami) z tego samego wzglednego miejsca."""
    la, lh = lengths[ai["path"]], lengths[human["path"]]
    if min(la, lh) < 120:
        return []
    if max(la, lh) <= FULL_MAX_WORDS and max(la, lh) <= 1.2 * min(la, lh):
        win = None
    else:
        top = min(FULL_MAX_WORDS, int(0.9 * min(la, lh)))
        win = (rng.randint(min(WINDOW_MIN_WORDS, top), top), rng.random())
    return [{**ai, "window": win, "words": la, "pair": tag}, {**human, "window": win, "words": lh, "pair": tag}]


def pool_pairs(ai_rows, pool, lengths, seed, tag):
    """Kazdy esej AI raz, z czlowiekiem z puli (pair_by_length) -> (pary, pula bez uzytych ludzi)."""
    part = pair_by_length(ai_rows + pool, lengths, seed=seed)
    used = {r["path"] for r in part if r["generated"] == 0}
    for r in part:
        r["pair"] = f"{tag}_{r['pair']}"
    return part, [h for h in pool if h["path"] not in used]


def repeats(row, scores, train):
    if not train:
        return 1
    p = scores.get(rel(row["path"]))
    if row["source"].startswith("ivy-"):
        return IVY_REPEAT_MISSED if p is not None and p < 0.5 else 1
    if p is None:
        return REPEAT_UNKNOWN
    return REPEAT_MISSED if p < 0.5 else REPEAT_CAUGHT


def hard_pairs(ai_rows, humans_by_rel, hum_pool, lengths, scores, train, seed):
    """Pierwsza para: dokladny czlowiek (jesli jest), kolejne powtorki: inni ludzie humanistyczni."""
    rng = random.Random(seed)
    out, rest = [], defaultdict(list)            # rest[k] = eseje AI do sparowania z pula w k-tej rundzie
    for i, a in enumerate(ai_rows):
        k0 = 0
        h = humans_by_rel.get(a.get("human"))
        if h is not None:
            pair = exact_pair(a, h, lengths, rng, f"x{seed}_{i}")
            out += pair
            k0 = 1 if pair else 0
        for k in range(k0, repeats(a, scores, train)):
            rest[k].append(a)
    pool = list(hum_pool)
    for k in sorted(rest):
        part, pool = pool_pairs(rest[k], pool, lengths, seed + 10 + k, f"p{seed}_{k}")
        out += part
    return out


def scores_path():
    return RUNS_DIR / RUN_NAME / "v4_scores.json"


def load_scores():
    p = scores_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def build(tok):
    rows = load_essay_rows()
    v4 = EssayDataModule(tok, max_state=MAX_STATE, batch_size=BATCH_SIZE, rows=rows,
                         val_pairs=VAL_PAIRS, test_pairs=TEST_PAIRS)
    v4.setup()                                  # identyczny podzial i pary jak w v4 (te same wiersze i seedy)
    rng = random.Random(SEED)
    scores = load_scores()

    rep = replay(v4.train_rows, REPLAY_PAIRS, rng)
    taken = {r["path"] for r in rep + v4.val_rows + v4.test_rows if r["generated"] == 0}
    humans = [r for r in rows if r["generated"] == 0]
    humans_by_rel = {rel(r["path"]): r for r in humans}
    h_train, h_val, h_test = split_essay_rows(humans)
    test_humans, val_humans = {r["path"] for r in h_test}, {r["path"] for r in h_val}

    pool = score_pool()
    el = [r for r in pool if r["source"].startswith("elegant-")]
    ivy = [r for r in pool if r["source"].startswith("ivy-")]
    # dokladny czlowiek tylko z tej samej czesci podzialu (nigdy z testu v4)
    for r in el + ivy:
        h = humans_by_rel.get(r.get("human"))
        if h is not None and (h["path"] in test_humans or r["split"] == "train" and h["path"] in val_humans):
            r["human"] = None
    exact = {r["human"] for r in el + ivy if r.get("human")}
    hum_train = [r for r in h_train if humanities(r) and r["path"] not in taken and rel(r["path"]) not in exact]
    hum_val = [r for r in h_val if humanities(r) and r["path"] not in taken and rel(r["path"]) not in exact]
    lengths = essay_lengths(rows + el + ivy)

    tr_hard = hard_pairs([r for r in el + ivy if r["split"] == "train"], humans_by_rel, hum_train, lengths, scores,
                         True, seed=100)
    va_hard = hard_pairs([r for r in el + ivy if r["split"] == "val"], humans_by_rel, hum_val, lengths, scores,
                         False, seed=200)

    train = rep + tr_hard
    rng.shuffle(train)
    ai_of = lambda rs: Counter(r["source"] for r in rs if r["generated"] == 1)
    missed = [r for r in el if scores.get(rel(r["path"]), 1.0) < 0.5]
    info = {
        "replay_pairs": len(rep) // 2,
        "replay_ai_sources": ai_of(rep),
        "hard_pairs": {"train": len(tr_hard) // 2, "val": len(va_hard) // 2},
        "hard_train_ai_sources": ai_of(tr_hard),
        "hard_val_ai_sources": ai_of(va_hard),
        "exact_human_pairs": {"train": sum(str(r["pair"]).startswith("x") for r in tr_hard) // 2,
                              "val": sum(str(r["pair"]).startswith("x") for r in va_hard) // 2},
        "v4_scores": {"ocenionych": len(scores), "eleganckie przepuszczone przez v4": len(missed),
                      "eleganckie": len(el)},
        "humanities_humans": {"train_pool": len(hum_train), "val_pool": len(hum_val)},
    }
    return train, [v4.val_rows, va_hard], v4.test_rows, info


class V5DataModule(EssayDataModule):
    def __init__(self, *a, val_sets=(), **kw):
        super().__init__(*a, **kw)
        self.val_sets = list(val_sets)

    def val_dataloader(self):
        return [self._loader(rows, False) for rows in self.val_sets]


def score_main():
    """v4 ocenia nowe eseje AI (cale eseje, ciecie jak w aplikacji). Wznawialne: ocenione sa pomijane."""
    from detektor.train.helpers import clean_essay, essay_windows, read_essay
    from detektor.train.s1.evaluate import p_ai
    from detektor.train.s1.kev4bit import load_trained

    scores = load_scores()
    todo = [r for r in score_pool() if rel(r["path"]) not in scores]
    print(f"do oceny {len(todo)} (juz ocenionych {len(scores)})", flush=True)
    if not todo:
        return
    tok, model, _ = load_trained(str(INIT_ADAPTER))
    out = scores_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(todo, 1):
        ps = [p_ai(tok, model, w) for w in essay_windows(clean_essay(read_essay(Path(r["path"]))))]
        scores[rel(r["path"])] = round(sum(ps) / len(ps), 4)
        if i % 200 == 0 or i == len(todo):
            out.write_text(json.dumps(scores), encoding="utf-8")
            print(f"{i}/{len(todo)}", flush=True)
    by_src = defaultdict(list)
    for r in score_pool():
        p = scores.get(rel(r["path"]))
        if p is not None:
            by_src[r["source"]].append(p >= 0.5)
    for s, v in sorted(by_src.items()):
        print(f"  {s:36} v4 wykrywa {sum(v)}/{len(v)} = {sum(v) / len(v):.0%}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()

    ensure_kev_on_path()
    if args.score:
        return score_main()
    out_dir = RUNS_DIR / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(RUN)
    train, vals, test, info = build(tok)

    dm = V5DataModule(tok, max_state=MAX_STATE, batch_size=BATCH_SIZE, val_sets=vals)
    n_val = max(1, round(len(train) / (VAL_EVERY_STEPS * ACCUMULATE)))
    val_every = len(train) // n_val // ACCUMULATE * ACCUMULATE
    dm.train_rows, dm.val_rows, dm.test_rows = train[: val_every * n_val], vals[0], test
    info["split"] = {k: corpus_counts(v) for k, v in (("train", dm.train_rows), ("val_v4", vals[0]),
                                                       ("val_hard", vals[1]), ("test", test))}
    (out_dir / "corpus.json").write_text(json.dumps(info, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(info, indent=1, default=dict), flush=True)
    print(f"train {len(dm.train_rows)} | val v4 {len(vals[0])} + trudny {len(vals[1])} | "
          f"{len(dm.train_rows) // ACCUMULATE} krokow, walidacja co {val_every // ACCUMULATE} ({n_val}x)", flush=True)
    if args.dry:
        return

    module = KevEssayModule(run=RUN, lr=LR, max_state=MAX_STATE, max_branch=MAX_BRANCH, init_adapter=str(INIT_ADAPTER))
    best_cb = ModelCheckpoint(dirpath=str(out_dir / "checkpoints"), filename="best-{step}-{val_loss:.4f}",
                              monitor="val_loss", mode="min", save_top_k=1)
    last_cb = ModelCheckpoint(dirpath=str(out_dir / "checkpoints"), filename="last", every_n_train_steps=SAVE_EVERY_STEPS,
                              save_top_k=1, monitor=None, enable_version_counter=False)
    cbs = [best_cb, last_cb, EarlyStopping(monitor="val_loss", mode="min", patience=3), Progress()]
    gcb = gpu_callback()
    if gcb is not None:
        cbs.append(gcb)
    trainer = L.Trainer(
        default_root_dir=str(out_dir), logger=CSVLogger(str(out_dir), name="logs"), max_epochs=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else 32, accumulate_grad_batches=ACCUMULATE,
        gradient_clip_val=1.0, log_every_n_steps=10, val_check_interval=val_every, num_sanity_val_steps=2,
        enable_progress_bar=False, callbacks=cbs, enable_checkpointing=True,
    )
    last = out_dir / "checkpoints" / "last.ckpt"
    ckpt = str(last) if last.exists() and not args.fresh else None
    print("wznawiam od", ckpt or "adaptera v4", flush=True)
    # Walidacja PRZED douczaniem = punkt odniesienia v4 na tych samych dwoch zbiorach
    if ckpt is None:
        trainer.validate(module, datamodule=dm, verbose=False)
        m = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items() if k.startswith("val_")}
        print("v4 przed douczaniem:", m, flush=True)
    trainer.fit(module, datamodule=dm, ckpt_path=ckpt)

    best = best_cb.best_model_path or None
    print("najlepszy checkpoint:", best, flush=True)
    if best:
        state = torch.load(best, map_location="cpu", weights_only=False)["state_dict"]
        module.load_state_dict(state, strict=False)
        print("wczytano najlepsze wagi (brakujace klucze to baza NF4):", len(state), "tensorow", flush=True)
    saved = module.save_adapter(OUT_ADAPTER)
    print("zapisano adapter:", saved, flush=True)


if __name__ == "__main__":
    main()
