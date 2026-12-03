import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = ROOT / "data" / "essays" / "human"
SAMPLES_DIR = ROOT / "data" / "essays" / "samples_review"
MIN_WORDS = 80


def clean_spaces(text):
    text = str(text).replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slugify(text, fallback):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.lower()).strip("_")
    return (s[:80] or fallback)


def save_unique(text, prefix, stem, used):
    body = clean_spaces(text)
    if len(body.split()) < MIN_WORDS:
        return False
    base = slugify(stem, prefix)
    name = f"{prefix}_{base}.txt"
    n = 1
    while name.lower() in used or (HUMAN_DIR / name).exists():
        n += 1
        name = f"{prefix}_{base}_{n}.txt"
    (HUMAN_DIR / name).write_text(body + "\n", encoding="utf-8")
    used.add(name.lower())
    return True


def import_persuade():
    print("PERSUADE 2.0 (HuggingFace: nbroad/persuade_2.0 / fallback lokalny CSV)...")
    used = {p.name.lower() for p in HUMAN_DIR.glob("*.txt")}
    n = 0
    try:
        from datasets import load_dataset
        ds = load_dataset("nbroad/persuade_corpus_2.0", split="train")
        for i, row in enumerate(ds):
            text = row.get("full_text") or row.get("text") or ""
            eid = str(row.get("essay_id_comp") or row.get("essay_id") or i)
            if save_unique(text, "persuade", eid, used):
                n += 1
            if (i + 1) % 2000 == 0:
                print(f"  persuade {i + 1}, zapisano {n}")
        print(f"PERSUADE zapisano: {n}")
        return n
    except Exception as e:
        print(f"PERSUADE HF niedostepne: {e}")

    candidates = [
        ROOT / "data" / "external" / "persuade" / "persuade_2.0_human_scores_demo_id_github.csv",
        ROOT / "data" / "persuade_2.0_human_scores_demo_id_github.csv",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        col = "full_text" if "full_text" in df.columns else "text"
        idcol = "essay_id_comp" if "essay_id_comp" in df.columns else df.columns[0]
        for i, row in df.iterrows():
            if save_unique(row[col], "persuade", str(row[idcol]), used):
                n += 1
        print(f"PERSUADE z CSV zapisano: {n}")
        return n
    print("PERSUADE: brak danych")
    return 0


def import_asap():
    print("ASAP 2.0...")
    used = {p.name.lower() for p in HUMAN_DIR.glob("*.txt")}
    n = 0
    try:
        from datasets import load_dataset
        ds = load_dataset("LearningAgencyLab/asap-2.0", split="train")
        for i, row in enumerate(ds):
            text = row.get("full_text") or row.get("essay") or row.get("text") or ""
            eid = str(row.get("essay_id") or i)
            if save_unique(text, "asap", eid, used):
                n += 1
            if (i + 1) % 2000 == 0:
                print(f"  asap {i + 1}, zapisano {n}")
        print(f"ASAP zapisano: {n}")
        return n
    except Exception as e:
        print(f"ASAP HF niedostepne: {e}")

    for path in [
        ROOT / "data" / "external" / "asap" / "ASAP_2_Final_github_train.csv",
        ROOT / "data" / "ASAP_2_Final_github_train.csv",
    ]:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        col = "full_text" if "full_text" in df.columns else ("essay" if "essay" in df.columns else "text")
        idcol = "essay_id" if "essay_id" in df.columns else df.columns[0]
        for i, row in df.iterrows():
            if save_unique(row[col], "asap", str(row[idcol]), used):
                n += 1
        print(f"ASAP z CSV zapisano: {n}")
        return n
    print("ASAP: brak danych")
    return 0


def import_ivypanda():
    print("IvyPanda (HF qwedsacf/ivypanda-essays)...")
    used = {p.name.lower() for p in HUMAN_DIR.glob("*.txt")}
    n = 0
    try:
        from datasets import load_dataset
        ds = load_dataset("qwedsacf/ivypanda-essays", split="train")
        for i, row in enumerate(ds):
            text = row.get("TEXT") or row.get("text") or ""
            src = str(row.get("SOURCE") or i)
            stem = src.rstrip("/").split("/")[-1] or f"row{i}"
            if save_unique(text, "ivypanda", stem, used):
                n += 1
            if (i + 1) % 2000 == 0:
                print(f"  ivypanda {i + 1}, zapisano {n}")
        print(f"IvyPanda zapisano: {n}")
        return n
    except Exception as e:
        print(f"IvyPanda niedostepne: {e}")
        return 0


def write_samples():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "studycorgi": None,
        "persuade": "persuade_",
        "asap": "asap_",
        "ivypanda": "ivypanda_",
    }
    files = sorted(HUMAN_DIR.glob("*.txt"))
    for source, prefix in mapping.items():
        pick = None
        for path in files:
            name = path.name.lower()
            if prefix is None:
                if not name.startswith(("persuade_", "asap_", "ivypanda_")):
                    pick = path
                    break
            elif name.startswith(prefix):
                pick = path
                break
        if pick is None:
            print(f"sample {source}: brak")
            continue
        out = SAMPLES_DIR / f"{source}.txt"
        out.write_text(pick.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"sample {source}: {pick.name} -> {out.name}")


def main():
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    import_persuade()
    import_asap()
    import_ivypanda()
    write_samples()
    print(f"Razem human txt: {len(list(HUMAN_DIR.glob('*.txt')))}")


if __name__ == "__main__":
    main()
