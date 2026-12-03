import re
import urllib.request
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
HUMAN_DIR = ROOT / "data" / "essays" / "human"
SAMPLES_DIR = ROOT / "data" / "essays" / "samples_review"
EXTERNAL = ROOT / "data" / "external"
MIN_WORDS = 80

PERSUADE_URL = "https://raw.githubusercontent.com/scrosseye/persuade_corpus_2.0/main/persuade_2.0_human_scores_demo_id_github.csv"
ASAP_URL = "https://raw.githubusercontent.com/scrosseye/ASAP_2.0/main/ASAP_2_Final_github_train.csv"


def clean_spaces(text):
    text = str(text).replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slugify(text, fallback):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text).lower()).strip("_")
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


def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1000:
        print(f"  mam juz {dest.name}")
        return dest
    print(f"  pobieram {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def import_csv(path, prefix, text_cols, id_cols):
    used = {p.name.lower() for p in HUMAN_DIR.glob("*.txt")}
    df = pd.read_csv(path)
    col = next((c for c in text_cols if c in df.columns), None)
    idcol = next((c for c in id_cols if c in df.columns), df.columns[0])
    if col is None:
        print(f"{prefix}: brak kolumny tekstu w {list(df.columns)[:12]}")
        return 0
    n = 0
    for i, row in df.iterrows():
        if save_unique(row[col], prefix, str(row[idcol]), used):
            n += 1
        if (i + 1) % 2000 == 0:
            print(f"  {prefix} {i + 1}/{len(df)}, zapisano {n}")
    print(f"{prefix} zapisano: {n}")
    return n


def import_persuade():
    print("PERSUADE 2.0...")
    path = download(PERSUADE_URL, EXTERNAL / "persuade" / "persuade_2.0.csv")
    return import_csv(path, "persuade", ["full_text", "text"], ["essay_id_comp", "essay_id"])


def import_asap():
    print("ASAP 2.0...")
    path = download(ASAP_URL, EXTERNAL / "asap" / "asap_train.csv")
    return import_csv(path, "asap", ["full_text", "essay", "text"], ["essay_id", "essay_id_comp"])


def import_ivypanda():
    print("IvyPanda (HF qwedsacf/ivypanda-essays)...")
    used = {p.name.lower() for p in HUMAN_DIR.glob("*.txt")}
    n = 0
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
