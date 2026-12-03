import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AI_DIR = ROOT / "data" / "essays" / "ai"
HUMAN_DIR = ROOT / "data" / "essays" / "human"
EXTERNAL = ROOT / "data" / "external" / "ai_datasets"
MIN_WORDS = 80


def clean_spaces(text):
    text = str(text).replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slugify(text, fallback="essay"):
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text).lower()).strip("_")
    return (s[:80] or fallback)


def model_dir(name):
    path = AI_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_ai_text(text, model_name, stem, used=None):
    body = clean_spaces(text)
    if len(body.split()) < MIN_WORDS:
        return None
    folder = model_dir(model_name)
    if used is None:
        used = {p.name.lower() for p in folder.glob("*.txt")}
    base = slugify(stem, model_name)
    name = f"{base}.txt"
    n = 1
    while name.lower() in used or (folder / name).exists():
        n += 1
        name = f"{base}_{n}.txt"
    (folder / name).write_text(body + "\n", encoding="utf-8")
    used.add(name.lower())
    return folder / name


def content_hash(text):
    return hashlib.sha1(clean_spaces(text).encode("utf-8")).hexdigest()[:16]
