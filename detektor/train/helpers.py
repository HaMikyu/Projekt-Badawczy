import hashlib
import random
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


def load_essay_rows(min_words=80):
    rows = []
    for path in list_human_essays():
        text = read_essay(path)
        if len(text.split()) < min_words:
            continue
        rows.append({
            "text": text,
            "generated": 0,
            "source": "human",
            "file": path.name,
            "path": str(path),
        })
    for folder in list_ai_models():
        for path in sorted(folder.glob("*.txt")):
            text = read_essay(path)
            if len(text.split()) < min_words:
                continue
            rows.append({
                "text": text,
                "generated": 1,
                "source": folder.name,
                "file": path.name,
                "path": str(path),
            })
    return rows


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
        key = f"{row['source']}/{row['file']}"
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
