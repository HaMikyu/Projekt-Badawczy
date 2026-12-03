from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
ESSAYS_DIR = PROJECT_DIR / "data" / "essays"
HUMAN_DIR = ESSAYS_DIR / "human"
AI_DIR = ESSAYS_DIR / "ai"
SAMPLES_DIR = ESSAYS_DIR / "samples_review"
MODELS_DIR = PACKAGE_DIR / "models"


def model_slug_to_dir(model_slug: str) -> str:
    return model_slug.replace("/", "__")


def list_human_essays():
    return sorted(HUMAN_DIR.glob("*.txt"))


def list_ai_models():
    if not AI_DIR.is_dir():
        return []
    return sorted([p for p in AI_DIR.iterdir() if p.is_dir()])


def list_ai_essays(model_slug: str):
    folder = AI_DIR / model_slug_to_dir(model_slug)
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.txt"))


def read_essay(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()
