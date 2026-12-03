import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("DETEKTOR_ROOT", Path(__file__).resolve().parents[1]))
KEV_DIR = Path(os.environ.get("DETEKTOR_KEV_DIR", ROOT / "models" / "kev-0.8b"))
AI_THRESHOLD = 0.50
HUMAN_THRESHOLD = 0.30
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def load_models(progress=None):
    def step(name):
        if progress:
            progress(name)

    step("kev")
    kev = None
    ready = (KEV_DIR / "head.pt").is_file() or (KEV_DIR / "adapter_model.safetensors").is_file()
    if ready:
        kev = {"dir": str(KEV_DIR), "loaded": False, "note": "Kev jeszcze nie podpiety w app"}
    return {"kev": kev}


def verdict(p_ai):
    if p_ai >= AI_THRESHOLD:
        return "AI"
    if p_ai < HUMAN_THRESHOLD:
        return "HUMAN"
    return "UNSURE"


def compute_basic_stats(text):
    clean = text.strip()
    words = _WORD_RE.findall(clean.lower())
    sentences = [s for s in re.split(r"[.!?]+", clean) if s.strip()]
    paragraphs = [p.strip() for p in clean.splitlines() if p.strip()]
    return {
        "characters": len(clean),
        "characters_no_spaces": len("".join(clean.split())),
        "words": len(words),
        "unique_words": len(set(words)),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "reading_time_sec": round(len(words) / 3.5),
    }


def analyze_text(text, models):
    clean = text.strip()
    basic = compute_basic_stats(clean)
    warnings_list = []
    if models.get("kev") is None:
        warnings_list.append(
            "Brak lokalnego modelu Kev. Korpus jest w data/essays/; trening Kev-0.8B dopiero przed nami."
        )
    if basic["words"] < 150:
        warnings_list.append("Tekst ma mniej niz 150 slow - werdykt bedzie mniej pewny.")

    return {
        "combined": {
            "label": "UNSURE",
            "ai_percent": 0.0,
            "human_percent": 0.0,
            "confidence": 0.0,
            "source": "Kev niezaladowany",
        },
        "kev": None,
        "basic_stats": basic,
        "warnings": warnings_list,
    }
