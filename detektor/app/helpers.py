"""Detektor dla aplikacji: Kev-0.8B douczony na esejach (v5), ciecie i usrednianie jak w ewaluacji.

Werdykt dla CALEGO eseju = srednia p(AI) z okien (helpers.essay_windows: caly esej, jesli <= 330 slow, inaczej kolejne
okna z pelnych zdan). Progi z ewaluacji v5 (data/test_frontier/README.md): AI od 0.6 (FP 0.2% ludzi, 97.4% AI na
tescie v4); ponizej 0.3 CZLOWIEK; pomiedzy NIEPEWNE - tu wpada m.in. esej, w ktorym tylko jedno z dwoch okien
wyglada na AI (srednia ~0.5).
"""
import os
import re
import sys
import threading
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = APP_DIR.parent
PROJECT_DIR = PACKAGE_DIR.parent
ROOT = Path(os.environ.get("DETEKTOR_ROOT", PROJECT_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODELS_DIR = PACKAGE_DIR / "models"
KEV_DIR = Path(os.environ.get("DETEKTOR_KEV_DIR", MODELS_DIR / "kev-0.8b-essay-v5"))
FALLBACK_DIRS = [MODELS_DIR / "kev-0.8b-essay"]          # v4, gdy v5 nie ma na dysku

AI_THRESHOLD = 0.60
HUMAN_THRESHOLD = 0.30
MIN_WORDS = 150
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_LOCK = threading.Lock()                                  # jeden model na GPU - analizy po kolei


def _adapter_dir():
    for d in [KEV_DIR, *FALLBACK_DIRS]:
        if (d / "essay_head.pt").is_file() and (d / "adapter_model.safetensors").is_file():
            return d
    return None


def load_models(progress=None):
    if progress:
        progress("kev")
    d = _adapter_dir()
    if d is None:
        return {"ready": False, "kev": None, "name": None}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # baza Qwen jest w cache HF - bez sieci
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Kev-0.8B (NF4) wymaga karty NVIDIA z CUDA - nie znaleziono GPU.")
    from detektor.train.helpers import ensure_kev_on_path
    ensure_kev_on_path()
    from detektor.train.s1.kev4bit import load_trained
    tok, model, meta = load_trained(str(d))
    name = "Kev-0.8B v5" if d.name.endswith("-v5") else "Kev-0.8B v4"
    return {"ready": True, "kev": (tok, model), "name": name, "dir": str(d)}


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
        "words": len(words),
        "unique_words": len(set(words)),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "reading_time_sec": round(len(words) / 3.5) if words else 0,
    }


def score_windows(text, models):
    """-> [(tekst okna, p_AI)] dla oczyszczonego eseju."""
    from detektor.train.helpers import clean_essay, essay_windows
    from detektor.train.s1.evaluate import p_ai
    tok, model = models["kev"]
    clean = clean_essay(text) or text.strip()
    wins = essay_windows(clean)
    with _LOCK:
        return [(w, p_ai(tok, model, w)) for w in wins]


def analyze_text(text, models):
    clean = text.strip()
    basic = compute_basic_stats(clean)
    warnings_list = []
    if basic["words"] < MIN_WORDS:
        warnings_list.append(f"Tekst ma mniej niz {MIN_WORDS} slow - wynik bedzie mniej pewny.")
    if not models.get("ready"):
        warnings_list.append("Brak wag detektora w detektor/models/kev-0.8b-essay-v5 - werdykt niedostepny.")
        return {
            "combined": {"label": "UNSURE", "ai_percent": 0.0, "human_percent": 0.0, "confidence": 0.0,
                         "source": "Kev niezaladowany"},
            "windows": [], "basic_stats": basic, "warnings": warnings_list,
        }

    scored = score_windows(clean, models)
    p = sum(s for _, s in scored) / len(scored)
    label = verdict(p)
    if label == "UNSURE" and len(scored) > 1 and any(s >= AI_THRESHOLD for _, s in scored):
        warnings_list.append("Czesc fragmentow wyglada na AI, czesc na czlowieka - mozliwy tekst mieszany.")
    return {
        "combined": {
            "label": label,
            "ai_percent": round(100 * p, 1),
            "human_percent": round(100 * (1 - p), 1),
            "confidence": round(100 * max(p, 1 - p), 1),
            "source": f"{models['name']} · {len(scored)} fragm. · prog AI {AI_THRESHOLD:.0%}, czlowiek < {HUMAN_THRESHOLD:.0%}",
        },
        "windows": [{"words": len(w.split()), "ai_percent": round(100 * s, 1), "start": w[:90]} for w, s in scored],
        "basic_stats": basic,
        "warnings": warnings_list,
    }
