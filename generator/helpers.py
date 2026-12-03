import hashlib
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
AI_DIR = ROOT / "data" / "essays" / "ai"
HUMAN_DIR = ROOT / "data" / "essays" / "human"
EXTERNAL = ROOT / "data" / "external" / "ai_datasets"
STATE_DIR = ROOT / "generator" / "state"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MIN_WORDS = 80

# Tylko braki: Grok i swiezy Gemini (reszta z import_ai_datasets).
MODELS = {
    "grok": "x-ai/grok-4.3",
    "gemini-flash": "google/gemini-2.5-flash",
}

SYSTEM_PROMPT = (
    "You are a college student writing an academic essay. "
    "Write only the essay body. No title page, no references list, "
    "no markdown headings like #, no meta commentary."
)


def load_api_key():
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Brak OPENROUTER_API_KEY w .env")
    return key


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


def topic_from_human_filename(path: Path):
    stem = path.stem
    stem = re.sub(r"^(asap|persuade|ivypanda|studycorgi)_\d*_*", "", stem, flags=re.I)
    stem = re.sub(r"^\d+_", "", stem)
    return stem.replace("_", " ").strip() or "general academic topic"


def collect_topics(limit=None):
    topics = []
    files = sorted(HUMAN_DIR.glob("*.txt"))
    for path in files:
        topics.append((topic_from_human_filename(path), path.stem))
        if limit and len(topics) >= limit:
            break
    return topics


def openrouter_chat(api_key, model_id, user_prompt, max_tokens=1200, temperature=0.9):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/HaMikyu/Projekt-Badawczy",
        "X-Title": "DetektorAI essay gen",
    }
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    for attempt in range(5):
        r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=180)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if r.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]
    r.raise_for_status()
    return None


def essay_prompt(topic, target_words=450):
    return (
        f"Write a student essay of about {target_words} words on this topic:\n"
        f"{topic}\n\n"
        "Use a natural student voice, concrete examples, and a clear introduction, "
        "body, and conclusion."
    )


def content_hash(text):
    return hashlib.sha1(clean_spaces(text).encode("utf-8")).hexdigest()[:16]
