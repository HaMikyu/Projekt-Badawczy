from pathlib import Path
import json
import time

from helpers import (
    MODELS,
    STATE_DIR,
    collect_topics,
    essay_prompt,
    load_api_key,
    openrouter_chat,
    save_ai_text,
)


# OpenRouter tylko na modele, ktorych prawie nie ma w publicznych datasetach.
# GPT/Claude/Llama/Mistral bierz z generator/import_ai_datasets.py
PER_MODEL = 50
TARGET_WORDS = 450
SLEEP = 0.5
ONLY_MODELS = ["grok", "gemini-flash"]


def state_path(model_name):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return STATE_DIR / f"{model_name}.json"


def load_state(model_name):
    path = state_path(model_name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"done_stems": [], "ok": 0, "fail": 0}


def save_state(model_name, state):
    state_path(model_name).write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def generate_for_model(api_key, model_name, model_id, topics):
    state = load_state(model_name)
    done = set(state.get("done_stems", []))
    used = None
    print(f"=== {model_name} ({model_id}) lim={PER_MODEL}, juz={len(done)} ===")
    for topic, stem in topics:
        if len(done) >= PER_MODEL:
            break
        if stem in done:
            continue
        prompt = essay_prompt(topic, TARGET_WORDS)
        try:
            text = openrouter_chat(api_key, model_id, prompt)
            path = save_ai_text(text, model_name, stem, used)
            if path is None:
                state["fail"] = state.get("fail", 0) + 1
                print(f"  skip krotki: {stem}")
            else:
                state["ok"] = state.get("ok", 0) + 1
                print(f"  ok {state['ok']}/{PER_MODEL}: {path.name}")
            done.add(stem)
            state["done_stems"] = list(done)
            save_state(model_name, state)
        except Exception as e:
            state["fail"] = state.get("fail", 0) + 1
            save_state(model_name, state)
            print(f"  err {stem}: {e}")
            time.sleep(2)
        time.sleep(SLEEP)
    print(f"koniec {model_name}: ok={state.get('ok')} fail={state.get('fail')}")


def main():
    api_key = load_api_key()
    topics = collect_topics(limit=max(PER_MODEL * 3, 200))
    print(f"tematy z human: {len(topics)}")
    print(f"OpenRouter tylko: {ONLY_MODELS} x {PER_MODEL}")
    for name in ONLY_MODELS:
        model_id = MODELS[name]
        generate_for_model(api_key, name, model_id, topics)


if __name__ == "__main__":
    main()
