from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

from helpers import AI_DIR, EXTERNAL, save_ai_text, slugify


def norm_label(model):
    s = str(model or "unknown").lower().strip()
    s = s.replace(" ", "-").replace("_", "-")
    if s in ("human", "0", "student", "real"):
        return None
    if "gpt-4o" in s or "gpt4o" in s or "omni" in s:
        return "gpt-4o"
    if "gpt-3.5" in s or "gpt3.5" in s or s == "gpt":
        return "gpt-3.5"
    if "gpt-4" in s or "gpt4" in s or "gpt-prompt" in s or "gpt-semantic" in s or "gpt-writing" in s:
        return "gpt-4"
    if "haiku" in s:
        return "claude-haiku"
    if "sonnet" in s:
        return "claude-sonnet"
    if "opus" in s:
        return "claude-opus"
    if "claude" in s:
        return "claude"
    if "gemini" in s:
        return "gemini"
    if "llama" in s:
        return "llama"
    if "mistral" in s or "mixtral" in s:
        return "mistral"
    if "grok" in s:
        return "grok"
    if "command" in s:
        return "command-r"
    if "yandex" in s:
        return "yandexgpt"
    if "gigachat" in s:
        return "gigachat"
    return slugify(s, "unknown-llm")


def used_for(model):
    folder = AI_DIR / model
    if folder.exists():
        return {p.name.lower() for p in folder.glob("*.txt")}
    return set()


def import_rip():
    print("RIP train.parquet...")
    path = hf_hub_download(
        repo_id="ShantanuT01/RIP-Dataset",
        filename="train.parquet",
        repo_type="dataset",
        local_dir=EXTERNAL / "rip",
    )
    df = pd.read_parquet(path)
    n = 0
    buckets = {}
    for i, row in df.iterrows():
        model = norm_label(row.get("model"))
        if model is None:
            continue
        if model not in buckets:
            buckets[model] = used_for(model)
        if save_ai_text(row["text"], model, f"rip_{i}", buckets[model]):
            n += 1
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{len(df)}, AI={n}")
    print(f"RIP AI: {n}")
    return n


def import_ghostbuster():
    print("Ghostbuster...")
    from datasets import load_dataset

    n = 0
    buckets = {}
    names = ["claude", "gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "human"]
    ds = load_dataset("polsci/ghostbuster-essay-cleaned")
    for split, data in ds.items():
        for i, row in enumerate(data):
            lab = row["label"]
            if isinstance(lab, int):
                lab = names[lab] if lab < len(names) else str(lab)
            model = norm_label(lab)
            if model is None:
                continue
            if model not in buckets:
                buckets[model] = used_for(model)
            stem = f"ghost_{row.get('ID', i)}_{Path(str(row.get('filename', i))).stem}"
            if save_ai_text(row["text"], model, stem, buckets[model]):
                n += 1
    print(f"Ghostbuster AI: {n}")
    return n


def import_artnitolog():
    print("artnitolog llm-generated-texts...")
    from datasets import load_dataset

    n = 0
    buckets = {}
    ds = load_dataset("artnitolog/llm-generated-texts")
    data = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    cols = data.column_names
    skip = {"dataset_name", "id", "prompt", "human"}
    model_cols = [c for c in cols if c.lower() not in skip]
    print(f"  model cols: {model_cols}")
    for i, row in enumerate(data):
        if str(row.get("dataset_name", "essay")).lower() not in ("essay", "essays", ""):
            # bierzemy tez inne jesli essay pusty, ale prefer essay
            if "essay" in set(data["dataset_name"]) and str(row.get("dataset_name")).lower() != "essay":
                continue
        for col in model_cols:
            text = row.get(col)
            if not isinstance(text, str) or not text.strip():
                continue
            model = norm_label(col)
            if model is None:
                continue
            if model not in buckets:
                buckets[model] = used_for(model)
            if save_ai_text(text, model, f"artni_{row.get('id', i)}_{col}", buckets[model]):
                n += 1
        if (i + 1) % 500 == 0:
            print(f"  {i+1}, AI={n}")
    print(f"artnitolog AI: {n}")
    return n


def import_dactyl():
    print("DACTYL...")
    from datasets import load_dataset

    n = 0
    buckets = {}
    ds = load_dataset("ShantanuT01/DACTYL")
    split_name = list(ds.keys())[0]
    data = ds[split_name]
    cols = data.column_names
    print(f"  cols={cols}")
    text_col = next((c for c in ("text", "essay", "content", "generated_text") if c in cols), None)
    label_col = next((c for c in ("label", "source", "model", "generator", "type", "is_human") if c in cols), None)
    domain_col = "domain" if "domain" in cols else None
    for i, row in enumerate(data):
        if domain_col:
            dom = str(row.get(domain_col, "")).lower()
            if "essay" not in dom and "student" not in dom and "writing" not in dom:
                continue
        if text_col is None:
            break
        text = row.get(text_col) or ""
        raw = row.get(label_col) if label_col else "dactyl-llm"
        if label_col and str(raw).lower() in ("human", "0", "student", "true") and "is_human" in (label_col or ""):
            continue
        if str(raw).lower() in ("human", "0", "student"):
            continue
        # binary labels: 1=AI often
        if isinstance(raw, (int, float)) and int(raw) == 0:
            continue
        model = norm_label(raw) if not isinstance(raw, (int, float)) else "dactyl-llm"
        if model is None:
            continue
        if isinstance(raw, (int, float)) and int(raw) == 1:
            model = "dactyl-llm"
        if model not in buckets:
            buckets[model] = used_for(model)
        if save_ai_text(text, model, f"dactyl_{i}", buckets[model]):
            n += 1
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}, AI={n}")
    print(f"DACTYL AI: {n}")
    return n


def import_biscope():
    print("BiScope essay files...")
    n = 0
    buckets = {}
    files = list_repo_files("HanxiGuo/BiScope_Data", repo_type="dataset")
    essay_files = [f for f in files if "essay" in f.lower() and f.endswith((".json", ".jsonl", ".csv", ".parquet", ".txt"))]
    print(f"  essay files: {len(essay_files)}")
    for fname in essay_files:
        low = fname.lower()
        if "human" in low:
            continue
        model = "biscope-llm"
        for key in ("gpt-3.5", "gpt-4", "claude-3-sonnet", "claude-3-opus", "gemini"):
            if key in low or key.replace("-", "") in low.replace("-", ""):
                model = norm_label(key) or key
                break
        if "gpt-3.5" in low or "gpt3.5" in low:
            model = "gpt-3.5"
        elif "gpt-4" in low:
            model = "gpt-4"
        elif "sonnet" in low:
            model = "claude-sonnet"
        elif "opus" in low:
            model = "claude-opus"
        elif "gemini" in low:
            model = "gemini"
        try:
            path = hf_hub_download(
                repo_id="HanxiGuo/BiScope_Data",
                filename=fname,
                repo_type="dataset",
                local_dir=EXTERNAL / "biscope",
            )
        except Exception as e:
            print(f"  skip {fname}: {e}")
            continue
        if model not in buckets:
            buckets[model] = used_for(model)
        p = Path(path)
        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
        elif p.suffix == ".csv":
            df = pd.read_csv(p)
        elif p.suffix == ".jsonl":
            df = pd.read_json(p, lines=True)
        elif p.suffix == ".json":
            df = pd.read_json(p)
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if save_ai_text(text, model, f"biscope_{p.stem}", buckets[model]):
                n += 1
            continue
        text_col = next((c for c in df.columns if str(c).lower() in ("text", "content", "essay", "ai_text", "generated")), df.columns[0])
        for i, row in df.iterrows():
            if save_ai_text(row[text_col], model, f"biscope_{p.stem}_{i}", buckets[model]):
                n += 1
        print(f"  {fname} -> {model}, total AI={n}")
    print(f"BiScope AI: {n}")
    return n


def import_daigt_hf():
    print("DAIGT / related HF sets...")
    from datasets import load_dataset

    n = 0
    buckets = {}
    candidates = [
        ("Nicebird/LLM-Generated-Student-Essays", None),
        ("Ateeqq/AI-and-Human-Generated-Text", None),
        ("andythetechnerd03/AI-Human-Text-Detection", None),
        ("Hello-SimpleAI/HC3", "all"),
        ("qqii/essays", None),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, cfg) if cfg else load_dataset(repo)
        except Exception as e:
            print(f"  skip {repo}: {e}")
            continue
        print(f"  loaded {repo}: {ds}")
        for split, data in ds.items():
            cols = data.column_names
            text_col = next((c for c in ("text", "essay", "answer", "chatgpt_answers", "machine_text", "generated") if c in cols), None)
            label_col = next((c for c in ("label", "source", "model", "generator") if c in cols), None)
            if text_col is None and "chatgpt_answers" in cols:
                text_col = "chatgpt_answers"
            for i, row in enumerate(data):
                val = row.get(text_col) if text_col else None
                texts = val if isinstance(val, list) else [val]
                raw = row.get(label_col) if label_col else "hf-llm"
                if isinstance(raw, (int, float)) and int(raw) == 0:
                    continue
                if str(raw).lower() in ("human", "0", "student"):
                    continue
                model = norm_label(raw) if not isinstance(raw, (int, float)) else "hf-llm"
                if isinstance(raw, (int, float)) and int(raw) == 1:
                    model = "hf-llm"
                if model is None:
                    continue
                if model not in buckets:
                    buckets[model] = used_for(model)
                for j, text in enumerate(texts):
                    if not isinstance(text, str):
                        continue
                    if save_ai_text(text, model, f"{slugify(repo)}_{split}_{i}_{j}", buckets[model]):
                        n += 1
                if (i + 1) % 5000 == 0:
                    print(f"  {repo} {split} {i+1}, AI={n}")
        print(f"  {repo} partial AI={n}")
    print(f"DAIGT/HF extra AI: {n}")
    return n


def count_ai():
    total = 0
    for folder in sorted(AI_DIR.glob("*")):
        if folder.is_dir():
            c = len(list(folder.glob("*.txt")))
            if c:
                print(f"  {folder.name}: {c}")
                total += c
    print(f"RAZEM AI txt: {total}")
    return total


def main():
    AI_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    import_rip()
    import_ghostbuster()
    import_artnitolog()
    import_biscope()
    import_dactyl()
    import_daigt_hf()
    count_ai()


if __name__ == "__main__":
    main()
