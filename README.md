# Projekt badawczy — detekcja tekstu AI

Lokalny detektor oparty o **Kev-0.8B** (open-source System One, Apache-2.0).
Stary stack (DistilBERT, DeBERTa option-scorer, model statystyczny) zostal usuniety z tree;
mozna go odzyskac z historii gita.

## Korpus esejow

```
data/essays/
  human/                 # ludzie: jeden esej = jeden .txt
    001_....txt
  ai/
    openai__gpt-5.2/     # kazdy model AI = osobny folder
      0001.txt
    x-ai__grok-4.7/
      0001.txt
```

`data/` jest w `.gitignore` (tresci lokalnie). Folder `ai/` na razie pusty — dane AI budujemy od zera.

## Kod

| sciezka | rola |
|---|---|
| `app/` | lokalna aplikacja (na razie stub bez wag Kev) |
| `train/s1/` | spike / smoke / QLoRA pod Kev |
| `train/helpers.py` | sciezki do `data/essays/` |
| `train/PLAN_SYSTEM_ONE_OPEN.md` | plan douczenia Kev |

## Nastepny krok

1. WSL2 + wagi `jaredpalmer/kev-0.8b`
2. Generowanie swiezych esejow AI (OpenRouter) do `data/essays/ai/{model}/`
3. Douczenie LoRA Kev-0.8B
