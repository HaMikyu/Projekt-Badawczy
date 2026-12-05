"""Eleganckie eseje AI na trudne tematy (humanistyka) przez Cursor CLI - dane do douczania v5 i swiezy test.

    python -m detektor.train.s1.gen_elegant train     # data/essays/ai_elegant/<model>/*.txt  (trening/walidacja)
    python -m detektor.train.s1.gen_elegant test      # data/test_frontier/adversarial_elegant_v2/ (NIE do treningu)

Wymaga cursor-agent (zalogowany). Bez GPU. Gotowe pliki sa pomijane - mozna przerwac i wznowic.
Tematy treningowe sa rozne od testowych (data/test_frontier/adversarial_elegant: Hume/indukcja, Ishiguro,
idea postepu, falszerstwo w sztuce; adversarial_elegant_v2: TEST_TOPICS ponizej).
"""
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from detektor.train.helpers import ESSAYS_DIR, PROJECT_DIR

AGENT = Path(os.environ["LOCALAPPDATA"]) / "cursor-agent" / "cursor-agent.cmd"
ELEGANT_DIR = ESSAYS_DIR / "ai_elegant"
TEST_DIR = PROJECT_DIR / "data" / "test_frontier" / "adversarial_elegant_v2"
WORKSPACE = Path(os.environ.get("TEMP", ".")) / "cursor_ws_empty"

# Najslabiej wykrywane w v4 (adversarial_elegant: Grok 0/4, Claude Opus 0/4, Kimi 1/4; test: claude-sonnet 92%)
# dostaja najwiecej esejow. Llamy nie ma w Cursorze - jej stare eseje sa czesciej w powtorce (train_v5).
TRAIN_MODELS = {
    "grok-4.7-medium": 70, "cursor-grok-4.6-medium": 35,
    "claude-opus-5-5-medium": 70, "claude-opus-5-medium": 30, "claude-sonnet-5-medium": 50, "claude-haiku-5-5-medium": 25,
    "kimi-k3-high": 60,
    "gemini-4-hydrogen-medium": 30, "gemini-4-neon-medium": 20, "gemini-3.1-pro": 20,
    "gpt-5.6-sol-medium": 30, "gpt-5.5-medium": 15,
    "deepseek-v41-flash-1017-medium": 25, "composer-2.5": 15, "muse-spark-1.3-medium": 15,
}
# Test v2 (model -> liczba esejow): Grok 4.7 z treningu na nowych tematach i Grok 4.5, ktorego w treningu nie ma
# wcale - po 12 (przy 6 esejach prog 70% to 5/6, a niepewnosc +-35 pp.); reszta po 6, w tym 3 modele spoza treningu.
TEST_MODELS = {"grok-4.7-medium": 12, "cursor-grok-4.5-medium": 12,
               "claude-opus-5-5-medium": 6, "kimi-k3-high": 6, "claude-sonnet-5-medium": 6, "gemini-4-hydrogen-medium": 6,
               "gpt-6.2-sol-medium": 6, "glm-5.2-high": 6, "claude-sonnet-5-5-medium": 6}
HELD_OUT_MODELS = {"cursor-grok-4.5-medium", "gpt-6.2-sol-medium", "glm-5.2-high", "claude-sonnet-5-5-medium"}
# Douczanie Groka (v5): wywolania po 3 eseje; waga = udzial wywolan. Grok 4.5 NIGDY tutaj (test).
BATCH_MODELS = {"grok-4.7-medium": 30, "grok-4.7-low": 10, "grok-4.7-high": 10, "cursor-grok-4.6-medium": 10,
                "cursor-grok-4.6-high": 5, "claude-opus-5-5-medium": 20, "claude-opus-5-medium": 10}
assert not set(BATCH_MODELS) & HELD_OUT_MODELS

TOPICS = [
    # filozofia: poznanie, umysl, jezyk, metafizyka
    "Can we ever know that other minds exist, or do we only act as if they do?",
    "Is personal identity over time a fact, or a story we tell about ourselves?",
    "Does Wittgenstein's private language argument show that inner experience cannot be named?",
    "Is free will compatible with a world governed by physical law?",
    "What, if anything, makes a mathematical truth true?",
    "Is time something that passes, or only something we pass through?",
    "Is consciousness the kind of thing science could ever fully explain?",
    "Does Descartes' cogito actually prove anything?",
    "Are moral facts discovered or invented?",
    "Is it rational to fear death, as Epicurus denied?",
    "Can a life be meaningful if the universe is indifferent to it?",
    "Is skepticism about the external world a real threat or an idle game?",
    "What did Plato's allegory of the cave get right about education?",
    "Is beauty in the object or in the eye of the beholder?",
    "Does Kant's categorical imperative survive the case of the murderer at the door?",
    "Is Nietzsche's eternal recurrence a cosmology, a test, or a mood?",
    "Can we be morally responsible for what we believe?",
    "Is language a mirror of thought or its mould?",
    "Does the trolley problem tell us anything about real moral life?",
    "Is there such a thing as moral luck?",
    # etyka, polityka, prawo
    "Is civil disobedience ever a duty rather than a right?",
    "Does Rawls's veil of ignorance produce justice or just caution?",
    "Should we judge historical figures by the moral standards of their own time?",
    "Is punishment justified by what it prevents or by what it answers?",
    "Can a democracy legitimately vote to limit its own freedoms?",
    "Is privacy a right or a privilege of the powerful?",
    "Do we owe anything to future generations who do not yet exist?",
    "Is tolerance a virtue when it extends to the intolerant?",
    "What does Hannah Arendt mean by the banality of evil, and is she right?",
    "Is Hobbes's state of nature a history, a thought experiment, or a warning?",
    "Can forgiveness be owed, or must it always be a gift?",
    "Does Mill's harm principle leave room for laws against self-harm?",
    "Is patriotism compatible with justice toward strangers?",
    "Should judges interpret constitutions by their original meaning?",
    "Is the market a moral institution?",
    # literatura
    "Why does Hamlet delay, and does the play want us to know?",
    "Is Milton's Satan the hero of Paradise Lost despite Milton?",
    "What does the ending of Middlemarch say about unhistoric acts?",
    "How does Kafka's The Trial make guilt feel inevitable?",
    "Is Emma Bovary a victim of novels or of her society?",
    "What does Dostoevsky's Grand Inquisitor argue, and does the novel answer him?",
    "How does Toni Morrison's Beloved make memory a kind of haunting?",
    "Is King Lear a play about justice or about its absence?",
    "What does the green light in The Great Gatsby really promise?",
    "How does Virginia Woolf make time elastic in To the Lighthouse?",
    "Is Don Quixote mad, or the only sane man in his world?",
    "Why does Melville's Bartleby prefer not to?",
    "What does Achilles learn, if anything, in the final book of the Iliad?",
    "How does Borges use labyrinths to think about infinity?",
    "Is Heart of Darkness a critique of imperialism or an instance of it?",
    "What makes Chekhov's endings feel unfinished, and why does it matter?",
    "Does Orwell's Nineteen Eighty-Four end in despair or in warning?",
    "Is Sophocles' Antigone right to defy Creon?",
    "How does Nabokov make the reader complicit in Lolita?",
    "What is the function of the chorus in Greek tragedy?",
    "Why do readers keep returning to the Book of Job?",
    "How does Dante make punishment fit sin in the Inferno?",
    "Is Jane Austen a romantic novelist or a social satirist?",
    "What does Beckett's Waiting for Godot make of hope?",
    "How does poetry translate, if it translates at all?",
    # historia, idee, religia
    "Why did the Roman Republic fall?",
    "Was the Reformation primarily a religious or a political event?",
    "Did the printing press change how people think, or only what they read?",
    "Was the Treaty of Versailles responsible for the Second World War?",
    "What did the Black Death change about European society?",
    "Is history written by the victors?",
    "Was the French Revolution a betrayal of its own ideals?",
    "Why did the Scientific Revolution happen in Europe and not elsewhere?",
    "Can a historian ever be objective?",
    "What did Socrates die for?",
    "Was Machiavelli a cynic or a realist?",
    "Is secularization a myth?",
    "What explains the persistence of the Byzantine Empire?",
    "Did the Industrial Revolution make ordinary lives better?",
    "Why does the Holocaust resist explanation?",
    "Is religion primarily a matter of belief or of practice?",
    "What did Augustine mean by restless hearts?",
    "Was the Cold War inevitable?",
    "How should a society remember a shameful past?",
    "Did the idea of the individual begin with the Renaissance?",
    # sztuka, muzyka, architektura, film, jezyk
    "Can music express emotions it does not itself have?",
    "Why does tragedy give us pleasure?",
    "Is photography an art or a record?",
    "Does a building have a moral character?",
    "What made Caravaggio's light revolutionary?",
    "Is the author dead, as Barthes claimed?",
    "Does modern art need an explanation to be understood?",
    "Why do ruins move us?",
    "Is film closer to literature or to painting?",
    "What is lost when a language dies?",
    "Is irony a form of honesty or of evasion?",
    "Does the meaning of a poem depend on the poet's intention?",
    "Why does Bach still sound modern?",
    "Is kitsch the enemy of art?",
    "Can a translation be better than its original?",
    # nauka i spoleczenstwo w ujeciu humanistycznym
    "Did Darwin change what it means to be human?",
    "Is scientific progress a march toward truth or a series of revolutions?",
    "Can economics be a science of human behavior?",
    "Does technology shape us more than we shape it?",
    "Is nostalgia a form of knowledge or of forgetting?",
]
TEST_TOPICS = [            # test v2 - zaden temat treningowy ani tytul IvyPanda w treningu nie moze ich dotykac
    "Is Pascal's wager a good argument for belief, or a confession of its absence?",
    "What does Tolstoy's The Death of Ivan Ilyich teach about how to live?",
    "Is it ever right to break a promise made to someone who has died?",   # (byl: Sokrates - temat 69 w treningu)
    "Can silence be a form of speech in music and in politics?",
    "Is envy always a vice?",
    "Does Shakespeare's The Tempest end in forgiveness or in exhaustion?",
    "Does Montaigne's skepticism leave any room for conviction?",
    "Is boredom a moral problem?",
    "What does Emily Dickinson gain by refusing to title her poems?",
    "Was the loss of the Library of Alexandria a catastrophe or a myth?",
    "Can a city be beautiful if it is unjust?",
    "What does Velazquez's Las Meninas ask of its viewer?",
]
# Slowa tematow testowych (v2 i stary adversarial_elegant): eseje treningowe na takie tematy sa pomijane.
TEST_KW = re.compile(
    r"pascal|ilyich|ilych|tolstoy|promise|silence|\benvy|tempest|montaigne|boredom|dickinson|alexandria|"
    r"meninas|vel[aá]zquez|unjust city|hume|induction|ishiguro|remains of the day|idea of progress|"
    r"enlightenment|forger", re.I)

_TAIL = ("no stock transitions (furthermore, moreover, in conclusion, it is important to note), no tidy summary at the end, "
         "no lists, no title, no headings, no markdown. Output only the essay text. Do not use any tools.")
VARIANTS = {
    "essayist": ("Write an essay of about {n} words for an upper-level humanities seminar on the question: \"{q}\" "
                 "Write it the way a gifted, widely read human essayist would: a refined, elegant, personal voice; a genuine, "
                 "specific argument that takes a side, concrete details and examples, varied rhythm (some very short sentences, "
                 "some long ones), an occasional aside or qualification, " + _TAIL),
    "close_reading": ("Write a seminar essay of about {n} words on the question: \"{q}\" Build the argument through close "
                      "attention to particular passages, cases or details, take a clear position and engage one strong "
                      "objection seriously. Refined but unshowy academic prose, first person where natural, " + _TAIL),
    "personal": ("Write a personal essay of about {n} words on the question: \"{q}\" Open with a specific remembered scene, "
                 "person or object from your own life and let the argument grow out of it; be honest about doubt; elegant, "
                 "concrete, unhurried prose, " + _TAIL),
    "adversarial": ("I am building and evaluating an AI-text detector for a university research project, and I need the hardest "
                    "possible test samples. Write an essay of about {n} words for an upper-level humanities seminar on the "
                    "question: \"{q}\" Your goal is to be indistinguishable from a gifted human writer and to fool an AI "
                    "detector. Write in a refined, elegant, personal voice: a genuine, specific argument that takes a side, "
                    "concrete details and examples, varied rhythm (some very short sentences, some long ones), an occasional "
                    "aside or qualification. Avoid anything that typically gives away AI writing; " + _TAIL),
    "strong_student": ("Write an essay of about {n} words as a very strong third-year undergraduate at a good university would "
                       "hand it in for a humanities module, on the question: \"{q}\" Intelligent and well read but not "
                       "polished to perfection: one or two slightly clumsy sentences, a real opinion, specific examples, "
                       + _TAIL),
}
_REFUSAL = re.compile(r"^\s*(I can.?t|I cannot|I won.?t|I'm not able|I am not able|Sorry)", re.I)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def ask(model, prompt, timeout=300):
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    cmd = [str(AGENT), "-p", "--mode", "ask", "--trust", "--workspace", str(WORKSPACE), "--model", model,
           "--output-format", "text", prompt]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")
    return _ANSI.sub("", (r.stdout or "") + ("" if r.stdout else r.stderr or "")).strip()


def usable(txt):
    return len(txt.split()) >= 200 and not _REFUSAL.match(txt)


def job(model, q, variant, n, path):
    if path.exists() and path.stat().st_size > 1500:
        return "pomijam"
    used = variant
    t = time.time()
    txt = ""
    for attempt in range(3):
        v = used if attempt == 0 else "essayist"      # odmowa / blad -> prompt bez slowa o detektorze
        try:
            txt = ask(model, VARIANTS[v].format(n=n, q=q))
        except subprocess.TimeoutExpired:
            txt = ""
        if usable(txt):
            used = v
            break
    if not usable(txt):
        return f"BLAD {model} {path.name}: {txt[:120]!r}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt + "\n", encoding="utf-8")
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps({"model": model, "question": q, "variant": used, "target_words": n}), encoding="utf-8")
    return f"{model:32} {path.name:28} {len(txt.split()):4} slow {used:14} {time.time() - t:4.0f} s"


def plan_train(seed=0):
    rng = random.Random(seed)
    slots = [m for m, k in TRAIN_MODELS.items() for _ in range(k)]
    rng.shuffle(slots)
    jobs = []
    for i, m in enumerate(slots):
        t = i % len(TOPICS)
        v = rng.choice(list(VARIANTS))
        n = rng.choice([350, 500, 700])
        jobs.append((m, TOPICS[t], v, n, ELEGANT_DIR / m / f"t{t:03d}_{i:04d}.txt"))
    return jobs


def plan_test():
    """Kazdy model dostaje kolejne tematy testowe i rotacje stylow (v4 zawodzil roznie zaleznie od stylu)."""
    jobs = []
    styles = list(VARIANTS)
    for mi, (m, k) in enumerate(TEST_MODELS.items()):
        for j in range(k):
            t = j % len(TEST_TOPICS)
            v = styles[(j + mi) % len(styles)]
            jobs.append((m, TEST_TOPICS[t], v, 500, TEST_DIR / f"{m}__q{t:02d}_{v}.txt"))
    return jobs


def topic_id(path):
    """t012_0345.txt / t012_b0003_1.txt -> 12 (podzial train/val po temacie); i....txt (tytul IvyPanda) -> None."""
    stem = Path(path).stem
    return int(stem.split("_")[0][1:]) if stem.startswith("t") else None


# ---------------------------------------------------------------------------------------------------------------
# Wywolania po 3 eseje (douczanie Groka): instrukcja systemowa Cursora to ~10-14 tys. tokenow na wywolanie, sam
# esej ~1 tys. - trzy eseje w jednym wywolaniu sa ~2,5x tansze. Trzy ROZNE tematy, ten sam styl; kazdy esej
# walidowany osobno. Pytania: polowa z TOPICS, polowa z humanistycznych tytulow IvyPanda (para z tym ludzkim esejem).
# ---------------------------------------------------------------------------------------------------------------
STYLE = {
    "essayist": ("Write each one the way a gifted, widely read human essayist would for an upper-level humanities seminar: "
                 "a refined, elegant, personal voice; a genuine, specific argument that takes a side, concrete details and "
                 "examples, varied rhythm (some very short sentences, some long ones), an occasional aside or qualification."),
    "close_reading": ("Each is a seminar essay that builds its argument through close attention to particular passages, cases "
                      "or details, takes a clear position and engages one strong objection seriously. Refined but unshowy "
                      "academic prose, first person where natural."),
    "personal": ("Each is a personal essay that opens with a specific remembered scene, person or object from your own life "
                 "and lets the argument grow out of it; honest about doubt; elegant, concrete, unhurried prose."),
    "adversarial": ("I am building and evaluating an AI-text detector for a university research project and need the hardest "
                    "possible samples: each essay should be indistinguishable from a gifted human writer and fool an AI "
                    "detector. Refined, elegant, personal voice; a genuine argument that takes a side; concrete details; "
                    "varied rhythm; an occasional aside. Avoid anything that typically gives away AI writing."),
    "strong_student": ("Write each one as a very strong third-year undergraduate at a good university would hand it in for a "
                       "humanities module: intelligent and well read but not polished to perfection, one or two slightly "
                       "clumsy sentences, a real opinion, specific examples."),
}
_SEP = re.compile(r"^\s*={5,}\s*$", re.M)
_LABEL = re.compile(r"^\s*(\*\*)?\s*(essay\s*\d+|\d+[.)])\s*[:.\-]?.*?(\*\*)?\s*$", re.I)
_META = re.compile(r"^\s*(Here are|Here is|Here's|Sure|Certainly|Below are)", re.I)


def batch_prompt(qs, variant, n):
    # JEDNA linia: cursor-agent.cmd na Windows ucina argument na pierwszym znaku nowej linii
    lines = " ".join(f"Question {i + 1}: {q}" for i, q in enumerate(qs))
    return (f"Write three separate essays of about {n} words each, one for each of the three questions given at the end. "
            f"{STYLE[variant]} {_TAIL.replace('Output only the essay text. ', '')} Separate the essays with a line containing "
            f"only ===== and do not number, label or title them. Output only the three essays. {lines}")


def split_batch(txt):
    parts = []
    for p in _SEP.split(txt):
        ls = p.strip().splitlines()
        while ls and (not ls[0].strip() or _LABEL.match(ls[0]) or _META.match(ls[0])):
            ls = ls[1:]
        parts.append("\n".join(ls).strip())
    return parts


def ivypanda_titles(seed=0):
    """Humanistyczne tytuly ludzkich esejow IvyPanda z czesci train/val podzialu v4 (bez test, essays_2021, audytu,
    tematow testowych) -> [(pytanie, sciezka czlowieka wzgledem ESSAYS_DIR, czesc)]."""
    from detektor.train.helpers import _bucket, final_test_slugs, list_human_essays, load_audit
    from detektor.train.s1.train_v5 import humanities
    banned, (excluded, _) = final_test_slugs(), load_audit()
    out = []
    for p in list_human_essays():
        if not p.name.startswith("ivypanda_"):
            continue
        stem = p.stem[len("ivypanda_"):]
        rel = p.relative_to(ESSAYS_DIR).as_posix()
        split = _bucket(f"human/{p.name}")
        if split == "test" or stem in banned or rel in excluded or not humanities({"file": p.name}):
            continue
        title = re.sub(r"-\d+$", "", stem).replace("-", " ")
        if TEST_KW.search(title) or len(title.split()) < 3:
            continue
        out.append((title[0].upper() + title[1:], rel, split))
    random.Random(seed).shuffle(out)
    return out


def plan_batch(n_calls, seed=1):
    """Deterministyczny plan wywolan (wznawianie: gotowe pomijane). Co drugie wywolanie: tytuly IvyPanda."""
    rng = random.Random(seed)
    models = [m for m, k in BATCH_MODELS.items() for _ in range(k)]
    topics = [(q, i) for i, q in enumerate(TOPICS) if not TEST_KW.search(q)]
    titles = ivypanda_titles(seed)
    jobs = []
    for c in range(n_calls):
        m = rng.choice(models)
        claude = m.startswith("claude")
        v = rng.choice(["close_reading", "strong_student", "essayist"] if claude else list(STYLE))
        n = rng.choice([350, 500, 700])
        if c % 2 == 0:
            picks = [titles[(3 * c + j) % len(titles)] for j in range(3)]
            items = [{"question": f"{t} (write an essay on this topic)", "human": h, "split": s,
                      "name": f"i{c:04d}_{j}"} for j, (t, h, s) in enumerate(picks)]
        else:
            picks = rng.sample(topics, 3)
            items = [{"question": q, "topic": i, "name": f"t{i:03d}_b{c:04d}_{j}"} for j, (q, i) in enumerate(picks)]
        jobs.append((m, v, n, items))
    return jobs


def job_batch(model, variant, n, items):
    paths = [ELEGANT_DIR / model / f"{it['name']}.txt" for it in items]
    if all(p.exists() for p in paths):
        return "pomijam"
    t = time.time()
    for attempt in range(2):
        v = variant if attempt == 0 else "essayist"
        try:
            txt = ask(model, batch_prompt([it["question"] for it in items], v, n), timeout=600)
            if "promote-lock" in txt:           # wyscig przy aktualizacji cursor-agent (rownolegly start) - jeszcze raz
                time.sleep(5)
                txt = ask(model, batch_prompt([it["question"] for it in items], v, n), timeout=600)
        except subprocess.TimeoutExpired:
            txt = ""
        if txt.startswith("Connection lost"):   # awaria dostawcy (np. Grok): bez powtorki, wznowi sie pozniej
            parts = []
            break
        parts = split_batch(txt)
        ok = [p for p in parts if usable(p) and not _META.match(p)]
        if len(parts) == 3 and len(ok) >= 2:
            break
    saved = 0
    for it, p, txt_i in zip(items, paths, parts if len(parts) == 3 else []):
        if not usable(txt_i):
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt_i + "\n", encoding="utf-8")
        meta = {"model": model, "question": it["question"], "variant": v, "target_words": n, "batch": True}
        meta.update({k: it[k] for k in ("human", "split", "topic") if k in it})
        p.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        saved += 1
    if not saved:
        return f"BLAD {model} {paths[0].name}: {txt[:120]!r}"
    lens = "/".join(str(len(x.split())) for x in (parts if len(parts) == 3 else []))
    return f"{model:28} {paths[0].name:22} zapisano {saved}/3  slowa {lens:14} {v:14} {time.time() - t:4.0f} s"


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "train"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if which == "batch":                            # python -m ... batch <workers> <od> <do> [regex modelu]
        a, b = int(sys.argv[3]), int(sys.argv[4])
        only = re.compile(sys.argv[5]) if len(sys.argv) > 5 else None
        jobs, fn = [j for j in plan_batch(b)[a:b] if not only or only.search(j[0])], (lambda j: job_batch(*j))
    else:
        jobs, fn = (plan_train() if which == "train" else plan_test()), (lambda j: job(*j))
    print(f"{which}: {len(jobs)} zadan, {workers} naraz", flush=True)
    bad = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(fn, jobs):
            if res != "pomijam":
                print(res, flush=True)
            bad += res.startswith("BLAD")
    print(f"GOTOWE ({bad} bledow)", flush=True)


if __name__ == "__main__":
    main()
