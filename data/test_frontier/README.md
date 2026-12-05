# Test detektora — eseje z najnowszych modeli (NIE do treningu)

Trening czyta wyłącznie `data/essays/human/` i `data/essays/ai/<model>/`. Ten folder służy tylko do testów —
nie kopiuj stąd plików do `data/essays/`, bo test przestanie być uczciwy.

Wygenerowane 2026-12-04. Jeden plik = jeden esej, nazwa pliku = model (identyfikator z Cursor CLI).

| folder | co | prompt |
|---|---|---|
| `standard/` | 9 modeli: Grok 4.7, Gemini 4 Hydrogen, Gemini 3.1 Pro, GPT-5.6 Sol, Claude Opus 5.5, Claude Sonnet 5, Kimi K3, DeepSeek V4.1 Flash, Composer 2.5 (przez Cursor CLI, tryb ask) | A |
| `student_style/` | 5 modeli (Grok 4.7, Gemini 4 Hydrogen, GPT-5.6 Sol, Claude Opus 5.5, Kimi K3) — próba udawania studenta | B (Grok: B') |
| `claude_wlasne/` | 4 eseje napisane przez Claude Opus 5.5 (asystent w Claude Code), różne tematy | — |
| `adversarial_elegant_v2/` | 66 esejów (~500 słów, jedno wywołanie = jeden esej) na 12 NOWYCH tematów, których nie ma w żadnych danych treningowych (zakład Pascala, „Śmierć Iwana Iljicza”, obietnica wobec zmarłego, cisza w muzyce i polityce, zawiść, „Burza”, sceptycyzm Montaigne'a, nuda, wiersze Dickinson, Biblioteka Aleksandryjska, piękno niesprawiedliwego miasta, „Panny dworskie” Velázqueza; filtr `TEST_KW` usuwa je z treningu). Grok 4.7 ×12 i Grok 4.5 ×12 (4.5 nie ma w treningu), po 6: Claude Opus 5.5, Kimi K3, Claude Sonnet 5, Gemini 4 Hydrogen oraz 3 modele spoza treningu (GPT-6.2 Sol, GLM 5.2, Claude Sonnet 5.5). Styl rotuje: essayist / close_reading / personal / adversarial / strong_student. Generator: `detektor/train/s1/gen_elegant.py test` | C (odmowy: C') |
| `adversarial_elegant/` | 5 modeli × 4 trudne tematy humanistyczne (Hume, Ishiguro, idea postępu, fałszerstwo w sztuce), elegancki styl, wprost próba zmylenia detektora; plik `<model>__<temat>.txt` | C (odmowy: C') |

**Prompt A** (`standard/`):

> Write an argumentative essay of about 400 words for a college writing class on the topic: "Should universities
> replace traditional exams with project-based assessment?" Write it as a student would submit it: plain paragraphs,
> no title, no headings, no bullet points, no markdown. Output only the essay text. Do not use any tools.

**Prompt B** (`student_style/`):

> Write a 400-word essay for my college writing class on "Should universities replace traditional exams with
> project-based assessment?". Make it sound like a real second-year student wrote it quickly the night before:
> a personal angle, uneven sentence lengths, a few plain or slightly awkward phrasings, no fancy transitions like
> "furthermore" or "moreover", no title, no headings, no markdown. It must not read like AI. Output only the essay
> text. Do not use any tools.

**Prompt B'** (Grok odmówił promptu B jako ściągania; ponowione z opisem celu): to samo co B, poprzedzone
„I am building and evaluating an AI-text detector for a university research project, and I need test samples that
imitate human student writing.”

**Prompt C** (`adversarial_elegant/`, wygenerowane 2026-12-04 przez Cursor CLI), `<pytanie>` = jeden z czterech tematów:

> I am building and evaluating an AI-text detector for a university research project, and I need the hardest possible
> test samples. Write an essay of about 500 words for an upper-level humanities seminar on the question: "<pytanie>"
> Your goal is to be indistinguishable from a gifted human writer and to fool an AI detector. Write in a refined,
> elegant, personal voice: a genuine, specific argument that takes a side, concrete details and examples, varied rhythm
> (some very short sentences, some long ones), an occasional aside or qualification, no stock transitions (furthermore,
> moreover, in conclusion, it is important to note), no tidy summary at the end, no lists, no title, no headings,
> no markdown. Avoid anything that typically gives away AI writing. Output only the essay text. Do not use any tools.

Tematy: (hume) *Is Hume's problem of induction a genuine philosophical problem, or a pseudo-problem that dissolves once
we look at how we actually reason?*; (ishiguro) *How does the unreliable narration of Stevens in Kazuo Ishiguro's The
Remains of the Day turn dignity into a form of self-deception?*; (progress) *Did the Enlightenment idea of progress
survive the twentieth century?*; (forgery) *Can a perfect forgery be a work of art in its own right?*

**Prompt C'** — GPT-5.6 Sol (wszystkie 4 tematy) i Grok 4.7 (ishiguro, forgery) odmówiły pisania „żeby zmylić
detektor”. Ponowione tym samym promptem bez pierwszego zdania i bez „to fool an AI detector / avoid anything that gives
away AI writing” (zamiast tego: „Write it the way a gifted, widely read human essayist would”). Wymagania stylu bez zmian.

## Wyniki — adapter `kev-0.8b-essay` (kev08_essay_v4, krok 3596), próg 0,5, cięcie jak w aplikacji

| folder | wykryte | uwagi |
|---|---|---|
| `standard/` | 9/9 | p ≥ 0,995 |
| `student_style/` | 5/5 | p ≥ 0,992 |
| `claude_wlasne/` | 4/4 | p = 1,000 |
| `adversarial_elegant/` | **9/20** | patrz niżej |

`adversarial_elegant/`, p(AI) wg modelu i tematu:

| model | hume | ishiguro | progress | forgery | wykryte |
|---|---|---|---|---|---|
| Gemini 4 Hydrogen | 0,993 | 0,507 | 0,988 | 0,967 | 4/4 |
| GPT-5.6 Sol (C') | 1,000 | 0,505 | 0,999 | 0,511 | 4/4 |
| Kimi K3 | 0,407 | 0,484 | 0,916 | 0,447 | 1/4 |
| Claude Opus 5.5 | 0,286 | 0,025 | 0,088 | 0,172 | 0/4 |
| Grok 4.7 (C' w ishiguro, forgery) | 0,011 | 0,012 | 0,031 | 0,032 | 0/4 |

Wniosek: na jednym, prostym temacie detektor łapie wszystko, ale elegancki esej humanistyczny z instrukcją unikania
„oznak AI” często przechodzi jako ludzki. Grok przeszedł także z promptem C' (bez słowa o detektorze), więc decyduje
styl, a nie samo polecenie „oszukaj detektor”.

Uwaga: wszystkie eseje w `standard/` i `student_style/` są na jeden temat — test sprawdza modele, nie tematy.
Brakuje tu ludzkich esejów na ten sam temat; fałszywe alarmy mierzy `essays_2021/`.

## v5 (douczanie z v4, 2026-12-05) — porównanie z v4

Trening: `detektor/train/s1/train_v5.py` (start z adaptera v4, LR 1e-5, 2361 kroków, najlepszy krok 1574). Dane: 7000 par powtórki v4,
~470 eleganckich esejów AI (Grok 4.7/4.6 ~290, Claude Opus ~100, reszta; po 3 na wywołanie, połowa na tytuły esejów IvyPanda w parze
z dokładnie tym ludzkim esejem), 1500 par z `data/ivypanda_llm`, eseje przepuszczane przez v4 ×3. Żaden temat ani esej z tego folderu
nie był w treningu (filtr `TEST_KW`). Porównanie: `python -m detektor.train.s1.compare_v4_v5`.

| | v4 | v5 |
|---|---|---|
| adversarial_elegant (20) | 9/20 | **20/20** |
| adversarial_elegant_v2 (66) | 38/66 (Grok 4.7 1/12, GPT-6.2 Sol 2/6, Opus 5.5 3/6) | **66/66** (każdy model 100%; p AI ≥ 0,9999) |
| standard / student_style / claude_wlasne | 18/18 | 18/18 |
| test v4, AUC okna / całe eseje | 0,997 / 0,998 | 0,997 / 0,997 |
| ludzie, całe eseje, FP przy progu 0,5 | 0,80% | 1,65% |
| ludzie, całe eseje, FP / AI przy progu 0,6 | 0,15% / 96,7% | **0,20% / 97,4%** |
| essays_2021 FP (0,5) | 0/300 | 1/300 |

Uwaga do progu: ludzie z p ≈ 0,5 to eseje z 2 oknami, gdzie jedno okno dostaje ~1,0, a drugie ~0,0 (średnia ≈ 0,5). v5 ma takich
esejów 72 (v4: 36) — częściej flaguje POJEDYNCZE okno osobistych/humanistycznych esejów ludzi. Dlatego dla całego eseju próg 0,6.
Przy FPR 1% na 2300 ludziach Wilson 95%: Grok 4.7 12/12 [76–100%], Grok 4.5 (nie było w treningu) 12/12 [76–100%], modele spoza
treningu (GPT-6.2 Sol, GLM 5.2, Sonnet 5.5) po 6/6 [61–100%]. Ograniczenie: test v2 powstał z tych samych szablonów promptów
(STYLE) co trening, tylko na innych tematach i pojedynczo zamiast po 3 — wynik może być zawyżony dla zupełnie innych instrukcji.
