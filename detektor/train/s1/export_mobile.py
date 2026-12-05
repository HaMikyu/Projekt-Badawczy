"""Eksport Kev-0.8B v5 do ONNX na telefon (CPU, bez GPU): baza Qwen3.5-0.8B + scalony LoRA v5 + glowica.

    python -m detektor.train.s1.export_mobile check     # fp32 CPU vs model z ewaluacji (GPU NF4) na kilku esejach
    python -m detektor.train.s1.export_mobile export    # ONNX fp32 -> 8 bit (MatMulNBits), wektory testowe
    python -m detektor.train.s1.export_mobile meta      # tokenizer + stale dla Kotlina (android-client/EKSPORT_MODELU.md)
    python -m detektor.train.s1.export_mobile bench     # szybkosc i zgodnosc int8 na CPU (onnxruntime)

Dla jednego pytania Kev liczy JEDNA sekwencje przyczynowa: <state> esej (<= 512 tokenow) + stala galaz pytania
(instrukcja, dwie opcje, <decide>); werdykt = glowica wskaznikowa na stanach ukrytych 3 pozycji (<decide>, koniec
opcji "false", koniec opcji "true"). Model ONNX: wejscia input_ids [1, L] (L stale, dopelnienie na KONCU - model jest
przyczynowy, wiec nie wplywa na wczesniejsze pozycje), readout [3] -> p [2] (softmax, opcje ["false", "true"]).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from detektor.train.helpers import MODELS_DIR, PROJECT_DIR, clean_essay, ensure_kev_on_path, essay_windows, read_essay

ADAPTER = MODELS_DIR / "kev-0.8b-essay-v5"
OUT = PROJECT_DIR / "android-client" / "app" / "src" / "main" / "assets"
WORK = PROJECT_DIR / "detektor" / "train" / "runs" / "export_mobile"
SEQ = 576                     # stan <= 512 + galaz pytania (sprawdzane w prepare)
PHONE_BRANCH = 68             # dlugosc galezi pytania (kev_meta.json: suffix)


class KevMobile(nn.Module):
    def __init__(self, lm, head):
        super().__init__()
        self.lm, self.head = lm, head

    def forward(self, input_ids, readout):
        pos = torch.arange(input_ids.shape[1]).unsqueeze(0)
        h = self.lm(input_ids=input_ids, position_ids=pos).last_hidden_state[0]
        r = h.index_select(0, readout)
        z = (self.head.k(r[1:]) @ self.head.q(r[0])) * self.head.scale
        return F.softmax(z, -1)


def nf4_base_state(ck):
    """Wagi bazy tak jak w treningu i ewaluacji (kev4bit: NF4 + double quant, compute bf16) -> fp32 CPU."""
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(ck.meta.base, revision=ck.meta.base_revision, quantization_config=cfg,
                                                dtype=torch.bfloat16, device_map={"": "cuda"}).model
    sd, n4 = {}, 0
    for name, mod in base.named_modules():
        if isinstance(mod, bnb.nn.Linear4bit):
            sd[name + ".weight"] = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).float().cpu()
            if mod.bias is not None:
                sd[name + ".bias"] = mod.bias.detach().float().cpu()
            n4 += 1
    for name, t in list(base.state_dict().items()):
        if name not in sd and not any(name.startswith(k.rsplit(".", 1)[0] + ".") for k in sd if k.endswith(".weight")):
            if t.dtype in (torch.bfloat16, torch.float16, torch.float32):
                sd[name] = t.detach().float().cpu()
    print(f"baza NF4: {n4} warstw Linear4bit zdekwantyzowanych, {len(sd)} tensorow", flush=True)
    del base
    torch.cuda.empty_cache()
    return sd


def load_fp32():
    ensure_kev_on_path()
    from kev.checkpoint import Checkpoint
    from kev.model import PointerHead, load_tokenizer
    from peft import PeftModel
    from peft.utils import load_peft_weights, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    meta_v5 = torch.load(ADAPTER / "essay_head.pt", map_location="cpu")
    ck = Checkpoint(meta_v5["run"])
    tok = load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)
    lm = AutoModelForCausalLM.from_pretrained(ck.meta.base, revision=ck.meta.base_revision, dtype=torch.float32,
                                              attn_implementation="eager").model
    # LoRA uczyl sie na bazie NF4 (QLoRA) - scalenie z oryginalnymi wagami fp32 daje INNY model (na granicznych
    # esejach |dp| ~0.1). Baza = dokladnie to, co widzial trening: NF4 zdekwantyzowane, reszta w bf16.
    res = lm.load_state_dict(nf4_base_state(ck), strict=False)
    assert not res.unexpected_keys and not [k for k in res.missing_keys if "rotary" not in k], res
    lm = PeftModel.from_pretrained(lm, str(ck.path))
    res = set_peft_model_state_dict(lm, load_peft_weights(str(ADAPTER), device="cpu"))
    bad = [k for k in getattr(res, "unexpected_keys", []) if "lora" in k]
    assert not bad, bad[:3]
    lm = lm.merge_and_unload().eval()
    head = PointerHead(lm.config.hidden_size, dp=ck.meta.head_dim)
    head.load_state_dict(meta_v5["head"])
    return tok, KevMobile(lm, head.eval()).eval()


def prepare(tok, window_text):
    """Okno eseju -> (ids [L<=SEQ], readout [3]) dokladnie jak w treningu (build_record + encode + rows_of)."""
    from kev.model import encode, rows_of
    from detektor.train.s1.datamodule import build_record
    from detektor.train.s1.train import MAX_STATE

    # telefon: stala dlugosc SEQ, galaz pytania 68 tokenow -> stan <= SEQ - 69 = 507 (trening: <= 511); jak KevEncoder
    rec, _, _ = build_record(window_text, tok, min(MAX_STATE, SEQ - PHONE_BRANCH))
    enc = encode(tok, rec, max_state=MAX_STATE, strict=True)
    S, Sp, rows = rows_of(enc)
    r = rows[0]
    ids = S + r["ids"]
    assert Sp + r["pos"] == list(range(len(ids))), "pozycje nie sa ciagle"
    assert len(ids) <= SEQ, len(ids)
    return ids, [len(S) + r["decide"]] + [len(S) + o for o in r["opts"]]


def pad(ids):
    return ids + [ids[-1]] * (SEQ - len(ids))


def sample_texts(n_each=4):
    root = PROJECT_DIR / "data" / "test_frontier" / "adversarial_elegant_v2"
    ai = sorted(root.glob("*.txt"))[::max(1, 66 // n_each)][:n_each]
    hum = sorted((PROJECT_DIR / "essays_2021").glob("*.txt"))[:n_each]
    return [(f, 1) for f in ai] + [(f, 0) for f in hum]


def check():
    """fp32 CPU (scalony LoRA, bez NF4) vs adapter GPU NF4 z ewaluacji + czy dopelnienie nic nie zmienia."""
    tok, m = load_fp32()
    from detektor.train.s1.evaluate import p_ai
    from detektor.train.s1.kev4bit import load_trained
    tok_g, model_g, _ = load_trained(str(ADAPTER))
    for f, y in sample_texts(3):
        w = essay_windows(clean_essay(read_essay(f)))[0]
        ids, ro = prepare(tok, w)
        with torch.no_grad():
            p_raw = float(m(torch.tensor([ids]), torch.tensor(ro))[1])
            p_pad = float(m(torch.tensor([pad(ids)]), torch.tensor(ro))[1])
        print(f"{f.name[:44]:44} y={y} GPU-NF4 {p_ai(tok_g, model_g, w):.4f}  CPU-fp32 {p_raw:.4f}  dopelnione {p_pad:.4f}"
              f"  ({len(ids)} tok)", flush=True)


def _patch_for_tracing():
    """Referencyjny splot przyczynowy z transformers liczy padding z ksztaltu wag - pod tracerem to tensor i F.conv1d
    sie wywraca. Ta sama operacja ze stalym dopelnieniem z lewej (jadro 4 -> 3 zera)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as q
    from transformers.activations import ACT2FN

    def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        k = 4
        assert weight.shape[-1] == k
        out = F.conv1d(F.pad(hidden_states.to(weight.dtype), (k - 1, 0)), weight=weight.unsqueeze(1), bias=bias,
                       groups=weight.shape[0])
        if activation is not None:
            out = ACT2FN[activation](out)
        return out.to(hidden_states.dtype)

    q.causal_conv1d_fn = conv

    # torch.linalg.solve_triangular (uklad (I + L) Y = B w kawalkach 64x64 Gated DeltaNet) nie ma odpowiednika w ONNX.
    # Odwrotnosc (I + L) blokowo (bloki 1 -> 2 -> ... -> 64): [[A,0],[C,D]]^-1 = [[A^-1,0],[-D^-1 C A^-1, D^-1]].
    # Stabilne jak podstawianie (szereg sum (-L)^k jest dokladny, ale potegi rosna do 1e18 -> NaN), 6 poziomow.
    def solve_unit_lower(A, B, upper=False, unitriangular=True, **kw):
        assert not upper and unitriangular
        n = A.shape[-1]
        T = A.tril(-1) + torch.eye(n, dtype=A.dtype)
        inv = torch.eye(n, dtype=A.dtype).expand(T.shape).clone()
        s = 1
        while s < n:
            rows = []
            for b in range(0, n, 2 * s):
                a_inv = inv[..., b:b + s, b:b + s]
                d_inv = inv[..., b + s:b + 2 * s, b + s:b + 2 * s]
                c = T[..., b + s:b + 2 * s, b:b + s]
                low = -(d_inv @ c @ a_inv)
                z = torch.zeros_like(a_inv)
                top = torch.cat([a_inv, z], -1)
                bot = torch.cat([low, d_inv], -1)
                blk = torch.cat([top, bot], -2)                         # [.., 2s, 2s]
                left = torch.zeros(blk.shape[:-1] + (b,), dtype=A.dtype)
                right = torch.zeros(blk.shape[:-1] + (n - b - 2 * s,), dtype=A.dtype)
                rows.append(torch.cat([left, blk, right], -1))
            inv = torch.cat(rows, -2)
            s *= 2
        return inv @ B

    torch.linalg.solve_triangular = solve_unit_lower


MODEL_FILE = OUT / "kev_v5.onnx"


def quantize(fp32):
    """Tylko wagi MatMul -> 8 bit w blokach po 32 (MatMulNBits, accuracy_level 4 = szybkie liczenie int8 w blokach),
    embeddingi (Gather) -> int8. Na 40 granicznych esejach ludzi |p - GPU| sr. 0.006 (maks. 0.04); dynamiczne int8
    (MatMulInteger, aktywacje per-tensor) dawalo 0.04-0.06 (maks. 0.65), 4 bit 0.06 (maks. 0.85)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer   # wymaga pip install onnx-ir

    t = time.time()
    q = MatMulNBitsQuantizer(onnx.load(str(fp32), load_external_data=True), bits=8, block_size=32, is_symmetric=True,
                             accuracy_level=4)
    q.process()
    tmp = WORK / "tmp_nb8.onnx"
    q.model.save_model_to_file(str(tmp), use_external_data_format=True)
    OUT.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(tmp), str(MODEL_FILE), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    for f in WORK.glob("tmp_nb8.onnx*"):
        f.unlink()
    print("model:", MODEL_FILE, f"{MODEL_FILE.stat().st_size / 1e6:.0f} MB ({time.time() - t:.0f} s)", flush=True)


def export():
    _patch_for_tracing()
    WORK.mkdir(parents=True, exist_ok=True)
    tok, m = load_fp32()
    f, _ = sample_texts(1)[0]
    ids, ro = prepare(tok, essay_windows(clean_essay(read_essay(f)))[0])
    fp32 = WORK / "kev_v5_fp32.onnx"
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(m, (torch.tensor([pad(ids)]), torch.tensor(ro)), str(fp32), input_names=["input_ids", "readout"],
                          output_names=["probs"], opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"ONNX fp32 w {time.time() - t:.0f} s", flush=True)
    model = onnx.load(str(fp32), load_external_data=True)
    onnx.save(model, str(fp32), save_as_external_data=True, all_tensors_to_one_file=True, location="kev_v5_fp32.data")
    del model
    quantize(fp32)
    golden(tok, m)


def golden(tok, m):
    """Wektory testowe dla Kotlina: tekst okna -> ids (tokenizer), readout, p (fp32)."""
    out = []
    for f, y in sample_texts(4):
        for w in essay_windows(clean_essay(read_essay(f)))[:2]:
            ids, ro = prepare(tok, w)
            with torch.no_grad():
                p = float(m(torch.tensor([pad(ids)]), torch.tensor(ro))[1])
            out.append({"file": f.name, "y": y, "text": w, "ids": ids, "readout": ro, "p": round(p, 5)})
    (WORK / "golden.json").write_text(json.dumps(out), encoding="utf-8")
    print("golden:", len(out), flush=True)


def bench():
    import onnxruntime as ort
    gold = json.loads((WORK / "golden.json").read_text(encoding="utf-8"))
    for threads in (4, 8):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        s = ort.InferenceSession(str(MODEL_FILE), so, providers=["CPUExecutionProvider"])
        diffs, ts = [], []
        for g in gold:
            t = time.time()
            p = s.run(None, {"input_ids": np.array([pad(g["ids"])], dtype=np.int64),
                             "readout": np.array(g["readout"], dtype=np.int64)})[0][1]
            ts.append(time.time() - t)
            diffs.append(abs(float(p) - g["p"]))
            if threads == 4:
                print(f"  {g['file'][:40]:40} y={g['y']} fp32 {g['p']:.4f}  int8 {p:.4f}", flush=True)
        print(f"{threads} watki: {np.median(ts):.2f} s / okno (mediana), max |int8 - fp32| = {max(diffs):.4f}", flush=True)


TOK_TESTS = [
    "Hello world. This is a test.", "  leading spaces and   multiple   gaps  ", "It's, I'm, you're, we'll, they'd, can't.",
    "Numbers 12345 and 3.14159, years 1999-2024!", "Zażółć gęślą jaźń. Łódź, Kraków; ĄĘÓŚŁŻŹĆŃ.",
    "Tabs\tand\nnewlines\r\nand\n\n\nmore", "Emoji 😀🎉 and symbols © ® ™ € £ ¥ § ¶", "é combining vs é precomposed",
    "Special <|im_end|> and <|endoftext|> stay text; <think> tag </think>.", "CAPS LOCK SHOUTING'S FINE'S",
    "URL https://example.com/a?b=c&d=e#f, mail: a.b@c.de", "日本語のテキストと中文混合 text",
    "Ellipsis... dashes -- and — em; quotes \"double\" 'single' «guillemets»", "x" * 300, "a  \n  b",
    "ws a b　c d e\x85f\x0bg  h\x1ci   j", "trailing spaces   ", "\n\nlead newline",
]


def meta():
    """Wszystko, czego aplikacja potrzebuje poza modelem: tokenizer (BPE bajtowe), stale tokeny galezi pytania,
    progi i wektory testowe (tokenizer + caly potok tekst -> okna -> ids/readout) dla testow Kotlina."""
    ensure_kev_on_path()
    from kev.checkpoint import Checkpoint
    from kev.model import _SPECIAL_RE, load_tokenizer, user_tokens
    from detektor.train.s1.datamodule import build_record
    from detektor.train.s1.train import MAX_STATE
    from detektor.app.helpers import AI_THRESHOLD, HUMAN_THRESHOLD, MIN_WORDS

    meta_v5 = torch.load(ADAPTER / "essay_head.pt", map_location="cpu")
    ck = Checkpoint(meta_v5["run"])
    tok = load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)
    j = json.loads(tok._tokenizer.to_str())
    vocab = j["model"]["vocab"]
    inv = [None] * len(vocab)
    for s, i in vocab.items():
        inv[i] = s
    assert all(s is not None and "\n" not in s and " " not in s for s in inv)
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    assert all(m.count(" ") == 1 for m in merges)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vocab.txt").write_text("\n".join(inv) + "\n", encoding="utf-8")
    (OUT / "merges.txt").write_text("\n".join(merges) + "\n", encoding="utf-8")
    added = [{"id": a["id"], "content": a["content"]} for a in j["added_tokens"]]

    # Uklad: [prefiks] + user_tokens(stan) + [galaz pytania]; galaz i readout (wzgledem jej poczatku) sa stale.
    prefix = suffix = rel = None
    texts = [w for f, _ in sample_texts(6) for w in essay_windows(clean_essay(read_essay(f)))]
    for w in texts + ["Short one."]:
        rec, _, _ = build_record(w, tok, MAX_STATE)
        st = user_tokens(tok, rec["state"])
        ids, ro = prepare(tok, w)
        n0 = len(ids) - len(st)
        k = next(i for i in range(len(ids)) if ids[i:i + len(st)] == st)
        p, s, r = ids[:k], ids[k + len(st):], [x - k - len(st) for x in ro]
        assert (prefix, suffix, rel) in ((None, None, None), (p, s, r)), "galaz nie jest stala"
        prefix, suffix, rel = p, s, r
    state_tpl = build_record("{TEXT}", tok, MAX_STATE)[0]["state"]
    assert state_tpl.count("{TEXT}") == 1
    m = {"model": "Kev-0.8B v5 (Qwen3.5-0.8B + LoRA, int8)", "seq": SEQ, "max_state": MAX_STATE,
         "prefix": prefix, "suffix": suffix, "readout_rel": rel, "state_template": state_tpl,
         "special_re": _SPECIAL_RE.pattern, "added_tokens": added, "pad": "last",
         "ai_threshold": AI_THRESHOLD, "human_threshold": HUMAN_THRESHOLD, "min_words": MIN_WORDS,
         "max_window_words": 330}
    (OUT / "kev_meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prefix", prefix, "suffix", len(suffix), "readout_rel", rel, "max", 1 + MAX_STATE + len(suffix))

    # Wektory testowe (NIE w assets - tylko dla testow JVM).
    tok_tests = [{"text": t, "ids": user_tokens(tok, t)} for t in TOK_TESTS]
    raws = [read_essay(f) for f, _ in sample_texts(6)]
    raws += ["# Title Of The Essay\n\n**Intro**\n\nThis “quoted” text—with dashes… is short.  It has two"
             " sentences! And a cut", "References\nfoo"]
    pipe = []
    for raw in raws:
        clean = clean_essay(raw)
        wins = essay_windows(clean) if clean else []
        recs = []
        for w in wins:
            ids, ro = prepare(tok, w)
            recs.append({"ids": ids, "readout": ro})
        pipe.append({"raw": raw, "clean": clean, "windows": wins, "records": recs})
    (WORK / "golden_tok.json").write_text(json.dumps(tok_tests, ensure_ascii=False), encoding="utf-8")
    (WORK / "golden_pipe.json").write_text(json.dumps(pipe, ensure_ascii=False), encoding="utf-8")
    print("tok tests", len(tok_tests), "pipe", len(pipe), sum(len(p["windows"]) for p in pipe))


if __name__ == "__main__":
    {"check": check, "export": export, "bench": bench, "meta": meta}.get(sys.argv[1], lambda: None)()


def evalint8():
    """int8 ONNX na CPU (jak w telefonie) vs v5 GPU (eval.json / frontier.json): cale eseje, srednia okien."""
    import random
    import onnxruntime as ort
    from detektor.train.s1.datamodule import EssayDataModule
    from detektor.train.s1.train import TEST_PAIRS, VAL_PAIRS
    from detektor.train.helpers import row_text

    ensure_kev_on_path()
    from kev.model import load_tokenizer
    from kev.checkpoint import Checkpoint
    meta_v5 = torch.load(ADAPTER / "essay_head.pt", map_location="cpu")
    ck = Checkpoint(meta_v5["run"])
    tok = load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    s = ort.InferenceSession(str(MODEL_FILE), so, providers=["CPUExecutionProvider"])

    def p_essay(text):
        ps = []
        for w in essay_windows(clean_essay(text)):
            ids, ro = prepare(tok, w)
            ps.append(float(s.run(None, {"input_ids": np.array([pad(ids)], dtype=np.int64),
                                         "readout": np.array(ro, dtype=np.int64)})[0][1]))
        return sum(ps) / len(ps)

    ev = json.loads((ADAPTER / "eval.json").read_text(encoding="utf-8"))
    gpu = {it["file"]: it["p"] for k in ("test_cale", "essays_2021") for it in ev[k]["items"]}
    dm = EssayDataModule(tok, max_state=512, val_pairs=VAL_PAIRS, test_pairs=TEST_PAIRS)
    dm.setup()
    rows = dm.test_rows
    random.Random(0).shuffle(rows)
    sets = {"essays_2021": [(f.name, read_essay(f), 0) for f in sorted((PROJECT_DIR / "essays_2021").glob("*.txt"))],
            "test_v4_ludzie": [(r["file"], row_text(r, clean=False), 0) for r in rows if r["generated"] == 0][:300],
            "test_v4_AI": [(r["file"], row_text(r, clean=False), 1) for r in rows if r["generated"] == 1][:150]}
    for d in ("adversarial_elegant_v2", "adversarial_elegant"):
        sets[d] = [(f.name, read_essay(f), 1) for f in sorted((PROJECT_DIR / "data" / "test_frontier" / d).glob("*.txt"))]
    out = {}
    for name, items in sets.items():
        t = time.time()
        res = [{"file": f, "y": y, "p": p_essay(txt), "p_gpu": gpu.get(f)} for f, txt, y in items]
        out[name] = res
        ps = [r["p"] for r in res]
        flag = lambda th: sum(p >= th for p in ps)
        dif = [abs(r["p"] - r["p_gpu"]) for r in res if r["p_gpu"] is not None]
        print(f"{name:24} n={len(ps):3}  >=0.5: {flag(0.5):3}  >=0.6: {flag(0.6):3}  "
              f"|int8-GPU| sr {np.mean(dif) if dif else float('nan'):.4f} max {max(dif) if dif else float('nan'):.4f}  "
              f"({time.time() - t:.0f} s)", flush=True)
    (WORK / "eval_int8.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__" and sys.argv[1] == "evalint8":
    evalint8()
