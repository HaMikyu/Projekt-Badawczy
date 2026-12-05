"""Trening Kev-0.8B (System One) na data/essays przez PyTorch Lightning.

    python -m detektor.train.s1.train            # start albo wznowienie od last.ckpt
    python -m detektor.train.s1.train --fresh    # od zera

Ograniczenia karty (6 GB, ~60% czasu, czujniki) wlacza GPU/gpu.py przy imporcie detektor.train.helpers.
Dane: czyszczenie artefaktow zrodla (clean_essay), bez esejow z essays_2021, pary czlowiek-AI o podobnej dlugosci
calego eseju (pair_by_length): krotkie w calosci, dlugie jako okno z pelnych zdan (wspolna dlugosc i miejsce startu).
Nic nie jest ucinane w polowie zdania (build_record). Aplikacja ma ciac tak samo: helpers.essay_windows.
"""
import argparse
import json
import time

import torch
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from detektor.train.helpers import (
    MODELS_DIR,
    RUNS_DIR,
    corpus_counts,
    ensure_kev_on_path,
    gpu_callback,
    load_essay_rows,
)
from detektor.train.s1.datamodule import EssayDataModule
from detektor.train.s1.module import KevEssayModule


RUN = "jaredpalmer/kev-0.8b"
RUN_NAME = "kev08_essay_v4"
MAX_STATE = 512
MAX_BRANCH = 768
BATCH_SIZE = 1
MAX_EPOCHS = 1
LR = 2e-5
ACCUMULATE = 8
VAL_PAIRS = 1000              # walidacja: 1000 par czlowiek + AI
TEST_PAIRS = 2000
VAL_EVERY_STEPS = 2000        # krokow optymalizatora miedzy walidacjami
SAVE_EVERY_STEPS = 250        # last.ckpt do wznowienia


class Progress(L.Callback):
    """Linia postepu co N krokow optymalizatora (do pliku logu zamiast paska)."""

    def __init__(self, every=50):
        self.every = every
        self.t0 = None
        self.step0 = 0
        self.buf = []

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.time()
        self.step0 = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        m = trainer.callback_metrics
        if "train_loss" in m:
            self.buf.append((float(m["train_loss"]), float(m.get("train_acc", 0.0))))
        step = trainer.global_step
        if step and step % self.every == 0 and (batch_idx + 1) % trainer.accumulate_grad_batches == 0:
            done = step - self.step0
            el = time.time() - self.t0
            total = trainer.estimated_stepping_batches
            eta = el / max(done, 1) * (total - step)
            loss = sum(b[0] for b in self.buf) / max(len(self.buf), 1)
            acc = sum(b[1] for b in self.buf) / max(len(self.buf), 1)
            self.buf.clear()
            print(f"krok {step}/{total}  loss {loss:.4f}  acc {acc:.3f}  "
                  f"{el / 3600:.2f} h  ETA {eta / 3600:.1f} h", flush=True)

    def on_validation_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        if "val_loss" in m and not trainer.sanity_checking:
            print(f"WALIDACJA krok {trainer.global_step}: val_loss {float(m['val_loss']):.4f}  "
                  f"val_acc {float(m.get('val_acc', 0)):.4f}", flush=True)


def load_tokenizer(run):
    ensure_kev_on_path()
    from kev.checkpoint import Checkpoint
    from kev.model import load_tokenizer as kev_load_tokenizer

    meta = Checkpoint(run).meta
    return kev_load_tokenizer(meta.base, revision=meta.base_revision)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="nie wznawiaj od last.ckpt")
    args = ap.parse_args()

    ensure_kev_on_path()
    rows = load_essay_rows()
    counts = corpus_counts(rows)
    if counts["human"] == 0:
        raise SystemExit("Brak esejow ludzkich w data/essays/human")
    if counts["ai"] == 0:
        raise SystemExit("Brak esejow AI w data/essays/ai/<model>/*.txt - najpierw wygeneruj dane")

    out_dir = RUNS_DIR / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(RUN)
    dm = EssayDataModule(tok, max_state=MAX_STATE, batch_size=BATCH_SIZE, rows=rows,
                         val_pairs=VAL_PAIRS, test_pairs=TEST_PAIRS)
    dm.setup()
    # Lightning waliduje tylko co val_check_interval paczek - NIE na koncu epoki. Dlugosc epoki przycinamy do
    # wielokrotnosci odstepu (i akumulacji), zeby ostatnia walidacja wypadla na ostatniej paczce.
    n_val = max(1, round(len(dm.train_rows) / (VAL_EVERY_STEPS * ACCUMULATE)))
    val_every = len(dm.train_rows) // n_val // ACCUMULATE * ACCUMULATE
    dm.train_rows = dm.train_rows[: val_every * n_val]
    split = {name: corpus_counts(part) for name, part in
             (("train", dm.train_rows), ("val", dm.val_rows), ("test", dm.test_rows))}
    (out_dir / "corpus.json").write_text(json.dumps({"all": counts, **split}, indent=2), encoding="utf-8")
    print("korpus:", counts["total"], "| train", split["train"]["total"], "val", split["val"]["total"],
          "test", split["test"]["total"], f"| walidacja co {val_every // ACCUMULATE} krokow ({n_val}x)", flush=True)

    module = KevEssayModule(run=RUN, lr=LR, max_state=MAX_STATE, max_branch=MAX_BRANCH)

    best_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="best-{step}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    last_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="last",
        every_n_train_steps=SAVE_EVERY_STEPS,
        save_top_k=1,
        monitor=None,
        enable_version_counter=False,
    )
    early = EarlyStopping(monitor="val_loss", mode="min", patience=3)
    cbs = [best_cb, last_cb, early, Progress()]
    gcb = gpu_callback()
    if gcb is not None:
        cbs.append(gcb)

    trainer = L.Trainer(
        default_root_dir=str(out_dir),
        logger=CSVLogger(str(out_dir), name="logs"),
        max_epochs=MAX_EPOCHS,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else 32,
        accumulate_grad_batches=ACCUMULATE,
        gradient_clip_val=1.0,
        log_every_n_steps=10,
        val_check_interval=val_every,
        num_sanity_val_steps=2,
        enable_progress_bar=False,
        callbacks=cbs,
        enable_checkpointing=True,
    )

    last = out_dir / "checkpoints" / "last.ckpt"
    ckpt = str(last) if last.exists() and not args.fresh else None
    print("wznawiam od", ckpt if ckpt else "zera", flush=True)
    trainer.fit(module, datamodule=dm, ckpt_path=ckpt)

    best = best_cb.best_model_path or None
    print("najlepszy checkpoint:", best, flush=True)
    if len(dm.test_rows):
        trainer.test(module, datamodule=dm, ckpt_path=best)   # wczytuje najlepsze wagi do module

    saved = module.save_adapter(MODELS_DIR / "kev-0.8b-essay")
    print("zapisano adapter:", saved, flush=True)


if __name__ == "__main__":
    main()
