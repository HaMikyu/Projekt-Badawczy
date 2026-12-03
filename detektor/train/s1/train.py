"""Trening Kev-0.8B (System One) na data/essays przez PyTorch Lightning.

    python -m detektor.train.s1.train
"""
from pathlib import Path
import json

import torch
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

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
MAX_STATE = 2048
MAX_BRANCH = 3072
BATCH_SIZE = 1
MAX_EPOCHS = 3
LR = 2e-5
ACCUMULATE = 8
LIMIT_TRAIN = None
LIMIT_VAL = None


def load_tokenizer(run):
    ensure_kev_on_path()
    from kev.checkpoint import Checkpoint
    from kev.model import load_tokenizer as kev_load_tokenizer

    meta = Checkpoint(run).meta
    return kev_load_tokenizer(meta.base, revision=meta.base_revision)


def main():
    ensure_kev_on_path()
    rows = load_essay_rows()
    counts = corpus_counts(rows)
    print("korpus:", counts)
    if counts["human"] == 0:
        raise SystemExit("Brak esejow ludzkich w data/essays/human")
    if counts["ai"] == 0:
        raise SystemExit("Brak esejow AI w data/essays/ai/<model>/*.txt - najpierw wygeneruj dane")

    out_dir = RUNS_DIR / "kev08_essay"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corpus.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    tok = load_tokenizer(RUN)
    dm = EssayDataModule(tok, max_state=MAX_STATE, batch_size=BATCH_SIZE)
    module = KevEssayModule(run=RUN, lr=LR, max_state=MAX_STATE, max_branch=MAX_BRANCH)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir / "checkpoints"),
        filename="kev08-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    early = EarlyStopping(monitor="val_loss", mode="min", patience=2)
    cbs = [ckpt_cb, early]
    gcb = gpu_callback()
    if gcb is not None:
        cbs.append(gcb)

    trainer = L.Trainer(
        default_root_dir=str(out_dir),
        max_epochs=MAX_EPOCHS,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="bf16-mixed" if torch.cuda.is_available() else 32,
        accumulate_grad_batches=ACCUMULATE,
        gradient_clip_val=1.0,
        log_every_n_steps=5,
        limit_train_batches=LIMIT_TRAIN,
        limit_val_batches=LIMIT_VAL,
        callbacks=cbs,
        enable_checkpointing=True,
    )

    trainer.fit(module, datamodule=dm)
    if len(dm.test_rows):
        trainer.test(module, datamodule=dm)

    saved = module.save_adapter(MODELS_DIR / "kev-0.8b-essay")
    print("zapisano adapter:", saved)


if __name__ == "__main__":
    main()
