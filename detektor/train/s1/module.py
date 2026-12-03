import torch
import torch.nn.functional as F
import lightning as L

from detektor.train.helpers import MODELS_DIR, ensure_kev_on_path
from detektor.train.s1.kev4bit import load_kev


class KevEssayModule(L.LightningModule):
    def __init__(
        self,
        run="jaredpalmer/kev-0.8b",
        lr=2e-5,
        weight_decay=0.01,
        max_state=2048,
        max_branch=3072,
    ):
        super().__init__()
        self.save_hyperparameters()
        ensure_kev_on_path()
        self.automatic_optimization = True
        self.tok = None
        self.model = None
        self._run = run
        self._lr = lr
        self._weight_decay = weight_decay
        self.max_state = max_state
        self.max_branch = max_branch

    def configure_model(self):
        if self.model is not None:
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok, self.model = load_kev(self._run, device=device, train=True)

    def forward_loss(self, records):
        encs = [
            self.model.encode(self.tok, rec, max_state=self.max_state, max_branch=self.max_branch)
            for rec in records
        ]
        device = next(self.model.parameters()).device
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = self.model.forward_batch(encs)
        losses = []
        correct = 0
        total = 0
        for zs, rec in zip(logits, records):
            for z, q in zip(zs, rec["questions"]):
                y = torch.tensor([q["label"]], device=z.device)
                losses.append(F.cross_entropy(z.float()[None], y))
                pred = int(torch.argmax(z).item())
                correct += int(pred == q["label"])
                total += 1
        loss = torch.stack(losses).mean()
        acc = correct / max(total, 1)
        return loss, acc

    def training_step(self, batch, batch_idx):
        loss, acc = self.forward_loss(batch)
        self.log("train_loss", loss, prog_bar=True, batch_size=len(batch))
        self.log("train_acc", acc, prog_bar=True, batch_size=len(batch))
        return loss

    def validation_step(self, batch, batch_idx):
        loss, acc = self.forward_loss(batch)
        self.log("val_loss", loss, prog_bar=True, batch_size=len(batch), sync_dist=False)
        self.log("val_acc", acc, prog_bar=True, batch_size=len(batch), sync_dist=False)
        return loss

    def test_step(self, batch, batch_idx):
        loss, acc = self.forward_loss(batch)
        self.log("test_loss", loss, batch_size=len(batch))
        self.log("test_acc", acc, batch_size=len(batch))
        return loss

    def configure_optimizers(self):
        params = list(self.model.trainable_parameters())
        if torch.cuda.is_available():
            import bitsandbytes as bnb
            return bnb.optim.PagedAdamW8bit(params, lr=self._lr, weight_decay=self._weight_decay)
        return torch.optim.AdamW(params, lr=self._lr, weight_decay=self._weight_decay)

    def save_adapter(self, out_dir=None):
        out = out_dir or (MODELS_DIR / "kev-0.8b-essay")
        out.mkdir(parents=True, exist_ok=True)
        self.model.lm.save_pretrained(str(out))
        torch.save(
            {
                "head": self.model.head.state_dict(),
                "temperature": float(self.model.head.temperature),
                "run": self._run,
                "max_state": self.max_state,
            },
            out / "essay_head.pt",
        )
        return out
