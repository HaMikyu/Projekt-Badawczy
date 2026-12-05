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
        max_state=512,
        max_branch=768,
        init_adapter=None,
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
        self.init_adapter = init_adapter        # douczanie: start z naszego adaptera (save_adapter), nie z Kev
        self.strict_loading = False            # checkpoint trzyma tylko LoRA + head (backbone NF4 wczytuje load_kev)

    def on_save_checkpoint(self, checkpoint):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        keep |= {f"model.head.{k}" for k in self.model.head.state_dict()}
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k in keep}

    def configure_model(self):
        if self.model is not None:
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok, self.model = load_kev(self._run, device=device, train=True)
        # Kev dzieli logity przez swoja temperature kalibracji (2.35) w trybie eval - walidacja liczylaby loss w innej
        # skali niz trening (T=1). Po douczeniu stara kalibracja i tak nie obowiazuje: T=1, kalibracja osobno na val.
        self.model.head.temperature = 1.0
        if self.init_adapter:
            self._load_adapter(self.init_adapter, device)

    def _load_adapter(self, adapter_dir, device):
        from pathlib import Path
        from peft.utils import load_peft_weights, set_peft_model_state_dict

        adapter_dir = Path(adapter_dir)
        weights = load_peft_weights(str(adapter_dir), device=device)
        res = set_peft_model_state_dict(self.model.lm, weights)
        bad = [k for k in getattr(res, "unexpected_keys", []) if "lora" in k]
        if bad:
            raise RuntimeError(f"LoRA z {adapter_dir} nie pasuje: {len(bad)} nieznanych kluczy, np. {bad[:3]}")
        meta = torch.load(adapter_dir / "essay_head.pt", map_location="cpu")
        self.model.head.load_state_dict(meta["head"])
        n = sum(1 for p in self.model.parameters() if p.requires_grad)
        print(f"start z adaptera {adapter_dir} ({len(weights)} tensorow LoRA, trenowalnych parametrow: {n})", flush=True)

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

    # Walidacja: kilka zbiorow (v5: stary v4 + trudny). val_loss / val_acc = SREDNIA zbiorow (kazdy liczy sie tak
    # samo, niezaleznie od rozmiaru); val_loss_<i> osobno. Przy jednym zbiorze = zwykla srednia jak w v4.
    def on_validation_epoch_start(self):
        self._val = {}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        loss, acc = self.forward_loss(batch)
        s = self._val.setdefault(dataloader_idx, [0.0, 0.0, 0])
        s[0] += float(loss) * len(batch)
        s[1] += acc * len(batch)
        s[2] += len(batch)
        return loss

    def on_validation_epoch_end(self):
        if not self._val:
            return
        losses, accs = [], []
        for i, (l_sum, a_sum, n) in sorted(self._val.items()):
            losses.append(l_sum / n)
            accs.append(a_sum / n)
            if len(self._val) > 1:
                self.log(f"val_loss_{i}", losses[-1], sync_dist=False)
                self.log(f"val_acc_{i}", accs[-1], sync_dist=False)
        self.log("val_loss", sum(losses) / len(losses), prog_bar=True, sync_dist=False)
        self.log("val_acc", sum(accs) / len(accs), prog_bar=True, sync_dist=False)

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
