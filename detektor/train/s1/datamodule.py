from torch.utils.data import DataLoader, Dataset
import lightning as L

from detektor.train.helpers import (
    drop_last_sentence,
    flatten,
    essay_lengths,
    load_essay_rows,
    pair_by_length,
    row_text,
    split_essay_rows,
    window_text,
)
from detektor.train.s1.questions import ESSAY_Q, QUESTION_IDS

GENRE = "student_essay"


def build_record(text, tok, max_state, question_ids=QUESTION_IDS):
    """Rekord Kev dla tekstu, ktory MIESCI SIE w max_state bez przycinania przez Kev (Kev ucina stan w polowie zdania).
    Za dlugi -> zdejmujemy cale zdania z konca. -> (rekord, tekst, ile zdan zdjeto)."""
    from kev.api import SystemOneRequest, to_record
    from kev.model import user_tokens

    qs = {k: ESSAY_Q[k] for k in question_ids}
    dropped = 0
    while True:
        rec, _ = to_record(SystemOneRequest(state={"genre": GENRE, "text": text}, questions=qs))
        if len(user_tokens(tok, rec["state"])) + 1 <= max_state:
            return rec, text, dropped
        shorter = drop_last_sentence(text)
        if not shorter or shorter == text:
            return rec, text, dropped           # jedno gigantyczne "zdanie" - zostawiamy (rzadkie)
        text, dropped = shorter, dropped + 1


def model_text(row):
    """Tekst, ktory widzi model: oczyszczony esej, caly albo okno pary (window_text), jednym blokiem."""
    text = row_text(row)
    win = row.get("window")
    return flatten(window_text(text, *win) if win else text)


class EssayDataset(Dataset):
    def __init__(self, rows, tok, max_state=512, question_ids=None, offset=0):
        self.rows = rows
        self.offset = offset                    # wznowienie: element i to rows[i + offset]
        self.tok = tok
        self.max_state = max_state
        self.question_ids = question_ids or QUESTION_IDS

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[(idx + self.offset) % len(self.rows)]
        rec, _, _ = build_record(model_text(row), self.tok, self.max_state, self.question_ids)
        y = int(row["generated"])
        for q in rec["questions"]:
            q["label"] = y
        rec["_meta"] = {"generated": y, "source": row["source"], "file": row["file"]}
        return rec


def collate_records(batch):
    return batch


class EssayDataModule(L.LightningDataModule):
    """Podzial train/val/test po hashu pliku, potem w kazdej czesci pary czlowiek-AI o podobnej dlugosci
    (pair_by_length): klasy maja ten sam rozklad dlugosci i tak samo czesto sa calym esejem / fragmentem."""

    def __init__(self, tok, max_state=512, batch_size=1, num_workers=0, min_words=80, seed=0, rows=None,
                 train_pairs=None, val_pairs=1000, test_pairs=2000):
        super().__init__()
        self.tok = tok
        self.max_state = max_state
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.min_words = min_words
        self.seed = seed
        self._rows = rows
        self.n_pairs = (train_pairs, val_pairs, test_pairs)
        self.train_rows = []
        self.val_rows = []
        self.test_rows = []

    def setup(self, stage=None):
        if self.train_rows:
            return
        rows = self._rows if self._rows is not None else load_essay_rows(min_words=self.min_words)
        lengths = essay_lengths(rows)
        parts = split_essay_rows(rows, seed=self.seed)
        self.train_rows, self.val_rows, self.test_rows = (
            pair_by_length(part, lengths, n, seed=self.seed + k, min_words=self.min_words)
            for k, (part, n) in enumerate(zip(parts, self.n_pairs))
        )

    def _loader(self, rows, shuffle):
        return DataLoader(EssayDataset(rows, self.tok, self.max_state), batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, collate_fn=collate_records)

    def train_dataloader(self):
        # Kolejnosc jest juz losowa i stala (pair_by_length tasuje z seedem), wiec bez shuffle. Po wznowieniu z
        # last.ckpt pomijamy przerobione przyklady - zwykly DataLoader zaczalby epoke od poczatku w nowej kolejnosci
        # (powtorki, dluzsza epoka, walidacja nie na koncu).
        done = 0
        if self.trainer is not None:
            done = self.trainer.global_step * self.trainer.accumulate_grad_batches * self.batch_size
        if done:
            print(f"[dane] wznowienie: pomijam {done} przerobionych przykladow", flush=True)
        # Dlugosc zostaje pelna: Lightning konczy epoke, gdy licznik paczek (odtworzony z checkpointu) dojdzie do
        # len(loadera), wiec przesuwamy indeks zamiast skracac liste.
        ds = EssayDataset(self.train_rows, self.tok, self.max_state, offset=done)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
                          collate_fn=collate_records)

    def val_dataloader(self):
        return self._loader(self.val_rows, False)

    def test_dataloader(self):
        return self._loader(self.test_rows, False)
