from torch.utils.data import DataLoader, Dataset
import lightning as L

from detektor.train.helpers import load_essay_rows, split_essay_rows
from detektor.train.s1.questions import ESSAY_Q, QUESTION_IDS


class EssayDataset(Dataset):
    def __init__(self, rows, tok, max_state=2048, question_ids=None):
        self.rows = rows
        self.tok = tok
        self.max_state = max_state
        self.question_ids = question_ids or QUESTION_IDS

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        from kev.api import SystemOneRequest, to_record

        row = self.rows[idx]
        ids = self.tok(row["text"], add_special_tokens=False).input_ids[: self.max_state - 1]
        text = self.tok.decode(ids)
        qs = {k: ESSAY_Q[k] for k in self.question_ids}
        rec, _ = to_record(SystemOneRequest(state={"genre": "student_essay", "text": text}, questions=qs))
        y = int(row["generated"])
        for q in rec["questions"]:
            q["label"] = y
        rec["_meta"] = {
            "generated": y,
            "source": row["source"],
            "file": row["file"],
        }
        return rec


def collate_records(batch):
    return batch


class EssayDataModule(L.LightningDataModule):
    def __init__(self, tok, max_state=2048, batch_size=1, num_workers=0, min_words=80, seed=0):
        super().__init__()
        self.tok = tok
        self.max_state = max_state
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.min_words = min_words
        self.seed = seed
        self.train_rows = []
        self.val_rows = []
        self.test_rows = []

    def setup(self, stage=None):
        rows = load_essay_rows(min_words=self.min_words)
        train, val, test = split_essay_rows(rows, seed=self.seed)
        self.train_rows = train
        self.val_rows = val
        self.test_rows = test

    def train_dataloader(self):
        return DataLoader(
            EssayDataset(self.train_rows, self.tok, self.max_state),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_records,
        )

    def val_dataloader(self):
        return DataLoader(
            EssayDataset(self.val_rows, self.tok, self.max_state),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_records,
        )

    def test_dataloader(self):
        return DataLoader(
            EssayDataset(self.test_rows, self.tok, self.max_state),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_records,
        )
