"""Wczytanie i podsumowanie korpusu data/essays.

    python -m detektor.train.s1.load_data
"""
import json

from detektor.train.helpers import corpus_counts, load_essay_rows, split_essay_rows


def main():
    rows = load_essay_rows()
    counts = corpus_counts(rows)
    train, val, test = split_essay_rows(rows)
    print(json.dumps({
        "counts": counts,
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "train_human": sum(1 for r in train if r["generated"] == 0),
        "train_ai": sum(1 for r in train if r["generated"] == 1),
        "val_human": sum(1 for r in val if r["generated"] == 0),
        "val_ai": sum(1 for r in val if r["generated"] == 1),
    }, indent=2))


if __name__ == "__main__":
    main()
