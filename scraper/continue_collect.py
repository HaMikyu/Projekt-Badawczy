"""Dokoncz zbieranie ludzkich esejow (StudyCorgi + gotowe korpusy).

    python scraper/continue_collect.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from download_essays import main as scrape_studycorgi
from import_datasets import import_asap, import_ivypanda, import_persuade, write_samples


HUMAN = ROOT / "data" / "essays" / "human"


def main():
    HUMAN.mkdir(parents=True, exist_ok=True)
    print("start, mam juz:", len(list(HUMAN.glob("*.txt"))))
    try:
        import_asap()
    except Exception as e:
        print("asap:", e)
    try:
        import_persuade()
    except Exception as e:
        print("persuade:", e)
    try:
        import_ivypanda()
    except Exception as e:
        print("ivypanda:", e)
    scrape_studycorgi()
    write_samples()
    print("koniec, razem:", len(list(HUMAN.glob("*.txt"))))


if __name__ == "__main__":
    main()
