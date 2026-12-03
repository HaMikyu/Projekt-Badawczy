import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from helpers import collect_studycorgi_urls, download_single_essay, existing_slugs, slug_from_url


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "essays" / "human"
MAX_WORKERS = 8


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Zbieram URL-e StudyCorgi (sitemap, rok <= 2021)...")
    links = collect_studycorgi_urls()
    print(f"URL-e: {len(links)}")

    known = existing_slugs(OUTPUT_DIR)
    todo = [u for u in links if slug_from_url(u) not in known]
    print(f"Juz mam: {len(known)}, do pobrania: {len(todo)}")

    saved = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_single_essay, url, OUTPUT_DIR, known): url
            for url in todo
        }
        for done_count, future in enumerate(as_completed(futures), start=1):
            item = future.result()
            if item and item != "skip":
                saved += 1
            else:
                failed += 1
            if done_count % 50 == 0 or done_count == len(todo):
                print(f"Postep: {done_count}/{len(todo)} (nowe: {saved}, bledy/puste: {failed})")
            if done_count % 25 == 0:
                time.sleep(0.4)

    print(f"Koniec StudyCorgi. Nowe: {saved}, bledy/puste: {failed}")
    print(f"Folder: {OUTPUT_DIR}")
    print(f"Razem plikow txt: {len(list(OUTPUT_DIR.glob('*.txt')))}")


if __name__ == "__main__":
    main()
