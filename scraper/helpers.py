import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

STOP_EXACT = {
    "works cited",
    "work cited",
    "references",
    "reference",
    "reference list",
    "bibliography",
    "footnotes",
    "citations",
    "sources",
    "sources cited",
    "list of references",
    "appendix",
    "appendices",
}

PROMO_PHRASES = (
    "we will write a custom",
    "get your 100% customized",
    "custom academic paper",
    "use a 15% discount",
    "study corgi",
    "studycorgi",
    "check out our",
    "check out this",
    "are you about to write",
    "are you looking for an essay",
    "essay sample",
    "essay example",
    "then you are at the right place",
    "here, you’ll find",
    "here, you'll find",
    "here you’ll find",
    "here you'll find",
    "this essay sample is for you",
)

SITEMAP_INDEX = "https://studycorgi.com/sitemap.xml"
MAX_YEAR = 2021


def fetch_html(url, retries=3, sleep=1.0):
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)
            if response.status_code == 200:
                return response.text
            if response.status_code in (403, 429):
                time.sleep(sleep * (attempt + 2) * 2)
                continue
        except requests.RequestException:
            pass
        time.sleep(sleep * (attempt + 1))
    return None


def clean_text(text):
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(r"\s+", " ", text).strip()


def is_stop_heading(text):
    low = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    if low in STOP_EXACT:
        return True
    return low.startswith(("works cited", "references", "reference list", "bibliography"))


def is_promo(text):
    low = text.lower()
    return any(phrase in low for phrase in PROMO_PHRASES)


def extract_essay_text(html):
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    title = clean_text(h1.get_text(" ", strip=True)) if h1 else ""
    box = soup.select_one(".article__content")
    if not box:
        return title, ""

    children = list(box.find_all(recursive=False))
    toc_index = -1
    for i, child in enumerate(children):
        classes = child.get("class") or []
        if "toc" in classes:
            toc_index = i
            break
    if toc_index != -1:
        children = children[toc_index + 1 :]

    paragraphs = []
    for child in children:
        name = child.name
        if name in ("h2", "h3", "h4"):
            heading = clean_text(child.get_text(" ", strip=True))
            if is_stop_heading(heading):
                break
        elif name == "p":
            txt = clean_text(child.get_text(" ", strip=True))
            if txt and not is_promo(txt):
                paragraphs.append(txt)
    return title, "\n\n".join(paragraphs)


def slug_from_url(url):
    path = urlparse(url).path.strip("/")
    slug = path.split("/")[-1] if path else "essay"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", slug).strip("_").lower()
    return slug[:90] or "essay"


def content_hash(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def existing_slugs(output_dir):
    found = set()
    for path in Path(output_dir).glob("*.txt"):
        name = path.stem.lower()
        if "_" in name and name.split("_", 1)[0].isdigit():
            name = name.split("_", 1)[1]
        found.add(name)
    return found


def year_from_post_sitemap(url):
    m = re.search(r"sitemap-pt-post-(\d{4})-", url)
    return int(m.group(1)) if m else None


def list_pre2022_post_sitemaps():
    html = fetch_html(SITEMAP_INDEX)
    if not html:
        return []
    soup = BeautifulSoup(html, "xml")
    out = []
    for loc in soup.find_all("loc"):
        url = loc.text.strip()
        if "sitemap-pt-post-" not in url:
            continue
        year = year_from_post_sitemap(url)
        if year is not None and year <= MAX_YEAR:
            out.append(url)
    return sorted(out)


def urls_from_sitemap(sitemap_url):
    html = fetch_html(sitemap_url)
    if not html:
        return []
    soup = BeautifulSoup(html, "xml")
    urls = []
    for loc in soup.find_all("loc"):
        url = loc.text.strip()
        path = urlparse(url).path.strip("/")
        if not path or "/" in path:
            continue
        if path.startswith(("year", "category", "tag", "page", "topic", "blog")):
            continue
        urls.append(url)
    return urls


def collect_studycorgi_urls():
    urls = []
    seen = set()
    for sm in list_pre2022_post_sitemaps():
        for url in urls_from_sitemap(sm):
            if url not in seen:
                seen.add(url)
                urls.append(url)
        time.sleep(0.3)
    return urls


def save_essay(output_dir, slug, body, prefix=""):
    name = f"{prefix}{slug}.txt" if prefix else f"{slug}.txt"
    path = Path(output_dir) / name
    path.write_text(body.strip() + "\n", encoding="utf-8")
    return path.name


def download_single_essay(url, output_dir, known_slugs):
    slug = slug_from_url(url)
    if slug in known_slugs:
        return "skip"
    html = fetch_html(url)
    if not html:
        return None
    title, body = extract_essay_text(html)
    if len(body.split()) < 80:
        return None
    save_essay(output_dir, slug, body)
    known_slugs.add(slug)
    return slug
