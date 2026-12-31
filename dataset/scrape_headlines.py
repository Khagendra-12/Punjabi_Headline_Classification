import os, re, time
from collections import Counter
from datetime import date
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
import pandas as pd
import requests
from bs4 import BeautifulSoup

SITES = [
    "https://www.punjabitribuneonline.com",
    "https://punjabi.abplive.com",
    "https://jagbani.punjabkesari.in",
    "https://punjabi.news18.com",
    "https://www.punjabijagran.com",
]

SECTIONS = {
    "Sports": {"sports", "sport", "khed"},
    "World": {"world", "international", "videsh"},
    "National": {"nation", "national", "india", "desh"},
    "Education": {"education", "education-jobs", "career"},
    "Lifestyle": {"lifestyle", "life-style", "entertainment"},
    "Religious": {"religion", "religious", "dharm", "dharam"},
    "Health": {"health", "sehat"},
    "Crime": {"crime"},
    "Literature": {"literature", "sahit", "sahitya"},
}
# Used for classes that sites rarely give their own section
KEYWORDS = {
    "Literature": ["ਕਵਿਤਾ", "ਕਹਾਣੀ", "ਸਾਹਿਤ", "ਪੁਸਤਕ", "ਗ਼ਜ਼ਲ"],
    "Religious": ["ਗੁਰਦੁਆਰਾ", "ਗੁਰਪੁਰਬ", "ਪ੍ਰਕਾਸ਼ ਪੁਰਬ", "ਸ੍ਰੀ ਦਰਬਾਰ ਸਾਹਿਬ", "ਅਕਾਲ ਤਖ਼ਤ", "ਮੰਦਰ"],
}
PER_CLASS = 500
PER_SITE = 100
MAX_PAGES, DELAY = 6, 2.0
AGENT = "StudentResearchScraper/1.0 (academic project)"
XLSX, CSV = "scraped_headlines.xlsx", "scraped_headlines.csv"

session = requests.Session()
session.headers["User-Agent"] = AGENT
robots_cache = {}

def norm(text):
    return " ".join(re.sub(r"[^\w\u0A00-\u0A7F]+", " ", str(text)).lower().split())

def allowed(url):
    root = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if root not in robots_cache:
        parser = RobotFileParser()
        try:
            r = session.get(root + "/robots.txt", timeout=20)
            if r.status_code == 404:
                parser.parse([])
            else:
                r.raise_for_status()
                parser.parse(r.text.splitlines())
        except requests.RequestException:
            parser.parse(["User-agent: *", "Disallow: /"])
        robots_cache[root] = parser
    return robots_cache[root].can_fetch(AGENT, url)

def fetch(url):
    if not allowed(url):
        print("  skipped (robots.txt):", url)
        return None
    time.sleep(DELAY)
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print("  failed:", url, e)
        return None
    return BeautifulSoup(r.content, "html.parser")

def segments(url):
    return [p for p in urlparse(url).path.lower().split("/") if p]

def find_sections(site):
    """Read the home page menu and return {label: (section_url, url_word)}."""
    soup = fetch(site + "/")
    found = {}
    if soup is None:
        return found
    for a in soup.find_all("a", href=True):
        url = urljoin(site + "/", a["href"]).split("?")[0].split("#")[0]
        parts = segments(url)
        if urlparse(url).netloc != urlparse(site).netloc or not 1 <= len(parts) <= 3:
            continue
        for label, words in SECTIONS.items():
            if parts[-1] in words and label not in found:
                found[label] = (url.rstrip("/") + "/", parts[-1])
    return found

def headlines(soup, base, word):
    """Yield (title, link) for articles belonging to this section."""
    for a in soup.find_all("a", href=True):
        url = urljoin(base, a["href"]).split("#")[0]
        parts = segments(url)
        if urlparse(url).netloc != urlparse(base).netloc or word not in parts[:-1]:
            continue
        title = " ".join((a.get("title") or a.get_text(" ")).split())
        gurmukhi = sum("\u0a00" <= c <= "\u0a7f" for c in title)
        if 4 <= len(title.split()) <= 30 and gurmukhi >= 10:
            yield title, url

def crawl(url, word):
    """Go through a section's pages until no new headlines appear."""
    seen_links, pattern = set(), None
    for page in range(1, MAX_PAGES + 1):
        patterns = [""] if page == 1 else ([pattern] if pattern else ["page/{}/", "page-{}/", "?page={}"])
        new = []
        for p in patterns:
            soup = fetch(url + p.format(page))
            if soup is None:
                continue
            new = [(t, l) for t, l in headlines(soup, url, word) if l not in seen_links]
            if new:
                pattern = p if page > 1 else None
                break
        if not new:
            return
        for title, link in new:
            if link not in seen_links:
                seen_links.add(link)
                yield title, link

def keyword_label(title):
    for label, words in KEYWORDS.items():
        if any(w in title for w in words):
            return label
    return None

def main():
    rows = pd.read_excel(XLSX).fillna("").to_dict("records") if os.path.exists(XLSX) else []
    for r in rows:
        r.setdefault("label_source", "section")
    seen = {norm(r["headline"]) for r in rows}
    if os.path.exists("punjabi_headlines_clean.csv"):
        seen |= {norm(h) for h in pd.read_csv("punjabi_headlines_clean.csv")["headline"]}
    else:
        print("Warning: clean dataset not found, overlap is not being checked")
    total = Counter(r["section_label"] for r in rows)

    def add(title, link, label, source):
        seen.add(norm(title))
        total[label] += 1
        rows.append({"headline": title, "section_label": label, "final_label": "", "url": link,
                     "scraped_on": date.today().isoformat(), "label_source": source})

    for site in SITES:
        print("\n" + site)
        sections = find_sections(site)
        print("  sections found:", ", ".join(sections) or "none")
        for label, (url, word) in sections.items():
            added = 0
            if total[label] >= PER_CLASS:
                continue
            for title, link in crawl(url, word):
                if norm(title) in seen:
                    continue
                by_keyword = keyword_label(title)
                if by_keyword and by_keyword != label:
                    if total[by_keyword] < PER_CLASS:
                        add(title, link, by_keyword, "keyword")
                    continue
                add(title, link, label, "section")
                added += 1
                if added >= PER_SITE or total[label] >= PER_CLASS:
                    break
            print(f"  {label}: +{added} (total {total[label]})")

        if rows:
            out = pd.DataFrame(rows)
            out.to_excel(XLSX, index=False)
            out.to_csv(CSV, index=False, encoding="utf-8-sig")

    print("\nTotals:", dict(total))
    for label in SECTIONS:
        if total[label] < PER_CLASS:
            print(f"Short on {label}: {total[label]} of {PER_CLASS}")

if __name__ == "__main__":
    main()