import requests
from bs4 import BeautifulSoup

from utils import clean_wikipedia_text

def extract_text_from_wikipedia(url: str) -> str:
    """
    Extracts main text from a Wikipedia URL (basic but effective).
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")

    # Main content container
    content = soup.select_one("#mw-content-text")
    if not content:
        return ""

    # Remove tables, infoboxes, navboxes, references section, etc.
    for sel in [
        "table", "sup.reference", "ol.references", "div.reflist",
        "div.navbox", "div.mw-references-wrap", "span.mw-editsection"
    ]:
        for el in content.select(sel):
            el.decompose()

    # Collect paragraphs
    paragraphs = [p.get_text(" ", strip=True) for p in content.find_all("p")]
    text = " ".join([p for p in paragraphs if len(p) > 60])

    # Cut off common noisy sections if present
    cut_markers = ["See also", "References", "External links", "Further reading"]
    for m in cut_markers:
        idx = text.find(m)
        if idx != -1:
            text = text[:idx]
            break

    return clean_wikipedia_text(text)
