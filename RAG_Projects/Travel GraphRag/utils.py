import re
from datetime import datetime

COUNTY_WORDS = [
    "how many", "count", "most", "least", "list all", "which", "top", "number of"
]

def is_structured_question(q: str) -> bool:
    ql = q.lower().strip()
    return any(w in ql for w in COUNTY_WORDS)

def clean_wikipedia_text(text: str) -> str:
    # remove citations like [1], [23]
    text = re.sub(r"\[\d+\]", "", text)
    # remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

def now_iso() -> str:
    return datetime.utcnow().isoformat()
