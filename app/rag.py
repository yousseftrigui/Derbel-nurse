"""Tiny BM25 retrieval over knowledge/*.md (no external service, offline, auditable)."""
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge"
STOP = {"the", "and", "for", "you", "your", "are", "with", "that", "this", "les", "des", "est",
        "pas", "une", "mon", "ma", "que", "qui", "dans", "pour", "and", "can", "not", "have"}


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def toks(t: str):
    return [w for w in re.findall(r"[a-z0-9]+", norm(t)) if len(w) > 2 and w not in STOP]


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", norm(title)).strip("-")


@lru_cache(maxsize=1)
def chunks() -> list[dict]:
    out = []
    for f in sorted(KB_DIR.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        if text.startswith("---"):
            text = text.split("---", 2)[2]
        for part in re.split(r"^## ", text, flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            kw = re.search(r"^Keywords:(.*)$", body, flags=re.M)
            kw = kw.group(1) if kw else ""
            body = re.sub(r"^Keywords:.*$", "", body, flags=re.M).strip()
            out.append({"id": f"{f.stem}#{slug(title)}", "doc": f.stem, "title": title.strip(),
                        "text": body, "_t": toks((title + " ") * 2 + (kw + " ") * 2 + body)})
    return out


def get(chunk_id: str):
    return next((c for c in chunks() if c["id"] == chunk_id), None)


def search(query: str, k: int = 3) -> list[dict]:
    cs, q = chunks(), set(toks(query))
    if not q:
        return []
    avg = sum(len(c["_t"]) for c in cs) / len(cs)
    df = {w: sum(w in c["_t"] for c in cs) for w in q}
    scored = []
    for c in cs:
        s = 0.0
        for w in q:
            tf = c["_t"].count(w)
            if tf:
                idf = math.log(1 + (len(cs) - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(c["_t"]) / avg))
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return [{k_: v for k_, v in c.items() if k_ != "_t"} | {"score": round(s, 2)} for s, c in scored[:k]]
