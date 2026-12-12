"""Section-aware chunking.

Clinical and policy text is organised by headed sections, and the section decides the meaning of a sentence
("History" vs "Assessment"). So we never merge across sections, we prefix every chunk with document and section
titles, and only split a section when it exceeds MAX_WORDS, with a one-sentence overlap so a statement and the
sentence that qualifies it are not separated."""
import re
from dataclasses import dataclass
from pathlib import Path

MAX_WORDS = 120
OVERLAP_SENTENCES = 1


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def indexed_text(self):
        return f"{self.title} | {self.section}\n{self.text}"


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", " ".join(text.split())) if s.strip()]


def split_section(text, max_words=MAX_WORDS, overlap=OVERLAP_SENTENCES):
    out, cur = [], []
    for s in _sentences(text):
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
            out.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_document(path):
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    title = raw.splitlines()[0].lstrip("# ").strip()
    chunks, n = [], 0
    for block in re.split(r"^## ", raw, flags=re.M)[1:]:
        section, _, body = block.partition("\n")
        for piece in split_section(body):
            n += 1
            chunks.append(Chunk(f"{path.stem}#{n}", path.stem, title, section.strip(), piece))
    return chunks


def load_corpus(folder):
    return [c for p in sorted(Path(folder).glob("*.md")) for c in chunk_document(p)]
