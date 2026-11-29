"""
Knowledge base: reads your PDFs and finds the passages that best match a query.

Put text-based PDFs in the 'knowledge' folder next to this file. On first use each PDF is
split into small chunks (keeping file name + page number) and indexed with BM25, a classic
keyword-ranking method. No embeddings, no paid services, nothing leaves your computer
until the agent sends the few matching passages to the AI model.
"""
import json
import os
import re

from pypdf import PdfReader
from rank_bm25 import BM25Okapi

KNOWLEDGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge")
CACHE_PATH = os.path.join(KNOWLEDGE_DIR, ".index_cache.json")
CHUNK_WORDS = 150   # size of one passage
OVERLAP_WORDS = 30  # shared words between neighbouring passages, so ideas aren't cut in half
MIN_TEXT_CHARS = 200  # a PDF with less text than this is probably a scan

_STOPWORDS = set("""a an and are as at be but by for from has have in is it its of on or that the
this to was were will with you your can how what which when where who why do does not no""".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 1 and w not in _STOPWORDS]


def _chunk_page(page_no: int, text: str) -> list[dict]:
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if len(piece) >= 15 or (start == 0 and piece):
            chunks.append({"page": page_no, "text": " ".join(piece)})
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def _extract_pdf(path: str) -> list[dict]:
    reader = PdfReader(path)
    chunks = []
    for i, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            chunks.extend(_chunk_page(i, text))
    return chunks


class KnowledgeBase:
    def __init__(self, directory: str = KNOWLEDGE_DIR):
        self.directory = directory
        self.chunks: list[dict] = []   # each: {"file", "page", "text"}
        self.docs = 0
        self.skipped: list[str] = []   # unreadable files or likely scans
        self._bm25 = None
        os.makedirs(directory, exist_ok=True)
        self._load()

    def _load(self) -> None:
        cache_path = os.path.join(self.directory, ".index_cache.json")
        try:
            with open(cache_path, encoding="utf-8") as f:
                cache = json.load(f)
        except (OSError, ValueError):
            cache = {}
        new_cache = {}

        for name in sorted(os.listdir(self.directory)):
            if not name.lower().endswith(".pdf"):
                continue
            path = os.path.join(self.directory, name)
            st = os.stat(path)
            sig = [st.st_size, int(st.st_mtime)]
            entry = cache.get(name)
            if entry and entry.get("sig") == sig:
                file_chunks = entry["chunks"]
            else:
                try:
                    file_chunks = _extract_pdf(path)
                except Exception:
                    self.skipped.append(f"{name} (could not be read)")
                    continue
            if sum(len(c["text"]) for c in file_chunks) < MIN_TEXT_CHARS:
                self.skipped.append(f"{name} (no readable text, maybe a scan)")
                continue
            new_cache[name] = {"sig": sig, "chunks": file_chunks}
            self.docs += 1
            self.chunks.extend({"file": name, **c} for c in file_chunks)

        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(new_cache, f)
        except OSError:
            pass
        if self.chunks:
            self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, query: str, k: int = 3) -> list[dict]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in best if scores[i] > 0]
