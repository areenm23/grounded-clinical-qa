"""In-memory vector store with a lexical (TF-IDF) fallback when the embedding API is unavailable."""
import hashlib, json, math, re
from collections import Counter
from pathlib import Path
import numpy as np
from .llm import LLMError, EMBED_MODEL
from .phi import mask

TOP_K = 5
MAX_CHART_CHUNKS = 12  # a selected chart this small is shown whole; a longer one is cut to its best chunks
MIN_SCORE = {"embedding": 0.55, "lexical": 0.08}   # below this the best hit counts as "nothing relevant"
KEEP_WITHIN = {"embedding": 0.12, "lexical": 0.20}  # drop hits far below the best one
STOP = set("a an the of in on for to and or is are was were be what which who does do how with this that patient".split())


def _toks(s):
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP]


class Retriever:
    def __init__(self, chunks, client=None, cache_dir=".cache"):
        self.chunks, self.client = chunks, client
        self.cache = Path(cache_dir) / "embeddings.json"
        self.vectors = None
        df = Counter(t for c in chunks for t in set(_toks(c.indexed_text)))
        self.idf = {t: math.log((1 + len(chunks)) / (1 + d)) + 1 for t, d in df.items()}
        self.lex = [self._tfidf(c.indexed_text) for c in chunks]

    def _tfidf(self, text):
        tf = Counter(_toks(text))
        v = {t: n * self.idf.get(t, math.log(1 + len(self.chunks)) + 1) for t, n in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def _doc_vectors(self):
        if self.vectors is None:
            texts = [mask(c.indexed_text) for c in self.chunks]
            key = hashlib.sha256((EMBED_MODEL + "\x00".join(texts)).encode()).hexdigest()
            saved = json.loads(self.cache.read_text()) if self.cache.exists() else {}
            if saved.get("key") == key:
                vecs = saved["vectors"]
            else:
                vecs = []
                for i in range(0, len(texts), 50):
                    vecs += self.client.embed(texts[i:i + 50], "RETRIEVAL_DOCUMENT")
                self.cache.parent.mkdir(exist_ok=True)
                self.cache.write_text(json.dumps({"key": key, "vectors": vecs}))
            m = np.array(vecs)
            self.vectors = m / np.linalg.norm(m, axis=1, keepdims=True)
        return self.vectors

    def search(self, query, k=TOP_K, doc_id=None):
        """Returns (hits [(chunk, score)], mode).

        With doc_id, every other patient's note is hidden and the selected chart is included as a unit: ranking
        chunks of one chart against policy text dropped the patient facts a criteria question depends on."""
        mode, scores = "lexical", None
        if self.client is not None:
            try:
                q = np.array(self.client.embed([mask(query)], "RETRIEVAL_QUERY")[0])
                scores, mode = self._doc_vectors() @ (q / np.linalg.norm(q)), "embedding"
            except LLMError:
                scores = None
        if scores is None:
            qv = self._tfidf(query)
            scores = [sum(w * v.get(t, 0) for t, w in qv.items()) for v in self.lex]
        pool = [(c, float(s)) for c, s in zip(self.chunks, scores)
                if doc_id is None or c.doc_id == doc_id or not c.doc_id.startswith("note_")]
        pool.sort(key=lambda x: -x[1])
        if not pool or pool[0][1] < MIN_SCORE[mode]:
            return [], mode
        chart = [(c, s) for c, s in pool if c.doc_id == doc_id][:MAX_CHART_CHUNKS]
        refs = [(c, s) for c, s in pool if c.doc_id != doc_id]
        if refs:
            floor = refs[0][1] - KEEP_WITHIN[mode]
            refs = [(c, s) for c, s in refs[:k] if s >= floor]
        return chart + refs, mode
