"""Stage 2: index and retrieve with BM25 (lexical search, no model download needed).

BM25 score of chunk d for query q:  sum over terms t in q of
    idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
Dense embeddings (e.g., a multilingual sentence encoder) are a drop-in upgrade; see README "Extensions".
"""
import json
import math
import re
from collections import Counter

from . import config

STOPWORDS = set("""
a an and are as at be been being but by can could did do does doing for from had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not of off on once only or
other our ours out over own same she should so some such than that the their theirs them then there these
they this those through to too under until up very was we were what when where which while who whom why
will with would you your yours about above after again against all also am any because before below
between both down during each few further let may might must shall us via within without
tell please know want like using use used get got make made one two three whether
""".split())

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def stem(w):
    """Light suffix stripping so 'falls'/'fall', 'sensors'/'sensor', 'monitoring'/'monitored',
    'engaged'/'engagement' and 'device'/'devices' share a stem. (A real stemmer, e.g. Porter, does more.)"""
    for suf, rep in (("ments", ""), ("ment", ""), ("ings", ""), ("ing", ""), ("ies", "y"), ("ed", ""), ("es", ""),
                     ("s", "")):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)] + rep
            break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def tokenize(text):
    return [stem(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, chunks, k1=config.BM25_K1, b=config.BM25_B):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lens) / max(len(self.lens), 1)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def load(cls, path=config.CHUNKS_FILE):
        with open(path, encoding="utf-8") as f:
            return cls([json.loads(line) for line in f if line.strip()])

    def score(self, q_terms, i):
        d, dl, s = self.docs[i], self.lens[i], 0.0
        for t in q_terms:
            tf = d.get(t)
            if tf:
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def upper_bound(self, q_terms):
        """Score a chunk would get if it contained every query term many times (used to normalise to 0..1)."""
        return sum(self.idf.get(t, 0.0) * (self.k1 + 1) for t in q_terms) or 1.0

    def search(self, query, k=config.TOP_K):
        q_terms = list(dict.fromkeys(tokenize(query)))  # unique, order kept
        if not q_terms:
            return q_terms, []
        scored = [(self.score(q_terms, i), i) for i in range(len(self.docs))]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(reverse=True)
        hits = [{**self.chunks[i], "score": round(s, 3)} for s, i in scored[:k]]
        return q_terms, hits

    def stats(self, q_terms, hits):
        """rel: top score / upper bound (0..1).
        cov: idf-weighted share of the query found in the top 3 hits. Rare or unknown words ("Chiang Mai",
        "brand", "subsidy") carry more weight, so a passage that matches only the generic words scores low."""
        if not q_terms or not hits:
            return {"rel": 0.0, "cov": 0.0, "known_terms": 0}
        max_idf = max(self.idf.values())
        weight = {t: self.idf.get(t, max_idf) for t in q_terms}
        top_terms = set()
        for h in hits[:3]:
            top_terms.update(tokenize(h["text"]))
        cov = sum(w for t, w in weight.items() if t in top_terms) / sum(weight.values())
        return {"rel": round(hits[0]["score"] / self.upper_bound(q_terms), 3), "cov": round(cov, 2),
                "known_terms": sum(t in self.idf for t in q_terms)}
