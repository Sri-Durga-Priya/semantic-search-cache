# cache/semantic_cache_v2.py
import re
import numpy as np


def _key(text):
    """Normalize text so 'Hello  World ' and 'hello world' count as the same query."""
    return re.sub(r"\s+", " ", text.strip().lower())


class SemanticCacheV2:
    """
    Two-level cache:
      1. exact match on normalized text (dictionary lookup, no embedding needed)
      2. semantic match: cosine similarity against all cached query vectors
    Fixed capacity with least-recently-used (LRU) eviction.
    """

    def __init__(self, similarity_threshold=0.70, capacity=1000, dim=384):
        self.threshold = similarity_threshold
        self.capacity = capacity
        self.vecs = np.zeros((capacity, dim), dtype=np.float32)  # unit-length vectors
        self.entries = [None] * capacity      # dicts: key, query, result
        self.last_used = np.zeros(capacity, dtype=np.int64)
        self.exact = {}                       # normalized text -> slot
        self.size = 0
        self.clock = 0

    def _touch(self, slot):
        self.clock += 1
        self.last_used[slot] = self.clock

    def check_exact(self, query_text):
        slot = self.exact.get(_key(query_text))
        if slot is None:
            return None
        self._touch(slot)
        e = self.entries[slot]
        return {"matched_query": e["query"], "similarity_score": 1.0,
                "result": e["result"]}

    def check(self, query_embedding):
        if self.size == 0:
            return None
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / np.linalg.norm(q)
        sims = self.vecs[:self.size] @ q      # cosine, since all vectors are unit length
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score < self.threshold:
            return None
        self._touch(best)
        e = self.entries[best]
        return {"matched_query": e["query"], "similarity_score": score,
                "result": e["result"]}

    def add(self, query_text, query_embedding, result):
        key = _key(query_text)
        if key in self.exact:
            return
        if self.size < self.capacity:
            slot = self.size
            self.size += 1
        else:                                 # full: evict least recently used
            slot = int(np.argmin(self.last_used))
            del self.exact[self.entries[slot]["key"]]
        v = np.asarray(query_embedding, dtype=np.float32)
        self.vecs[slot] = v / np.linalg.norm(v)
        self.entries[slot] = {"key": key, "query": query_text, "result": result}
        self.exact[key] = slot
        self._touch(slot)

    def clear(self):
        self.size = 0
        self.clock = 0
        self.exact = {}
        self.entries = [None] * self.capacity
        self.last_used[:] = 0

    def get_cache_size(self):
        return self.size