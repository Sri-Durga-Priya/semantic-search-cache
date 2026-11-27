# cache/two_tier_cache.py
"""
Two-tier cache:
  Tier 1  exact     normalized text -> result          (no embedding at all)
  Tier 2  semantic  fast static-embedding similarity   (no MiniLM call)
Both use LRU eviction and are thread-safe. Semantic lookup is one matrix-vector
product over a preallocated float32 matrix (no per-call list -> array copies).
"""
import threading
from collections import OrderedDict

import numpy as np


def normalize_key(text):
    return " ".join(text.lower().split())


class TwoTierCache:
    def __init__(self, threshold=0.80, max_size=1000):
        self.threshold = threshold
        self.max_size = max_size
        self.lock = threading.RLock()
        self.clear()

    def clear(self):
        with self.lock:
            self.exact = OrderedDict()
            self.mat = None                      # (max_size, dim) float32
            self.results = [None] * self.max_size
            self.used = np.zeros(self.max_size, dtype=np.int64)
            self.size = 0
            self.tick = 0

    def __len__(self):
        return self.size

    # ---- tier 1 ----
    def lookup_exact(self, query):
        key = normalize_key(query)
        with self.lock:
            if key in self.exact:
                self.exact.move_to_end(key)
                return self.exact[key]
        return None

    def remember_exact(self, query, result):
        key = normalize_key(query)
        with self.lock:
            self.exact[key] = result
            self.exact.move_to_end(key)
            while len(self.exact) > self.max_size:
                self.exact.popitem(last=False)

    # ---- tier 2 ----
    def lookup_semantic(self, vec):
        """Return (result or None, best_similarity)."""
        with self.lock:
            if self.size == 0:
                return None, 0.0
            sims = self.mat[: self.size] @ vec
            i = int(np.argmax(sims))
            score = float(sims[i])
            if score >= self.threshold:
                self.tick += 1
                self.used[i] = self.tick
                return self.results[i], score
            return None, score

    def add(self, query, vec, result):
        with self.lock:
            if self.mat is None:
                self.mat = np.zeros((self.max_size, vec.shape[0]), dtype="float32")
            if self.size < self.max_size:
                slot = self.size
                self.size += 1
            else:
                slot = int(np.argmin(self.used))      # evict least recently used
            self.tick += 1
            self.mat[slot] = vec
            self.results[slot] = result
            self.used[slot] = self.tick
            self.remember_exact(query, result)