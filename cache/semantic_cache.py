import threading
from collections import OrderedDict

import numpy as np


class SemanticCache:
    """
    Bounded semantic cache: normalized embeddings, NumPy cosine similarity,
    and LRU eviction.

    Data layout (this is what keeps lookups correct):
      - query_embeddings: matrix, one row per cached query. A row never
        changes meaning while its entry is alive.
      - row_to_entry / entry_to_row: explicit maps between a matrix row and
        an entry id.
      - cached_results: OrderedDict of entry_id -> result, kept in LRU order
        (least recently used first).

    The matrix row order and the LRU order are DIFFERENT things. The best
    matching row must be translated to an entry id through row_to_entry,
    never by indexing into the LRU-ordered dictionary.
    """

    def __init__(self, similarity_threshold=0.85, max_entries=1000):
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between -1 and 1."
            )

        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")

        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries

        self.query_embeddings = None
        self.cached_results = OrderedDict()  # entry_id -> result, LRU order
        self.row_to_entry = []               # row index -> entry_id
        self.entry_to_row = {}               # entry_id -> row index
        self.next_id = 0
        self.lock = threading.RLock()

        print(
            "\n[Semantic Cache] Initialized "
            f"(threshold={similarity_threshold}, "
            f"capacity={max_entries})."
        )

    @staticmethod
    def _normalize(embedding):
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)

        if vector.size == 0:
            raise ValueError("Embedding cannot be empty.")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Embedding contains invalid values.")

        norm = np.linalg.norm(vector)

        if norm == 0:
            raise ValueError("Embedding cannot be a zero vector.")

        return vector / norm

    def _ensure_matrix(self, dimension):
        if self.query_embeddings is None:
            self.query_embeddings = np.zeros(
                (self.max_entries, dimension), dtype=np.float32
            )
        elif self.query_embeddings.shape[1] != dimension:
            raise ValueError(
                "Query embedding dimension does not match cache."
            )

    def check_cache(self, query_embedding):
        """Return the best cached result at or above the threshold, else None."""
        query_vector = self._normalize(query_embedding)

        with self.lock:
            if not self.row_to_entry:
                return None

            self._ensure_matrix(query_vector.size)

            count = len(self.row_to_entry)
            similarities = self.query_embeddings[:count] @ query_vector

            best_row = int(np.argmax(similarities))
            best_score = float(similarities[best_row])

            if best_score < self.similarity_threshold:
                return None

            # Translate the matrix row to its entry id explicitly.
            entry_id = self.row_to_entry[best_row]

            # Mark as most recently used. This changes LRU order only;
            # the matrix rows are untouched.
            self.cached_results.move_to_end(entry_id)

            output = dict(self.cached_results[entry_id])
            output["cache_similarity"] = best_score

            return output

    def add_to_cache(self, query_embedding, result):
        vector = self._normalize(query_embedding)

        with self.lock:
            self._ensure_matrix(vector.size)

            if len(self.cached_results) >= self.max_entries:
                self._evict_least_recently_used()

            entry_id = self.next_id
            self.next_id += 1

            row = len(self.row_to_entry)
            self.query_embeddings[row] = vector
            self.row_to_entry.append(entry_id)
            self.entry_to_row[entry_id] = row

            self.cached_results[entry_id] = dict(result)

    def _evict_least_recently_used(self):
        """Remove the LRU entry and keep rows 0..n-1 densely packed."""
        old_id, _ = self.cached_results.popitem(last=False)
        freed_row = self.entry_to_row.pop(old_id)
        last_row = len(self.row_to_entry) - 1

        if freed_row != last_row:
            # Move the last row into the freed slot (O(1)), then fix maps.
            last_id = self.row_to_entry[last_row]
            self.query_embeddings[freed_row] = self.query_embeddings[last_row]
            self.row_to_entry[freed_row] = last_id
            self.entry_to_row[last_id] = freed_row

        self.row_to_entry.pop()

    def get_cache_size(self):
        with self.lock:
            return len(self.cached_results)