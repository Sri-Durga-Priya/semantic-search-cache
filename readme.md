# Semantic Search with Fuzzy Clustering and a Two-Level Cache
 
A FastAPI service that searches newsgroup posts by meaning rather than keywords, with an exact-match cache and a cosine-similarity semantic cache in front of the search pipeline.
 
## What it does
 
- Searches a 3,000-post subset of the 20 Newsgroups dataset by meaning, so "laws about firearms" can find posts about gun control.
- Assigns each query a dominant topic cluster using Fuzzy C-Means (20 clusters).
- Reuses earlier answers through two caches so repeated or reworded queries skip work.
- Reports per-stage timings and cache statistics through the API.
## How a query is processed
 
1. **Exact cache.** The query is lowercased and whitespace-normalized. If it was seen before, the saved answer is returned without embedding it.
2. **Embedding.** The query is embedded with `all-MiniLM-L6-v2` (384 dimensions).
3. **Semantic cache.** The query vector is compared with the vectors of earlier queries. If the best cosine similarity is at least 0.85, that earlier query's answer is returned.
4. **FAISS search.** Otherwise the 5 most similar posts are retrieved from a flat inner-product index.
5. **Clustering.** The query's membership in each of the 20 clusters is computed and the dominant cluster is reported.
6. **Store.** The answer is saved in both caches.
Requests sent with `"use_cache": false` skip steps 1, 3 and 6. The benchmark uses this as its baseline.
 
## Tech stack
 
Python, Sentence Transformers, FAISS, scikit-fuzzy, scikit-learn, FastAPI, NumPy.
 
## Project structure
 
```
api/main.py                   FastAPI app and query pipeline
cache/semantic_cache.py       Semantic cache (NumPy cosine similarity, LRU eviction)
cache/metrics.py              Cluster evaluation helpers (silhouette, Davies-Bouldin, UMAP)
clustering/cluster_model.py   Fuzzy C-Means training and query membership
clustering/cluster_analysis.py  Cluster distribution and boundary documents
embeddings/embedder.py        Sentence Transformers wrapper
embeddings/vector_embeddings.py  FAISS index build and search
data/dataset_loader.py        20 Newsgroups loader# Semantic Search with a Two-Level Query Cache
 
A FastAPI service that retrieves relevant documents from a 3,000-post subset of the [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) dataset using sentence embeddings and a FAISS index. Repeated and reworded queries are answered from a two-level cache instead of searching again.
 
This README documents **what was built, every design decision, the evidence behind each number, and the alternatives that were not chosen**. All numbers were measured on the author's machine with the scripts in this repository. Where something was *not* measured, the text says so.
 
## Contents
 
1. [Features](#features)
2. [Tech stack](#tech-stack)
3. [How it works](#how-it-works)
4. [Getting started](#getting-started)
5. [API reference](#api-reference)
6. [Configuration](#configuration)
7. [Project structure](#project-structure)
8. [Design decisions](#design-decisions)
9. [Results](#results)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Reproducing the experiments](#reproducing-the-experiments)
---
 
## Features
 
- Semantic retrieval: top-5 most similar documents for a free-text query (MiniLM embeddings + FAISS).
- Two-level cache: an exact-text lookup (no model call) and an embedding-similarity lookup for reworded queries.
- Fixed-size cache with least-recently-used (LRU) eviction.
- Fuzzy c-means clustering (20 clusters) over the document embeddings; each query gets a soft membership score per cluster and a `dominant_cluster` label.
- Embeddings and the trained clustering model are saved to disk, so restarts take seconds.
- Per-request latency reported in every response, and an on/off switch for the cache to allow before/after comparisons.
## Tech stack
 
Python, FastAPI, Uvicorn, Sentence-Transformers (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`), NumPy, scikit-learn (dataset loader and the original baseline cache), scikit-fuzzy.
 
## How it works
 
```
query ──► exact-text cache ──hit──► return stored result            (no encoding)
             │ miss
             ▼
        encode query (MiniLM, 384 dimensions)
             │
             ▼
        semantic cache: cosine similarity against all cached query vectors
             │ best score >= 0.70 ──hit──► return stored result
             │ miss
             ▼
        FAISS search (top 5 documents)
        + fuzzy cluster membership for the query
             │
             ▼
        store result in the cache (LRU eviction at 1,000 entries) ──► return
```
 
**Startup (once):** load the dataset, clean the text, embed the 3,000 documents (or load saved embeddings), build the FAISS index, and train or load the fuzzy c-means model.
 
**Decisions made on each request**
 
1. Empty query: return HTTP 400.
2. Same text as an earlier query: exact hit, no model call.
3. Cosine similarity to an earlier query is at least 0.70: semantic hit, reuse the stored documents.
4. Otherwise: search FAISS, report the query's dominant cluster, and cache the result.
---
 
## Getting started
 
**Prerequisites:** Python 3 with `pip`, internet access on the first run (the dataset and the embedding model are downloaded automatically), and roughly 1 to 2 minutes for the one-time setup below. Developed on Windows using a virtual environment.
 
```bash
# 1. Clone
git clone https://github.com/Sri-Durga-Priya/semantic-search-cache.git
cd semantic-search-cache
 
# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
 
# 3. Install dependencies
pip install -r requirements.txt
 
# 4. Start the server (from the project root)
uvicorn api.main:app
```
 
- **First launch:** embeds the 3,000 documents and trains the clustering model, then saves `doc_embeddings_3000.npy` and `cluster_model_3000.pkl` (about a minute or more).
- **Later launches:** loads those files and starts in seconds.
- Open `http://127.0.0.1:8000/docs` for the interactive API page.
- If you see `Errno 10048` (port already in use), an old server is still running. Stop it, or start on another port with `uvicorn api.main:app --port 8001`.
## API reference
 
| Method | Path | Description |
|---|---|---|
| POST | `/query` | Search; body `{"query": "..."}` |
| GET | `/cache/stats` | Entries, exact hits, semantic hits, misses, hit rate |
| DELETE | `/cache` | Empty the cache and reset the counters |
 
Example request:
 
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "nasa rocket orbital launch"}'
```
 
Example response (a semantic hit; `result` shortened):
 
```json
{
  "query": "nasa rocket orbital launch",
  "cache_hit": true,
  "hit_type": "semantic",
  "matched_query": "spacecraft launch into orbit explained",
  "match_similarity": 0.7619,
  "result": ["For an essay, I am writing about the space shuttle ...", "..."],
  "dominant_cluster": 12,
  "latency_ms": 12.606
}
```
 
`hit_type` is `"exact"`, `"semantic"`, or `null` for a miss. A miss also returns `retrieval_score`, the mean similarity of the 5 returned documents.
 
## Configuration
 
Settings are constants at the top of `api/main.py`.
 
| Setting | Value | Meaning |
|---|---|---|
| `N_DOCS` | 3000 | Documents indexed (the saved files carry this number in their names) |
| `THRESHOLD` | 0.70 | Minimum cosine similarity for a semantic cache hit |
| `CAPACITY` | 1000 | Maximum cached queries before LRU eviction |
| `USE_CACHE` | environment variable, default `1` | Set to `0` to disable the cache for comparisons |
 
PowerShell: `$env:USE_CACHE="0"`. Bash: `USE_CACHE=0 uvicorn api.main:app`.
 
## Project structure
 
| Path | Purpose |
|---|---|
| `api/main.py` | FastAPI app: startup, request flow, endpoints |
| `cache/semantic_cache_v2.py` | Current cache: NumPy matrix, LRU eviction, exact-match layer |
| `cache/semantic_cache.py` | Original scikit-learn cache, kept as the "before" for benchmarks |
| `clustering/cluster_model.py` | Fuzzy c-means wrapper |
| `embeddings/` | MiniLM encoder and FAISS helpers |
| `data/dataset_loader.py` | Loads 20 Newsgroups (headers, footers, quotes removed) |
| `utils/preprocessing.py` | Text cleaning for documents |
| `test_queries.py` | Hand-written paraphrase groups and "hard negative" pairs |
| `threshold_sweep.py`, `threshold_hard.py`, `threshold_overlap.py` | Threshold calibration |
| `evaluate.py`, `evaluate_bulk.py` | Baseline and 800-query labeled evaluation |
| `profile_latency.py`, `profile_v2.py` | Per-step latency measurements |
| `load_test.py` | 400-request simulated workload, cache on vs. off |
| `precision_at_k.py` | Precision@k for several values of k |
| `results/` | Saved output of the load tests |
 
Run every script from the project root, for example `python threshold_sweep.py`.
 
---
 
## Design decisions
 
### 1. Embedding model: `all-MiniLM-L6-v2`
 
- **Why:** small (384 dimensions) and fast on CPU, at about 7 ms per query when the machine was quiet. Good enough for this task (see Precision@5 below).
- **Note:** its vectors are unit length, so inner product equals cosine similarity. The cache normalizes vectors anyway.
- **Alternatives:** larger models (for example `all-mpnet-base-v2`, BGE, E5) usually match meaning better at higher encoding cost; hosted embedding APIs avoid local compute but add network latency and cost.
- **Not measured:** no other model was tested here.
### 2. Vector index: FAISS `IndexFlatIP` (exact search)
 
- **Why:** exact results with no tuning, and already fast at this size: **0.13 to 0.28 ms** for 3,000 vectors.
- **Scaling (random vectors, measured):** about 2.2 ms at 20,000 vectors, 8.9 ms at 100,000, 19.8 ms at 200,000.
- **Alternatives:** approximate indexes (IVF, HNSW, PQ) trade a little accuracy for much faster search on large corpora. They are not worth the complexity below roughly 100,000 vectors.
- **Consequence:** at 3,000 documents a semantic cache cannot save meaningful search time, because the search it skips takes well under a millisecond. It starts to matter as the corpus grows.
### 3. Corpus size: 3,000 of 18,846 posts
 
- **Why:** fast startup and quick experiments.
- **Trade-off:** fewer relevant documents per topic. Results on the full corpus were not measured.
### 4. Text preprocessing: lowercase, strip URLs, numbers, and punctuation
 
- **Status:** inherited from the first version; **not tested or tuned**.
- **Concern:** embedding models are trained on natural text, so heavy cleaning can discard useful signal. Documents are cleaned but queries are not, so the two sides are treated differently.
- **Evidence it is not obviously harmful:** Precision@5 was 93.3% in the baseline evaluation (see Results).
- **Worth testing:** embed raw text, or strip only URLs and whitespace, and compare Precision@k.
- **Display:** responses show a 300-character snippet of the original text; the embeddings use the cleaned text.
### 5. Number of results: k = 5
 
- **Why:** a common default; Precision@5 was 93.3% (18 queries).
- **Alternatives:** larger k returns more results but precision usually falls with rank. `precision_at_k.py` compares k = 1, 3, 5, 10, and 20. Search time barely depends on k at this size.
### 6. Cache similarity threshold: 0.70
 
This was the most important decision, and the original value was wrong.
 
- **Original value 0.85:** produced **zero cache hits** on reworded queries; the most similar reworded pair scored only 0.835.
- **What was measured:**
| Pair type | Cosine similarity range |
|---|---|
| Reworded queries, same topic (18 pairs) | 0.516 to 0.835 (mean 0.708) |
| Unrelated topics (135 pairs) | -0.182 to 0.245 (mean 0.009) |
| Hard negatives: similar wording, different need (12 pairs) | up to 0.813 (car vs. motorcycle) |
 
- **Key finding:** reworded pairs and similar-but-different pairs overlap, so **no single threshold separates them perfectly**. Raising the threshold enough to block every hard negative (about 0.85) removes all hits.
- **Quality of reused documents:** for each pair, the share of query A's top-5 documents that appear in query B's own top-20 results. A "weak reuse" is a quality below 40%.
| Threshold | Pairs that hit (of 30) | Avg reused-document quality | Weak reuses |
|---|---|---|---|
| 0.60 | 20 | 80% | 1 |
| 0.65 | 18 | 81% | 1 |
| **0.70** | **15** | **88%** | **0** |
| 0.75 | 10 | 88% | 0 |
| 0.80 | 2 | 80% | 0 |
| 0.85 | 0 | - | - |
 
- **Why 0.70:** it is the lowest threshold with zero weak reuses and still keeps half of the test pairs as hits. Quality stops improving above it, while hits drop quickly.
- **Cross-check on 800 labeled queries** (random 200-character post snippets replayed as a stream; accuracy counted on hits only):
| Threshold | Hit rate | Exact-category accuracy | Topic-group accuracy |
|---|---|---|---|
| 0.40 | 32.5% | 66.9% | 80.0% |
| 0.55 | 4.9% | 87.2% | 94.9% |
| 0.60 | 2.0% | 93.8% | 100% |
| 0.65 | 0.9% | 100% | 100% |
| 0.70 | 0.4% | 100% | 100% |
 
  Low thresholds return wrong-topic answers. The 100% figures at 0.65 and above rest on only a few hits (roughly 3 to 7 of 800), so they mean "no wrong hits observed", not proof of perfect accuracy. The low hit rates are expected because random posts rarely repeat a topic.
- **Alternatives:** verify a candidate hit before reusing it (top-k document overlap, or a cross-encoder reranker); use per-topic or adaptive thresholds; tune the threshold on real query logs.
- **Limits of this evidence:** only 30 hand-written pairs (6 topics, 12 hard negatives), so a change in a few pairs moves the percentages a lot.
### 7. Cache implementation: preallocated NumPy matrix
 
- **Problem found:** the original cache called scikit-learn's `cosine_similarity` on a Python list for every request. That cost more than the FAISS search it was meant to avoid, so a cache hit was **slower** than no cache (24.1 ms vs. 22.7 ms in the first end-to-end test).
- **Fix:** keep unit-length vectors in one preallocated matrix and compute a single matrix-vector product.
| Cache size | scikit-learn (median) | NumPy (median) | Speedup |
|---|---|---|---|
| 100 entries | 0.311 ms | 0.004 ms | about 78x |
| 1,000 entries | 2.212 ms | 0.029 ms | about 76x |
| 5,000 entries | 19.881 ms | 0.539 ms | about 37x |
 
- **Alternatives:** a FAISS index for the cache itself (useful beyond tens of thousands of entries), an external store such as Redis (shared across processes, survives restarts), or an existing library such as GPTCache.
### 8. Eviction: fixed capacity of 1,000 with LRU
 
- **Why:** without a limit, memory use and lookup time grow forever.
- **Not tuned:** 1,000 is a reasonable size, not a measured optimum.
- **Alternatives:** time-to-live (TTL) expiry, which matters if the documents change; least-frequently-used (LFU) eviction.
### 9. Exact-match layer (normalized text dictionary)
 
- **Why:** the encoder is the most expensive step (about 7 ms on a quiet machine, up to about 19 ms in a busy session, with identical code). An exact repeat can skip it entirely.
- **Measured:** the lookup for an exact repeat takes **about 0.005 ms**, versus about 20.7 ms for encode + search with no cache in the same run. That is the lookup alone; the full HTTP request, including FastAPI and JSON handling, averaged about 4.3 ms.
- **Alternatives:** broader normalization (stemming, stop-word removal) would catch more near-exact repeats, at the risk of merging different queries.
### 10. Saving embeddings and the clustering model
 
- **Why:** embedding the documents and training clusters on every launch was slow (re-embedding alone took over a minute). Loading 3,000 saved embeddings takes about 3 ms.
- **Pitfall fixed:** an early version saved only the cluster centers, and the restarted app crashed because other fields of the trained object were missing. The whole model is now saved with `pickle`.
- **Caution:** never unpickle files from untrusted sources. The `.npy` and `.pkl` files are generated locally and excluded from git.
- **Alternatives:** store the cluster state as plain NumPy arrays, and save the FAISS index with `faiss.write_index`.
### 11. Fuzzy clustering: fuzzy c-means, 20 clusters, fuzziness 2
 
- **What it does today:** each query gets a membership score for all 20 clusters, and the highest is returned as `dominant_cluster`.
- **What it does not do:** it does not change which documents are returned or whether the cache hits, so it does **not** improve search or caching in the current design.
- **Why 20:** it matches the 20 newsgroup categories. This is a choice, not something the algorithm discovered.
- **Not validated:** the clusters were never compared with the dataset's category labels. In 384-dimensional spaces, fuzzy c-means memberships are often close to equal across clusters, which would make the dominant cluster weak.
- **Alternatives:** K-Means or Gaussian mixtures, density-based clustering such as HDBSCAN, or using the clusters for routing (search only the top clusters, or partition the cache by cluster), which pays off on much larger corpora.
### 12. Bug fix: retrieval score
 
The original code computed `1 - distances`. FAISS returns inner products here, which are similarities where higher is better, so the formula was wrong. The score is now the mean inner product of the top-k results.
 
---
 
## Results
 
### Retrieval quality
 
- **Precision@5: 93.3%**, measured in the baseline evaluation on 18 hand-written queries across 6 categories. A returned document counts as relevant if its newsgroup category matches the query's expected category. Treat this as a quick sanity check, not a rigorous benchmark: the queries are few, hand-written, and cover distinct topics. Run `precision_at_k.py` to reproduce it on the current 3,000-document index.
### Latency per step (single run, median)
 
| Step | Time |
|---|---|
| Encode query | 7.3 ms (quiet machine); about 19 ms in a busy session |
| FAISS search, 3,000 vectors | 0.13 ms |
| Cache check, NumPy, 1,000 entries | 0.029 ms |
| Exact-repeat cache lookup | 0.005 ms |
 
### Simulated workload (400 requests, 86 distinct queries)
 
Requests were drawn so that a few queries repeat often. The test runs the app in-process (no network), so absolute times exclude network latency.
 
| | Cache off | Cache on |
|---|---|---|
| Mean latency | 32.90 ms | 7.06 ms |
| Median latency | 32.66 ms | 4.51 ms |
| p95 latency | 38.07 ms | 17.51 ms |
| Total time | 13.16 s | 2.83 s |
| Served from cache | 0% | 79.7% (exact 76.5%, semantic 3.2%) |
| Cache misses | 100% | 20.2% (average 16.49 ms) |
 
**How to read it**
 
- The raw comparison is about 4.7x, but the cache-off run was slower on the same work than the cache-on run's own misses (32.9 ms vs. 16.5 ms), which shows the machine was slower during that run. A same-run estimate (400 requests x 16.49 ms, about 6.6 s, versus 2.83 s) gives a more conservative **about 2.3x**, which is the figure to use.
- Most hits were exact repeats because the simulated stream repeats the same text. Only 13 requests were semantic hits, too few to say much about that layer's own benefit.
- This workload has no labels, so it says nothing about hit accuracy. Accuracy evidence comes from the threshold experiments above.
---
 
## Limitations
 
- **Small test sets:** 30 hand-written query pairs and 18 retrieval queries; a few pairs change the percentages noticeably.
- **Simulated traffic:** the roughly 80% cache-served figure depends on how often the simulation repeats queries, not on real users.
- **The semantic layer saves little here:** at 3,000 documents, search is already under a millisecond.
- **Timing noise:** encoder time varied between 7 and 20 ms across sessions on the same machine, so only same-session comparisons are trustworthy.
- **In-memory, single-process cache:** it is emptied on restart, is not shared across workers, and its counters are not thread-safe under heavy concurrency.
- **Preprocessing and clusters were not validated** (decisions 4 and 11).
## Future work
 
1. Run `precision_at_k.py` and check whether k = 5 is the best cutoff.
2. Compare embedding models and raw-text preprocessing using Precision@k.
3. Scale to the full 18,846 posts (or larger) and re-measure where the semantic cache starts to pay off.
4. Use the clusters for routing or cache partitioning, and validate them against the category labels.
5. Verify semantic hits before reusing them (top-k overlap or a cross-encoder).
6. Replace the in-memory cache with Redis for persistence and sharing.
7. Calibrate the threshold on real query logs.
## Reproducing the experiments
 
```bash
python threshold_sweep.py       # similarity distributions
python threshold_hard.py        # hard negatives
python threshold_overlap.py     # reused-document quality; also saves doc embeddings
python evaluate_bulk.py         # 800 labeled queries
python profile_latency.py       # per-step timing, original cache
python profile_v2.py            # per-step timing, new cache
python precision_at_k.py        # Precision@k
```
 
Simulated workload (PowerShell):
 
```powershell
$env:USE_CACHE="0"; python load_test.py
$env:USE_CACHE="1"; python load_test.py
```
 
Run the two load tests back to back with other programs closed. Timings vary between sessions.
 
utils/preprocessing.py        Text cleaning used before embedding
benchmark_v3.py               60-query benchmark
test_semantic_cache.py        Unit tests for the semantic cache
```
 
## Setup and run
 
```bash
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
uvicorn api.main:app --port 8000
```
 
Wait for `Application startup complete` (the app loads the data and builds the index and clustering model first), then open http://127.0.0.1:8000/docs.
 
## API
 
| Endpoint | Purpose |
|---|---|
| `POST /query` | Search. Body: `{"query": "laws about firearms", "use_cache": true}` |
| `GET /cache/stats` | Cache and timing statistics |
| `DELETE /cache` | Clear both caches |
 
Abridged response from `POST /query`:
 
```json
{
  "query": "laws about firearms",
  "cache_hit": false,
  "result": [{"doc_id": 123, "text": "first 500 characters of the post"}],
  "dominant_cluster": 19,
  "performance": {"embedding_ms": 12.7, "faiss_ms": 1.4, "clustering_ms": 0.5, "total_processing_ms": 14.7}
}
```
 
## Design decisions
 
- **Embedding model.** `all-MiniLM-L6-v2` is small and fast on CPU. The model is loaded once at startup, not per request.
- **Text cleaning for embeddings only.** Posts are cleaned before embedding (lowercase, URLs, numbers and punctuation removed), while the API returns the original text.
- **Exact FAISS index.** `IndexFlatIP` does exact inner-product search. With 3,000 vectors it takes about 1 ms. IVF or HNSW would be the choice at much larger scale. The model's output vectors are unit length, so inner product equals cosine similarity.
- **Fuzzy C-Means, 20 clusters, fuzziness 2.** Each post gets a membership score for every cluster, which suits posts that span topics. The dataset has 20 labelled categories.
- **Two-level cache.** The exact cache skips the embedding step, which is about 90% of the request time. The semantic cache reuses answers for reworded queries.
- **Semantic cache.** Normalized query vectors in a NumPy matrix, cosine similarity by matrix product, similarity threshold 0.85, LRU eviction at 1,000 entries, guarded by a lock. On the benchmark queries, paraphrases scored 0.61 to 0.94 similarity to their originals and unrelated queries reached at most 0.40, so 0.85 is a conservative setting (run `benchmark_v3.py --sweep` to see the trade-off).
## Benchmark
 
`benchmark_v3.py` sends a 60-query workload and compares it with a no-cache baseline:
 
| Query type | Count | Example | Tests |
|---|---|---|---|
| seed | 6 | "gun legislation" | first-time queries (must miss) |
| paraphrase | 24 | "laws about firearms" | the semantic cache |
| case variant | 12 | "GUN LEGISLATION" | exact-cache normalization |
| repeat | 18 | "gun legislation" again | the exact cache |
 
It runs the workload with the cache off, then with it on, repeats this for several runs, and then sends 14 unrelated queries (6 of them hard negatives such as "car insurance prices") that must not hit the cache.
 
Results at threshold 0.85:
 
| Metric | Result |
|---|---|
| Overall hit rate | 37/60 = 61.7% (30 of the 37 hits are exact or case-variant repeats) |
| Paraphrase hit rate (semantic) | 7/24 = 29.2% |
| Exact and case-variant hit rate | 30/30 |
| Top-5 overlap with a fresh search, on paraphrase hits | 74.3% (7 hits) |
| Paraphrase hits answered with another topic's entry | 0/7 |
| False hits on unrelated queries | 0/14 (0/6 hard negatives) |
| Same dominant cluster as a fresh search, on paraphrase hits | 57.1% (7 hits) |
| Latency, cache miss | about 15 to 17 ms |
| Latency, exact-cache hit | about 3 to 4 ms |
| Latency, paraphrase hit | about the same as a miss |
| Server time without cache | embedding about 90%, FAISS about 5%, clustering about 3% |
 
Reproduce:
 
```bash
pip install requests matplotlib
uvicorn api.main:app --port 8000
python benchmark_v3.py --url http://127.0.0.1:8000 --sweep
```
 
The overall hit rate is dominated by exact repeats, so the paraphrase hit rate is the semantic result. Sample sizes are small (24 paraphrases, 14 unrelated queries).
 
## Testing
 
```bash
python test_semantic_cache.py
```
 
The benchmark's wrong-entry check found the cache returning another query's stored answer after an LRU reordering. The cache now maps matrix rows to entries explicitly, and the tests cover lookups after reordering and eviction.
 
## Limitations
 
- A semantic hit is no faster than a miss at this scale, because the query must still be embedded before it can be compared.
- A semantic hit returns the earlier query's top 5 posts, so overlap with a fresh search is about 74%, not 100%.
- Only 29% of paraphrases hit at 0.85. A lower threshold would hit more, but overlap and false hits must be re-measured before changing it.
- The dominant-cluster label can differ between near-identical queries (57% agreement).
- Only the first 3,000 posts are indexed, and the benchmark is small.
- Text cleaning removes punctuation and numbers, which transformer models do not need. A comparison with raw text has not been run.
## Future work
 
- Cache the top 50 candidates per query and re-rank them against the new query, to raise overlap without re-embedding.
- Persist embeddings so startup is faster.
- Tune the threshold using labelled relevance data.
- Evaluate clusters against the true newsgroup labels (ARI, NMI).
 