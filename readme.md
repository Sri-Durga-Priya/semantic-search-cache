# Semantic Search with Fuzzy Clustering and Semantic Caching

A semantic search application built using **Sentence Transformers, FAISS, Fuzzy C-Means Clustering, and a Two-Level Caching System**. The project retrieves relevant documents based on the meaning of a query and improves response time by reusing results from previously processed queries.

---

## Overview

Traditional keyword-based search systems depend heavily on matching exact words. They may fail to retrieve relevant information when users express the same idea using different words.

This project addresses that limitation using semantic embeddings to understand the meaning of queries.

It also implements a two-level caching mechanism:

- **Exact Cache:** Reuses results for previously submitted queries after text normalization.
- **Semantic Cache:** Reuses results for differently worded queries when their embedding similarity exceeds a configured threshold.

The project additionally uses Fuzzy C-Means clustering to identify the dominant cluster associated with a query.

## Key Features

- Semantic search using Sentence Transformer embeddings.
- Vector similarity search using FAISS.
- Fuzzy C-Means clustering for topic membership analysis.
- PCA-based dimensionality reduction before clustering.
- Two-level caching: exact matching and semantic matching.
- Cosine similarity-based semantic cache lookup.
- LRU (Least Recently Used) cache eviction.
- FastAPI backend with REST API endpoints.
- Cache statistics and performance benchmarking.
- Saved document embeddings and trained clustering model for faster startup.

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Pretrained embedding model |
| FAISS | Vector similarity search |
| NumPy | Numerical computations and vector operations |
| Scikit-learn | Dataset loading and PCA |
| Scikit-fuzzy | Fuzzy C-Means clustering |
| FastAPI | Backend API development |
| Pydantic | Request validation |
| Uvicorn | ASGI server |

---

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[FastAPI Endpoint]
    B --> C{Exact Cache Lookup}
    C -->|Hit| D[Return Cached Result]
    C -->|Miss| E[Generate Query Embedding]
    E --> F{Semantic Cache Lookup}
    F -->|Hit| D
    F -->|Miss| G[FAISS Similarity Search]
    G --> H[Retrieve Top 5 Documents]
    G --> I[Fuzzy C-Means Prediction]
    H --> J[Combine Search Results and Cluster]
    I --> J
    J --> K[Store Result in Cache]
    K --> L[Return Response]
```

## How It Works

### 1. Dataset Loading

The project uses the **20 Newsgroups dataset** from Scikit-learn.

- The dataset contains text documents belonging to 20 discussion categories.
- The application indexes the first 3,000 documents.
- Original documents are retained for displaying search results.
- Cleaned documents are used for embedding generation.

### 2. Text Preprocessing

Before generating document embeddings, the text is cleaned using the preprocessing module.

The preprocessing steps include:

1. Converting text to lowercase.
2. Removing URLs.
3. Removing numbers.
4. Removing special characters and punctuation.
5. Removing extra whitespace.

### 3. Embedding Generation

The project uses the pretrained Sentence Transformer model:

`all-MiniLM-L6-v2`

Each document and query is converted into a **384-dimensional embedding vector**.

These embeddings represent the semantic information of the text and are used for similarity comparison.

The model is loaded once and reused across requests.

### 4. Vector Similarity Search Using FAISS

FAISS is used to retrieve documents whose embeddings have the highest inner-product scores relative to the query embedding.

The project uses:

`faiss.IndexFlatIP`

This performs exact inner-product search over the indexed document vectors.

The system retrieves the **Top 5 most similar documents** for each cache miss.

A higher inner-product score indicates a higher similarity score under this index. The document vectors are not explicitly normalized in the current FAISS indexing code, so these scores should not automatically be interpreted as cosine similarity.

### 5. Fuzzy C-Means Clustering

The project uses Fuzzy C-Means (FCM) to identify the cluster membership of a query.

Unlike K-Means, where each data point belongs to only one cluster, Fuzzy C-Means allows a data point to have membership values across multiple clusters.

**Clustering configuration:**

| Parameter | Value |
|---|---|
| Number of clusters | 20 |
| Fuzziness parameter (m) | 1.4 |
| PCA components | 32 |
| Error tolerance | 0.005 |
| Maximum iterations | 300 |
| Random seed | 42 |

The original 384-dimensional embeddings are reduced to 32 dimensions using PCA before clustering.

For a new query, the trained PCA transformation and cluster centers are used to calculate membership values. The cluster with the highest membership value is returned as the dominant cluster.

**Note:** In the current implementation, clustering provides additional topic information. It does not control FAISS document retrieval or cache-hit decisions.

---

## Two-Level Caching Mechanism

One of the main features of this project is its two-level caching system.

### Level 1: Exact Query Cache

The system first checks whether the incoming query has already been processed.

Before lookup, the query is normalized by:

- Converting it to lowercase.
- Removing leading and trailing whitespace.
- Replacing repeated whitespace with a single space.

For example:

```text
"How do Rockets Reach Orbit"
"how do rockets reach orbit"
"  how do rockets reach orbit  "
```

These queries produce the same normalized cache key.

If a matching query exists, the stored result is returned without generating a new embedding.

### Level 2: Semantic Cache

If the exact cache does not find a match:

1. The query is converted into an embedding.
2. The query embedding is normalized.
3. It is compared with the normalized embeddings stored in the semantic cache.
4. Cosine similarity is calculated using a matrix-vector multiplication.
5. The highest similarity score is compared with the configured threshold.

**Semantic cache configuration:**

| Parameter | Value |
|---|---|
| Similarity threshold | 0.70 |
| Maximum capacity | 1,000 entries |
| Embedding dimension | 384 |
| Similarity calculation | Cosine similarity |
| Eviction strategy | LRU |

If the similarity score is greater than or equal to 0.70, the system reuses the previously stored result.

Otherwise, it performs a fresh FAISS search and stores the new result.

### Why Use a Two-Level Cache?

| Exact Cache | Semantic Cache |
|---|---|
| Detects repeated queries | Detects semantically similar queries |
| Uses normalized text | Uses embedding similarity |
| Avoids embedding generation | Requires embedding generation |
| Fast dictionary lookup | NumPy matrix-vector multiplication |

### LRU Cache Eviction

The cache has a maximum capacity of 1,000 entries.

When it becomes full, the Least Recently Used (LRU) entry is removed to make space for a new entry.

This prevents the cache from growing indefinitely.

---

## Performance Optimization

The project includes several optimizations:

- The embedding model is loaded only once.
- Document embeddings are saved as NumPy files and reused on subsequent application startups.
- The complete trained clustering model is saved using Pickle.
- Semantic cache vectors are stored in a preallocated NumPy matrix.
- Matrix-vector multiplication is used for semantic similarity lookup.
- Exact query caching avoids unnecessary embedding generation.
- LRU eviction maintains a fixed cache capacity.

---

## Performance Benchmark

The caching mechanism was evaluated using a simulated workload of **400 requests**.

### Workload Generation

The workload was created using:

- 18 manually written queries.
- 100 queries extracted from documents outside the indexed collection.
- A shuffled query pool.
- Weighted random sampling to simulate a Zipf-like access pattern, where some queries are requested more frequently than others.

The resulting workload contained 86 distinct queries across 400 requests.

### Cache-Enabled Results

| Metric | Result |
|---|---:|
| Total requests | 400 |
| Exact cache hits | 306 |
| Semantic cache hits | 13 |
| Cache misses | 81 |
| Total cache hits | 319 |
| Recorded cache hit rate | Approximately 79.7% |
| Mean latency | 7.06 ms |
| Median latency | 4.51 ms |
| P95 latency | 17.51 ms |

The 319 cache hits correspond to 79.75% of the 400 requests before rounding.

### Cache-Enabled vs Cache-Disabled

| Metric | Cache Disabled | Cache Enabled |
|---|---:|---:|
| Mean latency | 32.90 ms | 7.06 ms |
| Median latency | 32.66 ms | 4.51 ms |
| P95 latency | 38.07 ms | 17.51 ms |
| Total execution time | 13.16 s | 2.83 s |
| Cache hit rate | 0% | Approximately 79.7% |

### Speedup Calculation

The cache-enabled run had an average cache-miss latency of 16.49 ms and an overall mean latency of 7.06 ms.

Using the cache-miss latency as a same-run baseline estimate:

```text
Speedup = Average cache-miss latency / Cache-enabled mean latency

        = 16.49 / 7.06

        = 2.33

        ≈ 2.3x
```

This represents an estimated 2.3x improvement using the same-run cache-miss baseline.

**Benchmark note:** The separately measured cache-disabled run reported 32.90 ms mean latency. Comparing that measurement directly with 7.06 ms gives approximately 4.66x. The two runs showed timing variation, so the 2.3x figure uses the cache-enabled run's own miss latency as a more conservative same-run estimate.

### Important Observations

- Most cache hits came from exact repeated queries.
- Exact hits accounted for 76.5% of all requests.
- Semantic hits accounted for 3.2% of all requests.
- Semantic caching requires embedding generation before checking similarity.
- At the current dataset size of 3,000 documents, FAISS search is already very fast, so exact caching provides a particularly useful performance benefit.

The benchmark uses FastAPI's in-process TestClient. Therefore, the reported latency excludes real network latency and should not be interpreted as production end-to-end latency.

---

## Similarity Threshold Selection

The semantic cache uses a similarity threshold of 0.70.

The threshold was selected after testing manually written paraphrase pairs and hard-negative query pairs.

A hard negative is a pair of queries that may have similar wording but require different answers.

The experiment evaluated whether cached results could be reused without significantly reducing document relevance.

| Threshold | Pairs Matched | Average Reused-Document Quality | Weak Reuses |
|---|---:|---:|---:|
| 0.60 | 20/30 | 80% | 1 |
| 0.65 | 18/30 | 81% | 1 |
| **0.70** | **15/30** | **88%** | **0** |
| 0.75 | 10/30 | 88% | 0 |
| 0.80 | 2/30 | 80% | 0 |
| 0.85 | 0/30 | - | - |

At 0.70, the experiment achieved 88% average reused-document quality without weak reuses in the tested pairs.

This is a small experimental evaluation, not a guarantee of semantic-cache accuracy for all possible queries.

---

## Project Structure

```text
semantic-search-cache/
│
├── api/
│   └── main.py
│
├── cache/
│   ├── __init__.py
│   ├── metrics.py
│   ├── semantic_cache.py
│   ├── semantic_cache_v2.py
│   └── two_tier_cache.py
│
├── clustering/
│   ├── cluster_analysis.py
│   └── cluster_model.py
│
├── data/
│   └── dataset_loader.py
│
├── embeddings/
│   ├── embedder.py
│   └── vector_embeddings.py
│
├── utils/
│   └── preprocessing.py
│
├── results/
│   ├── load_cache.txt
│   ├── load_nocache.txt
│   ├── overlap_output.txt
│   ├── profile_output.txt
│   └── profile_v2_output.txt
│
├── evaluate.py
├── evaluate_bulk.py
├── load_test.py
├── profile_latency.py
├── profile_v2.py
├── test_queries.py
├── threshold_hard.py
├── threshold_overlap.py
├── threshold_sweep.py
│
├── requirements.txt
└── readme.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sri-Durga-Priya/semantic-search-cache.git

cd semantic-search-cache
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
uvicorn api.main:app --port 8000
```

The application loads the dataset, embedding model, document embeddings, FAISS index, and clustering model during startup.

On the first run, the dataset and model files may need to be downloaded or generated.

### 5. Open API Documentation

Once the application starts, visit:

```text
http://127.0.0.1:8000/docs
```

FastAPI provides interactive API documentation through Swagger UI.

---

## API Endpoints

### 1. Search Query

**Endpoint:**

```http
POST /query
```

**Request Body:**

```json
{
  "query": "How do rockets reach orbit?"
}
```

**Example Response — Cache Miss:**

```json
{
  "query": "How do rockets reach orbit?",
  "cache_hit": false,
  "hit_type": null,
  "matched_query": "How do rockets reach orbit?",
  "retrieval_score": 0.0,
  "result": [
    "Relevant document snippet 1",
    "Relevant document snippet 2"
  ],
  "dominant_cluster": 12,
  "latency_ms": 16.5
}
```

The example values are illustrative. The actual response contains the retrieved document snippets and measured scores.

**Example Response — Semantic Cache Hit:**

```json
{
  "query": "Explain how spacecraft enter orbit",
  "cache_hit": true,
  "hit_type": "semantic",
  "matched_query": "How do rockets reach orbit?",
  "match_similarity": 0.76,
  "result": [
    "Previously stored relevant document snippet"
  ],
  "dominant_cluster": 12,
  "latency_ms": 12.6
}
```

### 2. Cache Statistics

**Endpoint:**

```http
GET /cache/stats
```

Returns:

- Total cache entries.
- Exact cache hits.
- Semantic cache hits.
- Cache misses.
- Overall cache hit rate.

### 3. Clear Cache

**Endpoint:**

```http
DELETE /cache
```

Clears the cache and resets the cache statistics.

---

## Running the Benchmark

The project includes a simulated 400-request workload in `load_test.py`.

Run with caching disabled:

**Windows PowerShell:**

```powershell
$env:USE_CACHE="0"
python load_test.py
```

Run with caching enabled:

```powershell
$env:USE_CACHE="1"
python load_test.py
```

**Linux / macOS:**

```bash
USE_CACHE=0 python load_test.py
USE_CACHE=1 python load_test.py
```

The benchmark reports mean, median, and p95 latency, along with exact hits, semantic hits, and misses.

For meaningful comparisons, run both tests under similar machine conditions.

---

## Limitations

- The current implementation indexes only 3,000 documents from the full dataset.
- The benchmark uses simulated traffic rather than real production requests.
- Most cache hits in the benchmark are exact repetitions.
- The semantic cache may incorrectly reuse results for queries with similar embeddings but different information needs.
- The current cache is in-memory and is cleared when the application restarts.
- The cache is designed for a single application process; it is not shared across multiple workers.
- Cache statistics are not designed for heavy concurrent access.
- The clustering output is not currently used to route or filter document retrieval.
- Clustering has not been comprehensively validated against the dataset's category labels.
- Document preprocessing and query preprocessing are not identical: documents are cleaned before embedding, while incoming queries are embedded without the same cleaning pipeline.
- Benchmark latency excludes real network overhead.

---

## Future Improvements

1. Increase the indexed dataset size and evaluate scalability.
2. Compare different embedding models for retrieval quality and speed.
3. Tune the semantic similarity threshold using real user queries.
4. Introduce result validation before accepting semantic cache hits.
5. Explore cross-encoder reranking to improve retrieval relevance.
6. Integrate Redis for persistent and shared caching.
7. Use clustering for search routing or cache partitioning.
8. Evaluate clustering quality using metrics such as ARI and NMI.
9. Test cache behavior under concurrent requests.
10. Evaluate retrieval quality using larger and more diverse query sets.

---

## Learning Outcomes

Through this project, I explored:

- Natural Language Processing and sentence embeddings.
- Semantic similarity and vector search.
- FAISS indexing and nearest-neighbor retrieval.
- Fuzzy C-Means clustering.
- PCA-based dimensionality reduction.
- Exact and semantic caching strategies.
- LRU cache eviction.
- API development using FastAPI.
- Performance profiling and benchmarking.

---
