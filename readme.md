# Semantic Search with Fuzzy Clustering and Semantic Cache

## Overview
This project implements a lightweight semantic search system over the 20 Newsgroups dataset.  
The system provides fast and meaningful search results by combining:  

- Document embeddings using a pre-trained Transformer model (MiniLM).  
- Fuzzy clustering to uncover semantic relationships in documents.  
- FAISS vector database for efficient nearest-neighbor retrieval.  
- Semantic cache to avoid recomputation for similar queries.  
- FastAPI service to expose the search system as a live API endpoint.  

The focus is on semantic understanding, query efficiency, and robust API design.

---
## Project Structure

```

semantic-search-cache/
│
├── api/ 
│ └── main.py
├── cache/ 
│ ├── semantic_cache.py
│ └── metrics.py
├── clustering/ 
│ ├── cluster_model.py
│ └── cluster_analysis.py
├── embeddings/ 
│ ├── embedder.py
│ └── vector_embeddings.py
├── data/ 
│ └── dataset_loader.py
├── utils/ 
│ └── preprocessing.py
├── requirements.txt
└── README.md

```
## Design Decisions

### 1. Embeddings: MiniLM (all-MiniLM-L6-v2)
- **Reason:** High-quality embeddings with a small model size → fast and memory-efficient.  
- **Tradeoff:** Larger models (e.g., all-mpnet-base-v2) are slightly more accurate but slower.  
- **Benefit:** Captures semantic meaning well, integrates seamlessly with FAISS and clustering.  

### 2. Fuzzy Clustering
- **Method:** Fuzzy c-means clustering instead of hard clustering.  
- **Reason:** Many documents span multiple topics (e.g., gun laws → politics & firearms). Fuzzy clustering produces probabilistic membership instead of a single label.  
- **Tradeoff:** Slightly slower but captures semantic ambiguity, improving cache effectiveness.  

**Number of Clusters:** 10 (tunable decision)  
- Chosen after exploring multiple cluster counts (5, 10, 15).  
- Silhouette score was positive, indicating clusters are meaningful.  
- Captures the semantic structure without over-fragmenting topics.  
- Boundary documents confirmed that cluster assignments reflect real ambiguity.  
- Tradeoff: Slightly slower than hard clustering but captures semantic ambiguity, improving cache efficiency and search insights.  

### 3. FAISS Vector Database
- **Why FAISS:** Efficient approximate nearest neighbor search for high-dimensional embeddings.  
- **Design:** IndexFlatIP (inner product) after normalizing embeddings.  
- **Benefit:** Enables instant search over thousands of embeddings, crucial for a responsive API.  

### 4. Semantic Cache
- **Goal:** Avoid recomputation for semantically similar queries.  
- **Mechanism:**
  1. Query → embedding  
  2. Compare with cached embeddings (cosine similarity)  
  3. If similarity ≥ threshold (0.85) → return cached result  
  4. Else → compute search & cluster info, then store in cache  
- **Tradeoff:** Higher threshold → fewer hits, more accurate results. Lower threshold → more hits, slightly less precise.  

---

## Query Workflow
User Query
->
Convert query → embedding
->
Check semantic cache
->
If similar query found
->
Return cached result
Else
->
Search FAISS vector DB
->
Retrieve top documents
->
Compute fuzzy cluster membership
->
Store result in cache
->
Return final result

This workflow ensures speed, accuracy, and semantic awareness.

---

## Metrics & Analysis

**Cluster Evaluation:**  
- Silhouette Score → measures cluster cohesion (higher is better).  
- Davies-Bouldin Index → measures cluster separation (lower is better).  
- Boundary documents → docs with close membership across multiple clusters.  

**Cache Evaluation:**  
- Tracks hits/misses over time.  
- Visualizes similarity distributions for queries and cache matches.  

**Visualization:**  
- UMAP 2D projections of clusters.  
- Boundary documents highlighted for better interpretability.  

---

## Setup & Run

**Install dependencies**
```bash
pip install -r requirements.txt
pip install umap-learn faiss-cpu sentence-transformers fastapi uvicorn
```
## Test Endpoints

| Method | Endpoint       | Description                                     |
|--------|----------------|-------------------------------------------------|
| POST   | /query         | Send a query and get top documents + cluster info |
| GET    | /cache/stats   | View cache statistics (hits, misses, hit rate) |
| DELETE | /cache         | Flush the semantic cache                        |

**Example Query**
```bash
curl -X POST "http://127.0.0.1:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query":"gun legislation"}'
```
## Strengths
- Combines semantic search with fuzzy clustering for nuanced retrieval.  
- Semantic cache reduces redundant computation → faster API responses.  
- Metrics and visualizations provide insight into cluster quality and cache efficiency.  
- Scalable to handle thousands of documents efficiently.  

---


## Technologies Used

- **FastAPI** – REST API framework
- **Sentence Transformers** – Text embeddings
- **FAISS** – Vector similarity search
- **Scikit-Learn** – Dataset utilities
- **Scikit-Fuzzy** – Fuzzy clustering
- **NumPy** – Numerical computation

---

## Where to Get Help

Useful resources:

FastAPI  
https://fastapi.tiangolo.com

FAISS  
https://github.com/facebookresearch/faiss

Sentence Transformers  
https://www.sbert.net

---

## Maintainers

Maintained by:

```
AI/ML Engineer Assignment Submission
Trademarkia
```

---

## Contributing

Contributions are welcome.

Steps:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Submit a pull request

---

## Future Improvements
- Dockerize API for easier deployment.  
- Persist precomputed embeddings for faster startup.  
- Add top-k and query length validation in API.  
- Extend caching strategy for distributed systems.