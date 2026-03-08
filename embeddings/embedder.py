# embedder.py
from sentence_transformers import SentenceTransformer

# Load the model once globally
_GLOBAL_EMBEDDER_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Embedding model loaded globally once.")

class Embedder:
    """
    Handles text embeddings using a pre-trained SentenceTransformer model.
    """

    def __init__(self):
        # Use the already-loaded global model
        self.model = _GLOBAL_EMBEDDER_MODEL

    def encode_documents(self, documents):
        embeddings = self.model.encode(
            documents,
            batch_size=32,
            show_progress_bar=True
        )
        return embeddings

    def encode_query(self, query):
        embedding = self.model.encode(query)
        return embedding