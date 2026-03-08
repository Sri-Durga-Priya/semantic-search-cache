# data/dataset_loader.py

from sklearn.datasets import fetch_20newsgroups

def load_dataset():
    """
    Load the 20 Newsgroups dataset.
    Returns:
        documents: list of text posts
        labels: numeric category IDs
        label_names: list of category names
    """
    # Load all posts, removing headers/footers/quotes to reduce noise
    dataset = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    
    # Raw text content for embeddings
    documents = dataset.data
    
    # Category labels for optional cluster evaluation/validation
    labels = dataset.target
    
    # Human-readable category names for analysis/interpretation
    label_names = dataset.target_names
    
    return documents, labels, label_names