# preprocessing.py

import re  # Regular expressions for text cleaning

def clean_text(text):
    """
    Clean a single document to improve embedding quality.
    
    - Lowercase text for consistency
    - Remove URLs, numbers, and special characters
    - Collapse multiple spaces
    """
    text = text.lower()                          # Normalize case
    text = re.sub(r"http\S+", "", text)          # Remove URLs
    text = re.sub(r"\d+", "", text)              # Remove numbers
    text = re.sub(r"[^a-z\s]", "", text)        # Keep only letters & spaces
    text = re.sub(r"\s+", " ", text).strip()    # Remove extra spaces
    return text

def preprocess_documents(documents):
    """
    Apply cleaning to a list of documents.
    
    Returns cleaned documents ready for embedding.
    """
    cleaned_documents = [clean_text(doc) for doc in documents]  # Efficient list comprehension
    return cleaned_documents