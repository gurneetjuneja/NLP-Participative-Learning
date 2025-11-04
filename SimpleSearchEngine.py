# --- Simple Search Engine using TF-IDF ---

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset (you can replace with text files or your own data)
documents = [
    "Python is a powerful programming language.",
    "Machine learning is a branch of artificial intelligence.",
    "Natural Language Processing enables computers to understand text.",
    "Deep learning techniques are part of machine learning.",
    "Information retrieval helps in building search engines."
]

# Step 1: Create TF-IDF model
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(documents)

# Step 2: Take user query
query = input("Enter your search query: ")

# Step 3: Transform query to vector
query_vector = vectorizer.transform([query])

# Step 4: Compute cosine similarity between query and documents
similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

# Step 5: Sort and display results
ranked_indices = similarity_scores.argsort()[::-1]

print("\nSearch Results:")
for i in ranked_indices:
    print(f"Score: {similarity_scores[i]:.3f} | Document: {documents[i]}")


# input: machine learning
