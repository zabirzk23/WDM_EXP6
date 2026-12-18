### EX6 Information Retrieval Using Vector Space Model in Python
### DATE: 18/12/2026
### AIM: To implement Information Retrieval Using Vector Space Model in Python.
### Description: 
<div align = "justify">
Implementing Information Retrieval using the Vector Space Model in Python involves several steps, including preprocessing text data, constructing a term-document matrix, 
calculating TF-IDF scores, and performing similarity calculations between queries and documents. Below is a basic example using Python and libraries like nltk and 
sklearn to demonstrate Information Retrieval using the Vector Space Model.

### Procedure:
1. Define sample documents.
2. Preprocess text data by tokenizing, removing stopwords, and punctuation.
3. Construct a TF-IDF matrix using TfidfVectorizer from sklearn.
4. Define a search function that calculates cosine similarity between a query and documents based on the TF-IDF matrix.
5. Execute a sample query and display the search results along with similarity scores.

### Program:
```
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab') # Added to download the missing resource

# Sample documents stored in a dictionary
documents = {
    "doc1": "This is the first document.",
    "doc2": "This document is the second document.",
    "doc3": "And this is the third one.",
    "doc4": "Is this the first document?",
}

# Preprocessing function to tokenize and remove stopwords/punctuation
def preprocess_text(text):

    tokens = word_tokenize(text.lower())

    tokens = [
        token for token in tokens
        if token not in stopwords.words("english")
        and token not in string.punctuation
    ]

    return " ".join(tokens)

# Preprocess documents and store them in a dictionary
preprocessed_docs = {
    doc_id: preprocess_text(doc)
    for doc_id, doc in documents.items()
}

# Construct TF-IDF matrix
tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(
    preprocessed_docs.values()
)

# Calculate cosine similarity between query and documents
def search(query, tfidf_matrix, tfidf_vectorizer):

    # Preprocess query
    processed_query = preprocess_text(query)

    # Convert query into TF-IDF vector
    query_vector = tfidf_vectorizer.transform([processed_query])

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    # Store results
    results = [
        (doc_id, documents[doc_id], score)
        for doc_id, score in zip(documents.keys(), similarity_scores)
    ]

    # Sort results by similarity score
    return sorted(results, key=lambda x: x[2], reverse=True)

# Get input from user
query = input("Enter your query: ")

# Perform search
search_results = search(
    query,
    tfidf_matrix,
    tfidf_vectorizer
)

# Display search results
print("Query:", query)

for i, result in enumerate(search_results, start=1):

    print(f"\nRank: {i}")
    print("Document ID:", result[0])
    print("Document:", result[1])
    print("Similarity Score:", result[2])
    print("----------------------")

# Get the highest rank cosine score
highest_rank_score = max(
    result[2] for result in search_results
)

print("The highest rank cosine score is:",
      highest_rank_score)

```
### Output:
<img width="1162" height="615" alt="image" src="https://github.com/user-attachments/assets/b6e83e9e-4ebd-4ba6-ad26-fa80ef140382" />

### Result:

The TF-IDF and cosine similarity based search system successfully processed the query and retrieved the most relevant documents with their similarity scores.
