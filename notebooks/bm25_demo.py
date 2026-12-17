from rank_bm25 import BM25Okapi

# Sample player documents
documents = [
    "Creative midfielder with excellent passing",
    "Defender with strong tackling and interceptions",
    "Attacking forward with excellent finishing",
    "Midfielder with passing and defensive interceptions"
]

# Convert documents into tokens
tokenized_documents = [
    document.lower().split()
    for document in documents
]

# Create BM25 model
bm25 = BM25Okapi(tokenized_documents)

# User search query
query = input("Enter scouting query: ")

# Tokenize query
tokenized_query = query.lower().split()

# Calculate relevance scores
scores = bm25.get_scores(tokenized_query)

# Sort documents by relevance
ranked_indices = scores.argsort()[::-1]

# Display results
print("\nBM25 Search Results")
print("=" * 50)

for index in ranked_indices:

    print("Document:", documents[index])
    print("Score:", round(scores[index], 4))
    print("-" * 50)
