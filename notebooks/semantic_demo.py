from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# Create example football documents
documents = [
    "A midfielder with excellent passing abilities",
    "A defender with strong tackling skills",
    "A striker with excellent finishing abilities",
    "A creative player who controls possession"
]

# Generate embeddings for all documents
document_embeddings = model.encode(documents)

# Accept user query
query = input("Enter scouting query: ")

# Generate query embedding
query_embedding = model.encode([query])

# Calculate cosine similarity
scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

# Combine documents with their scores
results = list(zip(documents, scores))

# Sort by similarity
results.sort(
    key=lambda item: item[1],
    reverse=True
)

# Display ranked results
for document, score in results:
    print("\nDocument:", document)
    print("Similarity:", round(float(score), 4))
