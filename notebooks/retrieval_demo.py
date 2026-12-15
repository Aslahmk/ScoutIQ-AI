from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "Midfielder with passing and dribbling skills",
    "Defender with tackling and interception skills",
    "Striker with shooting and finishing skills",
    "Midfielder with pressing and passing skills"
]

# Create document vectors
vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(documents)

# Get user input
query = input("Enter scouting query: ")

# Convert query into a vector
query_vector = vectorizer.transform([query])

# Calculate similarity
scores = cosine_similarity(
    query_vector,
    document_vectors
)[0]

# Display results
for document, score in zip(documents, scores):
    print("\nDocument:", document)
    print("Similarity:", round(score, 4))
