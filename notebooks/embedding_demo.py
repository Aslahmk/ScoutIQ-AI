from sentence_transformers import SentenceTransformer

# Load the pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

# Create an example sentence
sentence = "A midfielder with excellent passing abilities"

# Generate the sentence embedding
embedding = model.encode(sentence)

# Display the embedding dimensions
print("Embedding shape:", embedding.shape)

# Display the first 10 numerical values
print("\nFirst 10 values:")
print(embedding[:10])

# Display the complete number of dimensions
print("\nTotal dimensions:", len(embedding))
