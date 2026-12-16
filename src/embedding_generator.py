import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# Load player profiles
df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

# Convert profile column into a Python list
profiles = df["profile"].fillna("").tolist()

# Load the embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Generating player embeddings...")

# Generate embeddings
embeddings = model.encode(
    profiles,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save embeddings as a NumPy file
np.save(
    "data/processed/player_embeddings.npy",
    embeddings
)

print("\nTotal player profiles:", len(profiles))
print("Embedding shape:", embeddings.shape)
print("Embeddings saved successfully!")
