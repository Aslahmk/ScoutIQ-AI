import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load original player profiles
df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

# Load previously generated embeddings
document_embeddings = np.load(
    "data/processed/player_embeddings.npy"
)

# Check that every profile has an embedding
if len(df) != len(document_embeddings):
    raise ValueError(
        "Profile and embedding counts do not match. "
        "Regenerate player embeddings."
    )

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


def semantic_search(query, top_k=5):

    # Convert query into an embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    # Compare query with all player embeddings
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Create a copy of the player dataset
    results = df.copy()

    # Add semantic similarity scores
    results["similarity"] = scores

    # Rank results
    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    # Return top K player profiles
    return results.head(top_k)


if __name__ == "__main__":

    print("Welcome to ScoutIQ AI")
    print("Semantic Player Retrieval Engine")

    while True:

        query = input("\nEnter scouting query: ").strip()

        if query.lower() == "exit":
            print("Goodbye!")
            break

        if not query:
            print("Please enter a valid query.")
            continue

        results = semantic_search(query)

        print("\nTop matching players:")

        print(results[
            ["player", "team", "similarity"]
        ].to_string(index=False))

        print("\nRetrieved player profiles:")

        for profile in results["profile"]:
            print("\n", profile)
