import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load generated player profiles
df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

# Convert all profiles into vectors
document_vectors = vectorizer.fit_transform(
    df["profile"]
)


def search_players(query, top_k=5):

    # Convert user query into a vector
    query_vector = vectorizer.transform([query])

    # Calculate similarity scores
    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    # Copy original dataset
    results = df.copy()

    # Add similarity scores
    results["similarity"] = scores

    # Remove documents with no matching terms
    results = results[
        results["similarity"] > 0
    ]

    # Rank players by similarity
    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    # Return top matching players
    return results.head(top_k)


if __name__ == "__main__":

    print("Welcome to ScoutIQ AI")
    print("Football Player Retrieval Engine")

    while True:

        query = input("\nEnter scouting query: ")

        if query.lower().strip() == "exit":
            print("Goodbye!")
            break

        results = search_players(query)

        if results.empty:
            print("No matching players found.")
            continue

        print("\nRetrieved Players:")

        print(results[
            ["player", "team", "similarity"]
        ].to_string(index=False))

        print("\nPlayer Profiles:")

        for profile in results["profile"]:
            print("\n", profile)
