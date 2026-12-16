import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

# Load player profiles
df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

# Load saved embeddings
embeddings = np.load(
    "data/processed/player_embeddings.npy"
)

if len(df) != len(embeddings):
    raise ValueError(
        "Regenerate player embeddings."
    )


def find_similar_players(player_name, top_k=5):

    # Find matching player names
    matches = df[
        df["player"].str.contains(
            player_name,
            case=False,
            regex=False,
            na=False
        )
    ]

    # Handle missing players
    if matches.empty:
        print("Player not found.")
        return None

    # Select the first matching player
    player_index = matches.index[0]

    # Retrieve the selected player's embedding
    player_embedding = embeddings[
        player_index
    ].reshape(1, -1)

    # Compare with all player embeddings
    scores = cosine_similarity(
        player_embedding,
        embeddings
    )[0]

    # Create result dataset
    results = df.copy()
    results["similarity"] = scores

    # Remove the selected player
    results = results.drop(index=player_index)

    # Rank remaining players
    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    print("\nSelected player:")
    print(df.loc[player_index, "player"])

    return results.head(top_k)


if __name__ == "__main__":

    name = input("Enter player name: ").strip()

    if not name:
        print("Please enter a player name.")
    else:
        results = find_similar_players(name)

        if results is not None:

            print("\nSimilar player profiles:")

            print(results[
                ["player", "team", "similarity"]
            ].to_string(index=False))
