
import pandas as pd

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient, models

from src.rank_fusion import normalize_player_id

from src.rag_config import (
    PROFILE_PATH,
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    VECTOR_SIZE
)


def build_index():

    # Load player profiles
    df = pd.read_csv(PROFILE_PATH)

    required_columns = {
        "player_id",
        "player",
        "profile"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Missing required columns. "
            f"Found: {df.columns.tolist()}"
        )

    df = df.dropna(
        subset=["player_id", "player", "profile"]
    ).reset_index(drop=True)

    df = df[
        df["profile"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid player profiles found."
        )

    # Normalize original StatsBomb player IDs
    df["player_id"] = df["player_id"].apply(
        normalize_player_id
    )

    if df["player_id"].duplicated().any():
        raise ValueError(
            "Duplicate player IDs found."
        )

    profiles = df["profile"].astype(str).tolist()

    print("Total player profiles:", len(profiles))

    # Connect to local Qdrant
    client = QdrantClient(
        path=str(QDRANT_PATH)
    )

    try:

        # Prevent accidental replacement
        if client.collection_exists(COLLECTION_NAME):

            print("Collection already exists.")
            print("Existing index has not been modified.")

            return

        # Load embedding model
        print("Loading embedding model...")

        model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        # Generate embeddings
        print("Generating embeddings...")

        embeddings = model.encode(
            profiles,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        if embeddings.shape[1] != VECTOR_SIZE:

            raise ValueError(
                "Embedding dimension does not match VECTOR_SIZE"
            )

        points = []

        # Construct Qdrant points
        for index, row in df.iterrows():

            team = row.get("team", "Unknown")

            if pd.isna(team):
                team = "Unknown"

            point = models.PointStruct(

                id=int(index),

                vector=embeddings[index].tolist(),

                payload={

                    "player_id": int(row["player_id"]),

                    "player": str(row["player"]),

                    "team": str(team),

                    "profile": str(row["profile"]),

                    "source": "StatsBomb Open Data",

                    "competition": "FIFA World Cup 2022"
                }
            )

            points.append(point)

        # Create collection
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        # Upload points
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        print("Index created successfully.")
        print("Total indexed profiles:", count)

    finally:

        client.close()


if __name__ == "__main__":

    build_index()
