
from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient

from src.rank_fusion import normalize_player_id

from src.rag_config import (
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K,
    SCORE_THRESHOLD
)


class RAGRetriever:

    def __init__(self):

        print("Loading retrieval model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.client = QdrantClient(
            path=str(QDRANT_PATH)
        )

        if not self.client.collection_exists(
            COLLECTION_NAME
        ):
            self.client.close()

            raise RuntimeError(
                "Collection not found. Run rag_indexer first."
            )

    def retrieve(
        self,
        query,
        top_k=TOP_K,
        score_threshold=SCORE_THRESHOLD
    ):

        query = query.strip()

        if not query:
            return []

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        # Convert question into an embedding
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        # Search the vector database
        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True
        )

        results = []

        # Extract retrieved information
        for point in response.points:

            payload = point.payload or {}

            profile = payload.get("profile", "")

            if not profile.strip():
                continue

            # Verify that the migration is completed
            if "player_id" not in payload:

                raise RuntimeError(
                    f"Player ID missing for point {point.id}. "
                    "Run python -m src.migrate_qdrant first."
                )

            result = {
                "player_id": normalize_player_id(
                    payload["player_id"]
                ),

                "source_id": f"P{point.id}",

                "player": payload.get(
                    "player", "Unknown"
                ),

                "team": payload.get(
                    "team", "Unknown"
                ),

                "profile": profile,

                "source": payload.get(
                    "source", "Unknown"
                ),

                "competition": payload.get(
                    "competition", "Unknown"
                ),

                "score": float(point.score),

                "retrieval_method": "semantic"
            }

            results.append(result)

        return results

    def close(self):

        self.client.close()


if __name__ == "__main__":

    retriever = RAGRetriever()

    try:

        query = input(
            "Enter scouting question: "
        )

        results = retriever.retrieve(query)

        if not results:
            print("No relevant profiles found.")

        for result in results:

            print("\nPlayer:", result["player"])

            print("Player ID:", result["player_id"])

            print("Team:", result["team"])

            print("Source ID:", result["source_id"])

            print(
                "Similarity:",
                round(result["score"], 4)
            )

            print(
                "Retrieval Method:",
                result["retrieval_method"]
            )

            print("Profile:", result["profile"])

            print("-" * 50)

    finally:

        retriever.close()
