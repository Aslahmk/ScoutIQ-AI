from sentence_transformers import CrossEncoder
import math


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


class PlayerReranker:

    def __init__(
        self,
        model_name=DEFAULT_RERANKER_MODEL,
        device="cpu",
        model=None
    ):

        if model is None:

            print("Loading reranker model...")

            self.model = CrossEncoder(
                model_name,
                device=device
            )

        else:

            self.model = model

    def rerank(
        self,
        query,
        candidates,
        top_k=5
    ):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        pairs = []

        for candidate in candidates:

            profile = candidate.get("profile")

            if not isinstance(profile, str) or not profile.strip():
                raise ValueError(
                    "Candidate must contain a valid profile"
                )

            pairs.append(
                (query, profile)
            )

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        if len(scores) != len(candidates):
            raise ValueError("Unexpected number of scores")

        reranked = []

        for candidate, score in zip(
            candidates,
            scores
        ):

            record = candidate.copy()

            score = float(score)

            if not math.isfinite(score):
                raise ValueError("Invalid reranker score")

            record["rerank_score"] = score

            reranked.append(record)

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked[:top_k]
