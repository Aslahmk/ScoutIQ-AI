import pytest

from src.reranker import PlayerReranker


class FakeCrossEncoder:

    def predict(self, pairs, **kwargs):

        return [
            10.0 if "defensive" in document else 1.0
            for query, document in pairs
        ]


def make_reranker():

    return PlayerReranker(
        model=FakeCrossEncoder()
    )


def test_reranking_order():

    reranker = make_reranker()

    candidates = [
        {"player_id": 1, "profile": "attacking player"},
        {"player_id": 2, "profile": "defensive player"}
    ]

    results = reranker.rerank(
        "Find defensive players",
        candidates
    )

    assert results[0]["player_id"] == 2


def test_top_k():

    reranker = make_reranker()

    candidates = [
        {"player_id": 1, "profile": "attacking player"},
        {"player_id": 2, "profile": "defensive player"}
    ]

    results = reranker.rerank(
        "Find players",
        candidates,
        top_k=1
    )

    assert len(results) == 1


def test_empty_candidates():

    reranker = make_reranker()

    assert reranker.rerank(
        "Find players",
        []
    ) == []


def test_metadata_preservation():

    reranker = make_reranker()

    candidates = [
        {
            "player_id": 1,
            "profile": "defensive player",
            "rrf_score": 0.0325
        }
    ]

    results = reranker.rerank(
        "Find players",
        candidates
    )

    assert results[0]["rrf_score"] == 0.0325

    assert "rerank_score" not in candidates[0]


def test_missing_profile():

    reranker = make_reranker()

    with pytest.raises(ValueError):

        reranker.rerank(
            "Find players",
            [{"player_id": 1}]
        )


def test_invalid_top_k():

    reranker = make_reranker()

    with pytest.raises(ValueError):

        reranker.rerank(
            "Find players",
            [],
            top_k=0
        )
