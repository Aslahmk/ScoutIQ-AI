
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.hybrid_retriever import HybridRetriever

from src.query_router import QueryRouter


@pytest.fixture
def retriever():

    engine = HybridRetriever.__new__(
        HybridRetriever
    )

    engine.router = QueryRouter()

    player_a = {

        "player_id": 101,

        "player": "Player A",

        "team": "France",

        "position_group": "Midfielder",

        "passes": 50,

        "shots": 2
    }

    player_b = {

        "player_id": 102,

        "player": "Player B",

        "team": "Argentina",

        "position_group": "Midfielder",

        "passes": 80,

        "shots": 3
    }

    engine.structured = Mock()

    engine.structured.search.return_value = [
        player_a
    ]

    engine.player_metadata = {

        101: {

            "player_id": 101,

            "profile": "Creative French midfielder",

            "source_id": "P0"
        },

        102: {

            "player_id": 102,

            "profile": "Creative Argentine midfielder",

            "source_id": "P1"
        }
    }

    engine.bm25 = Mock()

    engine.bm25.df = [player_a, player_b]

    engine.bm25.search.return_value = [
        player_b,
        player_a
    ]

    engine.semantic = Mock()

    engine.semantic.retrieve.return_value = [
        player_b,
        player_a
    ]

    engine.reranker = Mock()

    engine.reranker.rerank.side_effect = (
        lambda query, candidates, top_k:
        candidates[:top_k]
    )

    return engine


def test_structured_route(retriever):

    response = retriever.search(
        "Players with at least 2 shots"
    )

    assert response["plan"]["route"] == "structured"

    assert len(response["results"]) == 1

    retriever.bm25.search.assert_not_called()

    retriever.semantic.retrieve.assert_not_called()

    retriever.reranker.rerank.assert_not_called()


def test_filtered_hybrid(retriever):

    response = retriever.search(
        "Find creative French midfielders "
        "with at least 30 passes"
    )

    assert response["plan"]["route"] == "filtered_hybrid"

    results = response["results"]

    assert len(results) == 1

    assert results[0]["player_id"] == 101

    assert results[0]["team"] == "France"

    assert results[0]["passes"] >= 30

    retriever.reranker.rerank.assert_called_once()


def test_source_metadata(retriever):

    response = retriever.search(
        "Find creative midfielders"
    )

    result = response["results"][0]

    assert result["source_id"] == "P0"

    assert result["profile"]

    assert result["player_id"] == 101


def test_no_matching_players(retriever):

    retriever.structured.search.return_value = []

    response = retriever.search(
        "Find creative French midfielders"
    )

    assert response["results"] == []

    retriever.reranker.rerank.assert_not_called()


def test_empty_query(retriever):

    with pytest.raises(ValueError):

        retriever.search("   ")


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "Creative midfielders",
            top_k=0
        )


def test_invalid_candidate_k(retriever):

    with pytest.raises(ValueError):

        retriever.search(

            "Creative midfielders",

            top_k=5,

            candidate_k=2
        )


def test_close(retriever):

    retriever.close()

    retriever.semantic.close.assert_called_once()
