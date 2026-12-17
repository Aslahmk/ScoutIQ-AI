from src.rank_fusion import reciprocal_rank_fusion


def test_combined_ranking():

    results = reciprocal_rank_fusion({
        "bm25": [
            {"player_id": 1},
            {"player_id": 2}
        ],
        "semantic": [
            {"player_id": 2},
            {"player_id": 3}
        ]
    })

    assert results[0]["player_id"] == 2


def test_id_normalization():

    results = reciprocal_rank_fusion({
        "bm25": [{"player_id": 2972.0}],
        "semantic": [{"player_id": "2972"}]
    })

    assert len(results) == 1

    assert results[0]["player_id"] == 2972


def test_statistical_constraints():

    results = reciprocal_rank_fusion(
        {
            "bm25": [
                {"player_id": 1},
                {"player_id": 2}
            ],
            "semantic": [
                {"player_id": 3},
                {"player_id": 2}
            ]
        },
        allowed_ids={2}
    )

    assert len(results) == 1

    assert results[0]["player_id"] == 2


def test_duplicate_results():

    results = reciprocal_rank_fusion({
        "bm25": [
            {"player_id": 1},
            {"player_id": 1}
        ]
    })

    assert len(results) == 1

    assert results[0]["rrf_score"] == 1 / 61


def test_empty_results():

    results = reciprocal_rank_fusion({
        "bm25": [],
        "semantic": []
    })

    assert results == []
