import pandas as pd

import pytest

from src.player_ranker import (
    min_max_normalize,
    rank_players
)


def test_normalization():

    values = pd.Series([100, 200, 300])

    result = min_max_normalize(values)

    assert result.tolist() == [0.0, 0.5, 1.0]


def test_constant_values():

    values = pd.Series([100, 100, 100])

    result = min_max_normalize(values)

    assert result.tolist() == [0, 0, 0]


def test_player_ranking():

    df = pd.DataFrame({

        "record_id": [1, 2],

        "player": ["Player A", "Player B"],

        "position_group": [
            "Midfielder",
            "Midfielder"
        ],

        "passes_feature": [100, 50],

        "interceptions_feature": [20, 10],

        "shots_feature": [10, 5]

    })

    result = rank_players(df, "Midfielder")

    assert result.iloc[0]["player"] == "Player A"

    assert result.iloc[0][
        "recommendation_score"
    ] == pytest.approx(100.0)

    assert result.iloc[1][
        "recommendation_score"
    ] == pytest.approx(0.0)


def test_invalid_position():

    df = pd.DataFrame()

    with pytest.raises(ValueError):

        rank_players(df, "Goalkeeper")
