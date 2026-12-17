import pandas as pd

from src.feature_engineering import OUTPUT_PATH

from src.player_ranker import rank_players

from src.scoring_config import DEFAULT_TOP_K


class RecommendationEngine:

    def __init__(self):

        self.df = pd.read_csv(OUTPUT_PATH)

    def recommend(
        self,
        position,
        team=None,
        min_passes=0,
        min_interceptions=0,
        min_shots=0,
        top_k=DEFAULT_TOP_K
    ):

        position = position.strip().title()

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        if min(
            min_passes,
            min_interceptions,
            min_shots
        ) < 0:
            raise ValueError(
                "Minimum statistics cannot be negative."
            )

        candidates = rank_players(
            self.df,
            position
        )

        if candidates.empty:
            return candidates

        if team:

            candidates = candidates[
                candidates["team"].str.casefold()
                == team.strip().casefold()
            ]

        candidates = candidates[
            candidates["passes"] >= min_passes
        ]

        candidates = candidates[
            candidates["interceptions"]
            >= min_interceptions
        ]

        candidates = candidates[
            candidates["shots"] >= min_shots
        ]

        candidates = candidates.head(top_k).copy()

        candidates["recommendation_rank"] = range(
            1, len(candidates) + 1
        )

        return candidates


if __name__ == "__main__":

    engine = RecommendationEngine()

    results = engine.recommend(
        position="Midfielder",
        min_passes=50,
        top_k=5
    )

    if results.empty:

        print("No matching players found.")

    else:

        print(
            results[[
                "recommendation_rank",
                "player",
                "team",
                "passes",
                "interceptions",
                "shots",
                "recommendation_score"
            ]].to_string(index=False)
        )
