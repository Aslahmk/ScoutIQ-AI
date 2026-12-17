import pandas as pd

from src.feature_engineering import OUTPUT_PATH


STAT_COLUMNS = {
    "passes",
    "shots",
    "interceptions",
    "dribbles",
    "pressures",
    "duels"
}


class StructuredRetriever:

    def __init__(self):

        self.df = pd.read_csv(OUTPUT_PATH)

        self.df["player_id"] = (
            self.df["player_id"].astype(int)
        )

    def search(
        self,
        position=None,
        team=None,
        min_stats=None,
        sort_by=None,
        top_k=5
    ):

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")

        results = self.df.copy()

        if position is not None:

            results = results[
                results["position_group"].str.lower()
                == position.strip().lower()
            ]

        if team is not None:

            results = results[
                results["team"].str.lower()
                == team.strip().lower()
            ]

        if min_stats is not None:

            for column, minimum in min_stats.items():

                if column not in STAT_COLUMNS:
                    raise ValueError(
                        f"Unsupported statistic: {column}"
                    )

                if minimum < 0:
                    raise ValueError(
                        "Minimum statistics cannot be negative"
                    )

                results = results[
                    results[column] >= minimum
                ]

        if sort_by is not None:

            if sort_by not in STAT_COLUMNS:
                raise ValueError(
                    f"Unsupported sorting column: {sort_by}"
                )

            results = results.sort_values(
                by=[sort_by, "player_id"],
                ascending=[False, True]
            )

        if top_k is not None:
            results = results.head(top_k)

        records = results.to_dict(
            orient="records"
        )

        for record in records:

            record["retrieval_method"] = "structured"

        return records


if __name__ == "__main__":

    retriever = StructuredRetriever()

    results = retriever.search(
        position="Midfielder",
        min_stats={"passes": 20},
        sort_by="passes",
        top_k=5
    )

    if not results:
        print("No matching players found.")

    for rank, player in enumerate(results, start=1):

        print("\nRank:", rank)
        print("Player:", player["player"])
        print("Player ID:", player["player_id"])
        print("Team:", player["team"])
        print("Position:", player["position_group"])
        print("Passes:", player["passes"])
        print("Interceptions:", player["interceptions"])
        print("Shots:", player["shots"])
        print("-" * 50)
