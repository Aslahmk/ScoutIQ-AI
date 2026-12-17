from src.scoring_config import POSITION_WEIGHTS


def min_max_normalize(series):

    minimum = series.min()

    maximum = series.max()

    if maximum == minimum:
        return series * 0

    normalized = (
        (series - minimum) /
        (maximum - minimum)
    )

    return normalized


def rank_players(df, position):

    if position not in POSITION_WEIGHTS:

        raise ValueError(
            f"Unsupported position: {position}"
        )

    candidates = df[
        df["position_group"] == position
    ].copy()

    if candidates.empty:
        return candidates

    weights = POSITION_WEIGHTS[position]

    candidates["recommendation_score"] = 0.0

    for feature, weight in weights.items():

        normalized_column = f"{feature}_normalized"

        candidates[normalized_column] = (
            min_max_normalize(
                candidates[feature]
            )
        )

        contribution_column = f"{feature}_contribution"

        candidates[contribution_column] = (
            candidates[normalized_column] * weight * 100
        )

        candidates["recommendation_score"] += (
            candidates[contribution_column]
        )

    candidates = candidates.sort_values(
        by=["recommendation_score", "record_id"],
        ascending=[False, True]
    )

    candidates["position_rank"] = range(
        1, len(candidates) + 1
    )

    return candidates
