from collections import defaultdict
from decimal import Decimal


def normalize_player_id(value):

    number = Decimal(str(value))

    if not number.is_finite():
        raise ValueError("Invalid player ID")

    if number != number.to_integral_value():
        raise ValueError("Player ID must be an integer")

    return int(number)


def reciprocal_rank_fusion(
    ranked_lists,
    k=60,
    top_k=5,
    allowed_ids=None
):

    if k <= 0:
        raise ValueError("k must be positive")

    if top_k < 1:
        raise ValueError("top_k must be positive")

    scores = defaultdict(float)

    records = {}

    contributions = defaultdict(dict)

    if allowed_ids is not None:

        allowed_ids = {
            normalize_player_id(pid)
            for pid in allowed_ids
        }

    for method, results in ranked_lists.items():

        seen = set()

        rank = 0

        for result in results:

            player_id = normalize_player_id(
                result["player_id"]
            )

            if player_id in seen:
                continue

            seen.add(player_id)

            if (
                allowed_ids is not None
                and player_id not in allowed_ids
            ):
                continue

            rank += 1

            score = 1 / (k + rank)

            scores[player_id] += score

            contributions[player_id][method] = {
                "rank": rank,
                "score": score
            }

            if player_id not in records:

                records[player_id] = result.copy()

                records[player_id]["player_id"] = player_id

    sorted_ids = sorted(
        scores,
        key=lambda pid: (-scores[pid], pid)
    )

    fused_results = []

    for player_id in sorted_ids[:top_k]:

        record = records[player_id].copy()

        record["rrf_score"] = scores[player_id]

        record["retrieval_methods"] = list(
            contributions[player_id].keys()
        )

        record["rank_contributions"] = (
            contributions[player_id]
        )

        fused_results.append(record)

    return fused_results
