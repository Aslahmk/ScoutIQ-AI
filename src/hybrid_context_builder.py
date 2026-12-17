import json


STAT_LABELS = {
    "passes": "Recorded passes",
    "shots": "Recorded shots",
    "interceptions": "Recorded interceptions",
    "dribbles": "Recorded dribbles",
    "pressures": "Recorded pressures",
    "duels": "Recorded duels"
}


def build_hybrid_context(results, plan):

    if not results:
        return ""

    context_blocks = []

    # Step 1: Include retrieval plan

    plan_block = (
        "RETRIEVAL PLAN\n"
        f"Route: {plan.get('route', 'Unknown')}\n"
        f"Position filter: {plan.get('position')}\n"
        f"Team filter: {plan.get('team')}\n"
        f"Minimum statistics: "
        f"{json.dumps(plan.get('min_stats', {}))}\n"
        f"Sort by: {plan.get('sort_by')}"
    )

    context_blocks.append(plan_block)

    # Step 2: Include dataset limitations

    limitations = (
        "DATASET LIMITATIONS\n"
        "The current dataset contains recorded events "
        "from one match between Argentina and France "
        "in the 2022 FIFA World Cup.\n"
        "Statistics represent recorded event totals, "
        "not season totals or per-90-minute statistics.\n"
        "Higher event counts do not necessarily "
        "indicate greater player ability.\n"
        "Retrieval rank indicates search relevance "
        "or requested statistical ordering, "
        "not overall player quality."
    )

    context_blocks.append(limitations)

    # Step 3: Process each retrieved player

    for rank, result in enumerate(results, start=1):

        lines = [
            f"[{result['source_id']}]",
            f"Retrieval rank: {rank}",
            f"Player ID: {result['player_id']}",
            f"Player: {result['player']}",
            f"Team: {result['team']}",
            f"Position: "
            f"{result.get('position_group', 'Unknown')}",
            f"Competition: "
            f"{result.get('competition', 'Unknown')}",
            f"Source: "
            f"{result.get('source', 'Unknown')}"
        ]

        # Step 4: Include available statistics

        for column, label in STAT_LABELS.items():

            value = result.get(column)

            if value is not None:

                lines.append(
                    f"{label}: {value}"
                )

        # Step 5: Include retrieval methods

        methods = result.get("retrieval_methods")

        if not methods:

            methods = [
                result.get(
                    "retrieval_method",
                    "Unknown"
                )
            ]

        lines.append(
            "Retrieval methods: "
            + ", ".join(methods)
        )

        # Step 6: Include textual evidence

        lines.append(
            f"Player profile: "
            f"{result.get('profile', 'Unavailable')}"
        )

        # Step 7: Combine player information

        block = "\n".join(lines)

        context_blocks.append(block)

    # Step 8: Combine all context blocks

    return "\n\n".join(context_blocks)