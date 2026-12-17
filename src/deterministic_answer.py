
STAT_LABELS = {
    "passes": "passes",
    "shots": "shots",
    "interceptions": "interceptions",
    "dribbles": "dribbles",
    "pressures": "pressures",
    "duels": "duels"
}


class DeterministicAnswerGenerator:

    @staticmethod
    def can_handle(plan):

        return (
            plan.get("route") == "structured"
            and bool(
                plan.get("sort_by")
                or plan.get("min_stats")
            )
        )

    def generate(self, results, plan):

        if not self.can_handle(plan):
            raise ValueError(
                "Unsupported deterministic query"
            )

        if not results:
            return (
                "No matching players were found "
                "in the available dataset."
            )

        sort_by = plan.get("sort_by")

        min_stats = plan.get("min_stats") or {}

        position = plan.get("position")

        team = plan.get("team")

        records = list(results)

        if sort_by:

            records.sort(
                key=lambda item: item[sort_by],
                reverse=True
            )

        lines = ["DIRECT ANSWER"]

        lines.append(
            f"Showing {len(records)} matching "
            "players from the available dataset."
        )

        if position:
            lines.append(f"Position: {position}")

        if team:
            lines.append(f"Team: {team}")

        if sort_by:

            label = STAT_LABELS.get(
                sort_by, sort_by
            )

            lines.append(
                f"Ordered by recorded {label} "
                "from highest to lowest."
            )

        if min_stats:

            requirements = []

            for stat, minimum in min_stats.items():

                label = STAT_LABELS.get(
                    stat, stat
                )

                requirements.append(
                    f"at least {minimum} {label}"
                )

            lines.append(
                "Requirements: "
                + ", ".join(requirements)
                + "."
            )

        lines.append("\nSUPPORTING EVIDENCE")

        selected_stats = []

        if sort_by:
            selected_stats.append(sort_by)

        for stat in min_stats:

            if stat not in selected_stats:
                selected_stats.append(stat)

        for rank, player in enumerate(
            records, start=1
        ):

            name = player["player"]

            player_team = player.get(
                "team", "Unknown"
            )

            source_id = player.get("source_id")

            if not source_id:
                raise ValueError(
                    f"Missing source ID for {name}"
                )

            statistics = []

            for stat in selected_stats:

                if stat not in player:
                    raise ValueError(
                        f"Missing statistic: {stat}"
                    )

                value = player[stat]

                label = STAT_LABELS.get(
                    stat, stat
                )

                statistics.append(
                    f"{value} recorded {label}"
                )

            lines.append(
                f"{rank}. {name} ({player_team})"
                f" - {', '.join(statistics)}"
                f" [{source_id}]"
            )

        lines.append("\nSCOUTING INTERPRETATION")

        lines.append(
            "These results describe recorded "
            "match activity. They do not establish "
            "overall player quality or effectiveness."
        )

        lines.append("\nLIMITATIONS")

        lines.append(
            "The current dataset contains recorded "
            "events from one match between Argentina "
            "and France in the 2022 FIFA World Cup. "
            "These are event totals, not season totals "
            "or per-90-minute statistics."
        )

        return "\n".join(lines)


if __name__ == "__main__":

    generator = DeterministicAnswerGenerator()

    plan = {
        "route": "structured",
        "position": "Midfielder",
        "team": None,
        "sort_by": "passes",
        "min_stats": {}
    }

    results = [
        {
            "player": "Enzo Fernandez",
            "team": "Argentina",
            "passes": 94,
            "source_id": "P33"
        },
        {
            "player": "Aurélien Djani Tchouaméni",
            "team": "France",
            "passes": 69,
            "source_id": "P20"
        },
        {
            "player": "Rodrigo Javier De Paul",
            "team": "Argentina",
            "passes": 68,
            "source_id": "P17"
        }
    ]

    answer = generator.generate(
        results=results,
        plan=plan
    )

    print(answer)
