import re


POSITION_MAP = {
    "defender": "Defender",
    "midfielder": "Midfielder",
    "forward": "Forward",
    "goalkeeper": "Goalkeeper"
}

TEAM_MAP = {
    "argentina": "Argentina",
    "argentine": "Argentina",
    "argentinian": "Argentina",
    "france": "France",
    "french": "France"
}

STAT_PATTERN = (
    r"(passes|shots|interceptions|"
    r"dribbles|pressures|duels)"
)


class QueryRouter:

    def route(self, query):

        text = query.lower().strip()

        position = None
        team = None
        min_stats = {}
        sort_by = None

        # Extract position
        for keyword, value in POSITION_MAP.items():

            pattern = rf"\b{keyword}s?\b"

            if re.search(pattern, text):
                position = value
                break

        # Extract team
        for keyword, value in TEAM_MAP.items():

            if re.search(rf"\b{keyword}\b", text):
                team = value
                break

        # Extract minimum statistics
        pattern = (
            r"(at least|minimum(?: of)?|"
            r"more than|over)\s+"
            r"(\d+)\s+" + STAT_PATTERN
        )

        matches = re.findall(pattern, text)

        for operator, number, statistic in matches:

            minimum = int(number)

            if operator in ("more than", "over"):
                minimum += 1

            min_stats[statistic] = max(
                minimum,
                min_stats.get(statistic, 0)
            )

        # Extract sorting intent
        sort_match = re.search(
            r"(?:most|highest(?: number of)?)\s+"
            + STAT_PATTERN,
            text
        )

        if sort_match:
            sort_by = sort_match.group(1)

        # Identify descriptive search terms
        descriptive_terms = [
            "creative",
            "playmaker",
            "attacking",
            "defensive",
            "aggressive",
            "technical",
            "similar",
            "pressing",
            "finishing"
        ]

        has_description = any(
            re.search(rf"\b{word}\b", text)
            for word in descriptive_terms
        )

        has_filters = bool(
            position or team or min_stats
        )

        # Select retrieval route
        if sort_by or min_stats:

            if has_description:
                route = "filtered_hybrid"
            else:
                route = "structured"

        elif has_filters:
            route = "filtered_hybrid"

        else:
            route = "hybrid"

        return {
            "query": query,
            "route": route,
            "position": position,
            "team": team,
            "min_stats": min_stats,
            "sort_by": sort_by
        }


if __name__ == "__main__":

    router = QueryRouter()

    while True:

        query = input("\nEnter scouting query: ")

        if query.lower().strip() == "exit":
            break

        result = router.route(query)

        for key, value in result.items():
            print(f"{key}: {value}")
