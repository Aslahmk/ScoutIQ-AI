from src.recommendation_rag import RecommendationRAG


def main():

    print("=" * 50)
    print("ScoutIQ AI")
    print("Advanced Player Recommendation Engine")
    print("=" * 50)

    rag = RecommendationRAG()

    while True:

        position = input(
            "\nEnter position "
            "(Defender/Midfielder/Forward/exit): "
        ).strip()

        if position.lower() == "exit":
            break

        try:

            team = input(
                "Enter team (optional): "
            ).strip()

            min_passes = int(
                input("Minimum passes [0]: ") or "0"
            )

            min_interceptions = int(
                input("Minimum interceptions [0]: ") or "0"
            )

            min_shots = int(
                input("Minimum shots [0]: ") or "0"
            )

            top_k = int(
                input("Number of recommendations [3]: ") or "3"
            )

            result = rag.recommend(
                position=position,
                team=team or None,
                min_passes=min_passes,
                min_interceptions=min_interceptions,
                min_shots=min_shots,
                top_k=top_k
            )

            print("\nSCOUTING REPORT")
            print("-" * 50)
            print(result["answer"])

            print("\nVERIFIED STATISTICAL RANKING")
            print("-" * 50)

            for player in result["candidates"]:

                print(
                    f"Rank {player['recommendation_rank']}: "
                    f"{player['player']} | "
                    f"{player['team']} | "
                    f"Score: "
                    f"{player['recommendation_score']:.2f}"
                )

                print(
                    f"Source: [R{player['record_id']}]"
                )

                print(
                    f"Passes: {player['passes']} | "
                    f"Interceptions: {player['interceptions']} | "
                    f"Shots: {player['shots']}"
                )

                print()

            print(
                "Citation status:",
                result["citation_status"]
            )

        except (ValueError, RuntimeError) as error:

            print("Error:", error)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nScoutIQ AI closed.")
