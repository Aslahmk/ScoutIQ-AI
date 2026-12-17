
import time

from src.hybrid_retriever import HybridRetriever


def main():

    print("=" * 60)

    print("ScoutIQ AI")

    print("Advanced Hybrid Retrieval Engine")

    print("=" * 60)

    retriever = HybridRetriever()

    try:

        while True:

            query = input(
                "\nEnter scouting query: "
            ).strip()

            if query.lower() == "exit":

                break

            if not query:

                continue

            start = time.perf_counter()

            response = retriever.search(

                query,

                top_k=5,

                candidate_k=20
            )

            elapsed = time.perf_counter() - start

            print("\nRETRIEVAL PLAN")

            print("-" * 50)

            for key, value in response["plan"].items():

                print(f"{key}: {value}")

            results = response["results"]

            if not results:

                print("\nNo matching players found.")

            for rank, record in enumerate(
                results,
                start=1
            ):

                print("\nRank:", rank)

                print("Player:", record["player"])

                print("Player ID:", record["player_id"])

                print("Team:", record["team"])

                print(
                    "Position:",
                    record.get("position_group", "Unknown")
                )

                print("Passes:", record.get("passes"))

                print("Shots:", record.get("shots"))

                print(
                    "Interceptions:",
                    record.get("interceptions")
                )

                print(
                    "Retrieval methods:",
                    record.get(
                        "retrieval_methods",
                        [record.get("retrieval_method")]
                    )
                )

                if "rrf_score" in record:

                    print(
                        "RRF score:",
                        round(record["rrf_score"], 6)
                    )

                if "rerank_score" in record:

                    print(
                        "Rerank score:",
                        round(record["rerank_score"], 4)
                    )

                print(
                    "Source ID:",
                    record["source_id"]
                )

                print(
                    "Profile:",
                    record["profile"]
                )

                print("-" * 50)

            print(
                "\nRetrieval latency:",
                round(elapsed, 3),
                "seconds"
            )

    finally:

        retriever.close()


if __name__ == "__main__":

    main()
