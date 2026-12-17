from src.hybrid_rag_pipeline import (
    HybridRAGPipeline
)


def main():

    print("=" * 60)

    print("ScoutIQ AI")

    print("Advanced Hybrid RAG Scouting System")

    print("=" * 60)

    pipeline = HybridRAGPipeline()

    try:

        while True:

            query = input(
                "\nEnter scouting question: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            print("\nAnalysing football evidence...")

            try:

                response = pipeline.ask(
                    query=query,
                    top_k=3,
                    candidate_k=20
                )

            except (ValueError, RuntimeError) as error:

                print("Error:", error)

                continue

            print("\n" + "=" * 60)

            print("SCOUTING REPORT")

            print("=" * 60)

            print(response["answer"])

            print("\nRETRIEVAL PLAN")

            print("-" * 60)

            for key, value in response["plan"].items():

                print(f"{key}: {value}")

            print("\nRETRIEVED SOURCES")

            print("-" * 60)

            for source in response["sources"]:

                print(
                    f"[{source['source_id']}] "
                    f"{source['player']} - "
                    f"{source['team']}"
                )

            print("\nSYSTEM STATUS")

            print(
                   "Generation method:",
                    response["generation_method"]
                          )

            print(
                    "Citation details:",
                     response["citation_details"]
                          )

            print(
                    "Generation metrics:",
                     response["generation_metrics"]
                         )
              

            print("-" * 60)

            print("Status:", response["status"])

            print(
                "Citation status:",
                response["citation_status"]
            )

            print("\nPERFORMANCE")

            print("-" * 60)

            for name, seconds in response["latency"].items():

                print(
                    f"{name}: {seconds:.3f} seconds"
                )

    finally:

        pipeline.close()

        print("\nScoutIQ AI closed.")


if __name__ == "__main__":

    main()