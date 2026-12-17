from src.rag_pipeline import RAGPipeline


def main():

    print("=" * 50)
    print("ScoutIQ AI")
    print("Football Scouting Intelligence System")
    print("Powered by Retrieval-Augmented Generation")
    print("=" * 50)

    pipeline = RAGPipeline()

    try:

        while True:

            query = input(
                "\nEnter scouting question (or exit): "
            ).strip()

            if query.lower() == "exit":
                print("Closing ScoutIQ AI.")
                break

            if not query:
                continue

            try:

                result = pipeline.ask(query)

                print("\n" + "=" * 50)
                print("SCOUTING REPORT")
                print("=" * 50)

                print(result["answer"])

                print("\nRETRIEVED SOURCES")
                print("-" * 50)

                for source in result["sources"]:

                    print(
                        f"[{source['source_id']}] "
                        f"{source['player']} | "
                        f"{source['team']}"
                    )

                    print(
                        f"Similarity: {source['score']:.4f}"
                    )

                    print(
                        f"Dataset: {source['source']}"
                    )

                    print(
                        f"Evidence: {source['profile']}\n"
                    )

                print(
                    "Citation status:",
                    result["citation_status"]
                )

                if result.get("invalid_citations"):
                    print(
                        "Warning: Unverified source IDs:",
                        result["invalid_citations"]
                    )

            except RuntimeError as error:

                print("Application error:", error)

    except KeyboardInterrupt:

        print("\nScoutIQ AI interrupted.")

    finally:

        pipeline.close()


if __name__ == "__main__":
    main()
