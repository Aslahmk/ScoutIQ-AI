from src.hybrid_retriever import HybridRetriever

from src.hybrid_context_builder import (
    build_hybrid_context
)


def main():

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

            response = retriever.search(
                query=query,
                top_k=3,
                candidate_k=20
            )

            results = response["results"]

            plan = response["plan"]

            if not results:

                print("No matching players found.")

                continue

            context = build_hybrid_context(
                results=results,
                plan=plan
            )

            print("\n" + "=" * 60)

            print("GENERATED HYBRID CONTEXT")

            print("=" * 60)

            print(context)

    finally:

        retriever.close()


if __name__ == "__main__":

    main()