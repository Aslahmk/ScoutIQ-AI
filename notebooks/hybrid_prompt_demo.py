from src.hybrid_retriever import HybridRetriever

from src.hybrid_context_builder import (
    build_hybrid_context
)

from src.hybrid_rag_prompt import (
    HYBRID_RAG_SYSTEM_PROMPT,
    build_hybrid_rag_prompt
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

                print(
                    "No matching players found."
                )

                continue

            context = build_hybrid_context(
                results=results,
                plan=plan
            )

            prompt = build_hybrid_rag_prompt(
                query=query,
                context=context
            )

            print("\n" + "=" * 60)

            print("SYSTEM PROMPT")

            print("=" * 60)

            print(HYBRID_RAG_SYSTEM_PROMPT)

            print("\n" + "=" * 60)

            print("GENERATED USER PROMPT")

            print("=" * 60)

            print(prompt)

            print(
                "\nTotal user prompt characters:",
                len(prompt)
            )

    finally:

        retriever.close()


if __name__ == "__main__":

    main()