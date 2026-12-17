from time import perf_counter

from src.rag_retriever import RAGRetriever


def evaluate_query(retriever, query, expected_players):

    start = perf_counter()

    results = retriever.retrieve(
        query,
        top_k=5
    )

    elapsed = perf_counter() - start

    expected = {
        player.strip().casefold()
        for player in expected_players
    }

    retrieved = [
        result["player"].strip().casefold()
        for result in results
    ]

    relevant_found = len(
        set(retrieved) & expected
    )

    precision = relevant_found / 5

    recall = (
        relevant_found / len(expected)
        if expected else 0
    )

    reciprocal_rank = 0

    for rank, player in enumerate(
        retrieved,
        start=1
    ):

        if player in expected:

            reciprocal_rank = 1 / rank

            break

    print("\nQuery:", query)
    print("Retrieved players:", retrieved)
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))
    print("Reciprocal rank:", reciprocal_rank)
    print("Retrieval latency:", round(elapsed, 3), "seconds")


if __name__ == "__main__":

    retriever = RAGRetriever()

    try:

        query = input("Enter evaluation query: ")

        names = input(
            "Enter known relevant player names, separated by commas: "
        )

        expected_players = [
            name.strip()
            for name in names.split(",")
            if name.strip()
        ]

        if not expected_players:
            print("Provide at least one relevant player.")
        else:
            evaluate_query(
                retriever,
                query,
                expected_players
            )

    finally:
        retriever.close()
