from src.query_router import QueryRouter

from src.structured_retriever import StructuredRetriever


router = QueryRouter()

retriever = StructuredRetriever()

while True:

    query = input("\nEnter scouting query: ")

    if query.lower().strip() == "exit":
        break

    plan = router.route(query)

    print("\nRetrieval plan:")
    print(plan)

    if plan["route"] == "structured":

        results = retriever.search(
            position=plan["position"],
            team=plan["team"],
            min_stats=plan["min_stats"],
            sort_by=plan["sort_by"],
            top_k=5
        )

        if not results:
            print("No matching players found.")

        for player in results:

            print("\nPlayer:", player["player"])
            print("Team:", player["team"])
            print("Passes:", player["passes"])
            print("Shots:", player["shots"])
            print("Interceptions:", player["interceptions"])

    else:

        print(
            "This query requires hybrid retrieval."
        )

        print(
            "Hybrid integration will be implemented next."
        )
