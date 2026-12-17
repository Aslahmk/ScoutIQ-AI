import pandas as pd
import time

from src.reranker import PlayerReranker


df = pd.read_csv(
    "data/processed/player_profiles.csv"
)

candidates = df.to_dict(
    orient="records"
)

reranker = PlayerReranker()

while True:

    query = input(
        "\nEnter scouting query: "
    ).strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    start = time.perf_counter()

    results = reranker.rerank(
        query=query,
        candidates=candidates,
        top_k=5
    )

    elapsed = time.perf_counter() - start

    for rank, player in enumerate(
        results,
        start=1
    ):

        print("\nRank:", rank)
        print("Player:", player["player"])
        print("Team:", player["team"])
        print("Passes:", player["Pass"])
        print("Shots:", player["Shot"])
        print("Interceptions:", player["Interception"])
        print("Pressures:", player["Pressure"])

        print(
            "Rerank score:",
            round(player["rerank_score"], 4)
        )

        print("-" * 50)

    print(
        "\nReranking latency:",
        round(elapsed, 3),
        "seconds"
    )
