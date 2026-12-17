from src.rank_fusion import reciprocal_rank_fusion


bm25_results = [
    {"player_id": 101, "player": "Player A"},
    {"player_id": 102, "player": "Player B"},
    {"player_id": 103, "player": "Player C"}
]


semantic_results = [
    {"player_id": "102.0", "player": "Player B"},
    {"player_id": 103, "player": "Player C"},
    {"player_id": 104, "player": "Player D"}
]


results = reciprocal_rank_fusion(
    ranked_lists={
        "bm25": bm25_results,
        "semantic": semantic_results
    },
    k=60,
    top_k=5
)


for rank, player in enumerate(results, start=1):

    print("\nRank:", rank)

    print("Player:", player["player"])

    print("Player ID:", player["player_id"])

    print(
        "RRF Score:",
        round(player["rrf_score"], 6)
    )

    print(
        "Retrieval methods:",
        player["retrieval_methods"]
    )

    print(
        "Contributions:",
        player["rank_contributions"]
    )

    print("-" * 50)
