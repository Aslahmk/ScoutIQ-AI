from sentence_transformers import CrossEncoder


print("Loading cross-encoder model...")

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)

query = "Find a player with strong defensive involvement"

documents = [
    "Player A recorded 90 passes, 8 interceptions "
    "and 25 pressures.",

    "Player B recorded 2 interceptions, 1 pressure "
    "and 10 shots.",

    "Player C recorded 5 interceptions, 18 pressures "
    "and 60 passes.",

    "Player D is a goalkeeper with 4 saves."
]

pairs = [
    (query, document)
    for document in documents
]

scores = model.predict(pairs)

ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

for rank, (document, score) in enumerate(
    ranked_results,
    start=1
):

    print("\nRank:", rank)
    print("Profile:", document)
    print("Relevance score:", round(float(score), 4))
    print("-" * 50)
