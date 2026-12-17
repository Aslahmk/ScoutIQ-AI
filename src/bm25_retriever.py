from pathlib import Path

import re
import unicodedata
import pandas as pd

from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parents[1]

PROFILES_PATH = (
    BASE_DIR / "data" / "processed" / "player_profiles.csv"
)

PROFILE_COLUMN = "profile"


class BM25Retriever:

    def __init__(self):

        self.df = pd.read_csv(PROFILES_PATH)

        if PROFILE_COLUMN not in self.df.columns:
            raise ValueError(
                f"Profile column not found. "
                f"Available columns: {self.df.columns.tolist()}"
            )

        self.df = (
            self.df
            .dropna(subset=[PROFILE_COLUMN])
            .reset_index(drop=True)
        )

        self.documents = (
            self.df[PROFILE_COLUMN]
            .astype(str)
            .tolist()
        )

        if not self.documents:
            raise ValueError("No player profiles available.")

        self.tokenized_documents = [
            self.tokenize(document)
            for document in self.documents
        ]

        if not any(self.tokenized_documents):
            raise ValueError("Player profiles contain no searchable tokens.")

        self.document_terms = [
            set(tokens)
            for tokens in self.tokenized_documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    @staticmethod
    def tokenize(text):

        text = unicodedata.normalize(
            "NFKD", str(text).lower()
        )

        text = "".join(
            char for char in text
            if not unicodedata.combining(char)
        )

        return re.findall(r"\b\w+\b", text)

    def search(self, query, top_k=5):

        if top_k <= 0:
            return []

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        query_terms = set(query_tokens)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-scores[index], index)
        )

        results = []

        for index in ranked_indices:

            if not query_terms.intersection(
                self.document_terms[index]
            ):
                continue

            row = self.df.iloc[index]

            result = {
                "player": row["player"],
                "team": row["team"],
                "profile": row[PROFILE_COLUMN],
                "bm25_score": float(scores[index]),
                "retrieval_method": "bm25"
            }

            if "player_id" in self.df.columns:
                result["player_id"] = row["player_id"]

            if "record_id" in self.df.columns:
                result["record_id"] = row["record_id"]

            results.append(result)

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":

    retriever = BM25Retriever()

    query = input("Enter scouting query: ")

    results = retriever.search(
        query,
        top_k=5
    )

    if not results:
        print("No matching player profiles found.")

    for rank, result in enumerate(results, start=1):

        print("\nRank:", rank)

        print("Player:", result["player"])

        print("Team:", result["team"])

        print(
            "BM25 Score:",
            round(result["bm25_score"], 4)
        )

        print("Profile:", result["profile"])

        print("-" * 50)
