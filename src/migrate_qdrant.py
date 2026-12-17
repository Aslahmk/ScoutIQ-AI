import pandas as pd

from pathlib import Path

from qdrant_client import QdrantClient

from src.rag_config import (
    QDRANT_PATH,
    COLLECTION_NAME
)

from src.rank_fusion import normalize_player_id


BASE_DIR = Path(__file__).resolve().parents[1]

PROFILES_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "player_profiles.csv"
)


def migrate_player_ids():

    df = pd.read_csv(PROFILES_PATH)

    player_lookup = {}

    for _, row in df.iterrows():

        key = (
            row["player"],
            row["team"]
        )

        player_id = normalize_player_id(
            row["player_id"]
        )

        if (
            key in player_lookup
            and player_lookup[key] != player_id
        ):
            raise ValueError(
                f"Ambiguous player identity: {key}"
            )

        player_lookup[key] = player_id

    client = QdrantClient(
        path=str(QDRANT_PATH)
    )

    try:

        offset = None

        updates = []

        while True:

            points, next_offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:

                payload = point.payload or {}

                key = (
                    payload.get("player"),
                    payload.get("team")
                )

                if key not in player_lookup:

                    raise ValueError(
                        f"Player not found in CSV: {key}"
                    )

                player_id = player_lookup[key]

                updates.append(
                    (point.id, player_id)
                )

            if next_offset is None:
                break

            offset = next_offset

        print("Validated profiles:", len(updates))

        for point_id, player_id in updates:

            client.set_payload(
                collection_name=COLLECTION_NAME,
                payload={
                    "player_id": player_id
                },
                points=[point_id],
                wait=True
            )

            print(
                f"Point {point_id} "
                f"-> Player ID {player_id}"
            )

        print("\nMigration completed successfully.")

        print("Updated profiles:", len(updates))

    finally:

        client.close()


if __name__ == "__main__":

    migrate_player_ids()