from qdrant_client import QdrantClient
from pprint import pprint

from src.rag_config import (
    QDRANT_PATH,
    COLLECTION_NAME
)


client = QdrantClient(
    path=str(QDRANT_PATH)
)

try:

    points, next_offset = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=3,
        with_payload=True,
        with_vectors=False
    )

    for point in points:

        print("\n" + "=" * 50)

        print("Qdrant Point ID:", point.id)

        print("Payload:")

        pprint(point.payload)

    print("\nTotal indexed profiles:")

    print(
        client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count
    )

finally:

    client.close()
