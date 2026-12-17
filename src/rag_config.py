from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROFILE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "player_profiles.csv"
)

QDRANT_PATH = PROJECT_ROOT / "rag_vector_store"

COLLECTION_NAME = "scoutiq_players"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

VECTOR_SIZE = 384

TOP_K = 3

SCORE_THRESHOLD = 0.3
