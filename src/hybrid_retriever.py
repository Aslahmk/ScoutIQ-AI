
from src.bm25_retriever import BM25Retriever

from src.rag_retriever import RAGRetriever

from src.structured_retriever import StructuredRetriever

from src.query_router import QueryRouter

from src.rank_fusion import (
    reciprocal_rank_fusion,
    normalize_player_id
)

from src.reranker import PlayerReranker

from src.rag_config import COLLECTION_NAME


class HybridRetriever:

    def __init__(self):

        print("Initializing hybrid retrieval engine...")

        self.router = QueryRouter()

        self.structured = StructuredRetriever()

        self.bm25 = BM25Retriever()

        self.semantic = RAGRetriever()

        try:

            self.reranker = PlayerReranker()

            self.player_metadata = self.load_metadata()

        except Exception:

            self.semantic.close()

            raise

        print("Hybrid retrieval engine ready.")

    def load_metadata(self):

        metadata = {}

        offset = None

        while True:

            points, next_offset = self.semantic.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:

                payload = point.payload or {}

                player_id = normalize_player_id(
                    payload["player_id"]
                )

                if player_id in metadata:

                    raise ValueError(
                        f"Duplicate indexed player ID: {player_id}"
                    )

                metadata[player_id] = {

                    **payload,

                    "player_id": player_id,

                    "source_id": f"P{point.id}"
                }

            if next_offset is None:

                break

            offset = next_offset

        return metadata

    def enrich_results(self, candidates):

        enriched = []

        for candidate in candidates:

            player_id = normalize_player_id(
                candidate["player_id"]
            )

            if player_id not in self.player_metadata:

                raise ValueError(
                    f"Missing indexed profile: {player_id}"
                )

            record = candidate.copy()

            record.update(
                self.player_metadata[player_id]
            )

            record["player_id"] = player_id

            enriched.append(record)

        return enriched

    def search(
        self,
        query,
        top_k=5,
        candidate_k=20
    ):

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be positive"
            )

        if candidate_k < top_k:

            raise ValueError(
                "candidate_k must be at least top_k"
            )

        # Step 1: Understand query
        plan = self.router.route(query)

        route = plan["route"]

        # Step 2: Retrieve eligible statistical records
        structured_results = self.structured.search(

            position=plan["position"],

            team=plan["team"],

            min_stats=plan["min_stats"],

            sort_by=plan["sort_by"],

            top_k=None
        )

        # Step 3: Handle exact structured queries
        if route == "structured":

            results = self.enrich_results(
                structured_results[:top_k]
            )

            return {

                "query": query,

                "plan": plan,

                "results": results
            }

        # Step 4: Build allowed player IDs
        allowed_ids = {

            normalize_player_id(
                record["player_id"]
            )

            for record in structured_results
        }

        if not allowed_ids:

            return {

                "query": query,

                "plan": plan,

                "results": []
            }

        # Store statistics for later enrichment
        stats_lookup = {

            normalize_player_id(
                record["player_id"]
            ): record

            for record in structured_results
        }

        # Step 5: Retrieve search candidates
        # Search the complete small dataset before filtering
        pool_size = max(
            candidate_k,
            len(self.player_metadata),
            len(self.bm25.df)
        )

        bm25_results = self.bm25.search(

            query,

            top_k=pool_size
        )

        semantic_results = self.semantic.retrieve(

            query,

            top_k=pool_size,

            score_threshold=None
        )

        # Step 6: Enforce mandatory constraints
        bm25_results = [

            record

            for record in bm25_results

            if normalize_player_id(
                record["player_id"]
            ) in allowed_ids
        ][:candidate_k]

        semantic_results = [

            record

            for record in semantic_results

            if normalize_player_id(
                record["player_id"]
            ) in allowed_ids
        ][:candidate_k]

        # Step 7: Combine rankings
        fused_results = reciprocal_rank_fusion(

            ranked_lists={

                "bm25": bm25_results,

                "semantic": semantic_results
            },

            k=60,

            top_k=candidate_k,

            allowed_ids=allowed_ids
        )

        # Step 8: Attach verified player statistics
        candidates = []

        for record in fused_results:

            player_id = normalize_player_id(
                record["player_id"]
            )

            combined = stats_lookup[player_id].copy()

            combined.update(record)

            candidates.append(combined)

        candidates = self.enrich_results(
            candidates
        )

        # Step 9: Cross-encoder reranking
        if candidates:

            results = self.reranker.rerank(

                query=query,

                candidates=candidates,

                top_k=len(candidates)
            )

        else:

            results = []

        # Step 10: Preserve explicit numerical sorting
        if plan["sort_by"] is not None:

            statistic = plan["sort_by"]

            results.sort(

                key=lambda record: (

                    -record[statistic],

                    -record.get("rerank_score", 0),

                    record["player_id"]
                )
            )

        return {

            "query": query,

            "plan": plan,

            "results": results[:top_k]
        }

    def close(self):

        self.semantic.close()
