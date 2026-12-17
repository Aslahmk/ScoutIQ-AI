
from time import perf_counter

from src.hybrid_retriever import HybridRetriever

from src.hybrid_context_builder import (
    build_hybrid_context
)

from src.hybrid_rag_prompt import (
    HYBRID_RAG_SYSTEM_PROMPT,
    build_hybrid_rag_prompt
)

from src.llm_client import LLMClient

from src.deterministic_answer import (
    DeterministicAnswerGenerator
)

from src.citation_validator import (
    CitationValidator
)


class HybridRAGPipeline:

    def __init__(
        self,
        retriever=None,
        llm=None
    ):

        print("Initializing Hybrid RAG pipeline...")

        self.retriever = (
            retriever
            if retriever is not None
            else HybridRetriever()
        )

        self.llm = (
            llm
            if llm is not None
            else LLMClient()
        )

        self.deterministic_generator = (
            DeterministicAnswerGenerator()
        )

        self.citation_validator = (
            CitationValidator()
        )

        print("Hybrid RAG pipeline ready.")

    def ask(
        self,
        query,
        top_k=3,
        candidate_k=20
    ):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if candidate_k < top_k:
            raise ValueError(
                "candidate_k must be at least top_k"
            )

        total_start = perf_counter()

        # 1. Retrieve relevant players

        retrieval_start = perf_counter()

        response = self.retriever.search(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        )

        results = response["results"]
        plan = response["plan"]

        # 2. Handle empty retrieval

        if not results:

            return {
                "query": query,
                "answer": (
                    "No matching players were found "
                    "in the available dataset."
                ),
                "plan": plan,
                "sources": [],
                "context": "",
                "status": "no_results",
                "generation_method": "none",
                "citation_status": "not_applicable",
                "citation_details": {},
                "generation_metrics": {},
                "latency": {
                    "retrieval": retrieval_latency,
                    "generation": 0.0,
                    "total": (
                        perf_counter() - total_start
                    )
                }
            }

        # 3. Build evidence context

        context = build_hybrid_context(
            results=results,
            plan=plan
        )

        generation_start = perf_counter()

        generation_metrics = {}

        # 4. Select answer generation method

        if self.deterministic_generator.can_handle(
            plan
        ):

            answer = self.deterministic_generator.generate(
                results=results,
                plan=plan
            )

            generation_method = "deterministic"

            status = "generated"

        else:

            generation_method = "llm"

            prompt = build_hybrid_rag_prompt(
                query=query,
                context=context
            )

            try:

                answer = self.llm.generate(
                    prompt=prompt,
                    system_prompt=HYBRID_RAG_SYSTEM_PROMPT,
                    temperature=0.1,
                    max_tokens=256
                )

                generation_metrics = dict(
                    getattr(
                        self.llm,
                        "last_generation_info",
                        {}
                    )
                )

                if not isinstance(answer, str):
                    raise RuntimeError(
                        "LLM returned an invalid response"
                    )

                if not answer.strip():
                    raise RuntimeError(
                        "LLM returned an empty response"
                    )

                status = "generated"

                if generation_metrics.get(
                    "done_reason"
                ) == "length":

                    status = "truncated"

            except RuntimeError as error:

                answer = (
                    "The relevant player evidence was "
                    "retrieved successfully, but the "
                    "language model could not generate "
                    "a scouting report. "
                    "Review the retrieved sources."
                )

                generation_metrics = {
                    "error": str(error)
                }

                status = "generation_failed"

        generation_latency = (
            perf_counter() - generation_start
        )

        answer = answer.strip()

        # 5. Validate source citations

        if status == "generation_failed":

            citation_details = {
                "status": "not_applicable",
                "valid_citations": [],
                "invalid_citations": []
            }

        else:

            citation_details = (
                self.citation_validator.validate(
                    answer=answer,
                    sources=results
                )
            )

        # 6. Return complete response

        return {
            "query": query,
            "answer": answer,
            "plan": plan,
            "sources": results,
            "context": context,
            "status": status,
            "generation_method": generation_method,
            "citation_status": (
                citation_details["status"]
            ),
            "citation_details": citation_details,
            "generation_metrics": generation_metrics,
            "latency": {
                "retrieval": retrieval_latency,
                "generation": generation_latency,
                "total": (
                    perf_counter() - total_start
                )
            }
        }

    def close(self):

        self.retriever.close()
