import re

from src.rag_retriever import RAGRetriever

from src.context_builder import build_context

from src.rag_prompt import (
    RAG_SYSTEM_PROMPT,
    build_rag_prompt
)

from src.llm_client import LLMClient


class RAGPipeline:

    def __init__(self):

        self.retriever = RAGRetriever()

        self.llm = LLMClient()

    def ask(self, query, top_k=3):

        query = query.strip()

        if not query:

            return {
                "answer": "Please enter a valid question.",
                "sources": [],
                "citation_status": "not_applicable"
            }

        # Step 1: Retrieve relevant profiles
        print("\nSearching football database...", flush=True)

        results = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )

        # Step 2: Handle missing evidence
        if not results:

            return {
                "answer": (
                    "No sufficiently relevant player "
                    "profiles were found."
                ),
                "sources": [],
                "citation_status": "not_applicable"
            }

        print(
            f"Retrieved {len(results)} profiles.",
            flush=True
        )

        # Step 3: Construct context
        context = build_context(results)

        # Step 4: Construct prompt
        prompt = build_rag_prompt(
            query,
            context
        )

        # Step 5: Generate answer
        print("Generating scouting report...", flush=True)

        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.2
        )

        # Step 6: Validate source identifiers
        valid_ids = {
            result["source_id"]
            for result in results
        }

        cited_ids = set(
            re.findall(r"\[(P\d+)\]", answer)
        )

        invalid_ids = cited_ids - valid_ids

        if invalid_ids:
            citation_status = "invalid_source_ids"

        elif not cited_ids:
            citation_status = "no_citations_detected"

        else:
            citation_status = "source_ids_valid"

        # Step 7: Return structured output
        return {
            "answer": answer,
            "sources": results,
            "citation_status": citation_status,
            "invalid_citations": sorted(invalid_ids)
        }

    def close(self):
        self.retriever.close()
