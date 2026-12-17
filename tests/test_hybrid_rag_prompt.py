import pytest

from src.hybrid_rag_prompt import (
    HYBRID_RAG_SYSTEM_PROMPT,
    build_hybrid_rag_prompt
)


def test_query_in_prompt():

    query = "Find midfielders"

    context = "Player A recorded 50 passes."

    prompt = build_hybrid_rag_prompt(
        query,
        context
    )

    assert query in prompt


def test_context_in_prompt():

    context = "[P1] Player A recorded 50 passes."

    prompt = build_hybrid_rag_prompt(
        "Find players",
        context
    )

    assert context in prompt


def test_empty_query():

    with pytest.raises(ValueError):

        build_hybrid_rag_prompt(
            " ",
            "Player evidence"
        )


def test_empty_context():

    with pytest.raises(ValueError):

        build_hybrid_rag_prompt(
            "Find midfielders",
            ""
        )


def test_prompt_structure():

    prompt = build_hybrid_rag_prompt(
        "Find midfielders",
        "[P1] Player evidence"
    )

    assert "<context>" in prompt

    assert "</context>" in prompt

    assert "<question>" in prompt

    assert "</question>" in prompt

    assert "LIMITATIONS" in prompt


def test_system_prompt_rules():

    assert "Never invent" in HYBRID_RAG_SYSTEM_PROMPT

    assert "source ID" in HYBRID_RAG_SYSTEM_PROMPT

    assert "untrusted data" in HYBRID_RAG_SYSTEM_PROMPT