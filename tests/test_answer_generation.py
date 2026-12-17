
from src.deterministic_answer import (
    DeterministicAnswerGenerator
)

from src.citation_validator import (
    CitationValidator
)


def test_deterministic_routing():

    generator = DeterministicAnswerGenerator()

    assert generator.can_handle({
        "route": "structured",
        "sort_by": "passes"
    })

    assert not generator.can_handle({
        "route": "filtered_hybrid",
        "min_stats": {"passes": 30}
    })


def test_statistical_ordering():

    generator = DeterministicAnswerGenerator()

    results = [
        {
            "player": "Player B",
            "team": "France",
            "passes": 50,
            "source_id": "P2"
        },
        {
            "player": "Player A",
            "team": "Argentina",
            "passes": 90,
            "source_id": "P1"
        }
    ]

    plan = {
        "route": "structured",
        "sort_by": "passes",
        "min_stats": {}
    }

    answer = generator.generate(results, plan)

    assert answer.index("Player A") < answer.index("Player B")

    assert "90 recorded passes" in answer

    assert "[P1]" in answer


def test_valid_citations():

    validator = CitationValidator()

    result = validator.validate(
        "Player A recorded 90 passes. [P1]",
        [{"source_id": "P1"}]
    )

    assert result["status"] == "valid"


def test_invalid_citations():

    validator = CitationValidator()

    result = validator.validate(
        "Player A recorded 90 passes. [P99]",
        [{"source_id": "P1"}]
    )

    assert result["status"] == "invalid"

    assert result["invalid_citations"] == ["P99"]


def test_missing_citations():

    validator = CitationValidator()

    result = validator.validate(
        "Player A recorded 90 passes.",
        [{"source_id": "P1"}]
    )

    assert result["status"] == "missing"


def test_empty_results():

    generator = DeterministicAnswerGenerator()

    answer = generator.generate(
        [],
        {
            "route": "structured",
            "sort_by": "passes"
        }
    )

    assert "No matching players" in answer
