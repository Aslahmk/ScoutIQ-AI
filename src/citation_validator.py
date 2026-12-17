
import re


class CitationValidator:

    PATTERN = re.compile(r"\[(P\d+)\]")

    def validate(self, answer, sources):

        if not isinstance(answer, str):
            raise ValueError("Answer must be a string")

        allowed_ids = {
            str(source["source_id"])
            for source in sources
            if source.get("source_id")
        }

        cited_ids = set(
            self.PATTERN.findall(answer)
        )

        invalid_ids = cited_ids - allowed_ids

        valid_ids = cited_ids & allowed_ids

        if invalid_ids:
            status = "invalid"

        elif not cited_ids:
            status = "missing"

        else:
            status = "valid"

        return {
            "status": status,
            "valid_citations": sorted(valid_ids),
            "invalid_citations": sorted(invalid_ids),
            "available_sources": sorted(allowed_ids),
            "citation_count": len(cited_ids)
        }
