import json
import re


class ParseError(Exception):
    """Raised when LLM response cannot be parsed into structured format."""


class ResponseParser:
    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON object from LLM response text, handling markdown fences."""
        text = text.strip()
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            text = match.group(1)
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ParseError(f"No JSON object found in response: {text[:200]}")
        return json.loads(text[start:end])

    @staticmethod
    def parse_mesh_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "diagnosis" not in data:
            raise ParseError("Missing required field 'diagnosis' in mesh analysis")
        return data

    @staticmethod
    def parse_stability_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "diagnosis" not in data:
            raise ParseError("Missing required field 'diagnosis' in stability analysis")
        return data

    @staticmethod
    def parse_convergence_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "converged" not in data:
            raise ParseError("Missing required field 'converged' in convergence analysis")
        return data
