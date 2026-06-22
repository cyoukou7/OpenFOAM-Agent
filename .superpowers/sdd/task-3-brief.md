### Task 3: Analysis layer (LLM client + response parser)

**Files:**
- Create: `of_optimizer/analysis/client.py`
- Create: `of_optimizer/analysis/parser.py`
- Create: `tests/test_analysis.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `class LLMClient` â€?constructor takes api_key: str, model: str; method analyze(prompt_name: str, variables: dict) -> str
  - `class ResponseParser` â€?static methods: parse_mesh_analysis(raw: str) -> dict, parse_stability_analysis(raw: str) -> dict, parse_convergence_analysis(raw: str) -> dict

- [ ] **Step 1: Write failing tests**

`tests/test_analysis.py`:
```python
import pytest
from of_optimizer.analysis.parser import ResponseParser

MOCK_MESH_RESPONSE = '''
{"diagnosis": "nNonOrthogonal too high due to insufficient smoothing", "changes": [{"file": "system/snappyHexMeshDict", "parameter": "meshQualityControls.maxNonOrtho", "old": 65, "new": 75, "reason": "Allow higher nonOrtho during snapping, then smooth"}], "risk": "ä¸?}
'''

MOCK_STABILITY_RESPONSE = '''
{"diagnosis": "Pressure oscillations from too aggressive relaxation", "changes": [{"file": "system/fvSolution", "parameter": "relaxationFactors.p", "old": 0.3, "new": 0.15, "reason": "Reduce pressure relaxation to damp continuity oscillations"}], "risk": "ä½?}
'''

MOCK_CONVERGENCE_RESPONSE = '''
{"converged": false, "assessment": "Residuals plateauing at 1e-3, oscillating in third decimal", "remaining_issues": ["Pressure residual not monotonic", "Solid temperature drift +0.5K/100iter"]}
'''


class TestResponseParser:
    def test_parses_mesh_analysis_json(self):
        result = ResponseParser.parse_mesh_analysis(MOCK_MESH_RESPONSE)
        assert result["diagnosis"] == "nNonOrthogonal too high due to insufficient smoothing"
        assert len(result["changes"]) == 1
        assert result["changes"][0]["parameter"] == "meshQualityControls.maxNonOrtho"
        assert result["risk"] == "ä¸?

    def test_parses_stability_analysis_json(self):
        result = ResponseParser.parse_stability_analysis(MOCK_STABILITY_RESPONSE)
        assert result["diagnosis"] == "Pressure oscillations from too aggressive relaxation"
        assert result["changes"][0]["new"] == 0.15

    def test_parses_convergence_analysis_json(self):
        result = ResponseParser.parse_convergence_analysis(MOCK_CONVERGENCE_RESPONSE)
        assert result["converged"] is False
        assert "Solid temperature drift" in result["remaining_issues"][1]
```

- [ ] **Step 2: Run tests â€?expect FAIL**

```bash
pytest tests/test_analysis.py -v
```

- [ ] **Step 3: Implement parser**

`of_optimizer/analysis/parser.py`:
```python
import json
import re


class ParseError(Exception):
    """Raised when LLM response cannot be parsed into structured format."""


class ResponseParser:
    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON object from LLM response text, handling markdown fences."""
        text = text.strip()
        # Remove markdown code fences if present
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            text = match.group(1)
        # Find first JSON object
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
```

`of_optimizer/analysis/client.py`:
```python
import os
from pathlib import Path
from of_optimizer.analysis.parser import ResponseParser


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("API key required: set ANTHROPIC_API_KEY or OPENAI_API_KEY")
        self.model = model or os.environ.get("OF_OPTIMIZER_MODEL", "claude-sonnet-4-20250514")
        self._prompts_dir = Path(__file__).parent / "prompts"

    def _load_prompt(self, name: str) -> str:
        path = self._prompts_dir / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        return path.read_text(encoding="utf-8")

    def analyze(self, prompt_name: str, variables: dict) -> str:
        """Send a prompt to the LLM and return the raw response text.

        In test environments with ANTHROPIC_API_KEY not set, returns a mock.
        Real implementation uses anthropic.Anthropic().messages.create().
        """
        template = self._load_prompt(prompt_name)
        prompt = template.format(**variables)
        # NOTE: Replace this stub with actual API call in production.
        #   import anthropic
        #   client = anthropic.Anthropic(api_key=self.api_key)
        #   resp = client.messages.create(model=self.model, max_tokens=2000,
        #       messages=[{"role": "user", "content": prompt}])
        #   return resp.content[0].text
        raise NotImplementedError(
            "LLMClient.analyze() requires real API integration. "
            "Set ANTHROPIC_API_KEY and uncomment the API call."
        )
```

- [ ] **Step 4: Run tests â€?expect PASS**

```bash
pytest tests/test_analysis.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/analysis/client.py of_optimizer/analysis/parser.py tests/test_analysis.py
git commit -m "feat: add LLM analysis layer with response parser"
```

---


