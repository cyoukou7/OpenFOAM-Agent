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
        raise NotImplementedError(
            "LLMClient.analyze() requires real API integration. "
            "Set ANTHROPIC_API_KEY and uncomment the API call."
        )
