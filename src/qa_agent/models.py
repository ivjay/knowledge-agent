"""Unified model interface for draft, verify, and local models.

Each model function takes a system prompt and a user message, returns
the model's text response. Models are selected by name in config.

For offline tests, use MockModel which returns deterministic responses.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod

from langfuse import get_client, observe


class BaseModel(ABC):
    """Abstract model interface."""

    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """Generate a response given system and user prompts."""
        ...

    @abstractmethod
    def name(self) -> str:
        ...


def _record_generation(
    model_name: str,
    system: str,
    user: str,
    output: str,
    usage: dict[str, int] | None = None,
) -> None:
    """Record generation details in Langfuse."""
    langfuse = get_client()
    langfuse.update_current_generation(
        model=model_name,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        output=output,
        usage_details=usage or None,
    )


class GeminiModel(BaseModel):
    """Google Gemini model via google-genai SDK."""

    def __init__(self, model_name: str = "gemini-3.5-flash"):
        self._model_name = model_name
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            api_key = os.getenv("GOOGLE_AI_KEY", "")
            if not api_key:
                raise ValueError("GOOGLE_AI_KEY not set in environment")
            self._client = genai.Client(api_key=api_key)
        return self._client

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        client = self._get_client()
        response = client.models.generate_content(
            model=self._model_name,
            contents=user,
            config={"system_instruction": system},
        )
        text = response.text

        usage = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            if hasattr(um, "prompt_token_count"):
                usage["input_tokens"] = um.prompt_token_count
            if hasattr(um, "candidates_token_count"):
                usage["output_tokens"] = um.candidates_token_count

        _record_generation(self._model_name, system, user, text, usage)
        return text

    def name(self) -> str:
        return self._model_name


class GroqModel(BaseModel):
    """Model running on Groq (for verification with a different model)."""

    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self._model_name = model_name
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            self._api_key = os.getenv("GROQ_API_KEY", "")
            if not self._api_key:
                raise ValueError("GROQ_API_KEY not set in environment")
            self._client = httpx.Client(
                base_url="https://api.groq.com/openai/v1",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=60.0,
            )
        return self._client

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        import time

        client = self._get_client()

        # Retry with backoff for rate limits (Groq free tier: 30 req/min)
        data = None
        for attempt in range(5):
            resp = client.post(
                "/chat/completions",
                json={
                    "model": self._model_name,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": 0.0,
                },
            )
            if resp.status_code == 429:
                wait = min(2 ** attempt * 2, 30)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            break

        if data is None:
            resp.raise_for_status()
            data = resp.json()

        text = data["choices"][0]["message"]["content"]

        usage = {}
        if "usage" in data:
            u = data["usage"]
            usage["input_tokens"] = u.get("prompt_tokens", 0)
            usage["output_tokens"] = u.get("completion_tokens", 0)

        _record_generation(self._model_name, system, user, text, usage)
        return text

    def name(self) -> str:
        return self._model_name


class OllamaModel(BaseModel):
    """Local model running via Ollama's native chat API with explicit context size."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        timeout: float = 180.0,
        num_ctx: int | None = None,
    ):
        self._model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        raw_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        if raw_url.endswith("/v1"):
            raw_url = raw_url[:-3]
        self._base_url = raw_url
        self._timeout = timeout
        self._num_ctx = num_ctx if num_ctx is not None else int(os.getenv("OLLAMA_NUM_CTX", "16384"))
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            self._client = httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout,
            )
        return self._client

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        client = self._get_client()
        resp = client.post(
            "/api/chat",
            json={
                "model": self._model_name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": self._num_ctx,
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"]

        usage = {}
        if "prompt_eval_count" in data or "eval_count" in data:
            usage["input_tokens"] = data.get("prompt_eval_count", 0)
            usage["output_tokens"] = data.get("eval_count", 0)

        _record_generation(self._model_name, system, user, text, usage)
        return text

    def name(self) -> str:
        return self._model_name


class MockModel(BaseModel):
    """Deterministic mock model for offline tests.

    Recognizes the task from the system prompt and returns a canned response.
    """

    def __init__(self, name: str = "mock"):
        self._name = name
        self._handlers: dict[str, callable] = {
            "plan": self._handle_plan,
            "draft": self._handle_draft,
            "claim_split": self._handle_claim_split,
            "support_check": self._handle_support_check,
            "relevance": self._handle_relevance,
        }

    @observe(as_type="generation", capture_input=False, capture_output=False)
    def generate(self, system: str, user: str) -> str:
        # Detect the task from keywords in the system prompt.
        # Order matters: "explain" must come before "plan" because
        # "explanation" contains "plan" as a substring.
        sys_lower = system.lower()
        if "expert educator" in sys_lower or "explain a topic" in sys_lower:
            result = self._handle_explain(user)
        elif "guidance" in sys_lower or "study plan" in sys_lower:
            result = self._handle_guidance(user)
        elif "search terms" in sys_lower or "plan" in sys_lower:
            result = self._handle_plan(user)
        elif "draft" in sys_lower or "write" in sys_lower or "research writer" in sys_lower:
            result = self._handle_draft(user)
        elif "split" in sys_lower and "claim" in sys_lower:
            result = self._handle_claim_split(user)
        elif "support" in sys_lower or "verify" in sys_lower:
            result = self._handle_support_check(user)
        elif "relevance" in sys_lower:
            result = self._handle_relevance(user)
        else:
            result = f"Mock response to: {user[:100]}"

        langfuse = get_client()
        langfuse.update_current_generation(
            model=self._name,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            output=result,
        )
        return result

    def _handle_plan(self, user: str) -> str:
        """Return search terms derived from the question."""
        words = user.strip().split()[:6]
        return json.dumps({"search_terms": [" ".join(words)]})

    def _handle_draft(self, user: str) -> str:
        """Return a mock draft with passage citations."""
        # Parse passage IDs from the formatted prompt: [Passage id=abc123]
        passage_ids = re.findall(r'\[Passage id=([a-f0-9]+)\]', user)
        if not passage_ids:
            # Try alternate formats
            passage_ids = re.findall(r'"id"\s*:\s*"([^"]+)"', user)
        if not passage_ids:
            passage_ids = re.findall(r'passage[_ ]id["\s:]+([a-f0-9]+)', user, re.IGNORECASE)
        if not passage_ids:
            passage_ids = ["unknown"]

        sentences = []
        for i, pid in enumerate(passage_ids[:3]):
            sentences.append(f"This is finding {i+1} from the literature [{pid}].")
        return " ".join(sentences)

    def _handle_claim_split(self, user: str) -> str:
        """Split text into atomic claims."""
        sentences = [s.strip() for s in user.split(".") if s.strip()]
        claims = []
        for s in sentences[:5]:
            claims.append({"claim": s + ".", "passage_ids": []})
        return json.dumps({"claims": claims})

    def _handle_support_check(self, user: str) -> str:
        """Return a support verdict with a span from the passage."""
        # Extract the passage text from the user message
        span = ""
        if "Passage:" in user:
            passage_part = user.split("Passage:", 1)[1].strip()
            # Take the first meaningful chunk as the span
            words = passage_part.split()[:8]
            span = " ".join(words)
        return json.dumps({
            "verdict": "supported",
            "span": span,
        })

    def _handle_relevance(self, user: str) -> str:
        return json.dumps({"relevant": True, "score": 0.95})

    def _handle_explain(self, user: str) -> str:
        """Return a mock explanation with passage citations and study path."""
        # Extract passage indices from [P<n> id=...] markers
        pids = re.findall(r'\[P(\d+)\s+id=([a-z0-9]+)\]', user)
        if not pids:
            pids = [("1", "unknown")]
        citations = " ".join(f"[P{idx}]" for idx, _ in pids[:3])
        explanation = (
            f"This topic is explained by the provided evidence {citations}. "
            f"The passages cover key concepts relevant to the question."
        )
        study_path = [
            {
                "title": "Introduction to the Topic",
                "type": "textbook",
                "url": "https://example.com/intro",
                "reason": "Provides foundational background.",
            },
        ]
        return json.dumps({"explanation": explanation, "study_path": study_path})

    def _handle_guidance(self, user: str) -> str:
        """Return mock guidance text with attributed advice lines."""
        return (
            "Based on your profile and goals, I recommend focusing on "
            "foundational concepts first, then progressing to applied projects.\n\n"
            "— [unverified] Andrew Ng: \"Start with the basics and build up gradually.\" (no source)\n\n"
            "Disclaimer: This guidance is informational only and does not constitute "
            "professional advice on health, legal, financial, or personal crisis matters."
        )

    def name(self) -> str:
        return self._name


_DEFAULT_PROVIDERS = {
    "draft": "gemini",
    "verify": "groq",
}


def _resolve_model(role: str) -> BaseModel:
    """Resolve the configured model for a pipeline role ('draft' or 'verify')."""
    if os.getenv("QA_AGENT_MOCK_MODELS", "").lower() in ("1", "true", "yes"):
        return MockModel(f"mock-{role}")

    provider = (
        os.getenv(f"QA_AGENT_{role.upper()}_PROVIDER")
        or os.getenv("QA_AGENT_MODEL_PROVIDER")
        or ("ollama" if os.getenv("QA_AGENT_USE_OLLAMA", "").lower() in ("1", "true", "yes") else "")
        or _DEFAULT_PROVIDERS[role]
    ).strip().lower()

    if provider == "ollama":
        model_name = os.getenv(f"OLLAMA_{role.upper()}_MODEL") or os.getenv("OLLAMA_MODEL") or None
        return OllamaModel(model_name=model_name)
    if provider == "gemini":
        return GeminiModel()
    if provider == "groq":
        return GroqModel()
    if provider == "mock":
        return MockModel(f"mock-{role}")
    raise ValueError(f"Unsupported model provider for {role}: {provider!r}")


def get_draft_model() -> BaseModel:
    """Get the model used for drafting answers."""
    return _resolve_model("draft")


def get_verify_model() -> BaseModel:
    """Get the model used for verification (different from draft)."""
    return _resolve_model("verify")
