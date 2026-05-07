"""LLM client wrappers used by every PreCoMem sub-agent.

Two providers are supported:

* ``openai`` — used for ``gpt-4o-mini``, ``gpt-4.1``, ``gpt-4.1-mini``.
* ``gemini`` — used for ``gemini-2.5-flash`` / ``gemini-2.5-pro``
  (DiMoBench verifier and one of the auxiliary judges).

The clients return raw strings; JSON parsing happens at the call site so
that the sub-agents can re-prompt on malformed output.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class LLMResponse:
    text: str
    raw: Optional[Dict[str, Any]] = None


class LLMClient:
    """Common interface."""

    def __init__(self, model: str, **kwargs: Any) -> None:
        self.model = model
        self.kwargs = kwargs

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        raise NotImplementedError

    # -- JSON helpers ------------------------------------------------
    @staticmethod
    def parse_json(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned).rstrip("`").rstrip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None


class OpenAIClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        request_timeout: float = 60.0,
        max_retries: int = 6,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ) -> None:
        super().__init__(model=model)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenAI SDK not installed. Run `pip install openai>=1.30.0`."
            ) from exc
        self._OpenAI = OpenAI
        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            timeout=request_timeout,
        )
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.max_retries = max_retries

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(min=1, max=30))
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else self.default_temperature
            ),
            "max_tokens": max_tokens or self.default_max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        completion = self.client.chat.completions.create(**kwargs)
        text = completion.choices[0].message.content or ""
        return LLMResponse(text=text, raw=completion.model_dump())


class GeminiClient(LLMClient):
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        request_timeout: float = 60.0,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
    ) -> None:
        super().__init__(model=model)
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "google-generativeai not installed. "
                "Run `pip install google-generativeai>=0.7.0`."
            ) from exc
        genai.configure(api_key=api_key or os.environ.get("GEMINI_API_KEY"))
        self._genai = genai
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.request_timeout = request_timeout

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(min=1, max=30))
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        model = self._genai.GenerativeModel(
            self.model,
            system_instruction=system,
            generation_config={
                "temperature": (
                    temperature if temperature is not None else self.default_temperature
                ),
                "max_output_tokens": max_tokens or self.default_max_tokens,
            },
        )
        response = model.generate_content(prompt, request_options={"timeout": self.request_timeout})
        text = getattr(response, "text", None) or ""
        return LLMResponse(text=text, raw=None)


def build_llm_client(
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    request_timeout: float = 60.0,
    max_retries: int = 6,
    default_temperature: float = 0.0,
    default_max_tokens: int = 1024,
) -> LLMClient:
    provider = provider.lower()
    if provider == "openai":
        return OpenAIClient(
            model=model,
            api_key=api_key,
            request_timeout=request_timeout,
            max_retries=max_retries,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )
    if provider in {"gemini", "google"}:
        return GeminiClient(
            model=model,
            api_key=api_key,
            request_timeout=request_timeout,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )
    raise ValueError(f"Unknown LLM provider: {provider}")
