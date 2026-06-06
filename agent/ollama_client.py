"""
OllamaClient — wraps the Ollama REST API for the AI agent.

Ollama exposes a local HTTP server on port 11434.
We use the /api/chat endpoint (multi-turn) rather than /api/generate
(single-shot) so the model receives the full conversation history
and can maintain context across reasoning steps.

Security notes:
  - Base URL and model name come from Config (env vars), never hardcoded.
  - We set explicit connect + read timeouts on every request so a
    slow or hung model cannot block the agent indefinitely.
  - We validate the response structure before returning to avoid
    passing None or garbage into the agent loop.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from agent.config import Config

logger = logging.getLogger(__name__)


# ── Custom exception ──────────────────────────────────────────────────────────

class OllamaError(Exception):
    """Raised when communication with Ollama fails after all retries."""


# ── Message type alias ────────────────────────────────────────────────────────

# A message is {"role": "user"|"assistant"|"system", "content": str}
Message = dict[str, str]


# ── Client ────────────────────────────────────────────────────────────────────

class OllamaClient:
    """
    Thin, stateless wrapper around the Ollama /api/chat endpoint.

    Responsibilities:
      - Build the correct JSON payload Ollama expects.
      - Handle timeouts, connection errors, and bad status codes.
      - Retry transient failures with exponential back-off.
      - Extract and validate the assistant text from the response.

    It does NOT maintain conversation history — that is the agent's job.
    The caller passes the full history on every call.
    """

    # Ollama's chat endpoint — everything goes here for multi-turn conversation.
    _CHAT_PATH = "/api/chat"
    # Health check endpoint — confirms Ollama is reachable before the first call.
    _HEALTH_PATH = "/api/tags"

    def __init__(self, config: Config) -> None:
        self._model = config.ollama_model
        self._base_url = config.ollama_base_url.rstrip("/")

        # httpx.Client is reused across calls for connection pooling.
        # Timeouts: 5 s to establish TCP connection, 120 s to receive the
        # full response (local LLMs can be slow on first token).
        self._http = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0),
            headers={"Content-Type": "application/json"},
        )

        self._max_retries = 3
        self._retry_base_delay = 1.0   # seconds; doubles each attempt

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(
        self,
        system_prompt: str,
        history: list[Message],
        temperature: float = 0.7,
    ) -> str:
        """
        Send the conversation to Ollama and return the assistant's reply.

        Args:
            system_prompt: The agent's instructions injected as the first
                           system message. Tells the LLM how to behave and
                           what tools are available.
            history:       Full conversation so far — list of
                           {"role": ..., "content": ...} dicts. The agent
                           appends each turn before calling this method.
            temperature:   Sampling temperature. Lower = more deterministic.
                           0.7 balances creativity and reliability for
                           tool-use reasoning.

        Returns:
            The assistant's raw reply as a string. The agent loop is
            responsible for parsing JSON actions out of it.

        Raises:
            OllamaError: After max retries, if Ollama is unreachable,
                         returns a bad status, or gives a malformed response.
        """
        messages = self._build_messages(system_prompt, history)
        payload = self._build_payload(messages, temperature)

        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                logger.debug(
                    "OllamaClient: attempt %d/%d, model=%s, messages=%d",
                    attempt, self._max_retries, self._model, len(messages),
                )
                response = self._http.post(self._CHAT_PATH, json=payload)
                response.raise_for_status()   # raises httpx.HTTPStatusError on 4xx/5xx
                return self._parse_response(response.json())

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning("OllamaClient: timeout on attempt %d", attempt)

            except httpx.ConnectError as exc:
                last_exc = exc
                logger.warning(
                    "OllamaClient: connection refused on attempt %d — "
                    "is Ollama running at %s?", attempt, self._base_url
                )

            except httpx.HTTPStatusError as exc:
                # 4xx errors (bad request, model not found) are not retryable.
                # 5xx errors (Ollama crashed) are retryable.
                if exc.response.status_code < 500:
                    raise OllamaError(
                        f"Ollama returned {exc.response.status_code}: "
                        f"{exc.response.text}"
                    ) from exc
                last_exc = exc
                logger.warning(
                    "OllamaClient: server error %d on attempt %d",
                    exc.response.status_code, attempt,
                )

            except (KeyError, ValueError) as exc:
                # Malformed response — not retryable.
                raise OllamaError(f"Unexpected Ollama response format: {exc}") from exc

            if attempt < self._max_retries:
                delay = self._retry_base_delay * (2 ** (attempt - 1))
                logger.info("OllamaClient: retrying in %.1fs", delay)
                time.sleep(delay)

        raise OllamaError(
            f"Ollama unreachable after {self._max_retries} attempts"
        ) from last_exc

    def is_available(self) -> bool:
        """
        Quick liveness check — returns True if Ollama responds to /api/tags.
        Call this at agent startup to give a clear error before the first
        chat call fails deep in a reasoning loop.
        """
        try:
            response = self._http.get(self._HEALTH_PATH)
            return response.status_code == 200
        except httpx.TransportError:
            return False

    def list_models(self) -> list[str]:
        """
        Return names of locally available Ollama models.
        Useful for startup validation — confirm the configured model exists
        before the agent tries to use it and gets a cryptic 404.
        """
        try:
            response = self._http.get(self._HEALTH_PATH)
            response.raise_for_status()
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
        except (httpx.TransportError, httpx.HTTPStatusError, KeyError) as exc:
            raise OllamaError(f"Could not list models: {exc}") from exc

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._http.close()

    # Context manager support: `with OllamaClient(config) as client:`
    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_messages(
        self,
        system_prompt: str,
        history: list[Message],
    ) -> list[Message]:
        """
        Prepend the system prompt to the history.

        Ollama's /api/chat expects messages in OpenAI-compatible format:
          [{"role": "system", "content": "..."},
           {"role": "user",   "content": "..."},
           {"role": "assistant", "content": "..."},
           ...]

        The system message must come first. The agent loop appends
        user and assistant turns to history; we just slot the system
        message in here so the caller never has to manage it.
        """
        system_message: Message = {"role": "system", "content": system_prompt}
        return [system_message] + list(history)

    def _build_payload(
        self,
        messages: list[Message],
        temperature: float,
    ) -> dict[str, Any]:
        """
        Build the JSON body for POST /api/chat.

        stream=False: receive the full response in one JSON object.
                      Streaming is more complex to parse and unnecessary
                      for our agent loop which waits for the full reply
                      before deciding the next action.
        """
        return {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                # Limit context window to avoid OOM on small machines.
                # Adjust upward if your model and hardware allow it.
                "num_ctx": 4096,
            },
        }

    def _parse_response(self, data: dict[str, Any]) -> str:
        """
        Extract the assistant's text from Ollama's response envelope.

        Ollama's /api/chat response shape (stream=False):
          {
            "model": "llama3",
            "message": {
              "role": "assistant",
              "content": "<the reply>"
            },
            "done": true,
            ...timing fields...
          }

        We validate that "message" and "content" exist and that content
        is a non-empty string before returning it. This prevents the
        agent loop from receiving None and failing silently.
        """
        try:
            content = data["message"]["content"]
        except KeyError as exc:
            raise OllamaError(
                f"Missing field in Ollama response: {exc}. Got: {data}"
            ) from exc

        if not isinstance(content, str):
            raise OllamaError(
                f"Expected string content, got {type(content).__name__}: {content!r}"
            )

        stripped = content.strip()
        if not stripped:
            raise OllamaError("Ollama returned an empty response")

        return stripped