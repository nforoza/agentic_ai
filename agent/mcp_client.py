"""
MCPClient — the agent's interface to the MCP tool server.

Responsibilities:
  - Discover available tools at startup (GET /tools/list).
  - Cache tool schemas and produce the system-prompt snippet that
    tells the LLM which tools it can call and how.
  - Execute individual tool calls (POST /tools/call) with auth,
    timeout, and retry logic matching OllamaClient.
  - Return results as plain strings the agent can inject into history.

Security notes:
  - The API key is pulled from Config (env var), never hardcoded.
  - It is sent in a header, not the URL or body, so it won't appear
    in server access logs or request history.
  - Tool names and arguments are validated by the server (Pydantic);
    the client adds a client-side name allowlist as a defence-in-depth
    measure so the LLM cannot hallucinate a call to a nonexistent tool
    without getting a clear local error.
  - We cap argument payload size to prevent the LLM from generating
    a request body large enough to cause issues on the server.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from agent.config import Config

logger = logging.getLogger(__name__)


# ── Custom exceptions ─────────────────────────────────────────────────────────

class MCPError(Exception):
    """Raised when the MCP server is unreachable or returns an unexpected error."""

class MCPToolNotFoundError(MCPError):
    """Raised when the agent requests a tool that doesn't exist on the server."""

class MCPToolExecutionError(MCPError):
    """Raised when the tool ran but returned a soft error in the response body."""


# ── Data classes ──────────────────────────────────────────────────────────────

class ToolSchema:
    """Holds the metadata for a single MCP tool."""

    def __init__(self, name: str, description: str, parameters: dict[str, str]) -> None:
        self.name = name
        self.description = description
        # parameters is {"arg_name": "type_hint_string"}, e.g. {"city": "string"}
        self.parameters = parameters

    def to_prompt_line(self) -> str:
        """
        Produce a compact one-line description for the system prompt.

        Example output:
          get_weather(city: string) — Returns current weather for a city
        """
        params = ", ".join(
            f"{k}: {v}" for k, v in self.parameters.items()
        )
        return f"{self.name}({params}) — {self.description}"

    def __repr__(self) -> str:
        return f"ToolSchema(name={self.name!r})"


# ── Client ────────────────────────────────────────────────────────────────────

class MCPClient:
    """
    HTTP client for the MCP tool server.

    Stateful in one way only: it caches the tool schemas discovered at
    startup. Everything else — HTTP sessions, retries, auth — is
    handled per-call.

    Usage:
        client = MCPClient(config)
        client.discover_tools()                        # once at startup
        snippet = client.tool_prompt_snippet()         # inject into system prompt
        result  = client.call_tool("get_weather",      # per agent step
                                   {"city": "Buenos Aires"})
    """

    _LIST_PATH = "/tools/list"
    _CALL_PATH = "/tools/call"
    _HEALTH_PATH = "/health"

    # Hard cap on the JSON-encoded size of arguments sent to the server.
    # Prevents the LLM from generating gigantic payloads.
    _MAX_ARGS_BYTES = 4_096

    def __init__(self, config: Config) -> None:
        self._base_url = config.mcp_base_url.rstrip("/")
        self._api_key = config.mcp_api_key   # from env var — never logged

        self._http = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
            headers={
                "Content-Type": "application/json",
                # Key goes in the header — not the URL, not the body.
                "X-API-Key": self._api_key,
            },
        )

        self._max_retries = 3
        self._retry_base_delay = 1.0

        # Populated by discover_tools(). Keys are tool names.
        self._tools: dict[str, ToolSchema] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def discover_tools(self) -> list[ToolSchema]:
        """
        Fetch the tool catalogue from GET /tools/list and cache it locally.

        Call this once at agent startup. The result is used to:
          1. Build the system-prompt snippet (so the LLM knows what to call).
          2. Validate tool names before firing a network request.

        Returns the list of discovered ToolSchema objects.
        Raises MCPError if the server is unreachable.
        """
        logger.info("MCPClient: discovering tools from %s", self._base_url)
        try:
            response = self._http.get(self._LIST_PATH)
            response.raise_for_status()
            raw_tools: list[dict[str, Any]] = response.json()
        except httpx.TransportError as exc:
            raise MCPError(
                f"Cannot reach MCP server at {self._base_url}. "
                "Is it running? (uvicorn mcp_server.server:app)"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise MCPError(
                f"MCP server returned {exc.response.status_code} on tool discovery"
            ) from exc

        self._tools = {}
        for item in raw_tools:
            try:
                schema = ToolSchema(
                    name=item["name"],
                    description=item.get("description", "No description"),
                    parameters=item.get("parameters", {}),
                )
                self._tools[schema.name] = schema
            except KeyError as exc:
                logger.warning("MCPClient: skipping malformed tool schema: %s", item)

        logger.info(
            "MCPClient: discovered %d tools: %s",
            len(self._tools),
            list(self._tools.keys()),
        )
        return list(self._tools.values())

    def tool_prompt_snippet(self) -> str:
        """
        Return a formatted string listing all tools for the system prompt.

        The agent injects this into SYSTEM_PROMPT so the LLM always knows
        the current tool catalogue. If discover_tools() hasn't been called
        yet, returns a safe fallback message rather than crashing.

        Example output:
            Available tools:
            - get_weather(city: string) — Returns current weather for a city
            - calculate(expression: string) — Evaluates a math expression safely
        """
        if not self._tools:
            return "No tools are currently available."

        lines = ["Available tools:"]
        for schema in self._tools.values():
            lines.append(f"  - {schema.to_prompt_line()}")
        return "\n".join(lines)

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        """
        Execute a single tool call against POST /tools/call.

        Args:
            tool_name:  Name of the tool to invoke. Must match a name
                        returned by discover_tools().
            arguments:  Key-value arguments the tool expects.

        Returns:
            The tool's result as a string, ready to be injected into
            the conversation history as a user-role observation message.

        Raises:
            MCPToolNotFoundError:   tool_name not in discovered catalogue.
            MCPToolExecutionError:  tool ran but returned a soft error.
            MCPError:               server unreachable after all retries.
        """
        # ── Client-side validation (defence in depth) ──────────────────────
        self._validate_tool_name(tool_name)
        self._validate_arguments(arguments)

        payload = {"tool_name": tool_name, "arguments": arguments}
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                logger.debug(
                    "MCPClient: calling tool=%s args=%s attempt=%d",
                    tool_name, arguments, attempt,
                )
                response = self._http.post(self._CALL_PATH, json=payload)
                response.raise_for_status()
                return self._parse_tool_response(response.json(), tool_name)

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning(
                    "MCPClient: timeout calling %s (attempt %d)", tool_name, attempt
                )

            except httpx.ConnectError as exc:
                last_exc = exc
                logger.warning(
                    "MCPClient: connection error on attempt %d", attempt
                )

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                body = exc.response.text

                if status == 401 or status == 403:
                    # Wrong API key — not retryable, fail immediately.
                    raise MCPError(
                        "MCP server rejected the API key. "
                        "Check MCP_API_KEY in your .env file."
                    ) from exc

                if status == 404:
                    # Tool not found on server — not retryable.
                    raise MCPToolNotFoundError(
                        f"Tool '{tool_name}' not found on MCP server. "
                        f"Run discover_tools() to refresh the catalogue."
                    ) from exc

                if status == 422:
                    # Validation error — arguments don't match the schema.
                    raise MCPError(
                        f"MCP server rejected arguments for '{tool_name}': {body}"
                    ) from exc

                # 5xx — retryable server error.
                last_exc = exc
                logger.warning(
                    "MCPClient: server error %d on attempt %d", status, attempt
                )

            # MCPToolNotFoundError / MCPError from _parse_tool_response
            # propagate immediately — no point retrying a soft error.
            except (MCPToolNotFoundError, MCPToolExecutionError, MCPError):
                raise

            if attempt < self._max_retries:
                delay = self._retry_base_delay * (2 ** (attempt - 1))
                logger.info("MCPClient: retrying in %.1fs", delay)
                time.sleep(delay)

        raise MCPError(
            f"MCP server unreachable after {self._max_retries} attempts "
            f"while calling tool '{tool_name}'"
        ) from last_exc

    def is_available(self) -> bool:
        """Liveness check — True if the MCP server responds on /health."""
        try:
            response = self._http.get(self._HEALTH_PATH)
            return response.status_code == 200
        except httpx.TransportError:
            return False

    @property
    def known_tools(self) -> list[str]:
        """Names of tools discovered so far."""
        return list(self._tools.keys())

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "MCPClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _validate_tool_name(self, tool_name: str) -> None:
        """
        Reject tool names that weren't in the discovered catalogue.

        This is the first line of defence against a hallucinated tool call:
        if the LLM invents a tool that doesn't exist, we catch it here
        with a clear error before touching the network.

        If the catalogue is empty (discover_tools() was never called),
        we skip validation and let the server decide — this allows the
        client to be used without a prior discovery step if needed.
        """
        if not self._tools:
            logger.warning(
                "MCPClient: tool catalogue is empty — skipping name validation. "
                "Call discover_tools() at startup."
            )
            return

        if tool_name not in self._tools:
            raise MCPToolNotFoundError(
                f"Unknown tool '{tool_name}'. "
                f"Known tools: {list(self._tools.keys())}"
            )

    def _validate_arguments(self, arguments: dict[str, Any]) -> None:
        """
        Sanity-check arguments before sending.

        Checks:
          - Must be a dict (not a list, string, or None).
          - JSON-encoded size must be under _MAX_ARGS_BYTES.

        The server performs deeper type validation with Pydantic.
        This is a lightweight client-side guard only.
        """
        if not isinstance(arguments, dict):
            raise MCPError(
                f"Tool arguments must be a dict, got {type(arguments).__name__}"
            )

        import json
        encoded = json.dumps(arguments)
        if len(encoded.encode()) > self._MAX_ARGS_BYTES:
            raise MCPError(
                f"Tool arguments exceed {self._MAX_ARGS_BYTES} bytes. "
                "The LLM may have generated an unexpectedly large payload."
            )

    def _parse_tool_response(
        self,
        data: dict[str, Any],
        tool_name: str,
    ) -> str:
        """
        Extract the result from a successful (200 OK) MCP response.

        The MCP server always returns 200 for known tools, even when
        the tool itself fails — the error is in the body:
          {"tool_name": "...", "result": null, "error": "message"}

        We surface soft errors as MCPToolExecutionError so the agent
        loop can decide what to do (retry with different args, inform
        the user, try another tool) rather than crashing.
        """
        error_msg = data.get("error")
        if error_msg:
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' returned an error: {error_msg}"
            )

        result = data.get("result")
        if result is None:
            raise MCPError(
                f"Tool '{tool_name}' returned null result with no error message. "
                f"Full response: {data}"
            )

        # Coerce to string — the agent expects a plain string observation.
        # Most tools return strings already; some may return numbers or dicts.
        return str(result)