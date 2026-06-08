"""
MCPClient — the agent's interface to the MCP tool server.

Responsibilities:
  - Run the MCP initialization handshake at startup.
  - Discover available tools (tools/list) and cache their schemas.
  - Produce the system-prompt snippet that tells the LLM which tools it can call.
  - Execute individual tool calls (tools/call) with auth, timeout, and retry logic.
  - Return results as plain strings the agent can inject into history.

Protocol: MCP over HTTP uses JSON-RPC 2.0 — every message (request, response,
notification) follows the same envelope regardless of what it's doing.
Unlike REST, the URL path never changes; the "method" field in the body
determines what the server should do.

Security notes:
  - The API key is pulled from Config (env var), never hardcoded.
  - Sent in a header, not the URL or body, so it won't appear in server logs.
  - Tool names are validated against the discovered catalogue before any network
    request, so the LLM cannot hallucinate a call to a nonexistent tool.
  - Argument payload size is capped to prevent oversized LLM-generated bodies.
"""

from __future__ import annotations

import json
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
    """Raised when the tool ran but returned isError=true in the response body."""


# ── Data classes ──────────────────────────────────────────────────────────────

class ToolSchema:
    """Holds the metadata for a single MCP tool."""

    def __init__(self, name: str, description: str, parameters: dict[str, str]) -> None:
        self.name = name
        self.description = description
        # parameters is {arg_name: json_type_string}, e.g. {"city": "string"}
        self.parameters = parameters

    def to_prompt_line(self) -> str:
        """
        Produce a compact one-line description for the system prompt.

        Example output:
          get_weather(city: string) — Returns current weather for a city
        """
        params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        return f"{self.name}({params}) — {self.description}"

    def __repr__(self) -> str:
        return f"ToolSchema(name={self.name!r})"


# ── Client ────────────────────────────────────────────────────────────────────

class MCPClient:
    """
    HTTP client for the MCP tool server.

    All communication uses a single POST /mcp endpoint with JSON-RPC 2.0
    messages. The client is stateful in one way: it caches tool schemas
    discovered at startup.

    Usage:
        client = MCPClient(config)
        client.discover_tools()                        # once at startup (runs init handshake)
        snippet = client.tool_prompt_snippet()         # inject into system prompt
        result  = client.call_tool("get_weather",      # per agent step
                                   {"city": "Buenos Aires"})
    """

    # MCP uses a single endpoint for ALL methods. The "method" field in the
    # JSON-RPC body determines what happens — not the URL path.
    _MCP_PATH = "/mcp"
    _HEALTH_PATH = "/health"

    _MAX_ARGS_BYTES = 4_096
    _MAX_RETRIES = 3
    _RETRY_BASE_DELAY = 1.0
    _PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, config: Config) -> None:
        self._base_url = config.mcp_base_url.rstrip("/")
        self._api_key = config.mcp_api_key   # from env var — never logged

        # httpx.Client is a persistent HTTP connection pool. Default headers
        # apply to every request so the API key is sent automatically.
        self._http = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
            headers={
                "Content-Type": "application/json",
                "X-API-Key": self._api_key,
            },
        )

        # JSON-RPC requires each request to carry a unique ID so the client
        # can match the response to the right call. A simple counter works here
        # because we're making synchronous requests one at a time.
        self._rpc_id = 0

        # Populated by discover_tools(). Keys are tool names.
        self._tools: dict[str, ToolSchema] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def discover_tools(self) -> list[ToolSchema]:
        """
        Run the MCP handshake then fetch and cache the tool catalogue.

        Call this once at agent startup. The result is used to:
          1. Build the system-prompt snippet (so the LLM knows what to call).
          2. Validate tool names before firing a network request.

        Returns the list of discovered ToolSchema objects.
        Raises MCPError if the server is unreachable.
        """
        logger.info("MCPClient: initializing connection to %s", self._base_url)
        # Handshake must happen before any other MCP call
        self._initialize()

        logger.info("MCPClient: discovering tools")
        result = self._send_rpc("tools/list")

        # Server returns {"tools": [{name, description, inputSchema}, ...]}
        raw_tools: list[dict[str, Any]] = result.get("tools", [])

        self._tools = {}
        for item in raw_tools:
            # inputSchema is a JSON Schema object:
            #   {"type": "object", "properties": {"city": {"type": "string"}}, "required": [...]}
            # We flatten it to {param_name: type_string} for easy prompt formatting.
            input_schema = item.get("inputSchema", {})
            properties = input_schema.get("properties", {})
            parameters = {k: v.get("type", "string") for k, v in properties.items()}

            schema = ToolSchema(
                name=item["name"],
                description=item.get("description", "No description"),
                parameters=parameters,
            )
            self._tools[schema.name] = schema

        logger.info(
            "MCPClient: discovered %d tools: %s",
            len(self._tools),
            list(self._tools.keys()),
        )
        return list(self._tools.values())

    def tool_prompt_snippet(self) -> str:
        """
        Return a formatted string listing all tools for the system prompt.

        The agent injects this into the system prompt so the LLM always knows
        the current tool catalogue. Returns a safe fallback if discover_tools()
        hasn't been called yet.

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

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """
        Execute a single tool call via the MCP tools/call method.

        Args:
            tool_name:  Name of the tool to invoke.
            arguments:  Key-value arguments the tool expects.

        Returns:
            The tool's result as a string, ready to be injected into
            the conversation history as an observation message.

        Raises:
            MCPToolNotFoundError:   tool_name not in discovered catalogue.
            MCPToolExecutionError:  tool ran but returned isError=true.
            MCPError:               server unreachable after all retries.
        """
        self._validate_tool_name(tool_name)
        self._validate_arguments(arguments)

        last_exc: Exception | None = None

        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                logger.debug(
                    "MCPClient: calling tool=%s args=%s attempt=%d",
                    tool_name, arguments, attempt,
                )
                # MCP spec uses "name" (not "tool_name") in tools/call params
                result = self._send_rpc("tools/call", {
                    "name": tool_name,
                    "arguments": arguments,
                })
                return self._parse_tool_response(result, tool_name)

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning("MCPClient: timeout on attempt %d", attempt)

            except httpx.ConnectError as exc:
                last_exc = exc
                logger.warning("MCPClient: connection error on attempt %d", attempt)

            except httpx.HTTPStatusError as exc:
                # 401/403 — wrong API key; retrying won't help
                if exc.response.status_code in (401, 403):
                    raise MCPError("MCP server rejected the API key.") from exc
                # 5xx — server-side failure; worth retrying
                last_exc = exc
                logger.warning(
                    "MCPClient: server error %d on attempt %d",
                    exc.response.status_code, attempt,
                )

            # Soft errors (bad tool name, isError=true) are not retryable
            except (MCPToolNotFoundError, MCPToolExecutionError, MCPError):
                raise

            if attempt < self._MAX_RETRIES:
                # Exponential backoff: 1s → 2s → 4s between attempts
                delay = self._RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.info("MCPClient: retrying in %.1fs", delay)
                time.sleep(delay)

        raise MCPError(
            f"MCP server unreachable after {self._MAX_RETRIES} attempts "
            f"while calling tool '{tool_name}'"
        ) from last_exc

    def is_available(self) -> bool:
        """Liveness check — True if the MCP server responds on /health."""
        try:
            return self._http.get(self._HEALTH_PATH).status_code == 200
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

    def _next_id(self) -> int:
        """Increment and return the next JSON-RPC request ID."""
        self._rpc_id += 1
        return self._rpc_id

    def _send_rpc(self, method: str, params: dict[str, Any] | None = None) -> dict:
        """
        Send a JSON-RPC 2.0 request and return the result payload.

        JSON-RPC wraps every call in the same envelope:
          {
            "jsonrpc": "2.0",   # protocol version — always this literal string
            "id": 1,            # correlates this request to its response
            "method": "...",    # what to do (e.g. "tools/call", "tools/list")
            "params": {...}     # method-specific arguments (optional)
          }

        The server always returns HTTP 200. Errors are signalled in the body:
          {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "..."}}
        not as HTTP 4xx/5xx — so we must inspect the body, not just the status.
        """
        body: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
        }
        if params is not None:
            body["params"] = params

        response = self._http.post(self._MCP_PATH, json=body)
        response.raise_for_status()
        data = response.json()

        # A JSON-RPC error response carries an "error" key instead of "result"
        if "error" in data:
            error = data["error"]
            raise MCPError(
                f"JSON-RPC error from '{method}': [{error['code']}] {error['message']}"
            )

        return data.get("result", {})

    def _initialize(self) -> None:
        """
        MCP initialization handshake — must run before any other MCP method.

        The three-step sequence:
          1. Client → 'initialize' request  (declares client capabilities)
          2. Server → 'initialize' response (declares server capabilities)
          3. Client → 'initialized' notification (no response expected)

        This lets both sides agree on the protocol version and advertise
        optional features (sampling, resources, prompts, etc.). Here we
        advertise empty capabilities since we only use tools.
        """
        self._send_rpc("initialize", {
            "protocolVersion": self._PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "MCPClient", "version": "1.0.0"},
        })

        # A JSON-RPC *notification* has no "id" field — the server MUST NOT reply.
        # We bypass _send_rpc() to avoid adding an id to this message.
        self._http.post(self._MCP_PATH, json={
            "jsonrpc": "2.0",
            "method": "initialized",
        })

    def _validate_tool_name(self, tool_name: str) -> None:
        """
        Reject tool names that weren't in the discovered catalogue.

        First line of defence against a hallucinated tool call: if the LLM
        invents a tool name, we catch it here with a clear error before any
        network traffic is generated.

        Skips validation if the catalogue is empty (discover_tools() was
        never called) and lets the server decide instead.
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
        Lightweight client-side argument sanity check.

        The server validates types deeply via JSON Schema; this just guards
        against obviously wrong shapes and oversized payloads from the LLM.
        """
        if not isinstance(arguments, dict):
            raise MCPError(
                f"Tool arguments must be a dict, got {type(arguments).__name__}"
            )

        encoded = json.dumps(arguments)
        if len(encoded.encode()) > self._MAX_ARGS_BYTES:
            raise MCPError(
                f"Tool arguments exceed {self._MAX_ARGS_BYTES} bytes — "
                "the LLM may have generated an unexpectedly large payload."
            )

    def _parse_tool_response(self, result: dict[str, Any], tool_name: str) -> str:
        """
        Extract the text result from a tools/call response.

        MCP tool responses always have this shape:
          {
            "content": [{"type": "text", "text": "..."}],
            "isError": false
          }

        isError=true means the tool ran but failed (e.g. bad city name).
        We raise MCPToolExecutionError so the agent loop can decide how to
        handle it (retry, inform the user, try a different tool) rather than crash.

        content is a list to support multi-modal responses (text + images).
        For this example we only handle text blocks.
        """
        if result.get("isError"):
            content = result.get("content", [])
            text = content[0].get("text", "unknown error") if content else "unknown error"
            raise MCPToolExecutionError(
                f"Tool '{tool_name}' returned an error: {text}"
            )

        content = result.get("content", [])
        if not content:
            raise MCPError(
                f"Tool '{tool_name}' returned empty content. Full result: {result}"
            )

        # Collect text from all text-type blocks (usually just one).
        # Joining with newline handles the rare case of multiple text blocks.
        return "\n".join(
            block["text"] for block in content
            if block.get("type") == "text" and "text" in block
        )