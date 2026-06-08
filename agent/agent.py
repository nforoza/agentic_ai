import json
import logging
from agent.config import Config
from agent.ollama_client import OllamaClient
from agent.mcp_client import MCPClient, MCPError, MCPToolExecutionError

logger = logging.getLogger(__name__)

# The system prompt tells the LLM two things:
#   1. The output format it must follow (JSON with "action" field)
#   2. Which tools are available and how to call them
# The {tools} placeholder is filled at runtime from the live MCP catalogue
# so the prompt always reflects what the server actually exposes.
SYSTEM_PROMPT = """You are a helpful AI agent. You have access to tools.
To use a tool, respond with JSON exactly like this:
{{"action": "tool_call", "tool": "<name>", "args": {{<key>: <value>}}}}
When you have a final answer, respond with:
{{"action": "final_answer", "answer": "<your answer>"}}
{tools}"""


class Agent:
    def __init__(self, config: Config):
        self.llm = OllamaClient(config)
        self.mcp = MCPClient(config)

        # Run the MCP handshake and fetch the tool catalogue once at startup.
        # This populates mcp._tools so:
        #   - tool_prompt_snippet() can list them in the system prompt
        #   - call_tool() can validate names before touching the network
        self.mcp.discover_tools()

        # Build the system prompt now that we know the real tool catalogue.
        # Example of what {tools} expands to:
        #   Available tools:
        #     - get_weather(city: string) — Get the current weather for a city
        #     - calculate(expression: string) — Evaluate a safe arithmetic expression
        self.system_prompt = SYSTEM_PROMPT.format(tools=self.mcp.tool_prompt_snippet())

        self.history: list[dict] = []

    def run(self, user_input: str) -> str:
        self.history.append({"role": "user", "content": user_input})

        for step in range(1, 11):      # max reasoning steps before giving up
            logger.debug("── Step %d ──────────────────────────────", step)

            response = self.llm.chat(self.system_prompt, self.history)
            self.history.append({"role": "assistant", "content": response})

            # Log the raw LLM output so you can see exactly what it decided at each step.
            # In a ReAct loop this will alternate between tool_call and final_answer JSON.
            logger.debug("LLM response: %s", response)

            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                # LLM replied with plain text instead of JSON — treat as final answer
                logger.debug("Response is not JSON — returning as plain-text answer")
                return response

            if parsed.get("action") == "final_answer":
                logger.debug("Action: final_answer — exiting loop")
                return parsed["answer"]

            if parsed.get("action") == "tool_call":
                # ── Example trace for "What's the weather in Paris?" ──────────
                #
                # LLM response (step 1):
                #   {"action": "tool_call", "tool": "get_weather", "args": {"city": "Paris"}}
                #
                # 1. _validate_tool_name("get_weather") — passes (in catalogue)
                # 2. POST /mcp  {"jsonrpc":"2.0","id":1,"method":"tools/call",
                #                "params":{"name":"get_weather","arguments":{"city":"Paris"}}}
                # 3. Server response:
                #    {"jsonrpc":"2.0","id":1,"result":
                #      {"content":[{"type":"text","text":"Weather in Paris is sunny"}],
                #       "isError":false}}
                # 4. observation → "Tool result: Weather in Paris is sunny"
                #    appended as {"role": "user", ...} so the LLM sees it next step
                #
                # LLM response (step 2):
                #   {"action": "final_answer", "answer": "It is currently sunny in Paris."}
                # ─────────────────────────────────────────────────────────────

                tool_name = parsed["tool"]
                tool_args = parsed.get("args", {})
                logger.debug("Action: tool_call — tool=%s args=%s", tool_name, tool_args)

                try:
                    result = self.mcp.call_tool(tool_name, tool_args)
                    observation = f"Tool result: {result}"
                    logger.debug("Tool result: %s", result)

                except MCPToolExecutionError as e:
                    # Tool ran but returned isError=true (e.g. unknown city).
                    # Inject the error as an observation so the LLM can recover
                    # (retry with different args, apologise to the user, etc.)
                    observation = f"Tool error: {e}"

                except MCPError as e:
                    # Server was unreachable or returned a protocol-level error.
                    # Inject it so the LLM can tell the user something went wrong
                    # rather than silently crashing the loop.
                    observation = f"Tool unavailable: {e}"

                # Feed the observation back as a "user" message — this is the
                # ReAct pattern: Reason (LLM) → Act (tool call) → Observe (this)
                self.history.append({"role": "user", "content": observation})

        return "Max steps reached. Last response: " + response