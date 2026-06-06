import json
from agent.config import Config
from agent.ollama_client import OllamaClient
from agent.mcp_client import MCPClient

SYSTEM_PROMPT = """You are a helpful AI agent. You have access to tools.
To use a tool, respond with JSON exactly like this:
{"action": "tool_call", "tool": "<name>", "args": {<key>: <value>}}
When you have a final answer, respond with:
{"action": "final_answer", "answer": "<your answer>"}
Available tools: get_weather(city), calculate(expression)"""

class Agent:
    def __init__(self, config: Config):
        self.llm = OllamaClient(config)
        self.mcp = MCPClient(config)
        self.history: list[dict] = []

    def run(self, user_input: str) -> str:
        self.history.append({"role": "user", "content": user_input})

        for _ in range(10):           # max reasoning steps
            response = self.llm.chat(SYSTEM_PROMPT, self.history)
            self.history.append({"role": "assistant", "content": response})

            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                return response       # plain text answer

            if parsed.get("action") == "final_answer":
                return parsed["answer"]

            if parsed.get("action") == "tool_call":
                result = self.mcp.call_tool(
                    parsed["tool"], parsed.get("args", {})
                )
                observation = f"Tool result: {result}"
                self.history.append({"role": "user", "content": observation})

        return "Max steps reached. Last response: " + response