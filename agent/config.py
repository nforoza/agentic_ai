import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    ollama_base_url: str
    ollama_model: str
    mcp_base_url: str
    mcp_api_key: str

    @classmethod
    def from_env(cls) -> "Config":
        missing = [k for k in ("MCP_API_KEY",) if not os.getenv(k)]
        if missing:
            raise EnvironmentError(f"Missing env vars: {missing}")
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3"),
            mcp_base_url=os.getenv("MCP_BASE_URL", "http://localhost:8000"),
            mcp_api_key=os.environ["MCP_API_KEY"],
        )