# Agentic AI

Local-first agentic AI project that runs with Ollama (local LLMs) and an MCP tool server.

## Architecture

![Agentic AI architecture](agentic_ai_architecture.svg)

## Project Structure

- **`agent/`**: agent runtime, configuration, and clients for Ollama and MCP.
- **`mcp_server/`**: FastAPI-based MCP tool server and tool schemas.
- **`tests/`**: unit tests for MCP server schemas, endpoints, and tools.
- **`main.py`**: application entrypoint (interactive mode and `--once` mode).
- **`start.sh`**: helper script that checks running processes and starts services.

## Prerequisites

- Python 3.13+
- Ollama installed locally

## Setup

```bash
cp .env.example .env
make setup
make install
```

## Configuration

`main.py` reads environment variables from `.env`.

Required:
- `MCP_API_KEY`

Optional (with defaults):
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_MODEL` (default: `llama3`)
- `MCP_BASE_URL` (default: `http://localhost:8000`)

Example `.env`:

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
MCP_BASE_URL=http://localhost:8000
MCP_API_KEY=your-dev-key
```

## Run

Start everything with the helper script:

```bash
zsh start.sh
```

Or run services manually:

```bash
ollama serve
uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000 --reload
python main.py
```

Single prompt mode:

```bash
python main.py --once "What is the weather in Buenos Aires?"
```

## Development Commands

```bash
make lint
make test
make all
```

## References

- https://modelcontextprotocol.io/
- https://mcpservers.org
- https://github.com/langchain-ai/langchain/tree/master
- https://www.reco.ai/learn/mcp-security
- https://blog.workday.com/en-us/building-enterprise-intelligence-a-guide-to-ai-agent-protocols-for-multi-agent-systems.html
- https://techcommunity.microsoft.com/blog/educatordeveloperblog/unleashing-the-power-of-model-context-protocol-mcp-a-game-changer-in-ai-integrat/4397564

