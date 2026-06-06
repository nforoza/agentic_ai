# Agentic AI

A local-first agentic AI system using Ollama (local LLMs) and a custom MCP tool server.

## Components

- **`agent/`** — Agent loop that queries Ollama and calls MCP tools via HTTP.
- **`mcp_server/`** — FastAPI server that exposes tools to the agent.

## Setup

```bash
cp .env.example .env   # fill in your values
make setup
make install
```

## Run

Start the MCP tool server:
```bash
uvicorn mcp_server.server:app --reload
```

Run the agent REPL:
```bash
python -m agent.agent
```
