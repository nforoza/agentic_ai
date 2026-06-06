# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
make setup    # Create Python 3.13 virtual environment at ./agentic_ai and upgrade pip
make install  # Install dependencies from requirements.txt
make lint     # Run pylint on paws/ and pcli/ modules
make test     # Run pytest with coverage on paws/ and pcli/, plus notebook validation
make all      # install → lint → test
```

Activate the virtual environment before running Python directly:
```bash
source .venv/bin/activate
```

To run a single test:
```bash
pytest tests/path/to/test_file.py::test_function_name
```

## Architecture

This is a LangGraph-based agentic AI framework with three planned components:

- **`paws/`** — Core agent logic. Will house LangGraph workflows (stateful, graph-based agents) and LangChain-OpenAI integrations for LLM inference.
- **`pcli/`** — CLI interface exposing `paws` functionality to the command line.
- **`notebooks/`** — Jupyter notebooks for exploration; the test suite validates these via `nbval`.

**Key dependencies and their roles:**
- `langgraph` — Orchestrates multi-step agent workflows as directed graphs with persistent state.
- `langchain-openai` — Provides OpenAI LLM integration (GPT models) via LangChain.
- `langchain-mcp-adapters` — Bridges LangChain agents to MCP (Model Context Protocol) servers, making external tools/resources available to agents.
- `pylint` — Linting; both `paws` and `pcli` are linted together.

The pattern is: agents in `paws` define LangGraph graphs that call OpenAI models and invoke MCP-exposed tools; `pcli` wraps these graphs in a user-facing CLI.