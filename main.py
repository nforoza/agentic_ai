"""
main.py — entrypoint for the Agentic AI project.

Responsibilities:
  1. Load environment variables from .env.
  2. Validate configuration (fail fast with clear messages).
  3. Confirm both Ollama and the MCP server are reachable.
  4. Discover available tools and build the agent.
  5. Run an interactive CLI loop until the user quits.
  6. Shut down cleanly on exit or Ctrl-C.

Run:
    python main.py
    python main.py --once "What is the weather in Buenos Aires?"
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import contextmanager
from typing import Generator

from dotenv import load_dotenv

# Load .env before any project imports so Config.from_env() sees the vars.
load_dotenv()

from agent.agent import Agent
from agent.config import Config
from agent.mcp_client import MCPError
from agent.ollama_client import OllamaError


# ── Logging setup ─────────────────────────────────────────────────────────────
# INFO for the console, DEBUG available via LOG_LEVEL=DEBUG in .env.
# We never log the API key — Config intentionally omits it from __repr__.

def _setup_logging() -> None:
    import os
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence httpx's verbose request logs unless we're in DEBUG.
    if level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ── CLI banner ────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════╗
║          Agentic AI — local LLM agent        ║
║   Model: {model:<36}║
║   MCP:   {mcp:<36}║
╚══════════════════════════════════════════════╝
"""

def _print_banner(config: Config, tool_names: list[str]) -> None:
    print(BANNER.format(
        model=config.ollama_model,
        mcp=config.mcp_base_url,
    ))
    if tool_names:
        print("  Available tools:", ", ".join(tool_names))
    else:
        print("  No tools discovered — check the MCP server.")
    print()


# ── Startup validation ────────────────────────────────────────────────────────

def _validate_ollama(agent: Agent, config: Config) -> None:
    """
    Confirm Ollama is running and the configured model is downloaded.
    Exits with a clear, actionable message if either check fails.
    """
    print("Checking Ollama...", end=" ", flush=True)
    if not agent.llm.is_available():
        print("FAILED")
        print(f"\n  ERROR: Cannot reach Ollama at {config.ollama_base_url}")
        print("  Fix:   ollama serve")
        sys.exit(1)

    available_models = agent.llm.list_models()
    if config.ollama_model not in available_models:
        print("FAILED")
        print(f"\n  ERROR: Model '{config.ollama_model}' is not downloaded.")
        if available_models:
            print(f"  Available models: {', '.join(available_models)}")
        print(f"  Fix:   ollama pull {config.ollama_model}")
        sys.exit(1)

    print("OK")


def _validate_mcp(agent: Agent, config: Config) -> None:
    """
    Confirm the MCP server is reachable and discover its tools.
    Exits with a clear, actionable message if it fails.
    """
    print("Checking MCP server...", end=" ", flush=True)
    if not agent.mcp.is_available():
        print("FAILED")
        print(f"\n  ERROR: Cannot reach MCP server at {config.mcp_base_url}")
        print("  Fix:   uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000")
        sys.exit(1)
    print("OK")

    print("Discovering tools...", end=" ", flush=True)
    try:
        tools = agent.mcp.discover_tools()
        print(f"{len(tools)} found")
    except MCPError as exc:
        print("FAILED")
        print(f"\n  ERROR: Tool discovery failed: {exc}")
        sys.exit(1)


# ── Context manager: managed agent lifetime ───────────────────────────────────

@contextmanager
def _build_agent(config: Config) -> Generator[Agent, None, None]:
    """
    Build the agent and guarantee HTTP clients are closed on exit,
    whether that exit is clean, an exception, or Ctrl-C.
    """
    agent = Agent(config)
    try:
        yield agent
    finally:
        agent.llm.close()
        agent.mcp.close()
        logger.debug("Agent shut down cleanly.")


# ── CLI loop ──────────────────────────────────────────────────────────────────

_QUIT_COMMANDS = {"quit", "exit", "q", "bye"}
_HELP_TEXT = (
    "  Commands:\n"
    "    quit / exit / q  — exit the agent\n"
    "    tools            — list available tools\n"
    "    history          — show conversation history\n"
    "    clear            — start a new conversation\n"
    "    help             — show this message\n"
)


def _run_interactive(agent: Agent) -> None:
    """
    Interactive REPL loop. Runs until the user quits or hits Ctrl-C / Ctrl-D.
    """
    print(_HELP_TEXT)

    while True:
        # ── Prompt ────────────────────────────────────────────────────────
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl-C or Ctrl-D — exit cleanly, no stack trace.
            print("\n\nGoodbye.")
            break

        if not user_input:
            continue

        # ── Built-in commands ──────────────────────────────────────────────
        if user_input.lower() in _QUIT_COMMANDS:
            print("Goodbye.")
            break

        if user_input.lower() == "help":
            print(_HELP_TEXT)
            continue

        if user_input.lower() == "tools":
            tools = agent.mcp.known_tools
            if tools:
                print("  Tools:", ", ".join(tools))
            else:
                print("  No tools discovered.")
            print()
            continue

        if user_input.lower() == "history":
            if not agent.history:
                print("  No history yet.")
            else:
                for i, msg in enumerate(agent.history, 1):
                    role = msg["role"].capitalize()
                    content = msg["content"]
                    # Truncate long messages in the history view.
                    if len(content) > 120:
                        content = content[:117] + "..."
                    print(f"  [{i}] {role}: {content}")
            print()
            continue

        if user_input.lower() == "clear":
            agent.history.clear()
            print("  Conversation cleared.\n")
            continue

        # ── Agent call ─────────────────────────────────────────────────────
        try:
            start = time.perf_counter()
            response = agent.run(user_input)
            elapsed = time.perf_counter() - start

            print(f"\nAgent: {response}")
            print(f"  ({elapsed:.1f}s)\n")

        except OllamaError as exc:
            print(f"\n  [Ollama error] {exc}")
            print("  Is Ollama still running? (ollama serve)\n")

        except MCPError as exc:
            print(f"\n  [MCP error] {exc}")
            print("  Is the MCP server still running?\n")

        except Exception as exc:
            # Catch-all: log the full traceback for debugging,
            # but keep the CLI alive so the user can try again.
            logger.exception("Unexpected error during agent.run()")
            print(f"\n  [Unexpected error] {exc}")
            print("  Check the logs for the full traceback.\n")


def _run_once(agent: Agent, prompt: str) -> None:
    """
    Non-interactive mode: run a single prompt and exit.
    Useful for scripting and quick testing.

        python main.py --once "What is 42 * 7?"
    """
    logger.info("Running in --once mode: %r", prompt)
    try:
        response = agent.run(prompt)
        print(response)
    except (OllamaError, MCPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


# ── Argument parser ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agentic AI — local LLM agent with MCP tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py\n"
            "  python main.py --once 'What is the weather in Buenos Aires?'\n"
            "  LOG_LEVEL=DEBUG python main.py\n"
        ),
    )
    parser.add_argument(
        "--once",
        metavar="PROMPT",
        help="Run a single prompt and exit (non-interactive mode)",
    )
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _setup_logging()
    args = _parse_args()

    # ── Phase 1: Load and validate config ──────────────────────────────────
    try:
        config = Config.from_env()
    except EnvironmentError as exc:
        print(f"\n  ERROR: {exc}")
        print("  Fix:   copy .env.example to .env and fill in the values.\n")
        sys.exit(1)

    # ── Phase 2: Build agent and validate services ─────────────────────────
    with _build_agent(config) as agent:
        _validate_ollama(agent, config)
        _validate_mcp(agent, config)

        _print_banner(config, agent.mcp.known_tools)

        # ── Phase 3: Run ───────────────────────────────────────────────────
        if args.once:
            _run_once(agent, args.once)
        else:
            _run_interactive(agent)


if __name__ == "__main__":
    main()