################################################################################
# Terminal 1: Start Ollama LLM Server
################################################################################
# Ollama is a local LLM runtime that serves language models (like Llama, Mistral)
# We check if it's already running to avoid duplicate instances and port conflicts
# pgrep -x "ollama" searches for an exact process match named "ollama"
# > /dev/null redirects stdout to discard the process ID output (we only need exit status)
if pgrep -x "ollama" > /dev/null; then
  echo "ollama is already running"
else
  # ollama serve starts the Ollama server daemon that listens for LLM inference requests
  ollama serve
fi

################################################################################
# Terminal 2: Start MCP Server (Model Context Protocol)
################################################################################
# The MCP server exposes tools and resources to AI agents via a standardized protocol
# We check if port 8000 is already in use to prevent "Address already in use" errors
# lsof -i :8000 lists all processes listening on port 8000
# 2>&1 redirects stderr to stdout, ensuring both are sent to /dev/null
# uvicorn is an ASGI web server that runs async Python web applications
# --host 127.0.0.1 binds the server only to localhost (local connections only)
# --port 8000 runs the server on port 8000
# --reload enables auto-restart on file changes (useful for development)
if lsof -i :8000 > /dev/null 2>&1; then
  echo "MCP server is already running on port 8000"
else
  # & runs uvicorn in the background, allowing the script to continue without blocking
  uvicorn mcp_server.server:app --host 127.0.0.1 --port 8000 --reload &
fi

################################################################################
# Terminal 3: Start Main Agent Application
################################################################################
# main.py runs the core agentic AI application that:
# - Connects to the local Ollama server for LLM inference
# - Communicates with the MCP server on port 8000 to access tools and resources
# - Orchestrates multi-step agent workflows using LangGraph
# We check if main.py is already running to prevent duplicate agent instances
# pgrep -f "main.py" searches the full command line for any process running main.py
# > /dev/null redirects stdout to discard the process ID (we only need exit status)
if pgrep -f "main.py" > /dev/null; then
  echo "main.py is already running"
else
  python main.py
fi
