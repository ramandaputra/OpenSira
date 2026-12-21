# OpenSira

Local-first personal AI framework inspired by OpenJarvis, featuring hybrid inference (Ollama / llama.cpp + optional OpenAI, Gemini, OpenRouter fallback), a multi-step ReAct agent loop, built-in tools (File I/O, Terminal, Web Search), local SQLite session/trace persistence, FastAPI SSE server, and interactive CLI.

## Quick Start

```powershell
# 1. Install dependencies with uv
uv sync --extra dev

# 2. Auto-detect local hardware and initialize ~/.opensira/config.toml
uv run opensira init

# 3. Check engine health and enabled tools
uv run opensira status

# 4. Run interactive CLI chat
uv run opensira chat

# 5. Run FastAPI server & Web Dashboard
uv run opensira serve --port 8765
```

## Architecture

- `opensira/config.py`: Local hardware detection (CPU/RAM/GPU) and TOML configuration.
- `opensira/intelligence/registry.py`: Local and cloud model metadata registry.
- `opensira/engines/`: Unified `InferenceEngine` adapters for Ollama, OpenAI-compatible servers (llama.cpp, OpenAI, OpenRouter), Gemini, and `HybridEngineRouter`.
- `opensira/tools/`: Workspace-scoped File I/O, guarded Terminal execution, and keyless DuckDuckGo Web Search / URL fetching.
- `opensira/agents/react.py`: Multi-step ReAct reasoning loop with streaming events and latency/token tracing.
- `opensira/memory/store.py`: Local SQLite persistence for chat sessions, messages, and execution traces.
- `opensira/server/app.py`: FastAPI REST + SSE streaming server.
- `opensira/cli.py`: Typer + Rich command-line interface.
