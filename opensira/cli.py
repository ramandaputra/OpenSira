"""OpenSira CLI: init, status, models, rag, chat, and serve."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from opensira import __version__
from opensira.agents.react import ReActAgent
from opensira.agents.router import QueryRouter
from opensira.config import (
    ProviderName,
    config_path,
    detect_hardware,
    load_config,
    save_config,
)
from opensira.engines.base import Message
from opensira.engines.factory import HybridEngineRouter, create_engine
from opensira.intelligence.registry import ModelRegistry
from opensira.memory.rag import PersonalRAGStore, fetch_gemini_embedding
from opensira.memory.store import LocalStore
from opensira.server.app import create_app
from opensira.tools import build_default_tool_registry

app = typer.Typer(
    name="opensira",
    help="OpenSira: Personal AI with Gemini AI (general) + Personal RAG (meal/medication reminders & notes).",
    no_args_is_help=True,
)
rag_app = typer.Typer(help="Manage local Personal RAG entries (jadwal makan, obat, catatan pribadi).")
app.add_typer(rag_app, name="rag")

console = Console()


@app.command()
def init(
    workspace: Optional[str] = typer.Option(
        None, "--workspace", "-w", help="Workspace directory for file/terminal tools."
    ),
    local_only: bool = typer.Option(
        False, "--local-only", help="Use Ollama as primary engine instead of Gemini AI."
    ),
) -> None:
    """Detect local hardware and write ~/.opensira/config.toml."""
    hw = detect_hardware()
    cfg = load_config()
    if local_only:
        cfg.engine.provider = "ollama"
        cfg.engine.model = hw.recommended_local_model
        cfg.engine.fallback_provider = None
        cfg.engine.fallback_model = None
    else:
        cfg.engine.provider = "gemini"
        cfg.engine.model = "gemini-3.5-flash-lite"
        cfg.engine.fallback_provider = "ollama"
        cfg.engine.fallback_model = hw.recommended_local_model

    if workspace:
        cfg.agent.workspace_dir = str(Path(workspace).expanduser().resolve())

    saved = save_config(cfg)

    table = Table(title="OpenSira Setup Summary", show_header=False)
    table.add_row("Primary Engine", f"{cfg.engine.provider} / {cfg.engine.model}")
    if cfg.engine.fallback_provider:
        table.add_row("Fallback Engine", f"{cfg.engine.fallback_provider} / {cfg.engine.fallback_model}")
    table.add_row("CPU / RAM", f"{hw.cpu_cores} cores / {hw.ram_gb} GB RAM")
    table.add_row("GPU", hw.gpu_name or "None detected (CPU mode)")
    table.add_row("Config Saved", str(saved))
    console.print(table)


@app.command()
def status() -> None:
    """Check engine health, Personal RAG count, hardware profile, and active tools."""
    cfg = load_config()
    hw = detect_hardware()
    db_file = Path(cfg.data_dir) / "opensira.db"
    rag_store = PersonalRAGStore(db_file)
    router = HybridEngineRouter.from_config(cfg)
    ok, detail = asyncio.run(router.health_check())
    tools = build_default_tool_registry(
        cfg.agent, rag_store=rag_store, gemini_api_key=cfg.api_key_for("gemini")
    )

    table = Table(title=f"OpenSira v{__version__} Status", show_header=False)
    table.add_row("Config Path", str(config_path(Path(cfg.data_dir))))
    table.add_row("Primary Engine", f"{cfg.engine.provider} / {cfg.engine.model}")
    if cfg.engine.fallback_provider:
        table.add_row(
            "Fallback Engine",
            f"{cfg.engine.fallback_provider} / {cfg.engine.fallback_model}",
        )
    table.add_row("Engine Health", f"{'OK' if ok else 'OFFLINE'} | {detail}")
    table.add_row("Personal RAG Items", str(rag_store.count()))
    table.add_row("Workspace", cfg.agent.workspace_dir)
    table.add_row("Enabled Tools", ", ".join(t["name"] for t in tools.list_tools()))
    table.add_row("Hardware", f"{hw.cpu_cores} cores, {hw.ram_gb} GB RAM" + (f", {hw.gpu_name}" if hw.gpu_name else ""))
    console.print(table)


@app.command()
def models() -> None:
    """List built-in local/cloud models and discovered Ollama models."""
    cfg = load_config()
    registry = ModelRegistry()
    ollama = create_engine("ollama", cfg)
    installed = set(asyncio.run(ollama.list_available_models()))

    table = Table(title="OpenSira Model Registry")
    table.add_column("Provider")
    table.add_column("Model ID")
    table.add_column("Locality")
    table.add_column("Context")
    table.add_column("Status")

    for m in registry.list_models():
        if m.provider == "ollama":
            st = "installed" if m.id in installed else "not pulled"
        elif m.locality == "cloud":
            st = "key set" if cfg.api_key_for(m.provider) else "needs API key"
        else:
            st = "local server"
        table.add_row(m.provider, m.id, m.locality, f"{m.context_length:,}", st)

    console.print(table)


@rag_app.command("list")
def rag_list(category: Optional[str] = typer.Option(None, "--category", "-c")) -> None:
    """List saved Personal RAG records."""
    cfg = load_config()
    rag = PersonalRAGStore(Path(cfg.data_dir) / "opensira.db")
    items = rag.list_items(category=category)
    if not items:
        console.print("Belum ada catatan Personal RAG. Gunakan `opensira rag add` atau `opensira rag seed`.")
        return
    table = Table(title="Personal RAG Knowledge Base")
    table.add_column("ID")
    table.add_column("Category")
    table.add_column("Title")
    table.add_column("Schedule")
    table.add_column("Content")
    for it in items:
        table.add_row(it["id"], it["category"], it["title"], it["schedule_time"] or "-", it["content"])
    console.print(table)


@rag_app.command("add")
def rag_add(
    title: str = typer.Option(..., "--title", "-t", help="Judul catatan/pengingat."),
    category: str = typer.Option("catatan", "--category", "-c", help="jadwal_makan, obat, jadwal, catatan"),
    content: str = typer.Option(..., "--content", "-d", help="Detail jadwal/pengingat."),
    schedule_time: str = typer.Option("", "--time", help="Jam/jadwal, mis. '07:30'."),
) -> None:
    """Add a personal reminder/schedule to Personal RAG."""
    cfg = load_config()
    rag = PersonalRAGStore(Path(cfg.data_dir) / "opensira.db")
    emb = asyncio.run(
        fetch_gemini_embedding(f"{title} {category} {schedule_time} {content}", cfg.api_key_for("gemini"))
    )
    item = rag.add_item(
        title=title,
        category=category,
        content=content,
        schedule_time=schedule_time,
        embedding=emb,
    )
    console.print(f"Tersimpan: [{item['category']}] {item['title']} (id={item['id']})")


@rag_app.command("seed")
def rag_seed() -> None:
    """Insert sample Indonesian meal & medication schedules into Personal RAG."""
    cfg = load_config()
    rag = PersonalRAGStore(Path(cfg.data_dir) / "opensira.db")
    created = rag.seed_examples()
    console.print(f"Berhasil menambahkan {len(created)} contoh catatan Personal RAG.")


@app.command()
def chat(
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="Override provider."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model."),
) -> None:
    """Start an interactive chat session with Gemini AI (general) + Personal RAG (personal reminders)."""
    cfg = load_config()
    eff_provider: ProviderName = (provider or cfg.engine.provider)  # type: ignore[assignment]
    eff_model = model or cfg.engine.model

    db_file = Path(cfg.data_dir) / "opensira.db"
    store = LocalStore(db_file)
    rag_store = PersonalRAGStore(db_file)
    session = store.create_session(title="CLI Chat", provider=eff_provider, model=eff_model)
    router = HybridEngineRouter.from_config(cfg, eff_provider, eff_model)
    q_router = QueryRouter(rag_store, gemini_api_key=cfg.api_key_for("gemini"))
    tools = build_default_tool_registry(
        cfg.agent, rag_store=rag_store, gemini_api_key=cfg.api_key_for("gemini")
    )

    console.print(
        Panel(
            f"OpenSira CLI  |  Engine: {eff_provider}/{eff_model}  |  RAG items: {rag_store.count()}\n"
            "Pertanyaan umum dijawab Gemini AI; pertanyaan pribadi (jadwal makan/obat) otomatis pakai Personal RAG.\n"
            "Ketik 'exit' atau 'quit' untuk keluar.",
            title="OpenSira",
        )
    )

    history: list[Message] = []

    async def _run_turn(prompt: str) -> None:
        route = await q_router.route(prompt, cfg.agent.system_prompt)
        route_label = "RAG + Gemini" if route.source == "rag" else "Gemini AI (Umum)"
        console.print(f"[magenta]Route -> {route_label}:[/magenta] {route.reason}")

        agent = ReActAgent(
            engine=router,
            tools=tools,
            model=eff_model,
            system_prompt=route.augmented_system_prompt,
            max_steps=cfg.agent.max_steps,
            temperature=cfg.engine.temperature,
            max_tokens=cfg.engine.max_tokens,
        )
        store.add_message(session["id"], "user", prompt)
        async for ev in agent.run_stream(prompt, history=history):
            if ev.type == "thought":
                console.print(f"[dim]Step {ev.step} thought: {ev.data['content']}[/dim]")
            elif ev.type == "tool_call":
                console.print(
                    f"[cyan]Step {ev.step} tool -> {ev.data['name']}({ev.data['arguments']})[/cyan]"
                )
            elif ev.type == "tool_result":
                status_tag = "[green]ok[/green]" if ev.data["ok"] else "[red]err[/red]"
                preview = (ev.data["output"] or ev.data.get("error") or "")[:240]
                console.print(f"  [{status_tag}] {preview}")
            elif ev.type == "final_answer":
                d = ev.data
                console.print(
                    Panel(
                        d["answer"],
                        title=f"OpenSira [{route_label}] ({d['provider']}/{d['model']}, {d['total_latency_ms']}ms)",
                    )
                )
                history.append(Message(role="user", content=prompt))
                history.append(Message(role="assistant", content=d["answer"]))
                store.add_message(session["id"], "assistant", d["answer"])
                store.record_trace(
                    session_id=session["id"],
                    provider=d["provider"],
                    model=d["model"],
                    steps=d["steps"],
                    tool_calls_count=d["tool_calls_count"],
                    prompt_tokens=d["prompt_tokens"],
                    completion_tokens=d["completion_tokens"],
                    total_latency_ms=d["total_latency_ms"],
                    status=d["status"],
                )
            elif ev.type == "error":
                console.print(f"[bold red]Error:[/bold red] {ev.data['error']}")

    while True:
        try:
            user_input = console.input("\n[bold]You>[/bold] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            console.print("Bye.")
            break
        asyncio.run(_run_turn(user_input))


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8765, "--port", help="Bind port."),
) -> None:
    """Launch the OpenSira FastAPI backend and Web Dashboard."""
    cfg = load_config()
    console.print(f"Starting OpenSira server at http://{host}:{port}")
    uvicorn.run(create_app(config=cfg), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
