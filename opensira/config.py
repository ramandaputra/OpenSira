"""Configuration management and local hardware auto-detection for OpenSira."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Literal

import psutil
import tomli_w
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

ProviderName = Literal["ollama", "llamacpp", "openai", "gemini", "openrouter"]


class HardwareProfile(BaseModel):
    os_name: str
    cpu_cores: int
    ram_gb: float
    gpu_name: str | None = None
    vram_gb: float | None = None
    recommended_local_model: str


class EngineConfig(BaseModel):
    provider: ProviderName = "gemini"
    model: str = "gemini-3.5-flash-lite"
    fallback_provider: ProviderName | None = "ollama"
    fallback_model: str | None = "llama3.2:3b"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_seconds: float = 120.0

    # Endpoints
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    llamacpp_base_url: str = Field(
        default_factory=lambda: os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1")
    )
    openai_base_url: str = Field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"


class AgentConfig(BaseModel):
    max_steps: int = 8
    workspace_dir: str = Field(default_factory=lambda: str(Path.cwd()))
    allow_terminal: bool = True
    allow_file_write: bool = True
    allow_web_search: bool = True
    system_prompt: str = (
        "You are OpenSira, a local-first personal AI assistant. "
        "Think clearly, use tools when needed to inspect files, run commands, or search the web, "
        "and provide concise, accurate answers grounded in real tool observations."
    )


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class OpenSiraConfig(BaseModel):
    engine: EngineConfig = Field(default_factory=EngineConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    data_dir: str = Field(default_factory=lambda: str(default_data_dir()))

    def api_key_for(self, provider: str) -> str | None:
        env_map = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        env_var = env_map.get(provider)
        if not env_var:
            return None
        val = os.getenv(env_var, "").strip()
        return val or None


def default_data_dir() -> Path:
    env_dir = os.getenv("OPENSIRA_HOME")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".opensira"


def config_path(data_dir: Path | None = None) -> Path:
    base = data_dir or default_data_dir()
    return base / "config.toml"


def detect_hardware() -> HardwareProfile:
    """Inspect local CPU, RAM, and NVIDIA GPU (if present) to suggest a local model."""
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    cpu_cores = os.cpu_count() or 1
    gpu_name: str | None = None
    vram_gb: float | None = None

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    vram_gb = round(float(parts[1]) / 1024.0, 1)
        except Exception:
            pass

    effective_mem = vram_gb if vram_gb is not None else ram_gb * 0.5
    if effective_mem >= 16:
        rec = "qwen2.5:14b"
    elif effective_mem >= 8:
        rec = "qwen2.5:7b"
    elif effective_mem >= 4:
        rec = "llama3.2:3b"
    else:
        rec = "qwen2.5:1.5b"

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        recommended_local_model=rec,
    )


def load_config(path: Path | None = None) -> OpenSiraConfig:
    """Load config from TOML file if present, overlaid with environment variables."""
    target = path or config_path()
    data: dict[str, Any] = {}
    if target.exists():
        with target.open("rb") as f:
            data = tomllib.load(f)

    cfg = OpenSiraConfig.model_validate(data)

    # Environment overrides
    if env_provider := os.getenv("OPENSIRA_PROVIDER"):
        if env_provider in ("ollama", "llamacpp", "openai", "gemini", "openrouter"):
            cfg.engine.provider = env_provider  # type: ignore[assignment]
    if env_model := os.getenv("OPENSIRA_MODEL"):
        cfg.engine.model = env_model
    if env_ollama := os.getenv("OLLAMA_BASE_URL"):
        cfg.engine.ollama_base_url = env_ollama
    if env_llama := os.getenv("LLAMACPP_BASE_URL"):
        cfg.engine.llamacpp_base_url = env_llama
    if env_openai := os.getenv("OPENAI_BASE_URL"):
        cfg.engine.openai_base_url = env_openai

    return cfg


def save_config(cfg: OpenSiraConfig, path: Path | None = None) -> Path:
    """Persist OpenSiraConfig to TOML."""
    target = path or config_path(Path(cfg.data_dir))
    target.parent.mkdir(parents=True, exist_ok=True)
    # Strip None values since TOML cannot serialize null
    raw = _strip_none(cfg.model_dump())
    with target.open("wb") as f:
        tomli_w.dump(raw, f)
    return target


def _strip_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj if v is not None]
    return obj
