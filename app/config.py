import os
from dataclasses import dataclass
from pathlib import Path

_PLACEHOLDERS = {"your_gemini_api_key_here", "your_google_places_key_here", ""}


def _load_env_file() -> None:
    """Load key=value pairs from project .env without overriding already-set env vars."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _clean_secret(name: str) -> str | None:
    val = (os.getenv(name) or "").strip()
    return None if val in _PLACEHOLDERS else val


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    ollama_url: str
    ollama_model: str
    gemini_api_key: str | None
    gemini_model: str
    google_places_key: str | None
    osrmroute_api_key: str | None
    osrmroute_base_url: str
    http_timeout_s: float

    @classmethod
    def from_env(cls) -> "Settings":
        _load_env_file()
        gemini_key = _clean_secret("GEMINI_API_KEY")
        provider = (os.getenv("LLM_PROVIDER") or ("gemini" if gemini_key and not os.getenv("OLLAMA_URL") else "ollama")).strip().lower()
        return cls(
            llm_provider=provider,
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "gemma3:4b"),
            gemini_api_key=gemini_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            google_places_key=_clean_secret("GOOGLE_PLACES_API_KEY"),
            osrmroute_api_key=_clean_secret("OSRMROUTE_API_KEY"),
            osrmroute_base_url=os.getenv("OSRMROUTE_BASE_URL", "https://osrmroute.com").rstrip("/"),
            http_timeout_s=float(os.getenv("HTTP_TIMEOUT_S", "120")),
        )
