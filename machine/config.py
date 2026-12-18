"""Settings: environment variables, a tiny .env loader, and folder paths."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = "paste-your-key-here"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"     # OpenAI's "fast, efficient general use" model; see /models
KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")


def _opt_float(value) -> float | None:
    try:
        return float(str(value).strip().lstrip("$")) if value not in (None, "") else None
    except ValueError:
        return None


def clean_api_key(raw: str | None) -> str:
    """Strip spaces and quotes; the 'paste-your-...' placeholders in .env.example count as no key."""
    key = (raw or "").strip().strip('"').strip("'").strip()
    return "" if key.lower().startswith("paste-your") else key


def _common_warnings(key: str, min_len: int) -> list[str]:
    warnings = []
    if any(c in key for c in " \t\"'"):
        warnings.append("the key contains a space or quote character; re-copy it")
    if len(key) < min_len:
        warnings.append("the key looks too short; was it cut off when pasting?")
    return warnings


def describe_key(key: str) -> tuple[str, list[str]]:
    """Masked one-line summary of an Anthropic key, plus warnings about common mistakes."""
    summary = f"{key[:7]}...{key[-4:]} ({len(key)} characters)"
    warnings: list[str] = []
    if key.startswith("sk-ant-oat"):
        warnings.append("this is a Claude login token, not an API key. Create an API key at "
                        "platform.claude.com/keys/api-keys")
    elif not key.startswith("sk-ant-"):
        warnings.append("API keys start with sk-ant- but this one does not")
    return summary, warnings + _common_warnings(key, 40)


def describe_openai_key(key: str) -> tuple[str, list[str]]:
    """Masked one-line summary of an OpenAI key, plus warnings about common mistakes."""
    summary = f"{key[:7]}...{key[-4:]} ({len(key)} characters)"
    warnings: list[str] = []
    if key.startswith("sk-ant-"):
        warnings.append("this is an Anthropic key; put it in ANTHROPIC_API_KEY, not OPENAI_API_KEY")
    elif not key.startswith("sk-"):
        warnings.append("OpenAI API keys start with sk- but this one does not")
    return summary, warnings + _common_warnings(key, 30)


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into the environment (no extra package needed).

    A real API key in .env wins over a stale one in the Windows environment.
    Every other setting only fills in what the environment has not already set.
    """
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key in KEY_VARS and clean_api_key(value):
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)


@dataclass
class Config:
    api_key: str                        # Anthropic key
    model: str                          # Anthropic model
    max_tokens: int
    data_dir: Path
    workspace_dir: Path
    history_turns: int
    stt_backend: str = "whisper"        # "whisper" (local, offline) or "google" (free web service)
    stt_model: str = "base.en"          # whisper size: tiny.en (fastest), base.en, small.en (best)
    mic_device: int | str | None = None
    base_url: str = DEFAULT_BASE_URL
    provider: str = "auto"              # auto, anthropic or openai
    openai_api_key: str = ""
    openai_model: str = DEFAULT_OPENAI_MODEL
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL
    openai_reasoning: str = ""          # "", none, low, medium or high (empty = the model's default)
    web_search: bool = True             # OpenAI web search; the model decides when a question needs it
    image_model: str = "gpt-image-2.6-flare"   # OpenAI image model (names change; see .env.example)
    image_quality: str = "auto"                # auto lets the model pick; low is cheapest; high costs most
    local_url: str = "http://localhost:11434/v1"   # Ollama; LM Studio is http://localhost:1234/v1
    local_model: str = "qwen3.5:4b"            # a small model that fits in 8 GB of RAM
    budget_usd: float | None = None            # warn when spending nears this (set to what you put on the key)
    price_in: float | None = None              # $ per million input tokens for a model without a known price
    price_out: float | None = None
    apps: str = ""                             # extra apps the AI may open: name=path;name2=path2
    database_url: str = ""                     # Neon (Postgres) connection string for the cloud memory backup
    cloud_url: str = ""                        # Upstash Redis REST url (memory backup + phone sync)
    cloud_token: str = ""
    wake_words: str = "hey_jarvis"             # comma list: hey_jarvis, hey_mycroft, hey_rhasspy, alexa
    wake_threshold: float = 0.5                # higher = fewer false wake-ups, lower = easier to trigger
    wake_model: str = ""                       # path to a custom wake word .onnx file (optional)
    max_searches: int = 3               # cap on searches per answer (each costs about 1 cent + tokens)

    @classmethod
    def load(cls) -> "Config":
        load_dotenv()
        env = os.environ.get
        data_dir = Path(env("MACHINE_DATA_DIR", ROOT / "data"))
        workspace = Path(env("MACHINE_WORKSPACE", ROOT / "workspace"))
        data_dir.mkdir(parents=True, exist_ok=True)
        workspace.mkdir(parents=True, exist_ok=True)
        mic = env("MACHINE_MIC", "").strip()
        return cls(
            stt_backend=env("MACHINE_STT", "whisper").strip().lower(),
            stt_model=env("MACHINE_STT_MODEL", "base.en").strip(),
            mic_device=int(mic) if mic.isdigit() else (mic or None),
            base_url=env("MACHINE_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
            provider=env("MACHINE_PROVIDER", "auto").strip().lower() or "auto",
            openai_api_key=clean_api_key(env("OPENAI_API_KEY")),
            openai_model=env("MACHINE_OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL,
            openai_base_url=(env("MACHINE_OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()
                             or DEFAULT_OPENAI_BASE_URL),
            openai_reasoning=env("MACHINE_OPENAI_REASONING", "").strip().lower(),
            web_search=env("MACHINE_WEB_SEARCH", "on").strip().lower() not in ("off", "0", "false", "no"),
            max_searches=int(env("MACHINE_MAX_SEARCHES", "3")),
            image_model=env("MACHINE_IMAGE_MODEL", "gpt-image-2.6-flare").strip(),
            image_quality=env("MACHINE_IMAGE_QUALITY", "auto").strip().lower() or "auto",
            local_url=env("MACHINE_LOCAL_URL", "http://localhost:11434/v1").strip(),
            local_model=env("MACHINE_LOCAL_MODEL", "qwen3.5:4b").strip(),
            budget_usd=_opt_float(env("MACHINE_BUDGET_USD")),
            price_in=_opt_float(env("MACHINE_PRICE_IN")),
            price_out=_opt_float(env("MACHINE_PRICE_OUT")),
            apps=env("MACHINE_APPS", "").strip(),
            database_url=(env("DATABASE_URL", "") or env("NEON_DATABASE_URL", "")).strip().strip('"').strip("'"),
            cloud_url=env("UPSTASH_REDIS_REST_URL", "").strip(),
            cloud_token=env("UPSTASH_REDIS_REST_TOKEN", "").strip(),
            wake_words=env("MACHINE_WAKE_WORDS", "hey_jarvis").strip().lower(),
            wake_threshold=float(env("MACHINE_WAKE_THRESHOLD", "0.5")),
            wake_model=env("MACHINE_WAKE_MODEL", "").strip().strip('"'),
            api_key=clean_api_key(env("ANTHROPIC_API_KEY")),
            model=env("MACHINE_MODEL", "claude-sonnet-5-5"),
            max_tokens=int(env("MACHINE_MAX_TOKENS", "2048")),
            data_dir=data_dir,
            workspace_dir=workspace,
            history_turns=int(env("MACHINE_HISTORY_TURNS", "12")),
        )
