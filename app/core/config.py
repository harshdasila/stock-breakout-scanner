from dataclasses import dataclass
from functools import lru_cache
from os import getenv
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _required(name: str) -> str:
    value = getenv(name)
    if value is None or value.strip() == "":
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _required_int(name: str) -> int:
    value = _required(name)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc


def _env_int(name: str, default: str) -> int:
    value = getenv(name, default)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    environment: str
    log_level: str
    log_directory: Path
    log_file: str
    log_max_bytes: int
    log_backup_count: int
    timeframe: str
    lookback_days: int
    yfinance_retries: int
    yfinance_timeout: int
    cache_directory: Path
    data_directory: Path
    universe_file: Path
    groq_api_key: str
    groq_model: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            app_name=getenv("APP_NAME", "Stock Scanner API"),
            app_version=getenv("APP_VERSION", "0.1.0"),
            environment=getenv("ENVIRONMENT", "development"),
            log_level=getenv("LOG_LEVEL", "INFO"),
            log_directory=Path(getenv("LOG_DIRECTORY", "logs")),
            log_file=getenv("LOG_FILE", "app.log"),
            log_max_bytes=_env_int("LOG_MAX_BYTES", "10485760"),
            log_backup_count=_env_int("LOG_BACKUP_COUNT", "5"),
            timeframe=_required("TIMEFRAME"),
            lookback_days=_required_int("LOOKBACK_DAYS"),
            yfinance_retries=_env_int("YFINANCE_RETRIES", "3"),
            yfinance_timeout=_env_int("YFINANCE_TIMEOUT", "30"),
            cache_directory=Path(_required("CACHE_DIRECTORY")),
            data_directory=Path(_required("DATA_DIRECTORY")),
            universe_file=Path(_required("UNIVERSE_FILE")),
            groq_api_key=getenv("GROQ_API_KEY", ""),
            groq_model=getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()


settings = get_settings()
