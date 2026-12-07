import logging
from pydantic_settings import BaseSettings
from pathlib import Path

logger = logging.getLogger("prognosai.config")


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "https://prognos-ai-five.vercel.app",
]


class Settings(BaseSettings):
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    model_dir: str = "./saved_models"
    data_dir: str = "./data"
    env: str = "development"
    auto_train: bool = False
    allowed_origins: str = "http://localhost:3000"
    allowed_origin_regex: str | None = None

    model_config = {"env_file": str(BASE_DIR / ".env"), "extra": "ignore", "protected_namespaces": ("settings_",)}

    @property
    def groq_key_configured(self) -> bool:
        return bool(self.groq_api_key.strip())

    @property
    def allowed_origins_list(self) -> list[str]:
        configured = [origin.strip().rstrip("/") for origin in self.allowed_origins.split(",") if origin.strip()]
        merged: list[str] = []
        for origin in DEFAULT_ALLOWED_ORIGINS + configured:
            if origin not in merged:
                merged.append(origin)
        return merged


settings = Settings()

MODEL_DIR = (BASE_DIR / settings.model_dir).resolve()
DATA_DIR = (BASE_DIR / settings.data_dir).resolve()

MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

TASKS = ["readmission", "los_band", "specialty"]

TASK_LABELS = {
    "readmission": ["No Readmission", "30-Day Readmission"],
    "los_band": ["Short (<3d)", "Medium (3-7d)", "Long (>7d)"],
    "specialty": ["Cardiology", "Neurology", "Orthopedics", "Oncology", "General Medicine"],
}

GROQ_MODEL = settings.groq_model


def warn_if_groq_key_missing() -> None:
    if settings.env.lower() == "test":
        return
    if not settings.groq_key_configured:
        logger.warning(
            "GROQ_API_KEY is not set. Copy backend/.env.example to backend/.env and add your key. "
            "Baseline and hybrid predictions will still work; groq model_type requests will fail."
        )      