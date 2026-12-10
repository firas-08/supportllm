"""Configuration de l'application, lue depuis les variables d'environnement."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Chaque champ se surcharge avec une variable SUPPORTLLM_<NOM> (ex. SUPPORTLLM_APP_ENV)."""

    model_config = SettingsConfigDict(env_prefix="SUPPORTLLM_", env_file=".env", extra="ignore")

    app_env: str = "dev"
    log_level: str = "INFO"
    llm_backend: str = "stub"
    llm_id: str = "Qwen/Qwen2.5-3B-Instruct"


@lru_cache
def get_settings() -> Settings:
    return Settings()