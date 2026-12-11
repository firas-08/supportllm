import pytest

from src.config import get_settings


@pytest.fixture(autouse=True)
def configuration_de_test(monkeypatch):
    """Les tests ignorent le .env du poste : jamais de vraie clé ni de vrai appel."""
    monkeypatch.setenv("SUPPORTLLM_APP_ENV", "test")
    monkeypatch.setenv("SUPPORTLLM_LLM_BACKEND", "stub")
    monkeypatch.setenv("SUPPORTLLM_GROQ_API_KEY", "cle-de-test")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
