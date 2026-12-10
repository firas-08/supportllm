from fastapi.testclient import TestClient

from src.api import app
from src.config import get_settings

client = TestClient(app)


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"


def test_chat_valide():
    reponse = client.post("/chat", json={"question": "Où est ma commande ?"})
    assert reponse.status_code == 200
    assert set(reponse.json()) == {"intent", "response"}


def test_chat_sans_question_renvoie_422():
    assert client.post("/chat", json={}).status_code == 422


def test_chat_question_vide_renvoie_422():
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_chat_en_get_renvoie_405():
    assert client.get("/chat").status_code == 405


def test_backend_non_implemente_renvoie_501(monkeypatch):
    monkeypatch.setenv("SUPPORTLLM_LLM_BACKEND", "hf")
    get_settings.cache_clear()
    try:
        assert client.post("/chat", json={"question": "x"}).status_code == 501
    finally:
        get_settings.cache_clear()
