import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import api
from src.config import get_settings
from src.llm import ErreurLLM, rediger
from src.retrieval import Cas, Retriever, intent_majoritaire

MOTS = ["refund", "track", "cancel"]


def faux_encodeur(textes):
    """Un vecteur par texte, selon les mots-clés présents. Aucun modèle à télécharger."""
    vecteurs = np.array([[float(m in t.lower()) for m in MOTS] for t in textes])
    normes = np.linalg.norm(vecteurs, axis=1, keepdims=True)
    return vecteurs / np.where(normes == 0, 1, normes)


@pytest.fixture
def retriever():
    exemples = pd.DataFrame(
        {
            "instruction": ["refund please", "track my order", "cancel it"],
            "intent": ["get_refund", "track_order", "cancel_order"],
            "response": ["Refund steps.", "Tracking steps.", "Cancel steps."],
        }
    )
    return Retriever(exemples, faux_encodeur)


@pytest.fixture
def client_rag(monkeypatch, retriever):
    monkeypatch.setenv("SUPPORTLLM_LLM_BACKEND", "rag")
    get_settings.cache_clear()
    monkeypatch.setattr(api, "get_retriever", lambda: retriever)
    return TestClient(api.app)


def test_le_cas_le_plus_proche_sort_en_premier(retriever):
    cas = retriever.chercher("I want to track it", k=2)
    assert cas[0].intent == "track_order"
    assert cas[0].score > cas[1].score


def test_le_vote_peut_contredire_le_premier_voisin():
    cas = [Cas("a", "x", "", 0.8), Cas("b", "y", "", 0.75), Cas("c", "y", "", 0.7)]
    assert intent_majoritaire(cas) == "y"


def test_chat_rag(client_rag, monkeypatch):
    monkeypatch.setattr(api, "rediger", lambda *args: "Texte rédigé.")
    reponse = client_rag.post("/chat", json={"question": "refund"})
    assert reponse.json() == {"intent": "get_refund", "response": "Texte rédigé."}


def test_question_hors_sujet_est_escaladee_sans_appeler_le_llm(client_rag, monkeypatch):
    monkeypatch.setattr(api, "rediger", lambda *args: pytest.fail("le LLM ne doit pas être appelé"))
    reponse = client_rag.post("/chat", json={"question": "I love pizza"})
    assert reponse.json()["intent"] == "unknown"


def test_panne_du_llm_renvoie_503(client_rag, monkeypatch):
    def en_panne(*args):
        raise ErreurLLM("timeout")

    monkeypatch.setattr(api, "rediger", en_panne)
    assert client_rag.post("/chat", json={"question": "refund"}).status_code == 503


def faux_groq(status, corps):
    return httpx.Client(transport=httpx.MockTransport(lambda requete: httpx.Response(status, json=corps)))


def test_rediger_renvoie_le_texte():
    client = faux_groq(200, {"choices": [{"message": {"content": " Sure. "}}]})
    assert rediger("q", [Cas("a", "x", "r", 0.9)], "cle", "m", client) == "Sure."


def test_rediger_signale_une_cle_refusee():
    with pytest.raises(ErreurLLM, match="401"):
        rediger("q", [Cas("a", "x", "r", 0.9)], "cle", "m", faux_groq(401, {}))
