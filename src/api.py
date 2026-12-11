"""API HTTP de SupportLLM."""

import logging
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings
from src.llm import ErreurLLM, rediger
from src.retrieval import Retriever, charger_retriever, intent_majoritaire

logger = logging.getLogger(__name__)

MESSAGE_ESCALADE = "I'm not sure I understood your request, so I'm forwarding it to a human agent."


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    intent: str
    response: str


@lru_cache
def get_retriever() -> Retriever:
    settings = get_settings()
    return charger_retriever(settings.data_path, settings.embedding_model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # L'index est construit au démarrage, pas à la première question d'un client.
    if get_settings().llm_backend == "rag":
        get_retriever()
    yield


app = FastAPI(title="SupportLLM", lifespan=lifespan)


def repondre_stub(question: str) -> ChatResponse:
    """Faux modèle : permet de développer et de tester l'API sans GPU."""
    return ChatResponse(intent="other", response=f"(stub) Question reçue : {question}")


def repondre_rag(question: str) -> ChatResponse:
    settings = get_settings()
    cas = get_retriever().chercher(question)
    if cas[0].score < settings.score_min:  # garde-fou : question trop éloignée
        return ChatResponse(intent="unknown", response=MESSAGE_ESCALADE)
    if settings.groq_api_key is None:
        raise HTTPException(status_code=500, detail="Clé d'API non configurée")
    try:
        texte = rediger(question, cas, settings.groq_api_key.get_secret_value(), settings.groq_model)
    except ErreurLLM as erreur:
        logger.error("Échec du LLM : %s", erreur)
        raise HTTPException(status_code=503, detail="Service de rédaction indisponible") from erreur
    return ChatResponse(intent=intent_majoritaire(cas), response=texte)


BACKENDS = {"stub": repondre_stub, "rag": repondre_rag}


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "env": settings.app_env}


@app.post("/chat", response_model=ChatResponse)
def chat(requete: ChatRequest) -> ChatResponse:
    backend = BACKENDS.get(get_settings().llm_backend)
    if backend is None:
        raise HTTPException(status_code=501, detail="Backend non implémenté")
    return backend(requete.question)