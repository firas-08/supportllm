"""API HTTP de SupportLLM."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings

app = FastAPI(title="SupportLLM")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    intent: str
    response: str


def repondre_stub(question: str) -> ChatResponse:
    """Faux modèle : permet de développer et de tester l'API sans GPU."""
    return ChatResponse(intent="other", response=f"(stub) Question reçue : {question}")


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "env": settings.app_env}


@app.post("/chat", response_model=ChatResponse)
def chat(requete: ChatRequest) -> ChatResponse:
    if get_settings().llm_backend != "stub":
        raise HTTPException(status_code=501, detail="Backend non implémenté")
    return repondre_stub(requete.question)