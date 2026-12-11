"""Rédaction de la réponse par un LLM (API Groq, compatible avec celle d'OpenAI)."""

import httpx

from src.retrieval import Cas

URL = "https://api.groq.com/openai/v1/chat/completions"

PROMPT_SYSTEME = (
    "You are a customer support agent. Answer the customer's question in at most 3 short "
    "sentences. Use only the information in the reference answers. If they do not cover the "
    "question, say you will forward it to a human agent. Replace placeholders such as "
    "{{Order Number}} with natural wording."
)


class ErreurLLM(Exception):
    """Le LLM n'a pas pu fournir de réponse."""


def construire_messages(question: str, cas: list[Cas]) -> list[dict]:
    """Le « augmented » du RAG : on met les cas retrouvés dans le prompt."""
    references = "\n\n".join(f"Reference {i}:\n{c.response[:1500]}" for i, c in enumerate(cas, 1))
    return [
        {"role": "system", "content": PROMPT_SYSTEME},
        {"role": "user", "content": f"{references}\n\nCustomer question: {question}"},
    ]


def rediger(question: str, cas: list[Cas], cle_api: str, modele: str, client: httpx.Client | None = None) -> str:
    envoyer = client.post if client else httpx.post
    try:
        reponse = envoyer(
            URL,
            headers={"Authorization": f"Bearer {cle_api}"},
            json={
                "model": modele,
                "messages": construire_messages(question, cas),
                "temperature": 0.2,
                "max_completion_tokens": 600,
                "reasoning_effort": "low",
            },
            timeout=20,
        )
        reponse.raise_for_status()
        texte = reponse.json()["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as erreur:
        raise ErreurLLM(f"Groq a répondu {erreur.response.status_code} : {erreur.response.text[:300]}") from erreur
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as erreur:
        raise ErreurLLM(f"Appel au LLM impossible : {erreur!r}") from erreur
    if not texte:
        raise ErreurLLM("Le LLM a renvoyé une réponse vide")
    return texte.strip()