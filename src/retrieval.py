"""Recherche des cas les plus proches d'une question (embeddings et similarité cosinus)."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

Encodeur = Callable[[list[str]], np.ndarray]  # un vecteur normalisé par texte


@dataclass(frozen=True)
class Cas:
    instruction: str
    intent: str
    response: str
    score: float


class Retriever:
    def __init__(self, exemples: pd.DataFrame, encodeur: Encodeur):
        self.exemples = exemples.reset_index(drop=True)
        self.encodeur = encodeur
        self.index = encodeur(self.exemples["instruction"].tolist())

    def chercher(self, question: str, k: int = 3) -> list[Cas]:
        """Renvoie les k cas les plus proches, du plus proche au moins proche."""
        scores = self.index @ self.encodeur([question])[0]
        cas = []
        for i in np.argsort(-scores)[:k]:
            ligne = self.exemples.iloc[i]
            cas.append(Cas(ligne["instruction"], ligne["intent"], ligne["response"], float(scores[i])))
        return cas


def intent_majoritaire(cas: list[Cas]) -> str:
    """Vote entre les voisins, pondéré par leur similarité."""
    poids: dict[str, float] = defaultdict(float)
    for c in cas:
        poids[c.intent] += c.score
    return max(poids, key=poids.get)


def charger_retriever(chemin: Path, modele: str) -> Retriever:
    """Construit le retriever réel : données sur disque et modèle d'embeddings."""
    # Import lourd : fait seulement quand on en a besoin.
    from sentence_transformers import SentenceTransformer

    embeddings = SentenceTransformer(modele)
    return Retriever(
        pd.read_json(chemin, lines=True),
        lambda textes: embeddings.encode(textes, normalize_embeddings=True),
    )