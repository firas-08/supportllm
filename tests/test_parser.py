import pytest

from src.baseline import parser_sortie_json


def test_json_propre():
    sortie = '{"intent": "cancel_order", "response": "Done."}'
    assert parser_sortie_json(sortie) == {"intent": "cancel_order", "response": "Done."}


def test_texte_parasite_autour_du_json():
    sortie = 'Voici la réponse : {"intent": "track_order", "response": "En route."} Bonne journée.'
    assert parser_sortie_json(sortie) == {"intent": "track_order", "response": "En route."}


def test_intent_normalise():
    sortie = '{"intent": " Cancel_Order ", "response": "  Done.  "}'
    assert parser_sortie_json(sortie) == {"intent": "cancel_order", "response": "Done."}


def test_accolades_dans_la_reponse():
    # Les réponses du dataset contiennent des placeholders comme {{Order Number}}
    sortie = '{"intent": "cancel_order", "response": "Order {{Order Number}} cancelled."}'
    assert parser_sortie_json(sortie)["response"] == "Order {{Order Number}} cancelled."


def test_champ_response_manquant():
    assert parser_sortie_json('{"intent": "track_order"}') == {"intent": "track_order", "response": ""}


@pytest.mark.parametrize(
    "sortie",
    [
        "Désolé, je ne sais pas.",  # aucun JSON
        '{"intent": "cancel_order", "resp',  # JSON tronqué : pas d'accolade fermante
        "{intent: cancel_order}",  # accolades présentes mais JSON invalide
    ],
)
def test_sortie_inexploitable_ne_plante_pas(sortie):
    resultat = parser_sortie_json(sortie)
    assert resultat["intent"] == ""
    assert resultat["response"] == sortie.strip()
