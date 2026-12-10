# SupportLLM

Assistant de support client qui répond au format JSON `{"intent": ..., "response": ...}`.
Le modèle de base (Qwen2.5-3B-Instruct) est fine-tuné en QLoRA sur le dataset public
[Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

## Résultats

Évalués sur 537 exemples (jeu d'évaluation dédoublonné), décodage déterministe, modèle en 4-bit, GPU T4.

| | Base (zero-shot) | Fine-tuné |
|---|---|---|
| F1 intent | 0,058 | **0,905** |
| ROUGE-L | 0,144 | **0,325** |
| Latence p50 | 2,5 s | 8,6 s |
| Latence p95 | 3,1 s | 19,8 s |
| JSON non exploitable | 17,7 % | 0 % |

Limites connues :
- Le prompt de la baseline ne liste pas les 27 intentions : l'écart de F1 est surestimé.
- La latence du fine-tuné dépasse l'objectif de 5 s (réponses longues). Piste : entraîner sur des réponses courtes.

## Structure

```
.github/workflows/   CI (GitHub Actions)
configs/             paramètres versionnés
deploy/              fichiers de déploiement
docs/                architecture, runbook
scripts/             scripts d'exploitation
src/                 code applicatif
tests/               tests automatisés
```

Modules de `src/` :
- `data_prep.py` : téléchargement, dédoublonnage sémantique et split train/eval
- `baseline.py` : évaluation zero-shot initiale (CPU)
- `train.py` : fine-tuning QLoRA (GPU)
- `evaluate.py` : évaluation base ou fine-tuné, avec reprise après interruption

## Démarrage

Prérequis : Python 3.11, [Poetry](https://python-poetry.org/), Git.

```bash
poetry install
poetry run python -m src.data_prep
```

L'entraînement et l'évaluation du modèle quantisé demandent un GPU (testé sur Google Colab, T4) :

```bash
python -m src.train
python -m src.evaluate --run-name base
python -m src.evaluate --run-name finetuned --adapter <chemin_de_l_adaptateur>
```

Les données (`data/`), les checkpoints (`models/`) et les résultats (`experiments/`) ne sont pas versionnés.

## Contribuer

- Une branche par ticket, nommée `type/description` (`feat/...`, `fix/...`, `chore/...`).
- Messages de commit au format [Conventional Commits](https://www.conventionalcommits.org/) : `type: description`.
- Pull request vers `master`, relue avant fusion.
