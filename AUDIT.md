# Audit final — Projet 3 : Q-Learning tabulaire sur MountainCar-v0

Audit indépendant réalisé le 2026-12-26 à partir des fichiers réels et de commandes relancées. Ancienne version archivée : `_archive/pre_audit_final/AUDIT_ancien.md`.

## 1. Tableau d'audit

| ID | Contrôle | Statut | Preuve |
|----|----------|--------|--------|
| A1 | Environnement conforme au code Gymnasium | CORRIGÉ | Terminaison position ≥ 0,5 et vitesse ≥ goal_velocity ; max_episode_steps = 200, reward_threshold = −110 ; incohérence docstring / code des bornes initiales signalée |
| A2 | Algorithme Q-learning (éq. 1) | OK | `src/q_learning.py`, tests unitaires de mise à jour |
| A3 | Fidélité à l'article | CORRIGÉ | Numéros de page ajoutés, Tableaux II/III vérifiés, trois erreurs de l'article signalées |
| B1–B7 | Code modulaire, CLI, graines, sauvegardes | OK | `src/*.py`, `results/meta.json`, `results/qtables/` |
| B8 | Qualité du code | CORRIGÉ | `ruff check` (E, F, W, N) sans erreur ; BOM retiré de 16 fichiers |
| C1 | Chiffres issus de `results/` | OK | Vérification automatique : 0 nombre sans source dans le PPTX ; seul −164,0 hors résultats, attribué à l'article |
| C2–C4 | Figures et tableaux régénérés | OK | `results/figures/fig00–fig15`, `agent.gif` |
| D1–D2 | Rapport en français, 9 sections + annexes | OK | `report/Rapport_Projet3_QLearning_MountainCar.pdf` (22 pages) |
| D3 | Renvois aux figures et tableaux, références | CORRIGÉ | Toutes les figures et tous les tableaux cités ; 17 références citées |
| D4–D6 | Discussion, limites, reproductibilité | OK | Sections 7 à 9 du rapport |
| E1–E3 | PPTX sur le template, polices, navigation FR, animations, notes | CORRIGÉ | 19 diapositives ; nom du thème et propriétés du document corrigés |
| E4 | Rendu visuel du PPTX | PARTIEL | Rendu avec PowerPoint (`presentation/render_slides.ps1`) ; LibreOffice absent, donc NON VÉRIFIÉ avec LibreOffice |
| E5 | Notes de l'orateur | OK | Présentes sur les 19 diapositives |
| F1 | Tests | OK | `pytest -q tests` : 15 passed |
| F2 | Notebook | OK | 9 cellules de code exécutées dans l'ordre, 0 erreur |
| F3 | Reproduction depuis `submission/code` | OK | Venv neuf, `pip check` sans erreur, 15 tests réussis, `experiments.py --quick` en 207 s, `plots.py` → 51 fichiers |
| F4 | Absence des autres projets (ANN, Ensemble Learning, classification) | OK | Recherche `rg` sans résultat dans les livrables |

Remarque F3 : en mode `--quick` (peu d'épisodes), toutes les configurations restent à −200, ce qui est attendu ; les chiffres du rapport proviennent de l'exécution complète.

## 2. Conformité au cahier des charges

| Exigence | Statut | Preuve |
|----------|--------|--------|
| Code Python modulaire + notebook | Présent | `src/`, `notebooks/` |
| Résultats réels | Présent | `results/summary.csv`, `runs.csv`, `long/` |
| Rapport PDF en français | Présent | `report/` |
| Présentation sur le template | Présent | `presentation/` |
| VALIDATION_S13.md | Présent | racine |
| Dossier submission/ | Présent | `submission/` (77,1 Mo) |
| Rôles des membres | Partiel | Marqueurs `[À COMPLÉTER]` (voir TODO.md) |

## 3. Points restants pour l'équipe

1. Compléter les rôles (diapositive 2), puis régénérer la présentation. L'annexe « Répartition des tâches » a été retirée du rapport à la demande de l'équipe.
2. Confirmer le nom de l'encadrante.
3. Vérifier le rendu PPTX avec LibreOffice si l'évaluation l'exige.