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

## 2. Conformité au cahier des charges du professeur (vérifiée le 2026-12-26)

| Exigence | Statut | Preuve (fichier et section) | Action |
|----------|--------|-----------------------------|--------|
| A1 Introduction (problème, contexte, motivation, objectifs) | Présent | Rapport §1.1–1.3 | — |
| A2 Revue de littérature (article + travaux connexes) | Présent | Rapport §2.1–2.4 | — |
| A3 Environnement (états, actions, récompense, fin) | Présent | Rapport §3 | — |
| A4 Méthodologie (Q-learning, discrétisation, ε-greedy, hyperparamètres) | Présent | Rapport §4.1–4.8 | Ajout du « pourquoi » explicite en §4.5 |
| A5 Implémentation (outils, architecture) | Présent | Rapport §5.1–5.4 | — |
| A6 Expériences (protocole, évaluation) | Présent | Rapport §6.1–6.2 | — |
| A7 Résultats et discussion critique | Présent | Rapport §7.1–7.9 | — |
| A8 Conclusion (résultats, limites, perspectives) | Présent | Rapport §8 | — |
| A9 Références | Présent | Rapport §9, REFERENCES.md | — |
| B Agent Q-learning tabulaire, code documenté, reproductible | Présent | `src/q_learning.py`, `src/train.py`, 15 tests, graines fixées | — |
| B Discrétisation (pourquoi, comment, bornes, N) | Présent | Rapport §4.5 et §7.4 (N ∈ {8, 12, 20, 40}) | Corrigé |
| B Analyse des performances | Présent | Rapport §7 | — |
| C Récompense cumulée par épisode et moyenne glissante | Présent | Figure 3, `results/curves.npz` | — |
| C Nombre d'épisodes | Présent | §6.1 (10 000 et 30 000 épisodes) | — |
| C Convergence avec critère explicite | Présent | §6.2 (moyenne glissante ≥ −110 sur 100 épisodes ; plateau à 95 %) | — |
| C Courbes d'apprentissage | Présent | Figures 3 à 5, `results/figures/` | — |
| C Interprétation critique et écarts avec l'article | Présent | §7.8, §7.9, diapositive 16 | — |
| D Présentation : problématique, article, environnement, méthode, implémentation, résultats, discussion/conclusion | Présent | Diapositives 4, 5, 6, 7, 8–9, 10–15, 16–17 | — |
| E1 Rapport PDF | Présent | `submission/Rapport_Projet3_QLearning_MountainCar.pdf` | — |
| E2 Code source (.py et .ipynb) | Présent | `submission/code/` | — |
| E3 Présentation .pptx | Présent | `submission/` (version complète et version Canva) | — |
| E4 Références (Gymnasium, article, documentation) | Présent | `submission/REFERENCES.md` | — |
| E5 README (installation, exécution) | Présent | `README.md`, `submission/README.md` | Durée du mode rapide corrigée |
| F VALIDATION_S13.md (6 thèmes + questions/réponses) | Présent | `VALIDATION_S13.md` §1–7 | — |
| Aucune mention d'un autre projet (ANN, Ensemble Learning, classification, matrice de confusion, ROC-AUC, Accuracy, F1-score) | Présent | Recherche dans le PDF, le PPTX (texte et notes), le notebook et les sources : 0 occurrence | — |
| Chiffres issus de `results/` uniquement | Présent | Vérification automatique C1 | — |

## 3. Points restants pour l'équipe

1. Confirmer le nom de l'encadrante (« Setti Ghada »).
2. Si l'évaluation l'exige, vérifier le rendu PPTX avec LibreOffice (vérifié avec PowerPoint uniquement).
3. Après import dans Canva, réappliquer les animations avec « Animer » (Canva ne conserve généralement pas les animations PowerPoint).