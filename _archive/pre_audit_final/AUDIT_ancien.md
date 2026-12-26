# AUDIT — état initial du projet (26/12/2026)

## 1. Inventaire initial

| Élément | Fichier(s) | État constaté |
|---|---|---|
| Article de référence | `Modelling-a-Reinforcement-Learning-Agent-...-1.pdf` | Présent, lu intégralement |
| Cours RL | `Reinforcment-Learning-1.pdf` (53 p.) | Présent ; notations MDP (S, A, P, R, γ), Bellman, Q-learning/SARSA |
| Code | `src/env.py`, `src/agents.py`, `src/experiments.py`, `src/plots.py` | Fonctionnel mais non conforme (voir §3) |
| Notebook | `MountainCar_QLearning.ipynb` (5 Ko) | Minimal, à la racine, sorties partielles |
| Résultats | `results/*.csv`, `curves.npz`, 7 figures | Produits avec une **réplique** de l'environnement, pas Gymnasium |
| Rapport | `Rapport_Projet3_QLearning.pdf` | Chiffres basés sur les résultats de la réplique |
| Présentation | `Presentation_Projet3_QLearning.pptx` (13 diapos) | **N'utilise pas le template** (Calibri, pas de barre de navigation, pas d'animations) |
| Template PPTX | `Ethics-of-Artificial-Intelligence.pptx` | **Absent** du dossier et de la machine |
| Git | — | Pas de dépôt |
| Tests | — | Absents |

Tout l'existant a été conservé dans `_archive/`.

## 2. Extraction de l'article (Chavali et al., MysuruCon 2022)

- Problème : MountainCar-v0 (OpenAI Gym), état = (position, vitesse), 3 actions (0, 1, 2).
- Bornes : position [-1,2 ; 0,6], vitesse [-0,07 ; 0,07] ; seuil de récompense -110.
- Discrétisation tabulaire : N = 12 → 12 × 12 états × 3 actions.
- Position de départ indiquée « 0.521 » (incohérent avec Gym : uniforme dans [-0,6 ; -0,4]).
- Équation (1) : Bellman pour v_π(s) ; mise à jour Q-learning non écrite explicitement.
- α décroissant via un « decay factor » ; ε-greedy.
- 4 groupes d'expériences : α 0,008 → 0,05 ; γ 0,99 → 0,55 ; decay 100 → 10 ; ε 0,01 → 0,1.
- Tableau II : meilleur score -108 (α=0,008, decay=100, ε=0,01, γ=0,99, 8 h 46) ; -109 avec decay=10 (1 h 42) ; -164 (α=0,05) ; -166 (ε=0,1) ; -200 (γ=0,55).
- Tableau III : comparaison qualitative (Low/High, Fast/Slow) avec Q-learning et SARSA « online », sans protocole.
- Matériel : i7, 16 Go, ~1,5 jour au total. Perspectives : TD3, PPO, DQN/experience replay.

## 3. Checklist « exigé / présent / manquant ou incorrect »

| Exigence | Avant | Problème | Correction |
|---|---|---|---|
| Environnement officiel Gymnasium | ✗ | Résultats produits avec `--replica` | Code 100 % Gymnasium 1.4.0 |
| N = 12 (article) par défaut | ✗ | Référence N = 20 | Référence N = 12, étude N = 8/12/20/40 |
| Décroissance « decay 100 → 10 » | ✗ | ε multiplicatif 0,9995, sans lien avec l'article | Schéma log `max(min, min(1, 1 − log10((t+1)/decay)))` pour ε et α |
| α décroissant (article) | ✗ | α constant | α_t décroissant vers α_min |
| Plages d'hyperparamètres de l'article | partiel | γ 0,55/0,9 seulement, ε non testé | α, γ, decay, ε, N un facteur à la fois |
| terminated vs truncated | partiel | Correct mais non documenté/testé | Docstring + test unitaire |
| Reproductibilité | partiel | Versions non épinglées (`>=`) | `requirements.txt` épinglé, graines documentées, `meta.json` |
| Multi-graines ± écart-type | ✓ | — | Conservé (5 graines) |
| Baseline aléatoire | ✓ | — | Conservée (+ taux de réussite, pas) |
| SARSA | ✓ | — | Conservé |
| Métriques : convergence, réussite, pas moyens | partiel | Pas de pas moyens ni de plateau | Ajoutés |
| Figures : heatmap max Q, trajectoire, ε/α, GIF | ✗ | Seule la politique existait | Ajoutées |
| Tests pytest | ✗ | — | `tests/test_core.py` |
| Structure `src/train.py`, `evaluate.py`, `q_learning.py`, `env_utils.py` | ✗ | — | Créés |
| Notebook exécutable avec flag rapide | ✗ | — | `notebooks/projet_qlearning_mountaincar.ipynb` (QUICK) |
| README complet (commandes Windows) | partiel | Commandes bash | README réécrit |
| Rapport : 9 sections + annexes | partiel | Chiffres obsolètes | Régénéré depuis `results/` |
| PPT conforme au template | ✗ | Template absent | Style reproduit ; à régénérer sur le vrai template (TODO.md) |
| Git | ✗ | — | `git init`, commits atomiques |

## 4. Incohérences de l'article signalées dans le rapport

1. « Score » non défini (moyenne sur combien d'épisodes ? en entraînement ou glouton ?).
2. Position de départ « 0.521 » contredite par la documentation (uniforme dans [-0,6 ; -0,4]).
3. Forme exacte de la décroissance non donnée (interprétation retenue : schéma logarithmique).
4. Tableau III qualitatif, sans mesure de mémoire ni de temps.
5. 1,5 jour de calcul pour un problème à 432 valeurs Q : très long, non expliqué.
6. Une seule exécution (pas de graines multiples ni d'écart-type).
7. Section « Values and Rewards » évoque une récompense liée à l'énergie, alors que l'environnement donne -1 par pas sans reward shaping.

## 5. État final (après corrections)

| Exigence | État |
|---|---|
| Code `src/` (6 modules), CLI, docstrings, typage | ✓ |
| Tests pytest | ✓ 10/10 |
| Protocole complet Gymnasium 1.4.0 (16 configs × 5 graines × 10 000 épisodes) | ✓ exécuté |
| Expérience longue (3 configs × 5 graines × 30 000 épisodes) | ✓ exécutée |
| 16 figures + GIF, toutes issues de `results/` | ✓ |
| Notebook exécuté de bout en bout, sorties conservées, flag QUICK | ✓ |
| Rapport PDF (9 sections + annexes, TdM, listes figures/tableaux) | ✓ 22 pages |
| Présentation sur le template (19 diapos, navigation FR cliquable, transitions, animations, notes) | ✓ |
| README, REFERENCES, VALIDATION_S13, TODO | ✓ |
| Points `[À COMPLÉTER]` restants | rôles des membres (voir TODO.md) |
