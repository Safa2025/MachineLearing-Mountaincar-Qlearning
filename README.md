# Apprentissage par renforcement : Q-Learning tabulaire sur MountainCar-v0

Projet 3 – Reinforcement Learning : Q-Learning (tabulaire) · Module Machine Learning avancée · ESPRIT · Année universitaire 2026/2027

## 1. Présentation

**Problème.** Dans l'environnement `MountainCar-v0` de Gymnasium, une voiture sous-motorisée, placée au fond d'une vallée, doit atteindre le drapeau au sommet de la colline de droite. Son moteur est trop faible pour monter directement : l'agent doit apprendre à prendre de l'élan. Chaque pas coûte −1 et un épisode est tronqué après 200 pas. Il n'y a pas de jeu de données : les données sont générées par l'environnement.

**Objectif.** Implémenter un agent Q-Learning tabulaire sur l'état continu discrétisé en N × N cases, étudier l'effet de chaque hyperparamètre (α, γ, décroissance de ε, N), comparer à SARSA et à une politique aléatoire, puis confronter les résultats à ceux de l'article de référence.

**Article de référence.** S. T. Chavali, C. T. Kandavalli, Sugash T M, J. Amudha, « Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization », IEEE MysuruCon 2022. DOI : [10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352).

## 2. Équipe et encadrement

- Jelassi Safa
- Heni Mohamed Aziz
- Kerkeni Mohamed Nassim
- Belarbi Mohamed Aziz
- Abbes Yasmine
- Mabrouk Aya

Encadrante : Setti Ghada

## 3. Résultats clés

Score : retour moyen de la politique gloutonne sur 100 épisodes, moyenne ± écart-type entre 10 graines, après 10 000 épisodes d'entraînement. Source : [`results/summary.csv`](results/summary.csv), [`results/comparisons.csv`](results/comparisons.csv) et [`results/meta.json`](results/meta.json).

| Configuration | Score glouton | Taux de réussite | Écart à la référence | Graines dont le score atteint −110 |
|---|---|---|---|---|
| Politique aléatoire | −200,0 ± 0,0 | 0 % | — | 0 / 10 |
| Q-Learning, réglage de l'article (N = 12, α_min = 0,008, γ = 0,99, ε_min = 0,01, decay = 100) | −163,8 ± 10,4 | 93 % | — | 0 / 10 |
| SARSA, réglage de l'article | −141,5 ± 17,8 | 95 % | +22,3 points, significatif (p = 0,003) | 0 / 10 |
| Q-Learning, décroissance rapide de ε seul (decay de ε = 10) | −142,1 ± 17,7 | 93 % | +21,6 points, significatif (p = 0,004) | 0 / 10 |
| Q-Learning, N = 40 | −199,2 ± 1,4 | 4 % | −35,4 points, significatif (p < 0,001) | 0 / 10 |

- Le tableau montre la référence et les configurations dont l'écart à la référence est significatif ; les 19 configurations sont dans `results/summary.csv`. Un écart est dit significatif s'il dépasse l'écart-type entre graines et si le test de permutation donne p < 0,05.
- Sur 190 tables Q apprises, 2 atteignent −110 en évaluation gloutonne ; aucune configuration ne l'atteint en moyenne.
- L'article annonce −108 et −109 pour ses deux meilleurs réglages, à partir d'une seule exécution par réglage.

Entraînement long (50 000 épisodes, 5 graines ; source : [`results/long/summary.csv`](results/long/summary.csv)) :

| Configuration | Score glouton, 10 000 épisodes | Score glouton, 50 000 épisodes | Graines dont le score atteint −110 |
|---|---|---|---|
| référence (réglage de l'article) | −163,8 ± 10,4 | −144,4 ± 25,6 | 1 / 5 |
| α_min = 0,05 | −153,5 ± 12,7 | −149,0 ± 10,0 | 0 / 5 |
| SARSA | −141,5 ± 17,8 | −139,0 ± 5,1 | 0 / 5 |

<p align="center">
  <img src="results/figures/fig01_courbe_reference.png" alt="Courbe d'apprentissage de la configuration de référence" width="48%">
  <img src="results/figures/fig09_scores_configs.png" alt="Score glouton par configuration" width="48%">
</p>

L'interprétation, la comparaison avec l'article et les limites sont dans le rapport.

## 4. Structure du dépôt

```text
.
├── README.md               présentation, installation, commandes
├── requirements.txt        dépendances aux versions épinglées
├── pyproject.toml          configuration de ruff (PEP 8) et de pytest
├── REFERENCES.md           article, documentation Gymnasium, cours, bibliographie
├── src/
│   ├── env.py              environnement Gymnasium, graines, discrétisation N × N
│   ├── agents.py           Q-Learning, SARSA, politique aléatoire, entraînement, évaluation
│   ├── experiments.py      plan d'expériences, graines en parallèle, métriques, test de permutation
│   └── plots.py            figures
├── tests/test_core.py      30 tests (pytest)
├── notebooks/              notebook principal, exécuté de haut en bas
├── results/                CSV, courbes (.npz), tables Q (.npy), figures, journaux
│   └── long/               entraînement long (50 000 épisodes)
├── report/                 rapport PDF
├── presentation/           présentation PPTX et version pour Canva
└── assets/fonts/           police de la présentation (Montserrat)
```

## 5. Installation

Python 3.14 (testé avec Python 3.14.7 sous Windows 11). Depuis la racine du projet, dans PowerShell :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell refuse d'exécuter le script d'activation, lancer d'abord `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`. L'installation dans un environnement vierge a pris ≈ 1,9 min.

## 6. Commandes

Toutes les commandes se lancent depuis la racine du projet, environnement activé. Les durées ont été mesurées sur un ordinateur portable (Intel Core i5-12450H, 12 processeurs logiques) ; elles dépendent de la charge de la machine.

| Tâche | Commande | Durée mesurée |
|---|---|---|
| Tests unitaires | `python -m pytest -q tests` | ≈ 5 s |
| Entraîner un agent (réglage de l'article, 10 000 épisodes) | `python src\agents.py --episodes 10000 --seed 0 --out results_demo\qtable_ref.npy` | ≈ 16 s |
| Entraîner SARSA | `python src\agents.py --algo sarsa --episodes 10000 --seed 0` | ≈ 16 s |
| Politique aléatoire | `python src\agents.py --algo random` | ≈ 1 s |
| Évaluer une table Q | `python src\agents.py --evaluate results\qtables\REF_seed0.npy` | ≈ 1 s |
| Démonstration rapide des expériences (1 000 épisodes, 2 graines) | `python src\experiments.py --quick --out results_quick` | ≈ 36 s |
| Figures de la démonstration rapide | `python src\plots.py --results results_quick` | ≈ 22 s |
| Protocole complet (19 configurations × 10 graines × 10 000 épisodes) | `python src\experiments.py` | ≈ 19 min (6 processus) |
| Entraînement long (3 configurations × 5 graines × 50 000 épisodes) | `python src\experiments.py --long --out results\long` | ≈ 7,2 min (6 processus) |
| Figures du rapport | `python src\plots.py` | ≈ 36 s |
| Exécuter le notebook | `python -m nbconvert --to notebook --execute --inplace notebooks\projet_qlearning_mountaincar.ipynb` | ≈ 27 s |

Remarques :

- `python src\experiments.py` et `python src\plots.py` sans option `--out` ou `--results` réécrivent `results/`. Si l'exécution est interrompue, les entraînements déjà terminés sont repris depuis `results/_cache/` à la relance ; ce dossier est supprimé à la fin d'une exécution complète.
- Options utiles : `--seeds`, `--episodes`, `--workers`, `--only REF,SARSA` (voir `python src\experiments.py --help` et `python src\agents.py --help`).
- Le notebook s'ouvre aussi dans VS Code ou Jupyter (Restart & Run All) ; il relit les résultats de `results/`.
- Le protocole complet et l'entraînement long ont été mesurés avec 6 processus en parallèle (valeur par défaut de `--workers` : la moitié des processeurs logiques), pendant que la machine exécutait d'autres programmes. Sous Windows, lancer les expériences dans une fenêtre PowerShell visible : lors de nos essais, des processus lancés en arrière-plan ont été fortement ralentis par le système.

## 7. Reproductibilité

- Graines : pour une graine g, `random` et `numpy` sont fixés à g et l'épisode t est réinitialisé avec `env.reset(seed=100003 * g + t)` ; 10 graines (0 à 9) par configuration ; évaluation gloutonne sur les graines 10 000 à 10 099, identiques pour toutes les tables Q.
- Versions épinglées dans [`requirements.txt`](requirements.txt) et enregistrées dans [`results/meta.json`](results/meta.json) : Python 3.14.7, Gymnasium 1.4.0, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2.
- Aucun chemin absolu dans le code.
- Vérification dans un environnement vierge (nouvel environnement virtuel, commandes de ce README) : faite le 30 décembre 2026 ; installation, 30 tests, entraînements, démonstration rapide, figures et notebook ont réussi. Les tables Q réentraînées avec la graine 0 (Q-Learning et SARSA) sont identiques, valeur par valeur, à `results/qtables/REF_seed0.npy` et `results/qtables/SARSA_seed0.npy`.
- Valeurs de l'environnement vérifiées dans le code de Gymnasium 1.4.0 (`envs/classic_control/mountain_car.py`) : position dans [−1,2 ; 0,6], vitesse dans [−0,07 ; 0,07], 3 actions, récompense −1 par pas, fin quand position ≥ 0,5 et vitesse ≥ 0, départ uniforme dans [−0,6 ; −0,4], troncature à 200 pas, seuil −110.

## 8. Livrables

- Rapport : [`report/Rapport_Projet3_QLearning_MountainCar.pdf`](report/Rapport_Projet3_QLearning_MountainCar.pdf)
- Présentation (PowerPoint, 16 diapositives : 4 pages communes et 2 pages par membre ; transitions en fondu, notes de l'orateur) : [`presentation/Presentation_Projet3_QLearning_MountainCar.pptx`](presentation/Presentation_Projet3_QLearning_MountainCar.pptx) ; copie pour l'import dans Canva : [`presentation/Presentation_Projet3_QLearning_MountainCar_Canva.pptx`](presentation/Presentation_Projet3_QLearning_MountainCar_Canva.pptx). Design original clair, sans modèle externe, aux couleurs choisies par l'équipe ; polices : Montserrat (fichiers dans `assets/fonts/`), Consolas et Segoe UI (fournies avec Windows)
- Code : [`src/`](src/) et [`notebooks/projet_qlearning_mountaincar.ipynb`](notebooks/projet_qlearning_mountaincar.ipynb)
- Références : [`REFERENCES.md`](REFERENCES.md)

## 9. Références

- S. T. Chavali et al., IEEE MysuruCon 2022 : [10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352)
- Documentation de MountainCar-v0 (Gymnasium) : [gymnasium.farama.org/environments/classic_control/mountain_car](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- Cours « Chapter 5: Reinforcement Learning », module Machine Learning avancée, ESPRIT (support interne)
- R. S. Sutton, A. G. Barto, Reinforcement Learning: An Introduction, 2e éd., MIT Press, 2018 : [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)
- C. J. C. H. Watkins, P. Dayan, « Q-learning », Machine Learning 8, 1992 : [10.1007/BF00992698](https://doi.org/10.1007/BF00992698)

La liste complète figure dans [`REFERENCES.md`](REFERENCES.md). Les PDF de l'article et du cours ne sont pas publiés dans ce dépôt (droits IEEE, support interne).
