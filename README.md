# Apprentissage par renforcement : Q-Learning tabulaire sur MountainCar-v0

Projet 3 — Module Machine Learning avancé · ESPRIT · Année universitaire 2026/2027

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-0081A5)

## 1. Description du projet

**Problème.** Dans l'environnement `MountainCar-v0` de Gymnasium, une voiture sous-motorisée, placée au fond d'une vallée, doit atteindre le drapeau au sommet de la colline de droite. Son moteur est trop faible pour monter directement : l'agent doit apprendre à prendre de l'élan en oscillant. Chaque pas coûte −1 et un épisode est tronqué après 200 pas.

**Objectif.** Implémenter un agent Q-learning tabulaire, discrétiser l'état continu (position, vitesse), reproduire le protocole de l'article de référence, puis analyser de façon critique les performances : récompense cumulée, moyenne glissante, convergence, taux de réussite et sensibilité aux hyperparamètres.

**Article de référence.** S. T. Chavali, C. T. Kandavalli, Sugash T M, J. Amudha, « Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization », 2022 IEEE 2nd Mysore Sub Section International Conference (MysuruCon). DOI : [10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352).

## 2. Équipe

- Jelassi Safa
- Heni Mohamed Aziz
- Kerkeni Mohamed Nassim
- Belarbi Mohamed Aziz
- Abbes Yasmine
- Mabrouk Aya

Encadrante : Setti Ghada

## 3. Résultats clés

Évaluation gloutonne sur 100 épisodes, moyenne ± écart-type sur 5 graines, 10 000 épisodes d'entraînement (source : [`results/summary.csv`](results/summary.csv) et [`results/meta.json`](results/meta.json)).

| Configuration | Score glouton moyen | Réussite |
|---|---|---|
| Agent aléatoire | −200,0 | 0 % |
| Réglage de l'article (N = 12, α_min = 0,008, γ = 0,99, ε_min = 0,01, decay = 100) | −160,6 ± 7,9 | 89 % |
| Q-learning, α_min = 0,05 | −142,0 ± 5,9 | 100 % |
| SARSA (même réglage que l'article) | −134,6 ± 18,7 | 100 % |

- Avec 30 000 épisodes, la meilleure exécution (réglage de l'article, graine 2) atteint −105,8, sous le seuil de −110 ([`results/long/runs.csv`](results/long/runs.csv)).
- Aucune configuration n'atteint −110 en moyenne sur les 5 graines ; l'article annonce −108 sur une seule exécution.

<p align="center">
  <img src="results/figures/fig01_courbe_reference.png" alt="Courbe d'apprentissage de la configuration de référence" width="48%">
  <img src="results/figures/fig08_evaluation_configs.png" alt="Score glouton par configuration" width="48%">
</p>

## 4. Structure du dépôt

```text
.
├── README.md               page d'accueil du dépôt
├── requirements.txt        dépendances aux versions épinglées
├── pyproject.toml          configuration du linter (ruff)
├── REFERENCES.md           article, environnement, documentation et ressources
├── VALIDATION_S13.md       fiche de validation de la semaine 13 (questions/réponses)
├── src/
│   ├── env_utils.py        création de l'environnement, graines, discrétisation
│   ├── q_learning.py       agent Q-learning / SARSA tabulaire, décroissance de ε et α
│   ├── train.py            entraînement d'un agent (ligne de commande)
│   ├── evaluate.py         évaluation gloutonne d'une Q-table
│   ├── experiments.py      protocole complet : 16 configurations × 5 graines
│   └── plots.py            génération des figures
├── tests/test_core.py      15 tests unitaires (discrétisation, mise à jour, décroissance)
├── notebooks/              notebook de démonstration (mode rapide et mode complet)
├── results/                CSV, courbes (.npz), Q-tables (.npy), figures, journaux
│   └── long/               expérience longue (30 000 épisodes)
├── report/                 rapport PDF final et sa source (build_report.py, pdf_style.py)
├── presentation/           présentation PPTX finale, version allégée pour Canva, scripts
│   └── template/           template PowerPoint utilisé pour générer la présentation
└── assets/fonts/           polices du rapport (Oswald, Montserrat, DejaVu Sans)
```

## 5. Installation

Python 3.14 (testé avec Python 3.14.7 sous Windows 11). L'installation des dépendances dans un environnement neuf a pris environ 7 minutes.

Windows (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS (NON VÉRIFIÉ : seules les commandes Windows ont été exécutées) :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 6. Utilisation

Commandes à lancer depuis la racine du dépôt, environnement activé (chemins Windows ; remplacer `\` par `/` sous Linux/macOS). Les durées ont été mesurées sur un ordinateur portable et varient selon la charge.

| Tâche | Commande | Durée mesurée |
|---|---|---|
| Tests unitaires | `python -m pytest -q tests` | ≈ 5 s |
| Entraîner un agent (réglage de l'article) | `python src\train.py --episodes 10000 --seed 0 --out results_repro\qtable_ref.npy` | ≈ 4 min (236 s) |
| Évaluer une Q-table | `python src\evaluate.py results\qtables\REF_seed0.npy` | ≈ 1 s |
| Démonstration rapide des expériences | `python src\experiments.py --quick --out results_quick` | ≈ 1 à 4 min |
| Figures de la démonstration rapide | `python src\plots.py --results results_quick` | ≈ 30 s |
| Protocole complet (16 configurations × 5 graines × 10 000 épisodes) | `python src\experiments.py` | ≈ 80 min (NON VÉRIFIÉ lors du dernier test, résultats fournis dans `results/`) |
| Expérience longue (3 configurations × 5 graines × 30 000 épisodes) | `python src\experiments.py --episodes 30000 --eval-every 2500 --only REF,alpha_0.05,SARSA --out results\long` | NON VÉRIFIÉ lors du dernier test (résultats fournis dans `results/long/`) |
| Régénérer les figures du rapport | `python src\plots.py` | ≈ 30 s |
| Régénérer le rapport PDF | `python report\build_report.py` | ≈ 10 s |
| Régénérer la présentation | `python presentation\build_presentation.py` | ≈ 5 s |
| Version allégée pour Canva | `python presentation\make_canva_version.py` | ≈ 20 s |
| Exécuter le notebook (mode rapide, `QUICK = True` par défaut) | `python -m nbconvert --to notebook --execute --output-dir results_quick notebooks\projet_qlearning_mountaincar.ipynb` | ≈ 35 s |

Attention : `python src\experiments.py` et `python src\plots.py` sans option `--out` / `--results` réécrivent les fichiers de `results/`. Le notebook peut aussi être ouvert dans VS Code ou Jupyter : `QUICK = True` lance une démonstration courte et relit les résultats complets déjà produits ; `QUICK = False` relance le protocole complet.

## 7. Reproductibilité

- Graines : `set_global_seed(seed)` fixe `random` et `numpy` ; chaque épisode est réinitialisé avec `env.reset(seed=seed * 100003 + episode)` ; 5 graines (0 à 4) par configuration ; évaluation gloutonne sur les graines 10 000 à 10 099.
- Versions : Python 3.14.7, Gymnasium 1.4.0, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2 (toutes épinglées dans [`requirements.txt`](requirements.txt) et enregistrées dans [`results/meta.json`](results/meta.json)).
- Faits de l'environnement vérifiés dans le code de Gymnasium 1.4.0 (`envs/classic_control/mountain_car.py`) : position dans [−1,2 ; 0,6], vitesse dans [−0,07 ; 0,07], 3 actions, récompense −1 par pas, fin quand position ≥ 0,5 et vitesse ≥ 0, départ uniforme dans [−0,6 ; −0,4], troncature à 200 pas, seuil de réussite −110. La docstring de Gymnasium indique « high=-0.5 » dans un exemple, alors que le code utilise −0,4 ; cette incohérence est signalée dans le rapport.

## 8. Livrables

- Rapport final : [`report/Rapport_Projet3_QLearning_MountainCar.pdf`](report/Rapport_Projet3_QLearning_MountainCar.pdf)
- Présentation finale : [`presentation/Presentation_Projet3_QLearning_MountainCar.pptx`](presentation/Presentation_Projet3_QLearning_MountainCar.pptx) (version allégée pour Canva : [`presentation/Presentation_Projet3_QLearning_MountainCar_Canva.pptx`](presentation/Presentation_Projet3_QLearning_MountainCar_Canva.pptx))
- Code source : [`src/`](src/) et [`notebooks/projet_qlearning_mountaincar.ipynb`](notebooks/projet_qlearning_mountaincar.ipynb)
- Références : [`REFERENCES.md`](REFERENCES.md)
- Fiche de validation : [`VALIDATION_S13.md`](VALIDATION_S13.md)

## 9. Références

- Chavali et al., 2022, MysuruCon : [10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352)
- Documentation de MountainCar-v0 (Gymnasium) : [gymnasium.farama.org/environments/classic_control/mountain_car](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- C. J. C. H. Watkins, P. Dayan, « Q-learning », Machine Learning 8, 1992 : [10.1007/BF00992698](https://doi.org/10.1007/BF00992698)
- R. S. Sutton, A. G. Barto, Reinforcement Learning: An Introduction, 2e éd., MIT Press, 2018 : [incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)

La liste complète figure dans [`REFERENCES.md`](REFERENCES.md).

## 10. Licence

Aucune licence n'a été choisie par l'équipe à ce jour. Le PDF de l'article n'est pas inclus dans le dépôt (droits IEEE) : il est accessible par son DOI.
