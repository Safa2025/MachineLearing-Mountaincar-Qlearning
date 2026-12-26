# Projet 3 — Q-Learning tabulaire sur MountainCar-v0

Module **Machine Learning avancé** (ESPRIT, 2026/2027) — Encadrante : Setti Ghada.

Équipe : Jelassi Safa, Heni Mohamed Aziz, Kerkeni Mohamed Nassim, Belarbi Mohamed Aziz, Abbes Yasmine, Mabrouk Aya.

Reproduction et analyse critique de : S. T. Chavali, C. T. Kandavalli, Sugash T M, J. Amudha,
« Modelling a Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With Tabular Discretization »,
IEEE MysuruCon 2022, DOI [10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352).

Environnement : [Gymnasium MountainCar-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car/).

## Résultats principaux (chiffres issus de `results/`)

Score = retour moyen de la politique gloutonne (ε = 0) sur 100 épisodes d'évaluation, moyenne ± écart-type sur 5 graines.

| Configuration | 10 000 épisodes | 30 000 épisodes |
|---|---|---|
| Aléatoire | −200,0 (0 % de réussite) | — |
| Référence de l'article (N=12, α_min=0,008, γ=0,99, ε_min=0,01, decay=100) | −160,6 ± 7,9 | −145,1 ± 27,2 (meilleure graine −105,8) |
| Q-learning α_min = 0,05 | −142,0 ± 5,9 | −143,5 ± 10,6 |
| SARSA (même configuration) | −134,6 ± 18,7 | −157,0 ± 13,4 |

L'article annonce −108 (une seule exécution, score non défini). Détails et discussion : `report/`.

## Contenu de ce dossier de soumission

- `Rapport_Projet3_QLearning_MountainCar.pdf` : rapport final
- `Presentation_Projet3_QLearning_MountainCar.pptx` : présentation finale
- `code/` : code source complet (`src/`, `tests/`, `notebooks/`, `results/`, générateurs)
- `REFERENCES.md` : références (environnement Gymnasium, article, documentation)
- `README.md` : ce fichier

**Toutes les commandes ci-dessous s'exécutent depuis le dossier `code`** : `cd code`.

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Testé avec Python 3.14.7 sous Windows 11. Sous Linux/macOS : `source .venv/bin/activate`.
`pygame` n'est pas nécessaire (l'animation est produite avec Matplotlib).

## Commandes

| Étape | Commande | Durée mesurée* |
|---|---|---|
| Tests unitaires | `python -m pytest -q tests` | < 1 s |
| Un entraînement (référence) | `python src\train.py --episodes 10000 --seed 0 --out results\qtable_ref.npy` | ≈ 2 à 4 min |
| Évaluer une Q-table | `python src\evaluate.py results\qtables\REF_seed0.npy` | ≈ 5 s |
| Démonstration rapide | `python src\experiments.py --quick --out results_quick` | ≈ 1 à 4 min selon la charge (75 s et 207 s mesurées) |
| Protocole complet (16 configs × 5 graines × 10 000 épisodes) | `python src\experiments.py` | ≈ 80 min |
| Expérience longue (3 configs × 5 graines × 30 000 épisodes) | `python src\experiments.py --episodes 30000 --eval-every 2500 --only REF,alpha_0.05,SARSA --out results\long` | ≈ 10 à 40 min |
| Figures | `python src\plots.py` | ≈ 1 min |
| Rapport PDF | `python report\build_report.py` | ≈ 15 s |
| Présentation PPTX | `python presentation\build_presentation.py` | ≈ 15 s |
| Notebook (rapide) | `python -m nbconvert --to notebook --execute --inplace notebooks\projet_qlearning_mountaincar.ipynb` | ≈ 2 min |

*Ordinateur portable, 12 cœurs logiques ; les durées varient fortement avec la charge.
Options utiles : `--workers N`, `--seeds K`, `--only REF,SARSA`. Dans le notebook, `QUICK = False` relance le protocole complet.

## Structure

```
├── README.md, requirements.txt, AUDIT.md, TODO.md, VALIDATION_S13.md, REFERENCES.md
├── src/
│   ├── env_utils.py     création env, graines, bornes, discrétisation (np.digitize)
│   ├── q_learning.py    agent Q-learning / SARSA, ε-greedy, décroissance log de ε et α
│   ├── train.py         boucle d'entraînement (terminated vs truncated), CLI
│   ├── evaluate.py      évaluation gloutonne, baseline aléatoire, CLI
│   ├── experiments.py   balayages un facteur à la fois, multi-graines, CSV/NPZ/JSON
│   └── plots.py         toutes les figures (+ GIF de l'agent)
├── tests/test_core.py   15 tests pytest
├── notebooks/           notebook principal (sorties conservées) + script de génération
├── results/             runs.csv, summary.csv, meta.json, curves.npz, qtables/, figures/, long/
├── report/              générateur + Rapport_Projet3_QLearning_MountainCar.pdf
├── presentation/        générateur + Presentation_Projet3_QLearning_MountainCar.pptx
├── assets/fonts/        Oswald, Montserrat, DejaVu Sans (licences libres)
├── submission/          dossier de remise final
└── _archive/            version précédente du projet (conservée)
```

## Reproductibilité

- Graines 0 à 4 : `random.seed`, `np.random.seed`, `np.random.default_rng(seed)` pour l'agent,
  `env.action_space.seed(seed)`, et `env.reset(seed=seed*100003 + épisode)`.
- Évaluation sur des graines disjointes (10 000 à 10 099).
- Versions épinglées (`requirements.txt`) et enregistrées dans `results/meta.json`. Aucun chemin absolu.
- Rapport et présentation lisent leurs chiffres dans `results/` : relancer les deux générateurs après de nouvelles expériences.

## Références

Voir `REFERENCES.md` et la section 9 du rapport.

## Faits vérifiés dans le code Gymnasium 1.4.0

`gymnasium/envs/classic_control/mountain_car.py` : position [−1,2 ; 0,6] et vitesse [−0,07 ; 0,07] (l. 109–112), `Discrete(3)` (l. 129), fin si position ≥ 0,5 et vitesse ≥ goal_velocity = 0 (l. 146), récompense −1 (l. 148), état initial uniforme dans [−0,6 ; −0,4] (l. 165). La docstring (l. 93) indique à tort « default low=-0.6, high=-0.5 ». `max_episode_steps=200` et `reward_threshold=-110` sont définis dans `gymnasium/envs/__init__.py`.
