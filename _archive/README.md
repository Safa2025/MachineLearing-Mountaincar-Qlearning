# Projet 3 – Q-Learning tabulaire sur MountainCar-v0
Module : Machine Learning avancée – Encadrant : Setti Ghada
Groupe : Jelassi Safa, Heni Mohamed Aziz, Kerkeni Mohamed Nassim, Belarbi Mohamed Aziz, Abbes Yasmine, Mabrouk Aya

Référence : Chavali et al., IEEE MysuruCon 2022, DOI 10.1109/MysuruCon55714.2022.9972352
Environnement : https://gymnasium.farama.org/environments/classic_control/mountain_car/

## Structure
- `src/env.py` : environnement (Gymnasium, ou réplique intégrée si absent)
- `src/agents.py` : Q-Learning, SARSA, discrétisation, évaluation
- `src/experiments.py` : toutes les expériences (multi-graines) -> `results/`
- `src/plots.py` : figures -> `results/figures/`
- `MountainCar_QLearning.ipynb` : notebook pas à pas
- `results/` : CSV, courbes, figures

## Installation
```
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Exécution
```
python src/experiments.py --episodes 10000 --seeds 5   # ~7 à 10 min
python src/plots.py
jupyter notebook MountainCar_QLearning.ipynb
```
L'option `--replica` force la réplique interne de MountainCar-v0. Les résultats fournis dans `results/` ont été produits avec cette réplique. Avec Gymnasium installé, relancer SANS `--replica` pour reproduire sur l'environnement officiel (les chiffres peuvent légèrement différer).

## Reproductibilité
Graines 0 à 4, 10 000 épisodes, évaluation gloutonne sur 100 épisodes.
