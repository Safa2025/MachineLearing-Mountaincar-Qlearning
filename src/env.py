"""Environnement MountainCar-v0 (Gymnasium), graines et discrétisation de l'état.

L'environnement est le VRAI `MountainCar-v0` de Gymnasium (aucune réplique). Les
constantes ci-dessous reprennent les valeurs du code source de Gymnasium
(`gymnasium/envs/classic_control/mountain_car.py`) ; `tests/test_core.py` vérifie
qu'elles sont identiques à celles de la version installée.

Discrétisation
--------------
L'observation continue ``(x, v)`` (position, vitesse) est projetée sur une grille
uniforme de ``N x N`` cases. Pour chaque dimension, de bornes ``[min, max]`` :

    largeur  = (max - min) / N
    indice   = min(N - 1, floor((valeur - min) / largeur))

L'implémentation compare la valeur aux ``N - 1`` seuils internes
``min + k * largeur`` (k = 1..N-1), ce qui est équivalent et évite tout
débordement : les bornes ``min`` et ``max`` tombent dans les cases 0 et N - 1.
La table Q a donc la forme ``(N, N, 3)``, soit ``3 N^2`` valeurs (432 pour N = 12).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

ENV_ID = "MountainCar-v0"
POS_MIN, POS_MAX = -1.2, 0.6  # bornes de la position (espace d'observation)
VEL_MIN, VEL_MAX = -0.07, 0.07  # bornes de la vitesse
GOAL_POSITION = 0.5  # drapeau : terminaison si position >= 0.5 (et vitesse >= 0)
START_LOW, START_HIGH = -0.6, -0.4  # position initiale uniforme, vitesse initiale nulle
N_ACTIONS = 3  # 0 : accélérer à gauche, 1 : ne pas accélérer, 2 : accélérer à droite
MAX_EPISODE_STEPS = 200  # troncature (wrapper TimeLimit)
REWARD_THRESHOLD = -110.0  # seuil de résolution de la spécification Gymnasium
ACTION_NAMES = ("gauche (0)", "neutre (1)", "droite (2)")


def set_global_seed(seed: int) -> None:
    """Fixe les graines globales de `random` et de `numpy`."""
    random.seed(seed)
    np.random.seed(seed)


def make_env(seed: int | None = None, render_mode: str | None = None) -> gym.Env:
    """Crée MountainCar-v0 avec ses wrappers standard (TimeLimit : 200 pas).

    Parameters
    ----------
    seed:
        Graine de l'espace d'actions (utilisée par la politique aléatoire).
        Les états initiaux sont fixés séparément par ``env.reset(seed=...)``.
    render_mode:
        Mode de rendu Gymnasium (``None`` pour l'entraînement).
    """
    env = gym.make(ENV_ID, render_mode=render_mode)
    if seed is not None:
        env.action_space.seed(seed)
    return env


def episode_seed(seed: int, episode: int) -> int:
    """Graine du `reset` de l'épisode `episode` pour la graine d'expérience `seed`.

    Chaque épisode reçoit une graine distincte et déterministe : l'état initial ne
    dépend que de (seed, episode), donc deux algorithmes comparés avec la même
    graine rencontrent exactement les mêmes états initiaux.
    """
    return seed * 100_003 + episode


@dataclass(frozen=True)
class Discretizer:
    """Grille uniforme ``N x N`` sur (position, vitesse).

    Attributes
    ----------
    n_bins:
        Nombre de cases N par dimension.
    pos_edges, vel_edges:
        Les ``N - 1`` seuils internes de chaque dimension.
    """

    n_bins: int
    pos_edges: tuple[float, ...] = field(init=False, repr=False)
    vel_edges: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_bins < 2:
            raise ValueError("n_bins doit être >= 2")
        pos = np.linspace(POS_MIN, POS_MAX, self.n_bins + 1)[1:-1]
        vel = np.linspace(VEL_MIN, VEL_MAX, self.n_bins + 1)[1:-1]
        object.__setattr__(self, "pos_edges", tuple(float(e) for e in pos))
        object.__setattr__(self, "vel_edges", tuple(float(e) for e in vel))

    @property
    def pos_width(self) -> float:
        """Largeur d'une case en position."""
        return (POS_MAX - POS_MIN) / self.n_bins

    @property
    def vel_width(self) -> float:
        """Largeur d'une case en vitesse."""
        return (VEL_MAX - VEL_MIN) / self.n_bins

    @property
    def n_states(self) -> int:
        """Nombre d'états discrets (N^2)."""
        return self.n_bins * self.n_bins

    @property
    def q_shape(self) -> tuple[int, int, int]:
        """Forme de la table Q : (N, N, nombre d'actions)."""
        return (self.n_bins, self.n_bins, N_ACTIONS)

    def __call__(self, obs: np.ndarray) -> tuple[int, int]:
        """Convertit l'observation continue (position, vitesse) en indices (i, j).

        `bisect_right` renvoie le nombre de seuils inférieurs ou égaux à la valeur,
        c'est-à-dire le même indice que `numpy.digitize`, dans [0, N - 1].
        """
        return (
            bisect_right(self.pos_edges, float(obs[0])),
            bisect_right(self.vel_edges, float(obs[1])),
        )

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Centres des cases en position et en vitesse (pour les figures)."""
        pos = POS_MIN + (np.arange(self.n_bins) + 0.5) * self.pos_width
        vel = VEL_MIN + (np.arange(self.n_bins) + 0.5) * self.vel_width
        return pos, vel
