"""Création de l'environnement MountainCar-v0, graines et discrétisation de l'état."""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np

ENV_ID = "MountainCar-v0"
POS_MIN, POS_MAX = -1.2, 0.6
VEL_MIN, VEL_MAX = -0.07, 0.07
N_ACTIONS = 3


def set_global_seed(seed: int) -> None:
    """Fixe les graines de `random` et `numpy`."""
    random.seed(seed)
    np.random.seed(seed)


def make_env(seed: int | None = None, render_mode: str | None = None) -> gym.Env:
    """Crée MountainCar-v0 (limite de 200 pas incluse via TimeLimit)."""
    env = gym.make(ENV_ID, render_mode=render_mode)
    if seed is not None:
        env.action_space.seed(seed)
    return env


def make_bins(n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie les bornes internes (n_bins - 1 seuils) d'un binning uniforme.

    Position dans [-1.2, 0.6] et vitesse dans [-0.07, 0.07] : bornes exactes de
    l'espace d'observation de Gymnasium, comme dans l'article.
    """
    pos_edges = np.linspace(POS_MIN, POS_MAX, n_bins + 1)[1:-1]
    vel_edges = np.linspace(VEL_MIN, VEL_MAX, n_bins + 1)[1:-1]
    return pos_edges, vel_edges


def discretize(obs: np.ndarray, bins: tuple[np.ndarray, np.ndarray]) -> tuple[int, int]:
    """Convertit l'observation continue (position, vitesse) en indices (i, j).

    `np.digitize` avec n_bins - 1 seuils internes renvoie un indice dans
    [0, n_bins - 1] ; les valeurs aux bornes restent dans la première/dernière case.
    """
    i = int(np.digitize(obs[0], bins[0]))
    j = int(np.digitize(obs[1], bins[1]))
    return i, j
