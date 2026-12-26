"""Agent TD tabulaire : Q-learning (hors politique) et SARSA (en politique).

Mise à jour :  Q(s,a) <- Q(s,a) + alpha_t * [ r + gamma * cible - Q(s,a) ]
  - Q-learning : cible = max_a' Q(s',a')
  - SARSA      : cible = Q(s',a') avec a' choisie par la politique epsilon-greedy
Si s' est terminal (drapeau atteint, `terminated`), cible = 0.
Si l'épisode est seulement tronqué (200 pas, `truncated`), s' n'est pas terminal :
on conserve le bootstrap gamma * cible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from env_utils import N_ACTIONS


def log_decay(t: int, minimum: float, decay: float) -> float:
    """Schéma de décroissance logarithmique : max(min, min(1, 1 - log10((t+1)/decay))).

    Vaut 1 pendant les ~`decay` premiers épisodes puis décroît jusqu'à `minimum`
    (atteint vers t ~ 10 * decay). Interprétation retenue du « decay » de l'article.
    """
    return max(minimum, min(1.0, 1.0 - math.log10((t + 1) / decay)))


@dataclass
class AgentConfig:
    """Hyperparamètres de l'agent (valeurs par défaut = meilleure ligne du Tableau II)."""

    n_bins: int = 12
    alpha_min: float = 0.008
    gamma: float = 0.99
    epsilon_min: float = 0.01
    decay: float = 100.0
    algo: str = "qlearning"


class TabularAgent:
    """Agent tabulaire avec Q-table de forme (N, N, 3) initialisée à zéro."""

    def __init__(self, cfg: AgentConfig, rng: np.random.Generator) -> None:
        if cfg.algo not in ("qlearning", "sarsa"):
            raise ValueError(f"algo inconnu : {cfg.algo}")
        self.cfg = cfg
        self.rng = rng
        self.q = np.zeros((cfg.n_bins, cfg.n_bins, N_ACTIONS))

    def epsilon(self, episode: int) -> float:
        """Taux d'exploration epsilon_t."""
        return log_decay(episode, self.cfg.epsilon_min, self.cfg.decay)

    def alpha(self, episode: int) -> float:
        """Taux d'apprentissage alpha_t."""
        return log_decay(episode, self.cfg.alpha_min, self.cfg.decay)

    def greedy(self, s: tuple[int, int]) -> int:
        """Action gloutonne (égalités départagées aléatoirement)."""
        row = self.q[s]
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def act(self, s: tuple[int, int], eps: float) -> int:
        """Politique epsilon-greedy."""
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy(s)

    def update(
        self,
        s: tuple[int, int],
        a: int,
        r: float,
        s2: tuple[int, int],
        a2: int | None,
        terminated: bool,
        alpha: float,
    ) -> float:
        """Applique une mise à jour TD et renvoie l'erreur TD."""
        if terminated:
            target = 0.0
        elif self.cfg.algo == "qlearning":
            target = float(self.q[s2].max())
        else:
            target = float(self.q[s2][a2])
        td = r + self.cfg.gamma * target - self.q[s][a]
        self.q[s][a] += alpha * td
        return float(td)
