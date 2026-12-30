"""Agents tabulaires (Q-Learning, SARSA, politique aléatoire), entraînement et évaluation.

Notation du cours (Chapitre 5) : après avoir observé ``S, A, R, S'`` (et ``A'`` pour SARSA),
l'erreur de différence temporelle et la mise à jour sont

    delta = R + gamma * cible(S') - Q(S, A)
    Q(S, A) <- Q(S, A) + alpha * delta

    Q-Learning (hors politique, Sutton et Barto, section 6.5) : cible(S') = max_a' Q(S', a')
    SARSA      (en politique, cours, diapositives 45 à 50)   : cible(S') = Q(S', A')

Fin d'épisode (API Gymnasium) :

* ``terminated`` (drapeau atteint) : S' est terminal, donc Q(terminal, .) = 0 et la
  cible vaut R ;
* ``truncated`` (limite de 200 pas) : S' n'est PAS terminal, l'épisode est seulement
  interrompu ; la cible conserve le terme ``gamma * cible(S')``.

Exemples
--------
    python src/agents.py --algo qlearning --episodes 10000 --seed 0 --out results_demo/q.npy
    python src/agents.py --evaluate results/qtables/REF_seed0.npy
    python src/agents.py --algo random
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from env import N_ACTIONS, Discretizer, episode_seed, make_env, set_global_seed

log = logging.getLogger("agents")

ALGOS = ("qlearning", "sarsa")
EVAL_SEED = 10_000  # graines d'évaluation, disjointes des graines d'entraînement
State = tuple[int, int]


def log_decay(t: int, minimum: float, decay: float) -> float:
    """Décroissance logarithmique : ``max(minimum, min(1, 1 - log10((t + 1) / decay)))``.

    Vaut 1 pendant les ``decay`` premiers épisodes, puis décroît linéairement en
    ``log10(t)`` et atteint son plancher ``minimum`` vers ``t = 10 * decay``.
    C'est l'interprétation retenue du « decay » de l'article, qui n'en donne pas la formule.
    """
    return max(minimum, min(1.0, 1.0 - math.log10((t + 1) / decay)))


@dataclass(frozen=True)
class AgentConfig:
    """Hyperparamètres d'un agent (valeurs par défaut : réglage de référence de l'article).

    Attributes
    ----------
    n_bins:
        Nombre de cases N par dimension (table Q de forme ``(N, N, 3)``).
    alpha_min:
        Plancher du taux d'apprentissage ``alpha_t``.
    gamma:
        Facteur d'actualisation.
    epsilon_min:
        Plancher du taux d'exploration ``epsilon_t``.
    decay:
        Paramètre de décroissance commun à ``epsilon_t`` et ``alpha_t`` (article).
    epsilon_decay, alpha_decay:
        Si renseigné, remplace ``decay`` pour ce seul taux (étude d'ablation).
    algo:
        ``"qlearning"`` ou ``"sarsa"``.
    """

    n_bins: int = 12
    alpha_min: float = 0.008
    gamma: float = 0.99
    epsilon_min: float = 0.01
    decay: float = 100.0
    epsilon_decay: float | None = None
    alpha_decay: float | None = None
    algo: str = "qlearning"

    def epsilon(self, episode: int) -> float:
        """Taux d'exploration ``epsilon_t`` de l'épisode `episode` (indexé à partir de 0)."""
        return log_decay(episode, self.epsilon_min, self.epsilon_decay or self.decay)

    def alpha(self, episode: int) -> float:
        """Taux d'apprentissage ``alpha_t`` de l'épisode `episode`."""
        return log_decay(episode, self.alpha_min, self.alpha_decay or self.decay)


class TabularAgent:
    """Agent à table Q de forme ``(N, N, 3)``, initialisée à zéro, politique epsilon-gloutonne."""

    on_policy: bool = False

    def __init__(self, cfg: AgentConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.q = np.zeros(Discretizer(cfg.n_bins).q_shape)

    def greedy(self, s: State) -> int:
        """Action gloutonne ``argmax_a Q(s, a)`` ; les égalités sont départagées au hasard."""
        row = self.q[s].tolist()
        best = max(row)
        if row.count(best) == 1:
            return row.index(best)
        ties = [a for a, value in enumerate(row) if value == best]
        return ties[int(self.rng.integers(len(ties)))]

    def act(self, s: State, epsilon: float) -> int:
        """Politique epsilon-gloutonne : action uniforme avec probabilité epsilon, sinon gloutonne."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy(s)

    def bootstrap(self, s2: State, a2: int | None) -> float:
        """Valeur de l'état suivant utilisée dans la cible (définie par chaque algorithme)."""
        raise NotImplementedError

    def update(
        self, s: State, a: int, r: float, s2: State, a2: int | None, terminated: bool, alpha: float
    ) -> float:
        """Applique ``Q(S, A) <- Q(S, A) + alpha * delta`` et renvoie l'erreur TD ``delta``."""
        i, j = s
        q_sa = float(self.q[i, j, a])
        target = r if terminated else r + self.cfg.gamma * self.bootstrap(s2, a2)
        delta = target - q_sa
        self.q[i, j, a] = q_sa + alpha * delta
        return delta


class QLearningAgent(TabularAgent):
    """Q-Learning : contrôle TD hors politique, cible ``R + gamma * max_a' Q(S', a')``."""

    on_policy = False

    def bootstrap(self, s2: State, a2: int | None) -> float:
        return max(self.q[s2].tolist())


class SarsaAgent(TabularAgent):
    """SARSA : contrôle TD en politique, cible ``R + gamma * Q(S', A')``."""

    on_policy = True

    def bootstrap(self, s2: State, a2: int | None) -> float:
        if a2 is None:
            raise ValueError("SARSA exige l'action suivante A'")
        return float(self.q[s2[0], s2[1], a2])


class RandomAgent:
    """Politique aléatoire uniforme (référence basse, aucun apprentissage)."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, s: State | None = None, epsilon: float = 1.0) -> int:
        """Action tirée uniformément parmi les 3 actions."""
        return int(self.rng.integers(N_ACTIONS))


def make_agent(cfg: AgentConfig, rng: np.random.Generator) -> TabularAgent:
    """Construit l'agent correspondant à ``cfg.algo``."""
    if cfg.algo == "qlearning":
        return QLearningAgent(cfg, rng)
    if cfg.algo == "sarsa":
        return SarsaAgent(cfg, rng)
    raise ValueError(f"algo inconnu : {cfg.algo!r} (attendu : {ALGOS})")


@dataclass
class TrainResult:
    """Résultat d'un entraînement (une configuration, une graine)."""

    q: np.ndarray  # table Q finale, forme (N, N, 3)
    returns: np.ndarray  # récompense cumulée de chaque épisode
    steps: np.ndarray  # nombre de pas de chaque épisode
    success: np.ndarray  # True si le drapeau est atteint (terminated)
    evals: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (épisode, retour glouton)
    seconds: float = 0.0  # durée réelle (horloge murale)
    cpu_seconds: float = 0.0  # temps processeur du processus


def run_episode(env, agent: TabularAgent, disc: Discretizer, epsilon: float, alpha: float, seed: int):
    """Joue et apprend un épisode ; renvoie (récompense cumulée, pas, drapeau atteint).

    Q-Learning : l'action de S' est choisie APRÈS la mise à jour (au tour de boucle suivant).
    SARSA : A' est choisie AVANT la mise à jour, car elle entre dans la cible.
    """
    obs, _ = env.reset(seed=seed)
    s = disc(obs)
    a = agent.act(s, epsilon)
    total, n = 0.0, 0
    while True:
        obs, r, terminated, truncated, _ = env.step(a)
        s2 = disc(obs)
        total += r
        n += 1
        done = terminated or truncated
        if agent.on_policy:
            a2 = agent.act(s2, epsilon)
            agent.update(s, a, r, s2, a2, terminated, alpha)
        else:
            agent.update(s, a, r, s2, None, terminated, alpha)
            a2 = None if done else agent.act(s2, epsilon)
        if done:
            return total, n, terminated
        s, a = s2, a2


def train(
    cfg: AgentConfig, episodes: int, seed: int, eval_every: int = 0, eval_episodes: int = 20
) -> TrainResult:
    """Entraîne un agent pendant `episodes` épisodes.

    Graines : `seed` fixe `random`, `numpy` et le générateur de l'agent ; l'épisode `t`
    est réinitialisé avec ``env.reset(seed=episode_seed(seed, t))``.
    Si `eval_every` > 0, la politique gloutonne est évaluée sur `eval_episodes` épisodes
    tous les `eval_every` épisodes (sans exploration ni apprentissage).
    """
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(seed)
    disc = Discretizer(cfg.n_bins)
    agent = make_agent(cfg, rng)
    returns = np.zeros(episodes)
    steps = np.zeros(episodes, dtype=np.int32)
    success = np.zeros(episodes, dtype=bool)
    evals: list[tuple[int, float]] = []
    t0, c0 = time.perf_counter(), time.process_time()
    for ep in range(episodes):
        returns[ep], steps[ep], success[ep] = run_episode(
            env, agent, disc, cfg.epsilon(ep), cfg.alpha(ep), episode_seed(seed, ep)
        )
        if eval_every and (ep + 1) % eval_every == 0:
            evals.append((ep + 1, evaluate_greedy(agent.q, eval_episodes)["mean"]))
    env.close()
    return TrainResult(
        q=agent.q,
        returns=returns,
        steps=steps,
        success=success,
        evals=np.array(evals, dtype=float).reshape(-1, 2),
        seconds=time.perf_counter() - t0,
        cpu_seconds=time.process_time() - c0,
    )


def summarize(returns: np.ndarray, steps: np.ndarray, success: np.ndarray) -> dict:
    """Statistiques d'un lot d'épisodes d'évaluation."""
    return {
        "mean": float(returns.mean()),
        "std": float(returns.std()),
        "best": float(returns.max()),
        "worst": float(returns.min()),
        "success_rate": float(success.mean()),
        "mean_steps": float(steps.mean()),
    }


def evaluate_greedy(q: np.ndarray, episodes: int = 100, seed: int = EVAL_SEED, record: bool = False) -> dict:
    """Évalue la politique gloutonne ``argmax_a Q(s, a)`` (epsilon = 0, aucune mise à jour).

    Les épisodes utilisent les graines ``seed, seed + 1, ...`` : toutes les tables sont
    évaluées sur les mêmes états initiaux. Si `record`, la trajectoire (position,
    vitesse, action) du premier épisode est ajoutée au résultat.
    """
    env = make_env(seed)
    disc = Discretizer(q.shape[0])
    policy = q.argmax(axis=-1)
    returns, steps, success, traj = [], [], [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        total, n, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            a = int(policy[disc(obs)])
            if record and k == 0:
                traj.append((float(obs[0]), float(obs[1]), a))
            obs, r, terminated, truncated, _ = env.step(a)
            total, n = total + r, n + 1
        returns.append(total)
        steps.append(n)
        success.append(terminated)
    env.close()
    out = summarize(np.array(returns), np.array(steps), np.array(success))
    if record:
        out["trajectory"] = traj
    return out


def evaluate_random(episodes: int = 100, seed: int = EVAL_SEED, action_seed: int = 0) -> dict:
    """Évalue la politique aléatoire uniforme sur les mêmes états initiaux que `evaluate_greedy`."""
    env = make_env(seed)
    agent = RandomAgent(np.random.default_rng(action_seed))
    returns, steps, success = [], [], []
    for k in range(episodes):
        env.reset(seed=seed + k)
        total, n, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            _, r, terminated, truncated, _ = env.step(agent.act())
            total, n = total + r, n + 1
        returns.append(total)
        steps.append(n)
        success.append(terminated)
    env.close()
    return summarize(np.array(returns), np.array(steps), np.array(success))


def build_parser() -> argparse.ArgumentParser:
    """Options de la ligne de commande."""
    ap = argparse.ArgumentParser(
        description="Entraîne puis évalue un agent tabulaire sur MountainCar-v0 (Gymnasium)."
    )
    ap.add_argument("--algo", choices=[*ALGOS, "random"], default="qlearning")
    ap.add_argument("--episodes", type=int, default=10_000, help="épisodes d'entraînement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bins", type=int, default=12, help="cases N par dimension")
    ap.add_argument("--alpha-min", type=float, default=0.008)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--epsilon-min", type=float, default=0.01)
    ap.add_argument("--decay", type=float, default=100.0, help="décroissance de epsilon et alpha")
    ap.add_argument("--eval-episodes", type=int, default=100, help="épisodes d'évaluation gloutonne")
    ap.add_argument("--quick", action="store_true", help="démonstration rapide : 1 000 épisodes")
    ap.add_argument("--out", default=None, help="fichier .npy où enregistrer la table Q")
    ap.add_argument("--evaluate", default=None, metavar="QTABLE", help="évalue une table Q .npy existante")
    return ap


def main() -> None:
    """Point d'entrée : entraînement d'un agent, évaluation d'une table ou politique aléatoire."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if args.evaluate:
        print(json.dumps(evaluate_greedy(np.load(args.evaluate), args.eval_episodes), indent=2))
        return
    if args.algo == "random":
        print(json.dumps(evaluate_random(args.eval_episodes, action_seed=args.seed), indent=2))
        return
    episodes = 1_000 if args.quick else args.episodes
    cfg = AgentConfig(
        n_bins=args.n_bins,
        alpha_min=args.alpha_min,
        gamma=args.gamma,
        epsilon_min=args.epsilon_min,
        decay=args.decay,
        algo=args.algo,
    )
    log.info("Configuration : %s ; %d épisodes ; graine %d", asdict(cfg), episodes, args.seed)
    res = train(cfg, episodes, args.seed)
    log.info(
        "Entraînement : %.1f s ; moyenne des 100 derniers épisodes : %.2f ; réussite : %.0f %%",
        res.seconds,
        res.returns[-100:].mean(),
        100 * res.success[-100:].mean(),
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, res.q)
        log.info("Table Q enregistrée dans %s", args.out)
    print(json.dumps(evaluate_greedy(res.q, args.eval_episodes), indent=2))


if __name__ == "__main__":
    main()
