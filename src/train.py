"""Boucle d'entraînement Q-learning / SARSA sur MountainCar-v0."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from env_utils import discretize, make_bins, make_env, set_global_seed
from evaluate import run_greedy
from q_learning import AgentConfig, TabularAgent

log = logging.getLogger("train")


def train(cfg: AgentConfig, episodes: int, seed: int, eval_every: int = 0, eval_episodes: int = 20) -> dict:
    """Entraîne un agent ; renvoie Q-table, récompenses, succès, pas et évaluations.

    Graines : `seed` pour numpy/random et l'espace d'actions, `seed*100003+ep` pour
    chaque reset (états initiaux reproductibles et différents d'un épisode à l'autre).
    """
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(seed)
    bins = make_bins(cfg.n_bins)
    agent = TabularAgent(cfg, rng)
    rewards = np.zeros(episodes)
    steps = np.zeros(episodes, dtype=np.int32)
    success = np.zeros(episodes, dtype=bool)
    evals: list[tuple[int, float]] = []
    t0 = time.perf_counter()
    for ep in range(episodes):
        eps, alpha = agent.epsilon(ep), agent.alpha(ep)
        obs, _ = env.reset(seed=seed * 100_003 + ep)
        s = discretize(obs, bins)
        a = agent.act(s, eps)
        total, n, done, term = 0.0, 0, False, False
        while not done:
            obs, r, term, trunc, _ = env.step(a)
            s2 = discretize(obs, bins)
            a2 = agent.act(s2, eps)
            agent.update(s, a, r, s2, a2, term, alpha)
            s, a = s2, a2
            total, n, done = total + r, n + 1, term or trunc
        rewards[ep], steps[ep], success[ep] = total, n, term
        if eval_every and (ep + 1) % eval_every == 0:
            evals.append((ep + 1, run_greedy(agent.q, eval_episodes)["mean"]))
    env.close()
    return {
        "q": agent.q,
        "rewards": rewards,
        "steps": steps,
        "success": success,
        "evals": np.array(evals),
        "seconds": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Entraîne un agent tabulaire.")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bins", type=int, default=12)
    ap.add_argument("--alpha-min", type=float, default=0.008)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--epsilon-min", type=float, default=0.01)
    ap.add_argument("--decay", type=float, default=100.0)
    ap.add_argument("--algo", choices=["qlearning", "sarsa"], default="qlearning")
    ap.add_argument("--out", default="results/qtable.npy")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = AgentConfig(args.n_bins, args.alpha_min, args.gamma, args.epsilon_min, args.decay, args.algo)
    log.info("Configuration : %s, %d épisodes, graine %d", asdict(cfg), args.episodes, args.seed)
    res = train(cfg, args.episodes, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, res["q"])
    log.info(
        "Fini en %.1f s ; moyenne des 100 derniers épisodes : %.2f ; Q-table -> %s",
        res["seconds"],
        res["rewards"][-100:].mean(),
        args.out,
    )
    log.info("Évaluation gloutonne : %s", run_greedy(res["q"]))


if __name__ == "__main__":
    main()
