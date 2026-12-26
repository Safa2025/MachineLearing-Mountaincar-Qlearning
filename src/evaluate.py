"""Évaluation gloutonne (epsilon = 0) d'une Q-table et baseline aléatoire."""

from __future__ import annotations

import argparse
import json

import numpy as np

from env_utils import discretize, make_bins, make_env

EVAL_SEED = 10_000  # graines d'évaluation disjointes de celles d'entraînement


def run_greedy(q: np.ndarray, episodes: int = 100, seed: int = EVAL_SEED, record: bool = False) -> dict:
    """Joue `episodes` épisodes avec la politique argmax Q ; renvoie les statistiques.

    Si `record`, renvoie aussi la trajectoire (position, vitesse, action) du 1er épisode.
    """
    env = make_env(seed)
    bins = make_bins(q.shape[0])
    returns, steps, success, traj = [], [], [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        total, n, done, term = 0.0, 0, False, False
        while not done:
            a = int(np.argmax(q[discretize(obs, bins)]))
            if record and k == 0:
                traj.append((float(obs[0]), float(obs[1]), a))
            obs, r, term, trunc, _ = env.step(a)
            total, n, done = total + r, n + 1, term or trunc
        returns.append(total)
        steps.append(n)
        success.append(term)
    env.close()
    out = summarize(np.array(returns), np.array(steps), np.array(success))
    if record:
        out["trajectory"] = traj
    return out


def run_random(episodes: int = 100, seed: int = EVAL_SEED) -> dict:
    """Baseline : actions uniformément aléatoires."""
    env = make_env(seed)
    returns, steps, success = [], [], []
    for k in range(episodes):
        env.reset(seed=seed + k)
        total, n, done, term = 0.0, 0, False, False
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            total, n, done = total + r, n + 1, term or trunc
        returns.append(total)
        steps.append(n)
        success.append(term)
    env.close()
    return summarize(np.array(returns), np.array(steps), np.array(success))


def summarize(returns: np.ndarray, steps: np.ndarray, success: np.ndarray) -> dict:
    """Statistiques d'évaluation."""
    return {
        "mean": float(returns.mean()),
        "std": float(returns.std()),
        "best": float(returns.max()),
        "success_rate": float(success.mean()),
        "mean_steps": float(steps.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Évalue une Q-table (.npy) en mode glouton.")
    ap.add_argument("qtable", help="chemin vers un fichier .npy")
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    print(json.dumps(run_greedy(np.load(args.qtable), args.episodes), indent=2))


if __name__ == "__main__":
    main()
