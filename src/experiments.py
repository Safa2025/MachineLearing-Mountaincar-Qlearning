"""Balayages d'hyperparamètres (un facteur à la fois) et multi-graines.

Usage :
    python src/experiments.py                       # protocole complet (10 000 épisodes, 5 graines)
    python src/experiments.py --quick               # démonstration rapide (300 épisodes, 2 graines)
    python src/experiments.py --episodes 30000 --eval-every 2500 \
        --only REF,alpha_0.05,SARSA --out results/long
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import run_greedy, run_random
from q_learning import AgentConfig
from train import train

log = logging.getLogger("experiments")
REFERENCE = AgentConfig()  # N=12, alpha_min=0.008, gamma=0.99, eps_min=0.01, decay=100
THRESHOLD = -110.0
WINDOW = 100

# groupe -> {nom: modifications par rapport à la référence}
GRID: dict[str, dict[str, dict]] = {
    "reference": {"REF": {}},
    "alpha": {
        "alpha_0.05": {"alpha_min": 0.05},
        "alpha_0.1": {"alpha_min": 0.1},
        "alpha_0.2": {"alpha_min": 0.2},
    },
    "gamma": {"gamma_0.9": {"gamma": 0.9}, "gamma_0.75": {"gamma": 0.75}, "gamma_0.55": {"gamma": 0.55}},
    "decay": {"decay_50": {"decay": 50.0}, "decay_25": {"decay": 25.0}, "decay_10": {"decay": 10.0}},
    "epsilon": {"eps_0.05": {"epsilon_min": 0.05}, "eps_0.1": {"epsilon_min": 0.1}},
    "bins": {"N_8": {"n_bins": 8}, "N_20": {"n_bins": 20}, "N_40": {"n_bins": 40}},
    "algo": {"SARSA": {"algo": "sarsa"}},
}


def rolling(x: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """Moyenne glissante (fenêtre complète uniquement)."""
    return np.convolve(x, np.ones(w) / w, mode="valid")


def first_episode(mask: np.ndarray) -> float:
    """Premier épisode (1-indexé, fin de fenêtre) où `mask` est vrai, sinon NaN."""
    idx = np.flatnonzero(mask)
    return float(idx[0] + WINDOW) if idx.size else float("nan")


def run_job(job: tuple) -> dict:
    """Entraîne puis évalue une configuration pour une graine."""
    group, name, cfg, seed, episodes, eval_every = job
    res = train(cfg, episodes, seed, eval_every=eval_every)
    ev = run_greedy(res["q"], 100)
    roll = rolling(res["rewards"])
    final = roll[-1]
    plateau = first_episode(roll >= -200 + 0.95 * (final + 200)) if final > -200 else float("nan")
    row = {
        "group": group,
        "config": name,
        "seed": seed,
        **asdict(cfg),
        "eval_mean": ev["mean"],
        "eval_std": ev["std"],
        "eval_best": ev["best"],
        "eval_success": ev["success_rate"],
        "eval_steps": ev["mean_steps"],
        "train_last100": float(res["rewards"][-100:].mean()),
        "train_best_rolling100": float(roll.max()),
        "train_success_last100": float(res["success"][-100:].mean()),
        "ep_to_threshold": first_episode(roll >= THRESHOLD),
        "ep_to_plateau": plateau,
        "seconds": res["seconds"],
    }
    return {
        "row": row,
        "rewards": res["rewards"],
        "steps": res["steps"],
        "success": res["success"],
        "evals": res["evals"],
        "q": res["q"],
    }


def build_jobs(episodes: int, seeds: int, eval_every: int, only: set[str] | None = None) -> list[tuple]:
    """Liste des tâches (groupe, nom, config, graine, épisodes, eval_every)."""
    jobs = []
    for group, configs in GRID.items():
        for name, mods in configs.items():
            if only and name not in only:
                continue
            for seed in range(seeds):
                jobs.append((group, name, replace(REFERENCE, **mods), seed, episodes, eval_every))
    return jobs


def save(out: Path, results: list[dict]) -> pd.DataFrame:
    """Écrit runs.csv, summary.csv, courbes (.npz) et Q-tables (.npy)."""
    (out / "qtables").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r["row"] for r in results])
    df.to_csv(out / "runs.csv", index=False)
    curves: dict[str, list] = {}
    for r in results:
        name = r["row"]["config"]
        for key in ("rewards", "steps", "success", "evals"):
            curves.setdefault(f"{name}__{key}", []).append(r[key])
        np.save(out / "qtables" / f"{name}_seed{r['row']['seed']}.npy", r["q"])
    np.savez_compressed(out / "curves.npz", **{k: np.array(v) for k, v in curves.items()})
    summ = (
        df.groupby(["group", "config"], sort=False)
        .agg(
            eval_mean=("eval_mean", "mean"),
            eval_mean_sd=("eval_mean", "std"),
            eval_best_seed=("eval_mean", "max"),
            eval_success=("eval_success", "mean"),
            eval_steps=("eval_steps", "mean"),
            train_last100=("train_last100", "mean"),
            train_best_rolling100=("train_best_rolling100", "mean"),
            ep_to_threshold=("ep_to_threshold", "mean"),
            seeds_reaching_threshold=("ep_to_threshold", lambda x: int(x.notna().sum())),
            ep_to_plateau=("ep_to_plateau", "mean"),
            seconds=("seconds", "mean"),
        )
        .round(2)
    )
    summ.to_csv(out / "summary.csv")
    return summ


def main() -> None:
    ap = argparse.ArgumentParser(description="Lance toutes les expériences.")
    ap.add_argument("--episodes", type=int, default=10_000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="300 épisodes, 2 graines")
    ap.add_argument("--only", default="", help="sous-ensemble de configurations, ex. REF,SARSA")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.seeds, args.eval_every = 300, 2, 100
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(
        args.episodes, args.seeds, args.eval_every, set(args.only.split(",")) if args.only else None
    )
    log.info("%d entraînements (%d épisodes chacun)", len(jobs), args.episodes)
    with Pool(args.workers) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    summ = save(out, results)
    rand = run_random(100)
    import gymnasium

    meta = {
        "episodes": args.episodes,
        "seeds": args.seeds,
        "eval_every": args.eval_every,
        "threshold": THRESHOLD,
        "window": WINDOW,
        "random_baseline": rand,
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "reference": asdict(REFERENCE),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Baseline aléatoire : %s", rand)
    print(summ.to_string())


if __name__ == "__main__":
    main()
