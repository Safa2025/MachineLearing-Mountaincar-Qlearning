"""Protocole expérimental : un hyperparamètre à la fois autour d'une référence, plusieurs graines.

Exemples
--------
    python src/experiments.py                      # protocole complet -> results/
    python src/experiments.py --quick --out results_quick
    python src/experiments.py --long --out results/long
    python src/experiments.py --only REF,SARSA --seeds 5 --out results_essai

Sorties écrites dans le dossier ``--out`` :

* ``runs.csv``         une ligne par entraînement (configuration, graine, métriques) ;
* ``summary.csv``      moyenne et écart-type entre graines par configuration ;
* ``comparisons.csv``  écart de chaque configuration à sa référence et test de permutation ;
* ``curves.npz``       courbes par épisode (récompense cumulée, pas, réussite, évaluations) ;
* ``qtables/``         table Q finale de chaque entraînement (.npy) ;
* ``meta.json``        protocole, versions, politique aléatoire, durée ;
* ``experiments_log.txt``  journal d'exécution.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from agents import AgentConfig, evaluate_greedy, evaluate_random, train
from env import REWARD_THRESHOLD

log = logging.getLogger("experiments")

REFERENCE = AgentConfig()  # N = 12, alpha_min = 0,008, gamma = 0,99, epsilon_min = 0,01, decay = 100
THRESHOLD = REWARD_THRESHOLD  # -110 : seuil de résolution de Gymnasium
WINDOW = 100  # fenêtre de la moyenne glissante (épisodes)
PLATEAU_FRACTION = 0.95  # critère de stabilisation : 95 % du gain final
EVAL_EPISODES = 100  # épisodes de l'évaluation gloutonne finale

# groupe -> {nom de la configuration : écarts par rapport à la référence}
GRID: dict[str, dict[str, dict]] = {
    "reference": {"REF": {}},
    "alpha": {
        "alpha_0.05": {"alpha_min": 0.05},
        "alpha_0.1": {"alpha_min": 0.1},
        "alpha_0.2": {"alpha_min": 0.2},
    },
    "gamma": {"gamma_0.9": {"gamma": 0.9}, "gamma_0.75": {"gamma": 0.75}, "gamma_0.55": {"gamma": 0.55}},
    "decay": {"decay_50": {"decay": 50.0}, "decay_25": {"decay": 25.0}, "decay_10": {"decay": 10.0}},
    "ablation": {
        "epsdecay_10": {"epsilon_decay": 10.0},  # décroissance rapide de epsilon seul
        "alphadecay_10": {"alpha_decay": 10.0},  # décroissance rapide de alpha seul
    },
    "epsilon": {"eps_0.05": {"epsilon_min": 0.05}, "eps_0.1": {"epsilon_min": 0.1}},
    "bins": {"N_10": {"n_bins": 10}, "N_20": {"n_bins": 20}, "N_40": {"n_bins": 40}},
    "algo": {
        "SARSA": {"algo": "sarsa"},
        "SARSA_alpha_0.05": {"algo": "sarsa", "alpha_min": 0.05},
    },
}
# configuration -> configuration à laquelle elle est comparée (par défaut : REF)
BASELINE_OF = {"SARSA_alpha_0.05": "alpha_0.05"}
LONG_CONFIGS = ("REF", "alpha_0.05", "SARSA")

PRESETS = {
    "full": {"episodes": 10_000, "seeds": 10, "eval_every": 500, "eval_episodes": 20},
    "quick": {"episodes": 1_000, "seeds": 2, "eval_every": 250, "eval_episodes": 20},
    "long": {"episodes": 50_000, "seeds": 5, "eval_every": 2_500, "eval_episodes": 100},
}


def rolling(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Moyenne glissante sur `window` épisodes (fenêtres complètes uniquement).

    Calculée par sommes cumulées : exacte pour des récompenses entières.
    """
    csum = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    return (csum[window:] - csum[:-window]) / window


def first_episode(mask: np.ndarray, offset: int = WINDOW) -> float:
    """Premier épisode (numéroté à partir de 1) où `mask` est vrai, sinon NaN.

    `offset` vaut `WINDOW` pour une moyenne glissante (fin de la première fenêtre)
    et 1 pour une série par épisode.
    """
    idx = np.flatnonzero(mask)
    return float(idx[0] + offset) if idx.size else float("nan")


def convergence_metrics(returns: np.ndarray, success: np.ndarray) -> dict:
    """Critères de convergence calculés sur la courbe d'entraînement d'une graine.

    * ``ep_first_success`` : premier épisode où le drapeau est atteint ;
    * ``ep_to_threshold``  : premier épisode où la moyenne glissante sur 100 épisodes
      atteint le seuil de -110 (critère de résolution) ;
    * ``ep_to_plateau``    : premier épisode où la moyenne glissante atteint 95 % du
      gain final, le niveau final étant la moyenne des 10 % derniers épisodes
      (critère de stabilisation, utile quand -110 n'est pas atteint).
    """
    roll = rolling(returns)
    tail = max(WINDOW, returns.size // 10)
    final_level = float(returns[-tail:].mean())
    plateau = float("nan")
    if final_level > -199.5:  # un apprentissage a eu lieu
        plateau = first_episode(roll >= -200.0 + PLATEAU_FRACTION * (final_level + 200.0))
    return {
        "train_mean": float(returns.mean()),
        "train_final_level": final_level,
        "train_last100": float(returns[-WINDOW:].mean()),
        "train_best_rolling100": float(roll.max()),
        "train_success_rate": float(success.mean()),
        "train_success_last100": float(success[-WINDOW:].mean()),
        "ep_first_success": first_episode(success, offset=1),
        "ep_to_threshold": first_episode(roll >= THRESHOLD),
        "ep_to_plateau": plateau,
    }


def run_job(job: dict) -> dict:
    """Entraîne puis évalue une configuration pour une graine ; met le résultat en cache."""
    cache = Path(job["cache"])
    key = json.dumps({k: job[k] for k in ("cfg", "seed", "episodes", "eval_every", "eval_episodes")})
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data["key"].item() == key:
                return {"config": job["config"], "seed": job["seed"], "cached": True}
    cfg = AgentConfig(**job["cfg"])
    res = train(cfg, job["episodes"], job["seed"], job["eval_every"], job["eval_episodes"])
    ev = evaluate_greedy(res.q, EVAL_EPISODES)
    row = {
        "group": job["group"],
        "config": job["config"],
        "seed": job["seed"],
        **asdict(cfg),
        "episodes": job["episodes"],
        "eval_mean": ev["mean"],
        "eval_std": ev["std"],
        "eval_best": ev["best"],
        "eval_worst": ev["worst"],
        "eval_success": ev["success_rate"],
        "eval_steps": ev["mean_steps"],
        **convergence_metrics(res.returns, res.success),
        "env_steps": int(res.steps.sum()),
        "seconds": res.seconds,
        "cpu_seconds": res.cpu_seconds,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        key=key,
        row=json.dumps(row),
        returns=res.returns.astype(np.float32),
        steps=res.steps,
        success=res.success,
        evals=res.evals,
        q=res.q,
    )
    os.replace(tmp, cache)
    return {"config": job["config"], "seed": job["seed"], "cached": False}


def build_jobs(out: Path, protocol: dict, only: set[str] | None = None) -> list[dict]:
    """Liste des entraînements, ordonnée par graine puis par configuration.

    L'ordre par graine répartit les configurations dans le temps : la charge de la
    machine affecte ainsi toutes les configurations de la même façon.
    """
    configs = [
        (group, name, replace(REFERENCE, **mods))
        for group, members in GRID.items()
        for name, mods in members.items()
        if not only or name in only
    ]
    jobs = []
    for seed in range(protocol["seeds"]):
        for group, name, cfg in configs:
            jobs.append(
                {
                    "group": group,
                    "config": name,
                    "cfg": asdict(cfg),
                    "seed": seed,
                    "episodes": protocol["episodes"],
                    "eval_every": protocol["eval_every"],
                    "eval_episodes": protocol["eval_episodes"],
                    "cache": str(out / "_cache" / f"{name}_seed{seed}.npz"),
                }
            )
    return jobs


def permutation_pvalue(x: np.ndarray, y: np.ndarray, max_exact: int = 200_000) -> float:
    """Test de permutation bilatéral sur la différence des moyennes de deux groupes.

    Exact (toutes les partitions) si leur nombre ne dépasse pas `max_exact`, sinon
    estimé par 100 000 permutations aléatoires à graine fixe.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    n, total = x.size, pooled.sum()
    observed = abs(x.mean() - y.mean())
    if math.comb(pooled.size, n) <= max_exact:
        idx = np.array(list(itertools.combinations(range(pooled.size), n)))
        sums = pooled[idx].sum(axis=1)
    else:
        rng = np.random.default_rng(0)
        sums = np.array([rng.permutation(pooled)[:n].sum() for _ in range(100_000)])
    diffs = np.abs(sums / n - (total - sums) / (pooled.size - n))
    return float((diffs >= observed - 1e-12).mean())


def compare(df: pd.DataFrame) -> pd.DataFrame:
    """Compare chaque configuration à sa référence sur le score glouton par graine.

    Un écart est déclaré significatif s'il dépasse le plus grand des deux
    écarts-types entre graines ET si le test de permutation donne p < 0,05.
    """
    rows = []
    for name in df["config"].unique():
        base = BASELINE_OF.get(name, "REF")
        if name == base or base not in set(df["config"]):
            continue
        x = df.loc[df.config == name, "eval_mean"].to_numpy()
        y = df.loc[df.config == base, "eval_mean"].to_numpy()
        diff = float(x.mean() - y.mean())
        sd_x = float(x.std(ddof=1)) if x.size > 1 else float("nan")
        sd_y = float(y.std(ddof=1)) if y.size > 1 else float("nan")
        se = math.sqrt(sd_x**2 / x.size + sd_y**2 / y.size) if x.size > 1 and y.size > 1 else float("nan")
        p = permutation_pvalue(x, y) if x.size > 1 and y.size > 1 else float("nan")
        rows.append(
            {
                "config": name,
                "baseline": base,
                "diff": diff,
                "sd_config": sd_x,
                "sd_baseline": sd_y,
                "welch_t": diff / se if se and se > 0 else float("nan"),
                "p_permutation": p,
                "significant": bool(abs(diff) > max(sd_x, sd_y) and p < 0.05),
            }
        )
    return pd.DataFrame(rows)


def aggregate(out: Path, jobs: list[dict]) -> pd.DataFrame:
    """Assemble le cache : runs.csv, summary.csv, comparisons.csv, curves.npz et tables Q."""
    (out / "qtables").mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}
    for job in jobs:
        with np.load(job["cache"], allow_pickle=False) as data:
            rows.append(json.loads(data["row"].item()))
            for key in ("returns", "steps", "success", "evals"):
                values = data[key].astype(np.int16) if key == "steps" else data[key]
                curves.setdefault(f"{job['config']}__{key}", []).append(values)
            np.save(out / "qtables" / f"{job['config']}_seed{job['seed']}.npy", data["q"])
    df = pd.DataFrame(rows)
    order = {name: k for k, name in enumerate(n for members in GRID.values() for n in members)}
    df = (
        df.assign(_order=df["config"].map(order))
        .sort_values(["_order", "seed"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    df.to_csv(out / "runs.csv", index=False)
    np.savez_compressed(out / "curves.npz", **{k: np.array(v) for k, v in curves.items()})
    summary = (
        df.groupby(["group", "config"], sort=False)
        .agg(
            seeds=("seed", "count"),
            eval_mean=("eval_mean", "mean"),
            eval_mean_sd=("eval_mean", "std"),
            eval_median_seed=("eval_mean", "median"),
            eval_best_seed=("eval_mean", "max"),
            eval_worst_seed=("eval_mean", "min"),
            eval_success=("eval_success", "mean"),
            seeds_solved_eval=("eval_mean", lambda x: int((x >= THRESHOLD).sum())),
            train_final_level=("train_final_level", "mean"),
            train_final_level_sd=("train_final_level", "std"),
            train_best_rolling100=("train_best_rolling100", "mean"),
            train_success_rate=("train_success_rate", "mean"),
            ep_first_success=("ep_first_success", "mean"),
            ep_to_plateau=("ep_to_plateau", "mean"),
            seeds_reaching_threshold=("ep_to_threshold", lambda x: int(x.notna().sum())),
            ep_to_threshold=("ep_to_threshold", "mean"),
            env_steps=("env_steps", "mean"),
            cpu_seconds=("cpu_seconds", "mean"),
            seconds=("seconds", "mean"),
        )
        .round(3)
    )
    summary.to_csv(out / "summary.csv")
    compare(df).round(4).to_csv(out / "comparisons.csv", index=False)
    return summary


def random_baseline(seeds: int) -> dict:
    """Politique aléatoire : 100 épisodes d'évaluation par graine d'actions."""
    per_seed = [evaluate_random(EVAL_EPISODES, action_seed=s) for s in range(seeds)]
    means = np.array([r["mean"] for r in per_seed])
    return {
        "mean": float(means.mean()),
        "sd_between_seeds": float(means.std(ddof=1)) if seeds > 1 else 0.0,
        "success_rate": float(np.mean([r["success_rate"] for r in per_seed])),
        "best_episode": float(max(r["best"] for r in per_seed)),
        "per_seed_mean": [float(m) for m in means],
        "episodes_per_seed": EVAL_EPISODES,
    }


def build_parser() -> argparse.ArgumentParser:
    """Options de la ligne de commande."""
    ap = argparse.ArgumentParser(description="Lance les expériences (hyperparamètres, graines, SARSA).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="démonstration : 1 000 épisodes, 2 graines")
    mode.add_argument(
        "--long", action="store_true", help="50 000 épisodes, 5 graines : REF, alpha_0.05, SARSA"
    )
    ap.add_argument("--episodes", type=int, default=None, help="épisodes par entraînement")
    ap.add_argument("--seeds", type=int, default=None, help="nombre de graines (0 à seeds - 1)")
    ap.add_argument("--eval-every", type=int, default=None, help="période des évaluations gloutonnes")
    ap.add_argument("--only", default="", help="sous-ensemble de configurations, ex. REF,SARSA")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="results", help="dossier de sortie")
    return ap


def main() -> None:
    """Exécute le protocole demandé et écrit les résultats."""
    args = build_parser().parse_args()
    protocol = dict(PRESETS["quick" if args.quick else "long" if args.long else "full"])
    for name in ("episodes", "seeds", "eval_every"):
        if getattr(args, name) is not None:
            protocol[name] = getattr(args, name)
    only = set(args.only.split(",")) if args.only else (set(LONG_CONFIGS) if args.long else None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out / "experiments_log.txt", mode="w", encoding="utf-8"),
        ],
    )
    jobs = build_jobs(out, protocol, only)
    log.info(
        "%d entraînements : %d configurations x %d graines, %d épisodes chacun, %d processus",
        len(jobs),
        len(jobs) // protocol["seeds"],
        protocol["seeds"],
        protocol["episodes"],
        args.workers,
    )
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        for k, done in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), start=1):
            log.info(
                "[%d/%d] %s graine %d%s (%.0f s écoulées)",
                k,
                len(jobs),
                done["config"],
                done["seed"],
                " (cache)" if done["cached"] else "",
                time.perf_counter() - t0,
            )
    summary = aggregate(out, jobs)
    import gymnasium
    import matplotlib

    meta = {
        "protocol": protocol,
        "configs": list(dict.fromkeys(j["config"] for j in jobs)),
        "threshold": THRESHOLD,
        "window": WINDOW,
        "plateau_fraction": PLATEAU_FRACTION,
        "eval_episodes": EVAL_EPISODES,
        "random_baseline": random_baseline(protocol["seeds"]),
        "reference": asdict(REFERENCE),
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "workers": args.workers,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(out / "_cache", ignore_errors=True)
    log.info("Politique aléatoire : %s", meta["random_baseline"])
    log.info("Terminé en %.0f s. Résumé :\n%s", meta["wall_seconds"], summary.to_string())


if __name__ == "__main__":
    main()
