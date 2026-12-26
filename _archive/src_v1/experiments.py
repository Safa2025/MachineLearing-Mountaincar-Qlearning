"""Lance toutes les expériences. Usage : python src/experiments.py [--episodes 10000] [--seeds 5] [--replica]"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import agents

BASE = dict(algo="qlearning", n_bins=20, alpha=0.1, gamma=0.99,
            eps_start=1.0, eps_min=0.01, eps_decay=0.9995)
CONFIGS = {
    "E0_reference_QL": {}, "E0_SARSA": {"algo": "sarsa"},
    "E1_alpha_0.008": {"alpha": 0.008}, "E1_alpha_0.05": {"alpha": 0.05}, "E1_alpha_0.2": {"alpha": 0.2},
    "E2_gamma_0.55": {"gamma": 0.55}, "E2_gamma_0.9": {"gamma": 0.9},
    "E3_eps_decay_0.999": {"eps_decay": 0.999}, "E3_eps_decay_0.9999": {"eps_decay": 0.9999},
    "E4_bins_10": {"n_bins": 10}, "E4_bins_12": {"n_bins": 12}, "E4_bins_40": {"n_bins": 40},
}


def run(job):
    name, seed, episodes, replica = job
    p = dict(BASE); p.update(CONFIGS[name])
    t0 = time.time()
    Q, rew, succ, backend = agents.train(episodes=episodes, seed=seed, force_replica=replica, **p)
    m, sd, sr = agents.evaluate(Q, p["n_bins"], force_replica=replica)
    conv = np.convolve(rew, np.ones(100) / 100, mode="valid")
    hit = np.where(conv >= -110)[0]
    row = dict(config=name, seed=seed, backend=backend, eval_mean=m, eval_std=sd, eval_success=sr,
               train_last200=rew[-200:].mean(),
               episodes_to_110=(int(hit[0]) + 100 if len(hit) else np.nan),
               seconds=time.time() - t0)
    return row, rew, Q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--replica", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(n, s, a.episodes, a.replica) for n in CONFIGS for s in range(a.seeds)]
    with Pool() as pool:
        out = pool.map(run, jobs)
    df = pd.DataFrame([o[0] for o in out]); df.to_csv(f"{a.out}/runs.csv", index=False)
    curves = {}
    for row, rew, _ in out:
        curves.setdefault(row["config"], []).append(rew)
    np.savez_compressed(f"{a.out}/curves.npz", **{k: np.array(v) for k, v in curves.items()})
    qs = {f"{o[0]['config']}__{o[0]['seed']}": o[2] for o in out
          if o[0]["config"] in ("E0_reference_QL", "E0_SARSA") and o[0]["seed"] == 0}
    np.savez_compressed(f"{a.out}/q_tables.npz", **qs)
    with open(f"{a.out}/random_baseline.txt", "w") as f:
        f.write(str(agents.random_baseline(force_replica=a.replica)))
    summ = df.groupby("config").agg(
        eval_mean=("eval_mean", "mean"), eval_mean_std=("eval_mean", "std"),
        eval_best=("eval_mean", "max"), success=("eval_success", "mean"),
        train_last200=("train_last200", "mean"),
        episodes_to_110=("episodes_to_110", "mean"), reached=("episodes_to_110", lambda x: x.notna().sum()),
        seconds=("seconds", "mean")).round(2)
    summ.to_csv(f"{a.out}/summary.csv"); print(summ)
