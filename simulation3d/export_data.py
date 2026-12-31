"""Export autonome : ne modifie ni les agents ni les résultats du projet."""
import csv
import json
import sys
from pathlib import Path

import gymnasium
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import env as mc
import agents as ag
from experiments import rolling

R = HERE.parent / "results"
OUT = HERE / "data"
KEYS = [0, 10, 100, 500, 1000, 2000, 5000, 10000]
CFG = ag.AgentConfig()
DISC = mc.Discretizer(CFG.n_bins)



class Recorder(ag.QLearningAgent):
    def act(self, s, epsilon):
        # Même tirage que TabularAgent.act ; compter la branche, pas l'action.
        if self.rng.random() < epsilon:
            self.random_count += 1
            return int(self.rng.integers(mc.N_ACTIONS))
        return self.greedy(s)

    def update(self, s, a, r, s2, a2, terminated, alpha):
        self.step += 1
        if self.watch and self.step == 20:
            before = float(self.q[s][a])
            best = self.bootstrap(s2, None)
            target = r + self.cfg.gamma * best
            delta = super().update(s, a, r, s2, a2, terminated, alpha)
            self.notes.append(dict(episode=self.ep, step=self.step, alpha=alpha, s=s, a=a, r=r,
                                   s2=s2, before=before, best=best, target=target,
                                   delta=delta, after=float(self.q[s][a])))
            return delta
        return super().update(s, a, r, s2, a2, terminated, alpha)


def trajectory(q=None, seed=ag.EVAL_SEED, random_seed=None):
    env = mc.make_env(seed)
    obs, _ = env.reset(seed=seed)
    start = float(env.unwrapped.state[0])
    rng = np.random.default_rng(random_seed)
    path, total = [], 0
    while True:
        a = (int(q[DISC(obs)].argmax()) if q is not None else
             2 if random_seed is None else int(rng.integers(3)))
        path.append([*map(float, obs), a])
        obs, reward, done, cut, _ = env.step(a)
        total += reward
        if done or cut:
            path.append([*map(float, obs), None])
            env.close()
            return dict(seed=seed, start=start, path=path, reward=total, success=done)


def training():
    """Rejouer REF : les évaluations intermédiaires n’affectent pas le générateur."""
    ag.set_global_seed(0)
    env = mc.make_env(0)
    agent = Recorder(CFG, np.random.default_rng(0))
    agent.notes = []
    tables = {0: agent.q.copy()}
    returns, eps, counts, alphas = [], [], [], []
    for t in range(KEYS[-1]):
        agent.ep, agent.watch = t+1, t+1 in KEYS
        agent.step = agent.random_count = 0
        eps.append(CFG.epsilon(t))
        alphas.append(CFG.alpha(t))
        reward, _, _ = ag.run_episode(env, agent, DISC, eps[-1], alphas[-1],
                                      mc.episode_seed(0, t))
        returns.append(int(reward))
        counts.append(agent.random_count)
        if agent.watch:
            tables[t+1] = agent.q.copy()
    env.close()
    np.testing.assert_array_equal(returns, np.load(R/"curves.npz")["REF__returns"][0])
    np.testing.assert_array_equal(agent.q, np.load(R/"qtables/REF_seed0.npy"))
    trials = [trajectory(agent.q, ag.EVAL_SEED+k) for k in range(100)]
    replay = next((r["seed"] for r in trials if r["success"]), ag.EVAL_SEED)
    snaps = [dict(episode=e, q=q.tolist(), **trajectory(q, replay)) for e,q in tables.items()]
    return dict(snapshots=snaps, transitions=agent.notes, rewards=returns,
                rolling=[None]*99+rolling(np.array(returns)).tolist(),
                epsilon=eps, alpha=alphas, exploration=counts, right=trajectory(seed=replay),
                ghosts=[trajectory(seed=replay, random_seed=k) for k in range(4)],
                trials=trials)


def rows(name):
    with (R/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def assemble():
    data = training()
    meta = json.loads((R/"meta.json").read_text(encoding="utf8"))
    runs = rows("runs.csv")
    summary = {}
    for row in rows("summary.csv"):
        name = row["config"]
        group = [r for r in runs if r["config"] == name]
        best = max(group, key=lambda r: float(r["eval_mean"]))
        assert abs(float(best["eval_mean"])-float(row["eval_best_seed"])) < .001
        summary[name] = dict(seed=int(best["seed"]), **{k:float(row[k]) for k in
            ["eval_mean","eval_mean_sd","eval_best_seed","eval_success","seeds"]})
    ref = np.load(R/"curves.npz")["REF__returns"][0]
    q = np.load(R/"qtables/REF_seed0.npy")
    ref_run = next(r for r in runs if r["config"]=="REF" and r["seed"]=="0")
    assert np.isclose(ag.evaluate_greedy(q)["mean"], float(ref_run["eval_mean"]))
    assert np.isclose(ref.mean(), float(ref_run["train_mean"]))
    data.update(summary=summary, random=meta["random_baseline"], reference=meta["reference"],
        referenceRewards=ref.tolist(), archiveGym=meta["gymnasium"], gym=gymnasium.__version__,
        edges=[DISC.pos_edges,DISC.vel_edges], threshold=meta["threshold"], evaluation=ag.evaluate_greedy(q),
        params=dict(N=CFG.n_bins, alpha_min=CFG.alpha_min, gamma=CFG.gamma, initial=1,
            decay=CFG.decay, minimum=CFG.epsilon_min, episodes=KEYS[-1], seed=0,
            position=[mc.POS_MIN,mc.POS_MAX], velocity=[mc.VEL_MIN,mc.VEL_MAX],
            limit=mc.MAX_EPISODE_STEPS, goal=mc.GOAL_POSITION, start=[mc.START_LOW,mc.START_HIGH]))
    raw = json.dumps(data, allow_nan=False, separators=(",",":"))
    (OUT/"sim_data.json").write_text(raw, encoding="utf8")
    (OUT/"sim_data.js").write_text("window.DATA="+raw+";", encoding="utf8")
    print(summary["REF"], [s["reward"] for s in data["snapshots"]])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    assemble()
