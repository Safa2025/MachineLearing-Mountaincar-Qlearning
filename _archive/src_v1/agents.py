"""Agents TD tabulaires : Q-Learning (hors politique) et SARSA (en politique).

Q(S,A) <- Q(S,A) + alpha [R + gamma * cible - Q(S,A)]
 - Q-Learning : cible = max_a' Q(S',a')
 - SARSA      : cible = Q(S',A')
Q(terminal, .) = 0 (convention du cours).
"""
import random
import numpy as np
from env import make_env, POS_MIN, POS_MAX, VEL_MIN, VEL_MAX


def discretize(pos, vel, n_pos, n_vel):
    i = int((pos - POS_MIN) / (POS_MAX - POS_MIN) * n_pos)
    j = int((vel - VEL_MIN) / (VEL_MAX - VEL_MIN) * n_vel)
    return min(max(i, 0), n_pos - 1), min(max(j, 0), n_vel - 1)


def eps_greedy(q_row, eps, rng):
    if rng.random() < eps:
        return rng.randrange(3)
    best = max(q_row)
    return rng.choice([a for a in range(3) if q_row[a] == best])


def train(algo="qlearning", episodes=10000, n_bins=20, alpha=0.1, gamma=0.99,
          eps_start=1.0, eps_min=0.01, eps_decay=0.9995, seed=0, force_replica=False):
    env, backend = make_env(seed, force_replica)
    rng = random.Random(seed)
    Q = np.zeros((n_bins, n_bins, 3))
    eps = eps_start
    rewards = np.zeros(episodes)
    successes = np.zeros(episodes, dtype=bool)
    for ep in range(episodes):
        pos, vel = env.reset(seed=seed * 100003 + ep)
        s = discretize(pos, vel, n_bins, n_bins)
        a = eps_greedy(Q[s], eps, rng)
        total, done = 0.0, False
        while not done:
            (pos, vel), r, term, trunc = env.step(a)
            s2 = discretize(pos, vel, n_bins, n_bins)
            a2 = eps_greedy(Q[s2], eps, rng)
            if term:
                target = 0.0
            elif algo == "qlearning":
                target = Q[s2].max()
            else:
                target = Q[s2][a2]
            Q[s][a] += alpha * (r + gamma * target - Q[s][a])
            s, a, total = s2, a2, total + r
            done = term or trunc
        eps = max(eps_min, eps * eps_decay)
        rewards[ep], successes[ep] = total, term
    return Q, rewards, successes, backend


def evaluate(Q, n_bins=20, episodes=100, seed=12345, force_replica=False):
    env, _ = make_env(seed, force_replica)
    tot = []
    for ep in range(episodes):
        pos, vel = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            s = discretize(pos, vel, n_bins, n_bins)
            (pos, vel), r, term, trunc = env.step(int(np.argmax(Q[s])))
            total += r
            done = term or trunc
        tot.append(total)
    tot = np.array(tot)
    return tot.mean(), tot.std(), float((tot > -200).mean())


def random_baseline(episodes=100, seed=0, force_replica=False):
    env, _ = make_env(seed, force_replica)
    rng = random.Random(seed)
    tot = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            _, r, term, trunc = env.step(rng.randrange(3))
            total += r
            done = term or trunc
        tot.append(total)
    return float(np.mean(tot))
