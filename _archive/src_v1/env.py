"""Environnement MountainCar-v0.

Utilise Gymnasium si disponible. Sinon, bascule sur une réplique de la dynamique
officielle (mêmes équations, bornes, récompense -1 par pas, limite de 200 pas).
"""
import math, random

try:
    import gymnasium as gym
    HAS_GYM = True
except ImportError:
    HAS_GYM = False

POS_MIN, POS_MAX = -1.2, 0.6
VEL_MIN, VEL_MAX = -0.07, 0.07
GOAL_POS = 0.5
FORCE, GRAVITY = 0.001, 0.0025
MAX_STEPS = 200


class MountainCarReplica:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.pos = self.vel = 0.0
        self.t = 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.pos = self.rng.uniform(-0.6, -0.4)
        self.vel, self.t = 0.0, 0
        return (self.pos, self.vel)

    def step(self, action):
        v = self.vel + (action - 1) * FORCE + math.cos(3 * self.pos) * (-GRAVITY)
        v = max(VEL_MIN, min(VEL_MAX, v))
        p = max(POS_MIN, min(POS_MAX, self.pos + v))
        if p == POS_MIN and v < 0:
            v = 0.0
        self.pos, self.vel = p, v
        self.t += 1
        terminated = p >= GOAL_POS and v >= 0
        truncated = self.t >= MAX_STEPS and not terminated
        return (p, v), -1.0, terminated, truncated


class GymWrapper:
    def __init__(self, seed=0):
        self.env = gym.make("MountainCar-v0")

    def reset(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        return (float(obs[0]), float(obs[1]))

    def step(self, action):
        obs, r, term, trunc, _ = self.env.step(action)
        return (float(obs[0]), float(obs[1])), r, term, trunc


def make_env(seed=0, force_replica=False):
    if HAS_GYM and not force_replica:
        return GymWrapper(seed), "gymnasium"
    return MountainCarReplica(seed), "replique"
