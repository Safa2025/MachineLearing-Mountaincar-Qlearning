"""Tests rapides : environnement, discrétisation, mise à jour de Q, reproductibilité, métriques."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import env as mc  # noqa: E402
from agents import (  # noqa: E402
    AgentConfig,
    QLearningAgent,
    SarsaAgent,
    evaluate_greedy,
    evaluate_random,
    log_decay,
    make_agent,
    train,
)
from experiments import convergence_metrics, permutation_pvalue, rolling  # noqa: E402

GRID_SIZES = [10, 12, 20, 40]


# --------------------------------------------------------------------------- environnement
def test_constants_match_installed_gymnasium():
    """Les constantes de src/env.py sont celles du MountainCar-v0 installé."""
    env = mc.make_env(0)
    raw = env.unwrapped
    assert (raw.min_position, raw.max_position) == (mc.POS_MIN, mc.POS_MAX)
    assert raw.max_speed == mc.VEL_MAX == -mc.VEL_MIN
    assert raw.goal_position == mc.GOAL_POSITION
    assert env.action_space.n == mc.N_ACTIONS
    assert env.spec.max_episode_steps == mc.MAX_EPISODE_STEPS
    assert env.spec.reward_threshold == mc.REWARD_THRESHOLD
    np.testing.assert_allclose(env.observation_space.low, [mc.POS_MIN, mc.VEL_MIN], rtol=1e-6)
    np.testing.assert_allclose(env.observation_space.high, [mc.POS_MAX, mc.VEL_MAX], rtol=1e-6)


def test_initial_state_and_reward():
    """Départ : position dans [-0,6 ; -0,4], vitesse nulle ; récompense -1 par pas."""
    env = mc.make_env(0)
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        assert mc.START_LOW <= obs[0] <= mc.START_HIGH and obs[1] == 0.0
    _, reward, terminated, truncated, _ = env.step(1)
    assert reward == -1.0 and not terminated and not truncated


def test_episode_is_truncated_after_200_steps():
    env = mc.make_env(0)
    env.reset(seed=0)
    for step in range(1, mc.MAX_EPISODE_STEPS + 1):
        _, _, terminated, truncated, _ = env.step(1)  # action neutre : le drapeau n'est jamais atteint
        assert not terminated
        assert truncated == (step == mc.MAX_EPISODE_STEPS)


# --------------------------------------------------------------------------- discrétisation
@pytest.mark.parametrize("n", GRID_SIZES)
def test_discretize_bounds(n):
    disc = mc.Discretizer(n)
    assert disc(np.array([mc.POS_MIN, mc.VEL_MIN])) == (0, 0)
    assert disc(np.array([mc.POS_MAX, mc.VEL_MAX])) == (n - 1, n - 1)
    assert disc.q_shape == (n, n, 3) and disc.n_states == n * n


def test_discretize_uniform_cells():
    disc = mc.Discretizer(12)
    assert disc.pos_width == pytest.approx(0.15) and disc.vel_width == pytest.approx(0.14 / 12)
    for k in range(12):
        center = mc.POS_MIN + (k + 0.5) * disc.pos_width
        assert disc(np.array([center, 0.0]))[0] == k
    assert disc(np.array([-0.5, 0.0])) == (4, 6)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_discretize_matches_formula_and_numpy(n):
    """Indice = min(N - 1, floor((valeur - min) / largeur)), identique à numpy.digitize."""
    disc = mc.Discretizer(n)
    space = mc.make_env(0).observation_space
    space.seed(0)
    for _ in range(2000):
        obs = space.sample()
        i, j = disc(obs)
        assert 0 <= i < n and 0 <= j < n
        assert i == int(np.digitize(obs[0], disc.pos_edges))
        assert j == int(np.digitize(obs[1], disc.vel_edges))
        x, v = float(obs[0]), float(obs[1])
        # hors voisinage immédiat d'un seuil (arrondis flottants), la formule fermée est exacte
        fx, fv = (x - mc.POS_MIN) / disc.pos_width, (v - mc.VEL_MIN) / disc.vel_width
        if abs(fx - round(fx)) > 1e-6:
            assert i == min(n - 1, math.floor(fx))
        if abs(fv - round(fv)) > 1e-6:
            assert j == min(n - 1, math.floor(fv))


# --------------------------------------------------------------------------- décroissance
def test_log_decay():
    assert log_decay(0, 0.01, 100) == 1.0
    assert log_decay(99, 0.01, 100) == 1.0
    assert log_decay(10_000, 0.01, 100) == 0.01
    assert 0.01 < log_decay(300, 0.01, 100) < 1.0
    assert log_decay(999, 0.008, 100) == pytest.approx(0.008, abs=1e-3)


def test_separate_decay_overrides():
    cfg = AgentConfig(decay=100.0, epsilon_decay=10.0)
    assert cfg.epsilon(50) < cfg.alpha(50) == 1.0
    cfg = AgentConfig(decay=100.0, alpha_decay=10.0)
    assert cfg.alpha(50) < cfg.epsilon(50) == 1.0


# --------------------------------------------------------------------------- mise à jour de Q
def _agent(algo="qlearning"):
    return make_agent(AgentConfig(n_bins=4, gamma=0.9, algo=algo), np.random.default_rng(0))


def test_agent_classes_and_zero_initialisation():
    assert isinstance(_agent(), QLearningAgent) and not _agent().on_policy
    assert isinstance(_agent("sarsa"), SarsaAgent) and _agent("sarsa").on_policy
    assert _agent().q.shape == (4, 4, 3) and not _agent().q.any()
    with pytest.raises(ValueError):
        make_agent(AgentConfig(algo="dqn"), np.random.default_rng(0))


def test_qlearning_update_uses_max_and_returns_td_error():
    ag = _agent()
    ag.q[1, 1] = [1.0, 5.0, 2.0]
    delta = ag.update((0, 0), 2, -1.0, (1, 1), None, terminated=False, alpha=0.5)
    assert delta == pytest.approx(-1 + 0.9 * 5.0)  # delta = R + gamma * max Q(S', .) - Q(S, A)
    assert ag.q[0, 0, 2] == pytest.approx(0.5 * (-1 + 0.9 * 5.0))


def test_qlearning_target_ignores_next_action():
    """Hors politique : la cible ne dépend pas de l'action A' réellement jouée."""
    values = []
    for a2 in (0, 1, 2, None):
        ag = _agent()
        ag.q[1, 1] = [1.0, 5.0, 2.0]
        ag.update((0, 0), 2, -1.0, (1, 1), a2, terminated=False, alpha=0.5)
        values.append(ag.q[0, 0, 2])
    assert len(set(values)) == 1


def test_sarsa_update_uses_next_action():
    ag = _agent("sarsa")
    ag.q[1, 1] = [1.0, 5.0, 2.0]
    delta = ag.update((0, 0), 2, -1.0, (1, 1), 0, terminated=False, alpha=0.5)
    assert delta == pytest.approx(-1 + 0.9 * 1.0)  # delta = R + gamma * Q(S', A') - Q(S, A)
    assert ag.q[0, 0, 2] == pytest.approx(0.5 * (-1 + 0.9 * 1.0))
    with pytest.raises(ValueError):
        ag.update((0, 0), 2, -1.0, (1, 1), None, terminated=False, alpha=0.5)


@pytest.mark.parametrize("algo", ["qlearning", "sarsa"])
def test_terminal_state_has_zero_value(algo):
    """terminated : Q(terminal, .) = 0, la cible vaut R."""
    ag = _agent(algo)
    ag.q[1, 1] = [9.0, 9.0, 9.0]
    ag.update((0, 0), 0, -1.0, (1, 1), 0, terminated=True, alpha=1.0)
    assert ag.q[0, 0, 0] == pytest.approx(-1.0)


def test_truncation_keeps_bootstrap():
    """truncated : l'état suivant n'est pas terminal, on conserve gamma * max Q(S', .)."""
    ag = _agent()
    ag.q[1, 1] = [2.0, 4.0, 3.0]
    ag.update((0, 0), 1, -1.0, (1, 1), None, terminated=False, alpha=1.0)
    assert ag.q[0, 0, 1] == pytest.approx(-1.0 + 0.9 * 4.0)


# --------------------------------------------------------------------------- politique
def test_greedy_policy_without_exploration():
    ag = _agent()
    ag.q[2, 3] = [0.0, -1.0, 3.0]
    assert all(ag.act((2, 3), 0.0) == 2 for _ in range(20))


def test_ties_are_broken_at_random():
    ag = _agent()
    ag.q[2, 3] = [1.0, 1.0, 0.0]
    assert {ag.greedy((2, 3)) for _ in range(200)} == {0, 1}


def test_full_exploration_is_uniform():
    ag = _agent()
    ag.q[0, 0] = [0.0, 0.0, 9.0]
    counts = np.bincount([ag.act((0, 0), 1.0) for _ in range(6000)], minlength=3)
    assert counts.min() > 1700  # environ 2 000 par action


# --------------------------------------------------------------------------- reproductibilité
@pytest.mark.parametrize("algo", ["qlearning", "sarsa"])
def test_training_is_reproducible(algo):
    cfg = AgentConfig(algo=algo)
    a, b, c = train(cfg, 5, seed=3), train(cfg, 5, seed=3), train(cfg, 5, seed=4)
    assert np.array_equal(a.q, b.q) and np.array_equal(a.returns, b.returns)
    assert not np.array_equal(a.q, c.q)
    assert a.returns.shape == (5,) and (a.steps == -a.returns).all()
    assert (a.steps <= mc.MAX_EPISODE_STEPS).all()


def test_evaluations_are_reproducible():
    q = train(AgentConfig(), 5, seed=0, eval_every=5, eval_episodes=2)
    assert q.evals.shape == (1, 2) and q.evals[0, 0] == 5
    assert evaluate_greedy(q.q, 3) == evaluate_greedy(q.q, 3)
    rnd = evaluate_random(3)
    assert rnd == evaluate_random(3) and rnd["mean"] >= -200.0


# --------------------------------------------------------------------------- métriques
def test_rolling_mean():
    assert rolling(np.arange(10.0), 5).tolist() == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    assert rolling(np.full(250, -110.0)).min() == -110.0  # exact : pas d'erreur d'arrondi au seuil


def test_convergence_metrics():
    returns = np.concatenate([np.full(300, -200.0), np.full(700, -100.0)])
    m = convergence_metrics(returns, returns > -200)
    assert m["ep_first_success"] == 301
    assert m["ep_to_threshold"] == 390  # fenêtre de 100 épisodes : 10 échecs et 90 succès -> -110
    assert m["ep_to_plateau"] == 395  # 95 % du gain final : moyenne glissante >= -105
    assert m["train_final_level"] == -100.0 and m["train_best_rolling100"] == -100.0
    never = convergence_metrics(np.full(1000, -200.0), np.zeros(1000, dtype=bool))
    assert all(math.isnan(never[k]) for k in ("ep_first_success", "ep_to_threshold", "ep_to_plateau"))


def test_permutation_test():
    assert permutation_pvalue(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 1.0
    p = permutation_pvalue(np.zeros(5), np.ones(5))
    assert p == pytest.approx(2 / 252)  # 2 partitions extrêmes sur C(10, 5) = 252
