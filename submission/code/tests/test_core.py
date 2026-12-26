"""Tests rapides : discrétisation, décroissance et mise à jour de Q."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from env_utils import POS_MAX, POS_MIN, VEL_MAX, VEL_MIN, discretize, make_bins  # noqa: E402
from q_learning import AgentConfig, TabularAgent, log_decay  # noqa: E402


@pytest.mark.parametrize("n", [8, 12, 20, 40])
def test_discretize_bounds(n):
    bins = make_bins(n)
    assert discretize(np.array([POS_MIN, VEL_MIN]), bins) == (0, 0)
    assert discretize(np.array([POS_MAX, VEL_MAX]), bins) == (n - 1, n - 1)


def test_discretize_uniform_cells():
    bins = make_bins(12)
    width = (POS_MAX - POS_MIN) / 12
    for k in range(12):
        center = POS_MIN + (k + 0.5) * width
        assert discretize(np.array([center, 0.0]), bins)[0] == k
    assert discretize(np.array([-0.5, 0.0]), bins) == (4, 6)


def test_log_decay():
    assert log_decay(0, 0.01, 100) == 1.0
    assert log_decay(99, 0.01, 100) == 1.0
    assert log_decay(10_000, 0.01, 100) == 0.01
    assert 0.01 < log_decay(300, 0.01, 100) < 1.0


def _agent(algo="qlearning"):
    return TabularAgent(AgentConfig(n_bins=4, gamma=0.9, algo=algo), np.random.default_rng(0))


def test_qlearning_update():
    ag = _agent()
    ag.q[(1, 1)] = [1.0, 5.0, 2.0]
    ag.update((0, 0), 2, -1.0, (1, 1), a2=0, terminated=False, alpha=0.5)
    assert ag.q[0, 0, 2] == pytest.approx(0.5 * (-1 + 0.9 * 5.0))


def test_sarsa_update_uses_next_action():
    ag = _agent("sarsa")
    ag.q[(1, 1)] = [1.0, 5.0, 2.0]
    ag.update((0, 0), 2, -1.0, (1, 1), a2=0, terminated=False, alpha=0.5)
    assert ag.q[0, 0, 2] == pytest.approx(0.5 * (-1 + 0.9 * 1.0))


def test_terminal_has_no_bootstrap():
    ag = _agent()
    ag.q[(1, 1)] = [9.0, 9.0, 9.0]
    ag.update((0, 0), 0, -1.0, (1, 1), a2=0, terminated=True, alpha=1.0)
    assert ag.q[0, 0, 0] == pytest.approx(-1.0)


def test_truncation_keeps_bootstrap():
    """Troncature (truncated) : l'état suivant n'est pas terminal, on garde gamma * max Q(s')."""
    ag = _agent()
    ag.q[(1, 1)] = [2.0, 4.0, 3.0]
    ag.update((0, 0), 1, -1.0, (1, 1), a2=0, terminated=False, alpha=1.0)
    assert ag.q[0, 0, 1] == pytest.approx(-1.0 + 0.9 * 4.0)


@pytest.mark.parametrize("n", [8, 12, 20, 40])
def test_discretize_random_observations_in_range(n):
    """Toute observation de l'espace Gymnasium donne des indices dans [0, N-1]."""
    from env_utils import make_env

    space = make_env(0).observation_space
    space.seed(0)
    bins = make_bins(n)
    for _ in range(2000):
        i, j = discretize(space.sample(), bins)
        assert 0 <= i < n and 0 <= j < n


def test_greedy_policy_without_exploration():
    ag = _agent()
    ag.q[(2, 3)] = [0.0, -1.0, 3.0]
    assert all(ag.act((2, 3), eps=0.0) == 2 for _ in range(20))
