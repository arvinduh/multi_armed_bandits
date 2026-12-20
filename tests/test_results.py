"""Reproduces the share-of-optimal-reward numbers quoted in the README.

Each strategy plays 10,000 games of 300 pulls on distribution set 0. The
best possible game pays 300 x 12 = 3,600 on average, so a strategy's
"share of optimal" is its mean total reward / 3,600. The seed is fixed so a
run is repeatable; the tolerance (0.3 points, about 2.5 standard errors for
the noisiest strategy) allows for RNG differences across NumPy versions.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src import simulation
from src.algorithms import epsilon, explore, stable

# Distribution set 0 from main.py (mean, std dev). Repeated here because
# importing main pulls in TensorFlow for the neural bandit.
ARMS = [(12, 4), (10, 6), (8, 4)]
PERIODS = 300
GAMES = 10_000
OPTIMAL = PERIODS * max(mean for mean, _ in ARMS)


@pytest.mark.parametrize(
  ("make_model", "expected_pct"),
  [
    (lambda: epsilon.EpsilonGreedy(num_options=3, epsilon=0.1), 97.6),
    (
      lambda: stable.StableExploration(
        num_options=3, stability_threshold=0.5, consecutive_count_needed=3
      ),
      95.1,
    ),
    (lambda: explore.ExploreExploit(num_options=3), 89.5),
  ],
  ids=["epsilon_greedy", "stable_exploration", "explore_then_commit"],
)
def test_share_of_optimal_reward(make_model, expected_pct):
  np.random.seed(0)  # scipy's norm.rvs draws from NumPy's global RNG.
  runner = simulation.MonteCarlo(
    model=make_model(),
    distributions=[(norm.rvs, params) for params in ARMS],
    periods=PERIODS,
    num_simulations=GAMES,
  )
  mean, _ = runner.run()
  assert 100 * mean / OPTIMAL == pytest.approx(expected_pct, abs=0.3)
