# Multi-Armed Bandits

A small Monte Carlo study of explore/exploit strategies on a three-armed
bandit with Gaussian rewards. Each strategy plays many 300-pull games and the
average total reward is compared with the best possible (always pulling the
best arm).

![Convergence of running estimates](img/convergence.png)

## Results

Distribution set 0 (arms N(12, 4), N(10, 6), N(8, 4)), 300 pulls per game.
"Share of optimal" is the mean total reward divided by 300 × 12 = 3,600.

| Strategy                     | Games  | Mean total reward | Std dev | Share of optimal |
| ---------------------------- | ------ | ----------------- | ------- | ---------------- |
| Epsilon-greedy (ε = 0.1)     | 10,000 | 3,514             | 98      | 97.6%            |
| Stable exploration (my rule) | 10,000 | 3,423             | 258     | 95.1%            |
| Explore-then-commit          | 10,000 | 3,221             | 430     | 89.5%            |
| Neural bandit (experimental) | 5      | 2,722             | 284     | 75.6%            |

The raw runs are in [`simulation_results.jsonl`](simulation_results.jsonl).
`tests/test_results.py` replays the first three rows with a fixed seed and
checks each share is within 0.3 points of the table, and CI runs it on every
PR. The neural bandit row is from only 5 games, so treat it as a smoke test,
not a result.

## Strategies

All four share one interface (`src/algorithms/base.py`: `select_arm`,
`update`, `reset`), so the simulator doesn't know which one it is running.

- **Explore-then-commit** (`explore.py`): pulls each arm once, then commits
  to whichever paid most on that single pull.
- **Epsilon-greedy** (`epsilon.py`): with probability ε pulls a random arm,
  otherwise the arm with the best average so far.
- **Stable exploration** (`stable.py`): my own stopping rule. Pulls one arm at
  a time until its running standard deviation changes by less than a
  threshold for a few pulls in a row, moves to the next arm, then commits to
  the best average.
- **Neural bandit** (`neural.py`, `train.py`): a small Keras classifier that
  reads the pull history (counts, running means and std devs, time left) and
  predicts which arm is best. It is trained on randomly generated three-armed
  bandits, where the true best arm is known, from an experience replay buffer
  filled by epsilon-greedy play. Fixed to exactly three arms; it
  underperforms the simple strategies here.

## Running it

Needs Python 3.10+.

```bash
pip install -r requirements.txt        # TensorFlow is only for the neural bandit
python main.py -m epsilon_greedy -e 0.1 -s 10000 -p 300
python main.py -m stable_exploration --stability_threshold=0.5 --consecutive_count=3
python main.py -m explore_exploit
```

Each run prints the mean and standard deviation of the total reward and
appends a line to `simulation_results.jsonl`.

| Flag                    | Default                            | Meaning                                                                    |
| ----------------------- | ---------------------------------- | -------------------------------------------------------------------------- |
| `-m`, `--model`         | `neural_bandit`                    | `explore_exploit`, `epsilon_greedy`, `stable_exploration`, `neural_bandit` |
| `-s`, `--simulations`   | `10000`                            | Games to play                                                              |
| `-p`, `--periods`       | `300`                              | Pulls per game                                                             |
| `-e`, `--epsilon`       | `0.1`                              | ε for epsilon-greedy                                                       |
| `-d`, `--distributions` | `0`                                | Arm set: 0 = N(12,4), N(10,6), N(8,4); 1 = N(18,4), N(8,2), N(8,1)         |
| `--stability_threshold` | `0.5`                              | Std dev change that counts as stable                                       |
| `--consecutive_count`   | `3`                                | Stable pulls in a row before moving on                                     |
| `--weights_path`        | `model/bandit_nn_final.weights.h5` | Neural bandit weights                                                      |

To check the results table:

```bash
pip install numpy scipy tqdm pytest
python -m pytest -q    # about 2 minutes
```

## Plots

Scripts in `src/graphs/` draw the figures in `img/`: how the running mean and
standard deviation of each arm converge (`convergence.py`, `error.py`) and
what the stable-exploration rule sees as it decides to move on
(`stable_std_evolution.py`).

![Estimate error by distribution set](img/all_distributions_error.png)

![Stable exploration's running std dev](img/stable_std_evolution_single.png)

## Author

Arvin Duh, [@arvinduh](https://github.com/arvinduh)
