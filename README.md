# Uncertainty-Aware Recurrence Conditioning for TGN

When an edge's history fits more than one cycle, choosing a single period can discard useful information. This project tests a simple alternative: keep several phase channels and weight them using a fitted clock model.

The code compares hard, equal and fitted-soft conditioning, checks whether assigning the right weights to each history matters, and tests the idea in TGN and GraphMixer. Direct probability forecasts and simple history baselines stay in the comparisons—we don't assume a neural model should win.

## Experiments

| Study | What it tests | Guide |
|---|---|---|
| Clock weights | Fitted weights versus equal weights as neighbor information changes | [Protocol](docs/PROTOCOL.md) |
| Weight reassignment | Whether history-specific weights help beyond keeping both periods available | [Protocol](docs/PROTOCOL.md) |
| TGN–GraphMixer | The same synthetic intervention in two architectures | [Run and protocol](docs/ARCHITECTURE_COMPARISON.md) |
| Dynamic context | Whether TGN adds value when neighbors carry a changing activity signal | [Run and protocol](docs/DYNAMIC_CONTEXT.md) |
| Bounded Wikipedia | Five arms in both architectures, with frequency, recency and calendar baselines | [Run and protocol](docs/WIKIPEDIA.md) |

The synthetic comparisons use matched histories and training budgets within each study. Wikipedia keeps the full event history but scores a fixed sample of validation and test queries. It is a development comparison, not a full TGB leaderboard result. Flight, email and residual sweeps are not included in this runnable release.

## Setup

Neural stages need a CUDA GPU. The requirements record the original software versions; see [environment notes](docs/REPRODUCIBILITY.md) before installing on a different stack.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-recorded.txt
python scripts/check_repository.py
```

Start with a plan; it doesn't generate data or train anything:

```bash
python scripts/run_experiments.py clock-weights plan --run-dir runs/clock-weights
python scripts/run_experiments.py clock-weights all --run-dir runs/clock-weights --execute
```

For the original reassignment comparison, sixteen calibration fits are included:

```bash
python scripts/run_experiments.py weight-reassignment all --run-dir runs/weight-reassignment --execute
```

To regenerate those fits too, add `--calibration-run runs/clock-weights`. The other studies have their own commands in the guides above. No Google Drive or previous Colab archive is needed for the synthetic workflows; Wikipedia requires the documented dataset input.

Completed work is verified before reuse. Outputs go under `runs/`, not into Git. Checkpoints, predictions and historical audit archives are deliberately left out of this repository.

## Reading the results

Soft conditioning can improve on hard selection without beating direct forecasting. Equal input norm controls feature magnitude before fusion, not every downstream activation. Repeating phase inputs also impose a symmetry; they are not evidence that a network discovered a recurrence law. The study guides explain the relevant limits and the [scope](docs/SCOPE.md) distinguishes supported reruns from historical results.

The portable launchers have [software checks](docs/VALIDATION.md), but have not been independently run end to end on a GPU. Preparing this repository does not create new experimental evidence.

## License

Project-authored code is [MIT licensed](LICENSE). Inherited TGL/DyGLib, TGM and TGB components keep their own notices in [Third-party attribution](THIRD_PARTY_NOTICES.md).
