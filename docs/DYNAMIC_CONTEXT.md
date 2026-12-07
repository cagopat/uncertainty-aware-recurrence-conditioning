# Does dynamic context give TGN an advantage?

This comparison adds a changing activity state that a neighbor can help reveal.
It asks whether TGN uses that information better than a direct fitted probability
model or a small sequence model—not whether a neural model can beat a deliberately
uninformative baseline. The original study ID is DC1, numerical repair v1.0.1.

## Run it

From the repository root, inspect the plan, then run the fixed comparison:

```bash
python scripts/run_dynamic_context.py plan
python scripts/run_dynamic_context.py all --execute
python scripts/run_dynamic_context.py status
```

The plan and status commands do not generate data or fit anything. Execution
needs the recorded numerical stack and a CUDA GPU; see
[the configuration](../configs/dynamic_context.json). There are 40 neural fits,
not a quick CPU demo. Install the dependencies yourself; the runner does not
download data, install packages or change Torch. If using a different stack,
add `--allow-environment-differences` from the first execution. That is recorded
as a portability run, not an exact replay of the original environment.

Outputs go to `runs/dynamic-context/`. You can use `--run-dir /path/to/new-run`.
The stages are `preflight`, `assets`, `baselines`, `train`, `evaluate`, and
`tables`; `all` runs them in that order. For example:

```bash
python scripts/run_dynamic_context.py train --unit B00__tgn_soft --execute
```

That command requires the completed preflight, assets and baseline fits.
Re-running `all --execute` verifies and skips completed units. Incomplete fits
restart as new attempts with the same seeds; there is no partial-epoch resume.
After inspecting a failed attempt and confirming its process stopped, use
`--retry-failed --old-runtime-stopped`. A stale process lock can be retired with
`unlock --execute --old-runtime-stopped`. Nothing deletes earlier attempts.

Each completed unit has an immutable hash receipt under
`results/<stage>/<unit>/RESULT.json`. The table-stage receipt points to
`SUMMARY.json`, `BLOCK_METRICS.json`, `CALIBRATION.json`, `COVERAGE.json`, and
`RESULTS.md`. All 40 fits must finish before the runner generates any test
population. It checks actual training-input hashes, minibatch orders, TGN
initializations and final-epoch selection, rather than trusting seed names.

## The fixed design

Eight independently seeded blocks each contain 2,048 training, 512 validation
and 4,096 test motifs. Every motif has a candidate edge `a → b` and an observed
neighbor `b → c`. Both histories cover integer times 80–95. The cutoff is 95;
the targets are candidate-event presence at 96–103.

The candidate has period two or four, equally likely, and a uniform phase.
A binary Markov activity state stays unchanged with probability 0.9. On dates
allowed by its clock, the candidate fires with probability 0.2 or 0.8 according
to that state. The neighbor fires with the same two state-dependent rates, but
does not have a periodic clock of its own. Events are fully recorded: a zero
is an observed absence, not an additional recording omission.

The primary test keeps the shared activity state. A second test replaces the
neighbor with an independent state process having the same marginal law,
while keeping candidate histories and targets fixed. These are the same
shared-trained models under a deployment shift, **not** models trained under
the independent condition. This control asks whether models over-use context
when its relationship to the target breaks.

The [generator and probability models](../experiments/dynamic_context/dynamic_probability.py)
contain the precise clocks, transition law, likelihoods, features and fitting
rules. Seeds, parameter bounds, starts and iteration limits are in
[the configuration](../configs/dynamic_context.json).

## Models and information

| Model | What it uses |
| --- | --- |
| Raw TGN | Query-lag encoding with the same input norm and fusion width as the phase variants. |
| Hard TGN | The highest-probability period in its attention phase bank. |
| Soft TGN | Both period channels, weighted by the fitted HMM period probabilities and normalized to the same bank norm. |
| MLP | The two observed histories, query features and fitted period masses. |
| GRU | The observed two-stream sequence, query features and fitted period masses. |
| Fitted HMM | Direct forecasting over clock and dynamic activity state; its model family contains the generator. |
| Fitted clock | A six-clock mixture with constant event probability on eligible dates; no neighbor or changing activity state. |
| Logistic | Raw history bits, count/recency/coactivity summaries, phase features, interactions and fitted period masses; training-only standardization and fixed L2 penalty. |
| Frequency16 | `(own event count + 1) / 18`, repeated at every forecast horizon. |
| Known own / known context | Exact references with supplied generating parameters, using candidate-only or candidate-plus-neighbor histories. |

The HMM is fitted using training candidate histories, neighbor histories and
future **candidate training labels**. No future neighbor data are inputs.
At prediction time, all fitted methods see only the permitted observed
histories. Latent states and clocks are kept in separate private arrays and
never passed to training. Logistic, MLP and GRU receive the same fitted HMM
period masses as the TGN variants. None receives its direct forecast or state
posterior as an input.

An important qualification: **hard TGN also receives the soft period masses
in its decoder metadata**. “Hard” describes the attention time bank, not all
information available to the network. Every neural decoder also sees `h/8`.
The phase input therefore does not force the complete model to repeat its
prediction every four steps.

The three TGN variants use the same functional snapshot host, initialization,
50,434 trainable parameters and norm-two query bank. Cutoff-age features enter
the same learned 32-to-16 fusion. Historical memory updates are unchanged.
See [the adapter](../experiments/dynamic_context/dynamic_models.py) and
[the host](../experiments/dynamic_context/inherited/tgn_host.py).
MLP and GRU have 13,825 and 6,273 parameters respectively; they are strong
small controls, not parameter-matched replicas of TGN.

## Training, selection and analysis

Each neural fit uses 16 epochs, 32 batches of 64 motifs per epoch, Adam with
learning rate 0.001, no weight decay and gradient clipping at one. All arms
share the same actual minibatch ordering within a block. The final epoch is
selected in advance; validation is reported only after fitting and never
chooses an epoch. All epoch checkpoints are retained. The
[training worker](../experiments/dynamic_context/dynamic_worker.py) is the
original numerical-repair worker with import names changed only.

**Training includes horizons 1–8.** Horizons 5–8 form the primary reporting
range, but these results do not measure extrapolation to untaught horizons.
The primary contrasts are soft TGN versus fitted HMM and versus GRU. The
other neural, fitted and exact comparisons remain in the output.

The analysis reports Brier score, log loss, within-horizon AUC, AP,
calibration and squared difference from the exact context forecast. It
includes zero/short candidate histories, correct/wrong MAP periods and
period/state entropy groups split at 0.5 bits. Paired percentile intervals
use 10,000 resamples of the eight whole blocks. They measure variation across
these synthetic draws and fixed procedures; they are pointwise intervals,
not multiplicity-adjusted confirmation. There is no formal pass/fail rule.
See [the unchanged analysis](../experiments/dynamic_context/dynamic_analysis.py).

## What is different about this public runner?

The original repair notebook reused completed assets and block-zero HMM and
clock fits from an interrupted run. A fresh public rerun should not depend on
someone else's failed Drive folder. This runner regenerates every block and
refits every baseline with the original seeds, functions and budgets. It does
not repeat the separate pre-execution design-preview audit or claim the old
run's identity. Its own source, runtime, configuration and output receipts
identify the new run.

The repair itself is retained exactly: only float64 simplex errors within
eight machine epsilons are canonicalized, with exact-zero and positive support
preserved. Larger errors are rejected. See
[the numerical interface](../experiments/dynamic_context/dynamic_numeric.py).

This is a fixed three-node synthetic motif with an exactly specified HMM
reference, not evidence of graph learning on a varied real network. The
original comparison did not establish a TGN advantage over the fitted HMM.
The GRU's fixed training budget is not a claim that its architecture was
fully optimized. Keep these limits, and the independent-neighbor deployment
shift, visible when interpreting a rerun.
