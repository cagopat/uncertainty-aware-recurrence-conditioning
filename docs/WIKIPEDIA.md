# Wikipedia: TGN and GraphMixer

This is the portable rerun of the **five-epoch bounded comparison** from
notebook 75. It tests whether recurrence conditioning helps real edit-stream
link ranking in two different architectures. It keeps strong history baselines,
including the ones that outperformed the neural models.

It is not a full TGB leaderboard run. Every event remains in the stream, but
evaluation scores one fixed sample of 1,000 validation and 2,000 test queries.
The ten-epoch continuation from notebook 76 is historical evidence, **not yet
supported by this public runner**. Do not change `epochs` to 10 and describe the
result as that continuation: its checkpoint-import and selection protocol was
a separate amendment made after the original test results were available.

## Run it

Use a CUDA environment with the dependencies in
[`requirements-wikipedia.txt`](../requirements-wikipedia.txt). Installation is
your choice; the runner does not install packages, replace Torch/CUDA, or
download data. Keep the same Python, numerical stack and GPU from engineering
through all neural stages. Plan and status need only Python's standard library.

Download the official **tgbl-wiki v2 ZIP** separately, including the released
validation and test negative files. See the [TGB dataset page](https://tgb.complexdatalab.com/docs/linkprop/)
or the exact source URL in [`configs/wikipedia.json`](../configs/wikipedia.json).
Pass its existing path explicitly; a local acquisition hash is not an
independent publisher checksum.

From the repository root:

```bash
python scripts/run_wikipedia.py plan
python scripts/run_wikipedia.py check-env
python scripts/run_wikipedia.py prepare --source /path/to/tgbl-wiki-v2.zip --execute
```

`prepare` authenticates the local package, audits the full source and seals the
query sample. It does not fit a predictor. Review its source counts, time order,
split boundaries and query sample in `runs/wikipedia/study/results/`.

```bash
python scripts/run_wikipedia.py engineering --execute
```

This runs parity fixtures and measures cost on your GPU. It is real engineering
work, including small fixture updates and timing probes, not a scientific run.
It does not use held-out test scores. Read the preflight and scaling reports.

```bash
python scripts/run_wikipedia.py run --execute --max-hours 12 --max-gib 20
python scripts/run_wikipedia.py status
```

The run stage binds the audited report hashes, checks the measured projection
against the caps, freezes the plan, fits baselines and all 30 neural units,
seals validation selections, then opens test scoring and analysis. There are no
notebook booleans or interactive prompts. `--execute` authorizes that stage;
the wrapper does not claim that an automatic hash binding is a human review.
If the cost or parity gate fails, execution stops without shrinking the design.
This runner does not offer the later continuation's 22-GiB amendment.

Use `--output /path/to/run` consistently to choose another local directory.
There is no Drive dependency. Completed units are verified and skipped on a
rerun. Incomplete units require inspection, then `--retry-failed`; committed
epoch boundaries can be recovered, but a partial epoch is not a checkpoint.
`--old-runtime-stopped` is only for a stale lock after its old process really
has stopped. Neither flag clears old evidence or changes convergence rules.

The human-readable result is under the completed `analysis/all` attempt as
`payload/RESULTS.md`, alongside `REPORT.json` and numerical tables. `status`
verifies the receipt chain. Saved unit logs, hashes, checkpoints, predictions
and ranks stay under the run directory, not in this repository.

## What is matched

| Choice | Protocol |
|---|---|
| Hosts and arms | TGN and GraphMixer; native, matched raw, hard, equal, fitted-soft in each |
| Replication | Seeds 1101, 1102, 1103, paired across arms: 30 fits on one network |
| Data | Complete 157,474-event, 9,227-node version-2 stream; source audit checks these expectations |
| Splits | Official timestamp-quantile 70%/15%/15% convention, source row order retained |
| Scoring sample | 1,000 validation and 2,000 test queries, uniform without replacement, seed 20261126 |
| Candidates | Complete released negative list per selected query, ordinarily 999 negatives; no sampled-shortlist replacement |
| History | All events, including unscored queries, update the common causal stream |
| Training | At most 5 epochs, patience 3, Adam at 0.0001, no weight decay, no tuning grid |
| Batches | Nominal 200 events, extended through the last timestamp; score before ingesting the batch |
| Training negative | One uniformly drawn known page per positive, rejecting that positive page only; common schedule |
| Model size | Width 100, 20 neighbors; GraphMixer has two mixer blocks and dropout 0.1 |
| Selection | Best sampled-validation logit MRR, earliest exact tie; all selections sealed before test |
| Baselines | Frequency, recent frequency, recency, popularity, EdgeBank variants, direct clock forecasts and history logistic |
| Fixed average | Mean of hard and soft sigmoid scores, within host/seed; two trained models, no fitted mixing weight |

The small query sample and five-epoch cap are budget choices, not a power
calculation or convergence guarantee. Retaining all events avoids confusing
cheap scoring with a thinned historical network. Complete candidate lists keep
the original ranking contest for each selected query. The same sample is used
for every epoch, arm, host, seed and baseline; it is not redrawn after results.

Modified arms share allocated architecture and initialization within a host.
Native has no fusion layer, so it is a practical host baseline rather than a
parameter-matched control. Parameter counts across hosts are reported, not
forced equal. GraphMixer's last-2,000-event node-context path and historical
text features remain available; a neural comparison does not isolate graph
structure from all other inputs.

## Clock weights and the intervention

For each candidate editor–page pair, use up to 672 **completed** hourly bins.
The candidate models are stationary, daily and weekly, indexed by
$P\in\{1,24,168\}$. With active-bin counts $s_r$, monitored-bin counts $n_r$,
Beta(1,1) priors and equal prior model mass:

$$
L_P(H)=\prod_{r=0}^{P-1}B(1+s_r,1+n_r-s_r),\qquad
w_P=\frac{L_P(H)}{\sum_{P'}L_{P'}(H)}.
$$

The implementation computes this in log space. No binomial coefficient is
added because the observations are dated. Multiple edits in one hour count as
one clock presence but remain separate neural events and frequency counts.
The partial first source hour and the hour containing the first uncommitted
event in a batch are excluded. No completed opportunity gives the raw fallback;
an unseen pair with completed monitored opportunities still has absence
evidence. A missing record is not proof that no real edit happened.

For event time $t_j$, query time $q$, batch cutoff $c$, width $D=100$ and native
time encoder $E$, define query lag $d_j=q-t_j$ and cutoff age $a_j=c-t_j$:

$$
R(d)=\sqrt{D/2}\,\frac{E(d)}{\lVert E(d)\rVert_2},\qquad
C_P(d)=\operatorname{repeat}_{D/2}
\left(\cos\frac{2\pi d}{3600P},\sin\frac{2\pi d}{3600P}\right).
$$

The stationary channel is raw time, not a claim of hourly recurrence. In
stationary/daily/weekly order, raw uses $(1,0,0)$, hard uses a one-hot MAP choice,
equal uses $(1,1,1)/\sqrt{3}$, and fitted-soft uses $w/\lVert w\rVert_2$.
The common fusion is

$$
\widetilde E_j=W\left[E(a_j),\alpha_1R(d_j),
\alpha_{24}C_{24}(d_j),\alpha_{168}C_{168}(d_j)\right]+b.
$$

This matches the pre-fusion time-bank norm, not the downstream magnitude or
number of active channels. TGN uses the fused historical-event time encoding
before attention key/value construction. GraphMixer uses it before edge
projection and token/channel mixing. Historical memory encoding stays native.
The repaired native TGN path is deliberately **uncached**; other optimizations
are subject to the original parity checks.

Soft features are not averaged output probabilities. Direct soft forecasts
instead average the three within-model query-hour scores
$p_P=(1+s_{r_q})/(2+n_{r_q})$. The fixed hard/soft average is a third operation:
averaging two trained models' sigmoid outputs. Streaming histories, raw time,
cutoff age and clock weights can change, so this study does not impose exact
periodic predictions or establish learned long-horizon extrapolation.

## Strong baselines, scoring and safeguards

The retained scores are cumulative pair frequency, seven-day frequency,
negative age since the latest pair event, destination popularity, ever-seen
and seven-day EdgeBank, stationary/daily/weekly posterior means, direct
soft/hard/equal means, and history logistic. All use history committed before
the same batch cutoff. Negative candidates never update memory.

History logistic uses 15 standardized history features, training-only fitting,
fixed regularization $C=1$, and at most 2,000 L-BFGS iterations. Its features
cover pair frequency/recency, endpoint activity, direct clock predictions,
daily/weekly weights, entropy and availability/unseen indicators.
Nonconvergence stops the worker. No baseline is removed for winning.
The exact feature list and fitting code are in
[`wiki_baselines.py`](../experiments/wikipedia/wiki_baselines.py).

Primary MRR ranks the positive's **logit** against its supplied candidates with
the pinned optimistic/pessimistic tie average. Sigmoid MRR is reported
separately because saturation can create ties. Brier/log loss on candidate
sets, when available in saved outputs, must not be interpreted as calibrated
probabilities of unobserved real-world edits.

Primary contrasts are fitted-soft minus hard and fitted-soft minus equal
within each host. The analysis reports every seed, paired mean, standard
deviation, range and descriptive t interval with two degrees of freedom.
Those intervals concern training variation on one fixed network and query
sample—not independent networks. A separate finite-population query-sampling
standard error conditions on the selected predictors. Entropy at least 0.5
bits defines a descriptive uncertainty subgroup; unavailable and unseen cases
are distinguished and denominators are reported.

Before training, the original preflight checks all ten host/arm combinations:
reference parity, initialization, input norms, fallbacks, gradients, feature
leakage sentinels, candidate chunk/permutation invariance, state purity,
pending-message devices and resume behavior. Sparse-scoring fixtures verify
that unscored batches still update state. Full parity tolerances remain
absolute $2\times10^{-6}$ and relative $2\times10^{-5}$.

The cost gate measures synchronized first/middle/late validation windows and
all preceding state ingestion, with warmup, three repeats and a factor-two
compute margin. It prices the full five-epoch maximum, baseline work, selected
validation replay, test scoring, checkpoints and an export copy. Engineering,
failed workers and scientific work count toward 12 cumulative worker-hours;
this is conservative accounting, not vendor GPU billing. The 20-GiB artifact
cap concerns the study evidence and projected export; local input/staging
copies can require additional disk. Latest-two-plus-best retention applies
only to newly created checkpoints, preserving their hashes and retirement
records. Old evidence is not cleaned automatically.

## Source and scope

[`configs/wikipedia.json`](../configs/wikipedia.json) is the original notebook-75
specification. Scientific and lifecycle modules are byte-identical copies;
only the new standard-library launcher replaces the Colab UI with explicit
commands and local paths. The public package omits personal archives, saved
predictions and large checkpoints. See
[`experiments/wikipedia/NOTICE.md`](../experiments/wikipedia/NOTICE.md) for
upstream pins and local adapter attribution.

The notebook-76 ten-epoch findings reused these training trajectories and the
same query sample after the five-epoch results had been seen. They are not
independent confirmation, and are not promised as a rerun target here. A fresh
five-epoch run reproduces this bounded protocol, not bitwise-identical outputs
on every GPU or the original continuation's already-seen test evidence.
