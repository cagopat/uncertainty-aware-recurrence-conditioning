# Does the representation transfer to GraphMixer?

This comparison asks whether keeping both plausible periods helps in two
different temporal models. It is the matched synthetic comparison from notebook
69, made runnable without earlier Drive folders. The GraphMixer model is a
task-specific adaptation, not an official TGM or TGB benchmark reproduction.

## Run it

Use the numerical dependencies described in the main README and a CUDA T4, L4
or A100. The runner records the software at the start and the CUDA version and
device at preflight. It refuses to continue an existing run after those change.
Nothing is installed automatically. This experiment does not use PyG or install
TGM: the required host implementations are included.

```bash
python scripts/run_architecture_comparison.py plan
python scripts/run_architecture_comparison.py all --execute
python scripts/run_architecture_comparison.py status
```

This is **176 neural fits**, not a quick demonstration. `plan` lists every unit
without importing numerical libraries or creating data. Running `all` performs
the CUDA fixture, clock fitting, cohort creation, tuning, main training, held-out
evaluation and tables. The public runner does not inherit a Colab approval or
resource allowance; `--execute` starts a separate rerun that you resource yourself.
No scientific run was performed while preparing this repository update.

Stages can also run separately:

```bash
python scripts/run_architecture_comparison.py preflight --execute
python scripts/run_architecture_comparison.py calibrate --execute
python scripts/run_architecture_comparison.py assets --execute
python scripts/run_architecture_comparison.py tune --execute
python scripts/run_architecture_comparison.py select --execute
python scripts/run_architecture_comparison.py train --execute
python scripts/run_architecture_comparison.py test --execute
python scripts/run_architecture_comparison.py evaluate --execute
python scripts/run_architecture_comparison.py tables --execute
```

Use `--run /path/to/new-run` to choose an output directory. Completed units are
hash-verified and skipped. After inspecting an incomplete attempt, add
`--retry-failed`; training resumes from the longest verified, contiguous epoch
chain. An unfinished epoch is repeated, not counted as another replication.
Nothing deletes old attempts. If a process was killed and its lock remains,
first confirm it has stopped, then use `unlock --execute --old-runtime-stopped`.
An exact `--unit` from `plan` can restrict a single stage; it cannot bypass its
dependencies. All 128 main fits must finish before **any** test cohort is created.

Outputs live under `runs/architecture-comparison/units/<stage>/<unit>/attempts/`.
Each completed unit has a `COMPLETE.json` pointing to its payload. The `tables/all`
payload contains `RESULTS.md`, `SUMMARY.json` and the bootstrap indices. Keep the
run directory for checkpoints, calibration fits, predictions and recovery logs.

## What is held fixed?

| Choice | Setting and reason |
|---|---|
| Data | Fresh disjoint three-node motifs: candidate `a → b`, visible neighbor `b → c`. This makes the information available to both hosts explicit. |
| Clock | Period two or four, each with probability one half; phase is uniform within period. The neighbor shares the exact clock with probability one half, otherwise draws independently and may match by chance. |
| Observation | Monitor timestamps 80–95; forecast from cutoff 95. Own records use an equal mixture of independent retention 0.875, independent retention 0.1875, and retention 0.875 on one hidden alternating opportunity parity. Neighbor retention is 0.75. No false-positive records. |
| Target | Underlying event presence at a future timestamp, not whether a future event is recorded. No sampled negative edges are used. |
| Clock fitting | 7,680 separate unlabeled calibration pairs per block; fit period frequency, recording proportions/rates, neighbor retention and sharing probability. The model knows the possible mechanisms, not an individual's hidden mechanism. |
| Neural data | 2,048 training and 512 validation motifs per block; 4,096 fresh test motifs for each main block. Zero-own-record and entirely empty histories stay in scope. |
| Replication | Two separate development blocks and 16 main blocks. Each main block regenerates calibration, training, validation and test data. Blocks, not individual predictions, are the replication unit. |
| Pairing | Both hosts and all arms share each block's data and batch schedules. Arms within one host share initialization and parameter count. Parameter counts are not matched across hosts. |
| Training | 32 epochs, batch size 64, 32 updates per epoch; Adam, gradient clipping at one, no dropout or weight decay. All fits use the final epoch, not the most favorable checkpoint. |
| Tuning | Learning rates 0.0003, 0.001 and 0.003; choose one per host by averaging final validation Brier over both development blocks and all four arms. Exact ties select the smaller rate. |
| Horizons | Train and validate on 1–4. Test on 1–8; primary comparison averages Brier at 5–8. Main validation curves do not select checkpoints or rates. |

The exact settings and seeds are in
[the configuration](../configs/architecture_comparison.json). The base seed is
2026111901; distinct reproducible stream, block and model seeds are derived from
it. Bootstrap seed 2026111902 supplies 10,000 whole-block resamples.

There are 18 calibration fits, 48 development neural fits
(`2 blocks × 2 hosts × 4 arms × 3 rates`) and 128 main neural fits
(`16 blocks × 2 hosts × 4 arms`). The development and main blocks are not parts of
one held-out temporal split: these are independent synthetic draws at one fixed
observation origin.

## Four neural arms and direct forecasts

For query $q=95+h$ and a recorded event at $t_j$, let $d=q-t_j$. The candidate's
fitted posterior supplies period masses $m=(m_2,m_4)$. It can use its own and its
neighbor's records, including monitored opportunities with no record. A missing
median-gap estimate does not mean no posterior is available.

Define a two-coordinate phase vector for each supported period:

```math
u_P(d)=\left[\cos\left(2\pi(d\bmod P)/P\right),
              \sin\left(2\pi(d\bmod P)/P\right)\right].
```

| Arm | Query-time representation |
|---|---|
| Raw | The host's cosine time encoding at lag $d$, normalized to norm two. |
| Hard | Keep the most probable period; exact ties choose period two. |
| Equal | Keep both period channels with weights $(1,1)/\sqrt{2}$. |
| Fitted-soft | Keep both channels with weights $m/\lVert m\rVert_2$. |

For the periodic arms, concatenate $w_2u_2(d)$ and $w_4u_4(d)$, then repeat that
four-coordinate bank four times to form a 16-coordinate vector. Its norm is two
for every valid event. Padded slots are zero. A tiny mass correction accepts only
float64 roundoff within $10^{-12}$; substantive probability errors stop the run.

All arms concatenate their query vector with the same 16-coordinate encoding of
cutoff age $95-t_j$. A learned 32-to-16 affine fusion begins at $[0.5I,0.5I]$ with
zero bias. Matching the **input bank** norm controls that simple magnitude
difference; it does not match fused activations, attention allocations, gradients
or optimization trajectories.

In TGN the fused vector replaces query-neighbor time features entering attention
keys and values. Historical encoding and functional GRU memory updates remain
unchanged. The host reconstructs the 16 observed timestamps from zero memory,
with atomic updates for simultaneous events. TGN has 50,434 trainable parameters.

GraphMixer uses the fused time vector alongside event attributes in its temporal
token branch: projection to 32 channels, two residual token/channel mixer blocks,
then valid-token averaging. Its node-context branch uses observed role features
and incident neighbor roles. It has no recurrent memory or attention; its cosine
time encoder is fixed in every arm. GraphMixer has 47,538 trainable parameters.
The shared decoder design consumes all three role representations, but the
hosts differ in their representational mechanisms and parameter counts.

The raw horizon and hidden-sharing decoder slots are zero. Neither fitted period
masses nor direct forecasts enter the decoder. Hard/equal/fitted-soft predictions
therefore repeat after four steps by construction; a small cycle difference is
not evidence of learned extrapolation. Both the forecast error and the comparison
against direct probability forecasting matter.

Direct references use the same fitted clock model without a neural decoder:
own-history hard/soft and candidate-plus-neighbor hard/soft forecasts. A
known-generating-law context-soft forecast is an evaluation-only reference.
The main direct baseline is **fitted context-soft**, not the known-law reference.
It averages event probabilities, whereas the neural soft arm combines phase
features before a nonlinear learned model. These are different operations.

## Measurements and interpretation

The primary contrasts are fitted-soft minus equal Brier **within each host**.
Soft–hard, soft–raw, soft–direct and the between-host contrast of soft–equal
differences are also reported. Primary means weight motifs within a horizon,
horizons 5–8 and main blocks equally. The output includes all horizons, taught
horizons, every block and subgroups for empty/sparse histories, period uncertainty,
hard-clock correctness and forecast disagreement.

Entropy at least 0.5 bits defines the declared high-uncertainty stratum. True
clocks and hidden sharing indicators are diagnostics only, never model inputs.
Subgroup counts are candidate–horizon placements, not independent replications.
Pointwise 95% paired bootstrap intervals resample all 16 whole blocks and are not
multiplicity-adjusted. There is no formal scientific pass/fail rule. Brier and
log loss measure probability accuracy; AUC/AP measure ranking and need not agree.
The analysis checks ties and compares logit versus probability ranking.

## Checks and implementation boundary

The user-run GPU preflight uses three hand-built histories and zero optimizer
steps. It checks identical initialization within each host, batching, empty
histories, matched norms, one-hot hard/soft equivalence, candidate-specific
conditioning, checkpoint restoration, cycle symmetry and gradients through each
host. Forward tolerances are absolute and relative $2\times10^{-5}$; bank-norm
tolerance is $10^{-6}$. This repository's local tests do not execute that fixture.

Scientific modules are retained byte-for-byte from the experiment package. The
portable runner replaces Drive initialization, manual approval prompts and
export packaging with explicit commands, immutable receipts and verified retry.
The unused Drive workflow section is removed from the public specification;
the retained clock-fitting input loses only its unused Drive root. Seeds,
data generation, fitting, tensors, budgets in updates, metrics and selection are
unchanged. These orchestration changes give the rerun a new identity rather than
pretending to reproduce the original freeze record.

GraphMixer follows the pinned
[TGM example](https://github.com/tgm-team/tgm/blob/0678c1310e6e2b14f147b366b76ff605a0626aa4/examples/linkproppred/graphmixer.py),
but changes widths, role features, padding, decoder and candidate conditioning for
this task. Exact upstream snapshots and the TGM MIT license are retained under
[`upstream/`](../experiments/architecture_comparison/upstream/). The functional
TGN host retains the existing TGL/DyGLib attribution; see the root notices.

For $B$ motifs, $H$ horizons, $L\le32$ tokens and bank width $d=16$, the additional
two-period bank costs $O(BHLd)$ and its dense fusion $O(BHLd^2)$. These exclude
clock inference, history reconstruction, training and I/O. They are not a claim
that candidate-conditioned models preserve efficient node-level caching on
large graphs. A benefit in this adaptation is evidence about representation
portability, not general superiority of GraphMixer, TGN or graph learning.
