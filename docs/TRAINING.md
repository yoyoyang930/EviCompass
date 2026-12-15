# Three-stage training and the offline tool teacher

This implementation follows the method interfaces in the final manuscript. New
runs produce their own models, trajectories, and metrics; they do not recover
the paper's historical tables or constitute completed training on real data.
`NumpyBackend` is a deterministic software fixture. `TorchBackend(tiny=True)`
uses a randomly initialized small model to check actual backpropagation and
parameter-freezing boundaries; it is not suitable for performance comparisons.

Training the full model requires a local base model, verifiable labels, and
source-disjoint `read`/`route`/`cal`/`val`/`test` partitions. See
[DATA_FORMAT.md](DATA_FORMAT.md) for the data schema. Model loading is local by
default and does not automatically download weights.

```powershell
python -m evicompass train --data data/dataset.jsonl --output runs/qwen --model-path models/Qwen2.5-1.5B-Instruct --config configs/paper.json
```

Training saves `checkpoint.pt`, `training_report.json`, and
`offline_policy_labels.jsonl`. The last file contains offline targets,
counterfactual gains, and complete training states. It must not be used as
deployment input or as a test-time tool menu.

## Stage one: the evidence adapter and evidence LoRA

This stage uses only the `read` partition. The base model and numerical
transforms remain fixed while the numerical adapter and independent evidence
LoRA are trained:

`loss = mean(answer_NLL_per_question) + 0.2 * mean(valid_claim_view_NLL)`.

The answer loss uses the same answer path as deployment. Closed-choice answers
use cross-entropy over single-token candidate identifiers. Open answers use
the mean negative log-likelihood of the reference response tokens. When final
fact labels are available, the final response also includes a JSON object of
facts supporting the answer. This component is trained with the same fact-output
prompt used at deployment. Its response-token NLL and the answer component are
combined with token-count weighting within the same `L_ans`. Ground truth
appears only as a response-loss target, never in the inference-time fact-generation
prompt. Final facts are not copied from the fused argmax.

Missing fact labels, invalid claims, and inapplicable scales are masked out of
the fact loss; they are not negative examples. Claim-view supervision and
calibration records are also masked if any operand in `required_operands` is
unobserved, or if labeled `support_intervals` are not fully visible in the
branch's native support. When support-interval annotations are absent, the
implementation uses the declared scale applicability and does not infer hidden
event locations.

Stage-one final-fact responses likewise supervise only facts currently visible
in at least one applicable branch. Other facts receive `hypothesis_id=null` in
a copy of the labels, and their response tokens are masked by the model. The
original annotations remain unchanged. This filtering determines offline loss
applicability only; annotated intervals never enter model inputs or tool menus.
A scale branch reads only its own numerical memory, never other branches'
opinions or ground truth.

Training states include initial states and trajectories from predetermined legal
exploration. Exploration samples only from the public legal menu, without
consulting answers, factual ground truth, or annotated intervals. Before each
parameter update, the selected trajectories are replayed to obtain judgments
from the current evidence model, avoiding persistent reuse of probabilities
produced by older parameters. Numerical transforms, the executor, and probability
serialization stop gradients; the adapter and response path remain
differentiable.

Variable RMS factors are fitted only on the `read` partition and then frozen.
LoRA targets only the query and value projections, with `rank=4` and `alpha=8`.
The paper specifies 384 evidence updates, batch size 8 for DBPA, and batch size
4 for the other specified public datasets. The general configuration uses 4;
set it explicitly to 8 for DBPA.

AdamW uses a LoRA learning rate of `2e-4`, adapter learning rate of `1e-3`, weight
decay `0.01`, `betas=(0.9,0.999)`, `epsilon=1e-8`, and gradient clipping at 1.
The evidence stage uses 20 warmup steps, followed by cosine decay to 0.1 times
the initial learning rate.

Each batch accumulates gradients through individual backward passes to avoid
retaining four or eight complete Qwen forward graphs simultaneously. Batch
states are first replayed without gradients to count all valid claim-views.
Each answer loss is divided by the number of questions in the batch; each fact
loss is multiplied by 0.2 and divided by the total number of valid views in the
batch. Each term is backpropagated immediately, releasing its graph. Gradients
are still clipped once and parameters updated once per batch. The policy stage
similarly accumulates the batch-mean action loss. This preserves the original
batch objective; it does not average fact losses separately within each question
and then average those question-level values.

## Stage two: freezing and temperature calibration

The evidence LoRA and adapter are completely frozen. Raw branch logits are
collected only on the independent `cal` partition, using predetermined legal
trajectories that do not depend on labels. Valid fact NLL is averaged within
each question first, then across questions, so questions with more views do not
receive greater weight.

The implementation optimizes `log(T)` over the engineering search range
`[-5,5]` using 96 golden-section iterations, also comparing the result with
`T=1`. It reports the measured NLL before and after calibration. The search
range and iteration count are implementation choices, not additional
experimental findings from the paper.

If `cal` contains no valid fact labels, the default three-stage pipeline fails
explicitly. Data with answer labels only can still be used with
`fit_evidence()` and `distill_policy()`, but the run must explicitly declare
`T=1` as uncalibrated or use another compliant, independent fact-calibration
dataset. Answer probabilities or test labels must not be substituted for branch
calibration.

Calibrated branch probabilities do not automatically imply calibrated fused
probabilities or final answers. Evaluation separately reports Brier score, NLL,
and ECE for the actual final outputs. The temperature must not be refitted in
response to test results.

After the standalone `calibrate` command succeeds, the model is marked
`policy_requires_redistillation=True`. The prediction command refuses to deploy
this state because changing `T` also changes policy inputs and the frozen
teacher's scores. Run `train-policy` on the `route` partition to distill the
policy again before prediction. If calibration fails, the original temperature,
training stage, and marker are restored rather than leaving a partially
calibrated state.

## Stage three: realized tool gains and independent policy distillation

This stage uses only the `route` partition, which must be disjoint from
`read`/`cal`/`val`/`test` with respect to events, overlapping windows, and
reference measurements. The policy LoRA is initialized by copying the evidence
LoRA; only the policy LoRA is updated afterwards. The base model, adapter,
evidence LoRA, and `T` remain frozen, and the optimizer is recreated. The paper's
defaults are 96 policy updates and 8 warmup steps.

For each training state, the teacher clones the environment and actually
executes budget-feasible one-step and two-step candidate trajectories. It then
scores them with the same frozen answer model used at deployment. Each
trajectory's necessary-fact set is fixed at its starting state:

```text
loss(S) = answer_NLL(S) + 0.2 * necessary_fact_NLL(S)
cost(tau) = new_raw / B_raw + returned / B_return + 0.5 * calls
utility(tau) = loss(S) - loss(S_tau) - 0.05 * cost(tau)
```

`new_raw` counts only previously unvisited raw scalars. Reanalyzing observed
data still incurs returned-scalar and tool-call costs. The defaults are
`B_raw=128`, `B_return=128`, and at most two calls, with initial accesses
recorded separately. If a budget is zero and no acquisition occurs on that
axis, its cost contribution is zero; the implementation does not divide by zero.

For a necessary claim without evidence, the teacher uses a uniform probability
`1/K` only in the offline loss. Runtime state remains unknown, and no artificial
evidence is created. Probabilities are clipped at `1e-6` before taking logarithms.
Samples without fact labels use answer gains only. Necessary claims cannot be
dropped along a trajectory. If parsing fails, the complete hypothesis list must
be supplied in the offline fact annotation. Teacher and validation scoring use
the fixed, complete original answer and fact references, rather than the
visibility-dependent label copies used in stage one. Otherwise, dropping unseen
facts could create spurious utility improvements.

The empty STOP trajectory has utility 0. The teacher selects the first action
of the highest positive-utility trajectory, or STOP if none has positive utility.
Ties favor lower cost, then fewer calls, then a fixed JSON parameter ordering.
Two-step search can capture delayed gains when localization has no immediate
benefit but a subsequent rotation does. Trajectories are rescored at each later
state. Search covers only the public finite menu; it is not globally optimal
search and does not guarantee that every deployed action improves accuracy.

Action cross-entropy is normalized over legal actions and STOP only. Action
identifiers and their parameter table are permuted together. Training covers
initial states, legal exploration states, teacher-path states, and states
visited by the current policy. The same frozen teacher relabels and aggregates
the current policy's states. The default `aggregation_rounds=1` means one
additional aggregation round after the initial collection; the total update
budget remains 96. Round counts and stopping rules must be selected in advance
on `val`, never adjusted using `test`.

State deduplication retains numerical evidence and previously used actions,
while ignoring elapsed time and model-call counters. Consequently, the same
evidence trajectory collected in multiple rounds merges its origin markers.
Necessary facts are scored by semantic hypothesis ID, preventing label
mismatches when array ordering differs. Changing the hypothesis set along a
trajectory raises an error.

The complete `train_pipeline()` requires at least one evidence update and one
policy update. If a standalone policy helper is configured for zero updates,
it does not clear the redistillation-required marker and cannot claim to have
completed policy training.

## Validation, costs, and implementation boundaries

`validation_loss()` actually runs the current policy on `val` and reports initial
and final answer NLL plus mean tool-call count. This checks policy-induced state
changes without updating parameters or temperature. Evaluate `test` only after
the configuration and training budgets are fixed. The program does not
automatically search hyperparameters or select checkpoints using test scores.

Teacher enumeration can be expensive. Candidate counts depend on the public
window grid, number of variables, scales, and rotation orders; two-step search
cost grows approximately quadratically with menu size. The default
`max_action_candidates=32` is an engineering bound on the public finite menu.
Selection rotates across claims and tool kinds, then disperses intervals,
scales, and orders using the random seed, call step, and a stable action hash.
It never ranks candidates using answers or fact labels. Teacher and deployment
policy use the same menu, and the teacher searches only within that menu; this
does not establish optimality over all parameter combinations. Freeze this
setting before training. Setting it to 0 retains all candidates for small
datasets, but can exceed the model's context limit.

Development checks may explicitly reduce candidate lengths, rotation orders,
`levels`, `max_calls`, and update counts, provided the configuration is saved.
Such runs cannot be reported as results under the paper's default configuration.

The paper's numerical defaults are `N_tok=12`; an adapter with two
cross-attention layers, width 64, four heads, and feed-forward width 128;
`J=3`; `B=8` localization bins; local lengths 32/64/128; at least 16 points;
and rotation orders 0/0.5/1/1.25. Public grid stride 32, `initial_cells=8`,
candidate limit 32, temperature-search settings, exploration sampling, and the
aggregation-round count are engineering choices.

A zero-order readout returns `4PQ` real scalars; a nonzero-order paired readout
returns `8PQ`. The executor chooses a common `Q` from the remaining return
budget. Tool-call and raw-access/return budgets do not account for model time
spent on offline teacher search; training elapsed time must be recorded
separately.

`tests/test_data_training_evaluation.py` includes actual tiny neural-network
tests. They check finite answer/fact/action losses, real adapter and policy
weight updates, fixed base-model weights, and unchanged evidence LoRA, adapter,
and temperature during policy training. Additional tests cover source leakage,
fixed test splits, delayed two-step gains, offline uniform scoring for unknown
claims, question-weighted calibration, and metric denominators. These checks
establish that the code paths run; they do not demonstrate reproduction of the
paper's performance.

