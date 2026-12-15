# Internal API contract

This is implementation documentation, not a record of reproduced experiments.
All paths are relative to this self-contained project. Python 3.10+.

## Samples and offline labels

A sample is a JSON object with `sample_id`, `event_id`, `source_group`, `split`
(`read`, `route`, `cal`, `val`, `test`), `dataset`, `capability` (U/P/R/D),
`question`, `context`, optional `options` (list of strings), `observations`,
and optional explicitly public `claims`. Labels are under `labels` only and
are removed before initializing deployment state.

An observation has `id`, `variable`, `source_id`, `version` (default `1`),
`start` (native absolute integer origin, default 0), `dt` (>0), `values`
(one regularly sampled channel), `initial_ranges` (half-open local indices),
`role` (target/reference/related), optional `unit`, and `accessible` (default
true). Full values stay in the executor store; only accessed values enter state.
Missing/nonfinite/irregular values are rejected at transform time, never
silently filled. Public catalog exposes IDs, lengths, roles, units and dt only.

A claim has `id`, `predicate_id`, `variables` (public variable names),
`temporal_roles` mapping role to a list of `{window_id,start,end}`, `conditions`
(dictionary of public values), `condition_sources` (question/public_config/context),
`hypothesis_ids` (canonical ordered semantic strings), `required_operands`
(window IDs), optional `parent_id`, plus validator-produced `valid` and `issues`.
No event support/ground truth may be used to construct it. An absent scope uses
the declared public window, not an annotated event interval.

Labels: `{answer: str, answer_index: optional int, facts: [
{claim_id, hypothesis_id, necessary: bool, applicable_scales: [str],
 annotation_source: str, support_intervals: optional list} ]}`.
Labels are offline loss targets only. No label field may enter model prompts.

## Engine and state

`Engine(sample, backend, config)` owns the private observation store.
`initialize()` returns state; `legal_actions()` returns a stable list of dicts;
`step(action)` executes and updates state; `run()` returns a prediction object.
`clone()` branches an engine for offline teacher enumeration, sharing backend.
`state` contains question/context/options, validated `claims` (list), `branches`
(list), `fusion` (claim_id to summary), `budget`, `localization`, `history`,
and public `catalog`. It contains no labels or unobserved raw values.

Each branch: `{id, claim_id, scale, operands, records, probabilities, logits,
coverage, provenance, version}`. Each numerical record has `kind`, `values`
(list of real scalars), `window_id`, `variable`, `operand`, `scale`, `domain`,
`coordinates` (one coordinate per scalar), `support` (native coordinate IDs),
`source_ids`, `derivation_ids`, `parent_version`, and optional `order`/`cells`.
Initial records and later tool records coexist, exact duplicates are removed.
Branch probabilities always replace prior versions. Context-only branches have
claim_id null and no probabilities. Provenance is the union of visible records.

`budget`: `{calls,new_raw,returned,initial_raw,max_calls,max_new_raw,max_returned}`.
Actions include `id`, `kind` (reread/observe/reference/localize/rotate), `claim_id`,
`operands` (list `{window_id,start,end}`), for rereading `scale`, and for
rotation `scale`,`order`. New observations return budgeted multiscale summaries;
every returned numerical scalar is charged, including recomputed parent values.
The executor determines Q using remaining return budget; callers cannot evade it.

## Backend (models.py)

`NumpyBackend(config)` is an explicit deterministic smoke-test fixture, not the
paper's learned model. `TorchBackend(config, model_path=None, device=None,
local_files_only=True, tiny=False)` is the real neural implementation. Tiny mode
uses randomly initialized small causal LM weights and only verifies the code path.

Both expose:

* `parse_claims(question, context, catalog, options, error=None)` -> list of dicts.
  Neural parser uses the frozen base with LoRA disabled. At most one repair.
* `judge(branch, claim, question, context)` -> `{logits:list,probabilities:list}`.
  A branch never sees other branch opinions. Temperature is applied here.
* `answer(state)` -> `{answer:str, answer_index:int|null, probabilities:list|null}`.
  Also returns model-generated `facts`, never a copy of fused argmax decisions.
* `choose_action(state, actions)` -> action ID or `STOP`. Only legal IDs are scored.
* `answer_loss(state, labels)` -> scalar tensor on TorchBackend.
* `evidence_loss(branch, claim, question, context, hypothesis_id, permute=True)`
  -> scalar tensor, or None for masked labels.
* `policy_loss(state, actions, target_id, permute=True)` -> scalar tensor.
* `set_stage(stage)` where stage is evidence/calibration/policy/inference.
* `trainable_parameters(stage)` -> optimizer groups including learning rates.
* `initialize_policy()` copies evidence LoRA to independent policy LoRA.
* `save(path)` / `load(path)` persist adapter, both LoRAs, temperature, RMS scales.
  Runtime config, backbone/tokenizer signatures and the recalibration policy
  invalidation marker are saved as well. CLI restores the saved runtime config.
* `temperature` positive float and `rms_scales` variable-name to float dictionary.

Torch losses preserve adapter gradients, but serialized probability opinions are
detached as the manuscript requires. Inference methods use no_grad. Training
uses the same prompt and numerical records as deployment.

## Training and evaluation

Training can import Engine, Config and TorchBackend lazily. Evidence fitting uses
read data only, calibration cal only, teacher/policy route only, validation for
selection, test for evaluation. Teacher computes loss by calling the deployed
answer loss and fixed necessary-claim set; it never puts labels in state. Teacher
enumerates feasible one/two-step actions and includes STOP utility zero.
Dataset/scorer and CLI helpers must not import Torch until needed.
