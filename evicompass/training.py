"""Three-stage fitting and realized-gain teacher with strict split boundaries.

Annotations appear only in offline losses and teacher label files. The teacher
executes candidate tools on cloned environments, so each endpoint is scored by
the exact frozen answer path deployed by the Engine. Exhaustive bounded search
can be expensive; no hidden oracle interval or hand-assigned gain is used.
"""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from .data import fit_rms_scales, public_sample, validate_dataset, write_jsonl


def _partition(samples, split):
    selected = [sample for sample in samples if sample.get("split") == split]
    if not selected:
        raise ValueError(f"training stage requires a nonempty {split!r} partition")
    return selected


def _float(value):
    return float(value.detach().cpu()) if hasattr(value, "detach") else float(value)


def _no_grad():
    try:
        import torch
        return torch.no_grad()
    except ImportError:
        return nullcontext()


def _engine(sample, backend, config):
    from .engine import Engine
    environment = Engine(public_sample(sample), backend, config)
    environment.initialize()
    return environment


def _exploration_states(sample, backend, config, seed):
    """Predetermined legal sampling; never consults the sample's annotations."""
    environment = _engine(sample, backend, config)
    states = [deepcopy(environment.state)]
    rng = random.Random(seed)
    for _ in range(config.max_calls):
        menu = environment.legal_actions()
        if not menu:
            break
        environment.step(menu[rng.randrange(len(menu))])
        states.append(deepcopy(environment.state))
    return states


def _fixed_facts(labels, state):
    """Freeze the necessary claim set and canonical hypothesis ordering."""
    claims = {claim["id"]: claim for claim in state.get("claims", [])}
    targets = []
    for fact in labels.get("facts", []):
        if not fact.get("necessary", False) or fact.get("hypothesis_id") is None:
            continue
        claim = claims.get(fact["claim_id"], {})
        hypotheses = fact.get("hypothesis_ids", claim.get("hypothesis_ids", []))
        if len(hypotheses) < 2 or fact["hypothesis_id"] not in hypotheses:
            raise ValueError(f"Offline necessary fact {fact['claim_id']} needs its canonical hypothesis_ids")
        if len(set(hypotheses)) != len(hypotheses):
            raise ValueError("Offline fact hypotheses must be unique")
        runtime_hypotheses = claim.get("hypothesis_ids")
        if runtime_hypotheses and set(runtime_hypotheses) != set(hypotheses):
            raise ValueError("Offline and runtime fact hypothesis sets differ")
        targets.append((fact["claim_id"], tuple(hypotheses), hypotheses.index(fact["hypothesis_id"])))
    return tuple(targets)


def fact_loss(state, fixed_facts, probability_floor=1e-6):
    """Uniform fallback exists only in this offline score, not runtime state."""
    losses = []
    runtime_claims = {claim["id"]: claim for claim in state.get("claims", [])}
    for claim_id, hypotheses, target in fixed_facts:
        summary = state.get("fusion", {}).get(claim_id, {})
        probabilities = summary.get("probabilities")
        runtime_hypotheses = runtime_claims.get(claim_id, {}).get("hypothesis_ids")
        if runtime_hypotheses and (len(runtime_hypotheses) != len(hypotheses)
                                   or set(runtime_hypotheses) != set(hypotheses)):
            raise ValueError("A trajectory changed a necessary claim's hypothesis set")
        if probabilities is None:
            probability = 1.0 / len(hypotheses)
        else:
            if len(probabilities) != len(hypotheses):
                raise ValueError("A trajectory changed a necessary claim's hypothesis set")
            if not runtime_hypotheses:
                raise ValueError("Available fact probabilities need explicit runtime hypothesis ordering")
            # Fixed annotation order need not match a parser's ordering. Score
            # the semantic target, not the same array position in two orders.
            runtime_target = runtime_hypotheses.index(hypotheses[target])
            probability = float(probabilities[runtime_target])
            if not math.isfinite(probability) or probability < 0 or probability > 1:
                raise ValueError("Invalid probability during offline fact scoring")
        losses.append(-math.log(max(probability_floor, probability)))
    return float(np.mean(losses)) if losses else 0.0


def teacher_target(engine, labels, config, depth=None):
    """Execute all feasible trajectories up to depth two and choose their first action.

Tie order is lower acquisition cost, fewer calls, then stable JSON parameter
order. STOP has utility zero. The input environment and its state are unchanged.
The returned gains and labels must be stored offline, never in a controller state.
"""
    if "answer" not in labels:
        raise ValueError("Teacher supervision requires a verified reference answer")
    # Engine.__init__ creates a nonempty state before initializing judgments.
    # initialize() is idempotent; truthiness of state is not a readiness check.
    if hasattr(engine, "initialize"):
        engine.initialize()
    fixed_facts = _fixed_facts(labels, engine.state)
    remaining = max(0, int(engine.state["budget"]["max_calls"] - engine.state["budget"]["calls"]))
    depth = min(remaining, config.teacher_depth if depth is None else int(depth))
    if depth < 0 or depth > 2:
        raise ValueError("The manuscript teacher supports a bounded depth of 0, 1 or 2")

    def score(environment):
        with _no_grad():
            answer = _float(environment.backend.answer_loss(environment.state, labels))
        if not math.isfinite(answer):
            raise ValueError("Nonfinite frozen answer loss in teacher scoring")
        return answer + config.fact_weight * fact_loss(environment.state, fixed_facts, config.probability_floor)

    baseline = score(engine)
    origin_budget = dict(engine.state["budget"])
    best = {"target_id": "STOP", "utility": 0.0, "cost": 0.0,
            "trajectory": [], "baseline_loss": baseline, "endpoint_loss": baseline}
    candidate_count = 0

    def traverse(environment, trajectory, remaining_depth):
        nonlocal candidate_count, best
        if remaining_depth == 0:
            return
        menu = sorted(environment.legal_actions(), key=lambda action: json.dumps(action, sort_keys=True, ensure_ascii=False))
        for action in menu:
            child = environment.clone()
            child.step(action)
            path = trajectory + [deepcopy(action)]
            budget = child.state["budget"]
            new = budget["new_raw"] - origin_budget["new_raw"]
            returned = budget["returned"] - origin_budget["returned"]
            calls = budget["calls"] - origin_budget["calls"]
            if new < 0 or returned < 0 or calls < 0:
                raise ValueError("Acquisition counters decreased along a teacher trajectory")
            # A zero budget permits no acquisition on that axis; 0/0 contributes 0.
            raw_cost = new / config.max_new_raw if config.max_new_raw else (0 if new == 0 else math.inf)
            return_cost = returned / config.max_returned if config.max_returned else (0 if returned == 0 else math.inf)
            cost = raw_cost + return_cost + calls * config.call_cost
            endpoint = score(child)
            utility = baseline - endpoint - config.cost_weight * cost
            candidate_count += 1
            parameter_order = json.dumps(path, sort_keys=True, ensure_ascii=False)
            previous_order = json.dumps(best["trajectory"], sort_keys=True, ensure_ascii=False)
            strictly_better = utility > best["utility"] + 1e-12
            tie_better = (utility > 0 and abs(utility - best["utility"]) <= 1e-12
                          and (cost, len(path), parameter_order) < (best["cost"], len(best["trajectory"]), previous_order))
            if strictly_better or tie_better:
                best = {"target_id": path[0]["id"], "utility": utility, "cost": cost,
                        "trajectory": path, "baseline_loss": baseline, "endpoint_loss": endpoint}
            traverse(child, path, remaining_depth - 1)

    traverse(engine, [], depth)
    best["candidate_endpoints"] = candidate_count
    best["fixed_necessary_claims"] = [entry[0] for entry in fixed_facts]
    return best


def _optimizer(backend, config, stage, total_steps):
    import torch
    groups = backend.trainable_parameters(stage)
    if not groups:
        raise ValueError(f"No trainable parameter groups for {stage}")
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay,
                                 betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_epsilon)
    warmup = config.evidence_warmup if stage == "evidence" else config.policy_warmup

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup - 1)
        progress = min(1.0, max(0.0, progress))
        return config.lr_final_ratio + (1 - config.lr_final_ratio) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    return optimizer, scheduler, parameters


def _fact_applicable(branch, claim, fact, observations):
    """Offline label mask: required operands and annotated support must be seen.

This checks annotation applicability only. It does not add support intervals,
source catalogs, or any label to a model prompt or to a runtime branch.
"""
    if fact.get("applicable_scales") is not None and branch.get("scale") not in fact["applicable_scales"]:
        return False
    records = [record for record in branch.get("records", []) if record.get("support") and record.get("values")]
    observed_operands = {record.get("window_id") for record in records}
    if any(operand not in observed_operands for operand in claim.get("required_operands", [])):
        return False
    intervals = fact.get("support_intervals")
    if intervals is None:
        return True
    catalog = {observation["id"]: observation for observation in observations}
    visible = set()
    for record in records:
        for coordinate in record["support"]:
            try:
                decoded = json.loads(coordinate) if isinstance(coordinate, str) else coordinate
                if isinstance(decoded, (list, tuple)) and len(decoded) == 3:
                    visible.add(tuple(decoded))
            except (ValueError, TypeError):
                continue
    for interval in intervals:
        if not isinstance(interval, dict) or interval.get("window_id") not in catalog:
            raise ValueError("Fact support_intervals must reference declared observation windows")
        observation = catalog[interval["window_id"]]
        start, end = interval.get("start"), interval.get("end")
        if (not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start < end <= len(observation["values"])):
            raise ValueError("Fact support interval is outside its observation window")
        for index in range(start, end):
            coordinate = (observation.get("source_id"), observation["variable"], observation.get("start", 0) + index)
            if coordinate not in visible:
                return False
    return True


def _labeled_branch_targets(state, labels, observations):
    claims = {claim["id"]: claim for claim in state.get("claims", [])}
    labels_by_claim = {fact["claim_id"]: fact for fact in labels.get("facts", [])
                       if fact.get("hypothesis_id") is not None}
    targets = []
    for branch in state.get("branches", []):
        claim_id = branch.get("claim_id")
        fact, claim = labels_by_claim.get(claim_id), claims.get(claim_id)
        if fact is None or claim is None or not claim.get("valid", True):
            continue
        if not _fact_applicable(branch, claim, fact, observations):
            continue
        if fact["hypothesis_id"] not in claim.get("hypothesis_ids", []):
            continue
        targets.append((branch, claim, fact["hypothesis_id"]))
    return targets


def _visible_answer_labels(state, labels, observations):
    """Mask unavailable final-fact targets for stage-one fitting only.

The frozen teacher deliberately does NOT use this helper: its complete answer
reference and necessary-fact target set must stay fixed along every trajectory.
"""
    result = deepcopy(labels)
    claims = {claim["id"]: claim for claim in state.get("claims", []) if claim.get("valid", True)}
    for fact in result.get("facts", []):
        if fact.get("hypothesis_id") is None:
            continue
        claim = claims.get(fact["claim_id"])
        visible = claim is not None and any(
            branch.get("claim_id") == claim["id"] and _fact_applicable(branch, claim, fact, observations)
            for branch in state.get("branches", []))
        if not visible:
            fact["hypothesis_id"] = None
    return result


def _replay_state(sample, cached_state, backend, config):
    """Recompute serialized opinions under current evidence parameters.

Training caches annotation-free tool trajectories, not permanently stale model
opinions. Replaying them also preserves deployment cache/update ordering.
"""
    environment = _engine(sample, backend, config)
    for entry in cached_state.get("history", []):
        if "action" in entry:
            environment.step(entry["action"])
    return environment.state


def _backward_evidence_batch(batch, backend, config):
    """Accumulate exactly the batch objective while releasing each forward graph.

``batch`` holds detached deployment states. Answer terms are normalized by the
number of questions and evidence terms by the full batch's valid view count,
not by each question's potentially different number of views.
"""
    import torch
    targets_by_sample = [_labeled_branch_targets(state, sample["labels"], sample["observations"])
                         for sample, state in batch]
    valid_views = sum(len(targets) for targets in targets_by_sample)
    answer_sum, evidence_sum = 0.0, 0.0
    for (sample, state), targets in zip(batch, targets_by_sample):
        answer_labels = _visible_answer_labels(state, sample["labels"], sample["observations"])
        answer = backend.answer_loss(state, answer_labels)
        if not torch.isfinite(answer):
            raise ValueError("Nonfinite evidence answer loss")
        answer_sum += _float(answer)
        (answer / len(batch)).backward()
        del answer
        for branch, claim, hypothesis_id in targets:
            evidence = backend.evidence_loss(branch, claim, state["question"], state.get("context", {}),
                                             hypothesis_id, permute=True)
            if evidence is None:
                raise ValueError("Backend masked a prevalidated factual target; batch denominator would be incorrect")
            if not torch.isfinite(evidence):
                raise ValueError("Nonfinite branch evidence loss")
            evidence_sum += _float(evidence)
            (evidence * (config.evidence_weight / valid_views)).backward()
            del evidence
    answer_mean = answer_sum / len(batch)
    evidence_mean = evidence_sum / valid_views if valid_views else 0.0
    return {"loss": answer_mean + config.evidence_weight * evidence_mean,
            "answer_loss": answer_mean, "evidence_loss": evidence_mean, "labeled_views": valid_views}


def _backward_policy_batch(batch, backend):
    """Accumulate mean action CE without retaining multiple Qwen forward graphs."""
    import torch
    loss_sum = 0.0
    for example in batch:
        term = backend.policy_loss(example["state"], example["actions"], example["target_id"], permute=True)
        if not torch.isfinite(term):
            raise ValueError("Nonfinite policy loss")
        loss_sum += _float(term)
        (term / len(batch)).backward()
        del term
    return loss_sum / len(batch)


def fit_evidence(samples, backend, config):
    """Fit adapter + evidence LoRA only, with per-sample answer and valid-view NLL."""
    import torch
    validate_dataset(samples)
    selected = _partition(samples, "read")
    if any("answer" not in sample.get("labels", {}) for sample in selected):
        raise ValueError("Every evidence training sample needs a verified answer")
    backend.temperature = 1.0
    backend.rms_scales = fit_rms_scales(samples)
    backend.policy_requires_redistillation = True
    backend.set_stage("evidence")
    # State generation calls exactly the same execution/update path as deployment.
    # Probabilities and tool computations are serialized; no labels enter states.
    corpus = [(sample, state) for index, sample in enumerate(selected)
              for state in _exploration_states(sample, backend, config, config.seed + index)]
    optimizer, scheduler, parameters = _optimizer(backend, config, "evidence", config.evidence_steps)
    rng = random.Random(config.seed)
    history = []
    for step in range(config.evidence_steps):
        batch = [corpus[rng.randrange(len(corpus))] for _ in range(config.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            batch = [(sample, _replay_state(sample, state, backend, config)) for sample, state in batch]
        metrics = _backward_evidence_batch(batch, backend, config)
        norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
        optimizer.step()
        scheduler.step()
        history.append({"step": step + 1, **metrics, "gradient_norm": _float(norm)})
    backend.set_stage("calibration")
    return {"stage": "evidence", "updates": len(history), "samples": len(selected),
            "training_states": len(corpus), "history": history}


def fit_temperature(question_records, lower=-5.0, upper=5.0, iterations=96):
    """Optimize log(T) with per-record then per-question NLL weighting.

Each element is a list of (unscaled_logits, canonical_target_index). The bounded
scalar search is an explicit implementation choice; log-temperature is positive
after exponentiation. Empty questions are masked rather than negative targets.
"""
    records = []
    for question in question_records:
        valid = []
        for logits, target in question:
            logits = np.asarray(logits, dtype=float)
            if logits.ndim != 1 or len(logits) < 2 or not np.isfinite(logits).all() or not 0 <= target < len(logits):
                raise ValueError("Invalid temperature calibration record")
            valid.append((logits, int(target)))
        if valid:
            records.append(valid)
    if not records:
        raise ValueError("Temperature fitting needs valid factual calibration labels")
    if not lower < upper or iterations < 1:
        raise ValueError("Invalid log-temperature search bounds")

    def objective(log_temperature):
        temperature = math.exp(log_temperature)
        question_losses = []
        for question in records:
            losses = []
            for logits, target in question:
                scaled = logits / temperature
                maximum = float(scaled.max())
                losses.append(maximum + math.log(float(np.exp(scaled - maximum).sum())) - float(scaled[target]))
            question_losses.append(float(np.mean(losses)))
        return float(np.mean(question_losses))

    ratio = (math.sqrt(5) - 1) / 2
    left, right = float(lower), float(upper)
    first, second = right - ratio * (right - left), left + ratio * (right - left)
    f_first, f_second = objective(first), objective(second)
    for _ in range(iterations):
        if f_first < f_second:
            right, second, f_second = second, first, f_first
            first = right - ratio * (right - left)
            f_first = objective(first)
        else:
            left, first, f_first = first, second, f_second
            second = left + ratio * (right - left)
            f_second = objective(second)
    candidates = [left, right, (left + right) / 2]
    if lower <= 0 <= upper:
        candidates.append(0.0)
    log_temperature = min(candidates, key=objective)
    return {"temperature": math.exp(log_temperature), "nll_before": objective(0),
            "nll_after": objective(log_temperature), "questions": len(records),
            "records": sum(map(len, records)), "log_temperature_bounds": [lower, upper]}


def _calibrate_impl(samples, backend, config):
    validate_dataset(samples)
    selected = _partition(samples, "cal")
    backend.set_stage("calibration")
    backend.temperature = 1.0
    questions = []
    for index, sample in enumerate(selected):
        records = []
        facts = {fact["claim_id"]: fact for fact in sample.get("labels", {}).get("facts", [])
                 if fact.get("hypothesis_id") is not None}
        for state in _exploration_states(sample, backend, config, config.seed + 10000 + index):
            claims = {claim["id"]: claim for claim in state.get("claims", [])}
            for branch in state.get("branches", []):
                fact, claim = facts.get(branch.get("claim_id")), claims.get(branch.get("claim_id"))
                if fact is None or claim is None or not claim.get("valid", True):
                    continue
                if not _fact_applicable(branch, claim, fact, sample["observations"]):
                    continue
                if fact["hypothesis_id"] not in claim["hypothesis_ids"]:
                    raise ValueError("Calibration fact is outside canonical hypotheses")
                logits = branch.get("logits")
                if logits is not None:
                    records.append((logits, claim["hypothesis_ids"].index(fact["hypothesis_id"])))
        questions.append(records)
    report = fit_temperature(questions)
    backend.temperature = report["temperature"]
    backend.policy_requires_redistillation = True
    backend.set_stage("inference")
    report["stage"] = "calibration"
    return report


def calibrate(samples, backend, config):
    """Fit only on cal data; unsuccessful fitting leaves the old model intact."""
    previous_temperature = backend.temperature
    previous_stage = getattr(backend, "stage", "inference")
    previous_redistillation = getattr(backend, "policy_requires_redistillation", False)
    try:
        return _calibrate_impl(samples, backend, config)
    except Exception:
        backend.set_stage(previous_stage)
        backend.temperature = previous_temperature
        backend.policy_requires_redistillation = previous_redistillation
        raise


def _state_key(sample_id, state):
    # Preserve the exact public numeric evidence and the actions affecting the
    # legal menu. Exclude wall-clock timing, model usage and historical opinions:
    # identical evidence paths must deduplicate across DAgger collection rounds.
    canonical = {key: state[key] for key in ("question", "context", "options", "budget",
                 "fusion", "localization", "catalog", "claims", "branches") if key in state}
    canonical["used_actions"] = sorted((entry["action"] for entry in state.get("history", [])
                                        if "action" in entry),
                                       key=lambda action: json.dumps(action, sort_keys=True, ensure_ascii=False))
    serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sample_id + ":" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _collect_policy_examples(selected, backend, config, examples, seen, round_number):
    """Aggregate initial, exploration, teacher and current-policy visited states."""
    rng = random.Random(config.seed + round_number * 100003)
    for sample in selected:
        initial = _engine(sample, backend, config)
        environments = [(initial, "initial")]
        # Legal exploration is annotation-free; teacher path uses labels offline.
        for strategy in ("exploration", "teacher", "policy"):
            environment = initial.clone()
            environments.append((environment.clone(), strategy))
            for _ in range(config.max_calls):
                menu = environment.legal_actions()
                if not menu:
                    break
                if strategy == "exploration":
                    target_id = menu[rng.randrange(len(menu))]["id"]
                elif strategy == "policy":
                    target_id = backend.choose_action(environment.state, menu)
                else:
                    target_id = teacher_target(environment, sample["labels"], config)["target_id"]
                if target_id == "STOP":
                    break
                lookup = {action["id"]: action for action in menu}
                if target_id not in lookup:
                    raise ValueError(f"Policy selected illegal action {target_id}")
                environment.step(lookup[target_id])
                environments.append((environment.clone(), strategy))
        for environment, origin in environments:
            key = _state_key(sample["sample_id"], environment.state)
            if key in seen:
                seen[key]["origins"] = sorted(set(seen[key]["origins"]) | {origin})
                continue
            target = teacher_target(environment, sample["labels"], config)
            example = {"sample_id": sample["sample_id"], "state": deepcopy(environment.state),
                       "actions": deepcopy(environment.legal_actions()), "target_id": target["target_id"],
                       "teacher": target, "origins": [origin], "aggregation_round": round_number}
            examples.append(example)
            seen[key] = example


def distill_policy(samples, backend, config, output_dir=None):
    import torch
    validate_dataset(samples)
    selected = _partition(samples, "route")
    if any("answer" not in sample.get("labels", {}) for sample in selected):
        raise ValueError("Policy training requires verified reference answers")
    backend.policy_requires_redistillation = True
    backend.initialize_policy()
    backend.set_stage("policy")
    optimizer, scheduler, parameters = _optimizer(backend, config, "policy", config.policy_steps)
    examples, seen, history = [], {}, []
    rng = random.Random(config.seed + 1)
    rounds = max(1, config.aggregation_rounds + 1)
    for round_number in range(rounds):
        _collect_policy_examples(selected, backend, config, examples, seen, round_number)
        updates = config.policy_steps // rounds + int(round_number < config.policy_steps % rounds)
        for _ in range(updates):
            batch = [examples[rng.randrange(len(examples))] for _ in range(config.batch_size)]
            optimizer.zero_grad(set_to_none=True)
            loss = _backward_policy_batch(batch, backend)
            norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            scheduler.step()
            history.append({"step": len(history) + 1, "loss": loss, "gradient_norm": _float(norm),
                            "aggregation_round": round_number, "states": len(examples)})
    if output_dir is not None:
        write_jsonl(Path(output_dir) / "offline_policy_labels.jsonl", examples)
    backend.set_stage("inference")
    if config.policy_steps > 0:
        backend.policy_requires_redistillation = False
    return {"stage": "policy", "updates": len(history), "samples": len(selected),
            "training_states": len(examples), "aggregation_rounds": rounds - 1,
            "state_origins": {origin: sum(origin in example["origins"] for example in examples)
                              for origin in ("initial", "exploration", "teacher", "policy")},
            "history": history}


def validation_loss(samples, backend, config):
    """Read-only policy-distribution shift diagnostic; no temperature refit."""
    selected = [sample for sample in samples if sample.get("split") == "val" and "answer" in sample.get("labels", {})]
    initial_values, final_values, calls = [], [], []
    for sample in selected:
        environment = _engine(sample, backend, config)
        with _no_grad():
            initial_values.append(_float(backend.answer_loss(environment.state, sample["labels"])))
        for _ in range(config.max_calls):
            menu = environment.legal_actions()
            if not menu:
                break
            chosen = backend.choose_action(environment.state, menu)
            if chosen == "STOP":
                break
            lookup = {action["id"]: action for action in menu}
            if chosen not in lookup:
                raise ValueError("Validation policy selected an illegal action")
            environment.step(lookup[chosen])
        with _no_grad():
            final_values.append(_float(backend.answer_loss(environment.state, sample["labels"])))
        calls.append(environment.state["budget"]["calls"])
    return {"questions": len(final_values),
            "initial_answer_nll": float(np.mean(initial_values)) if initial_values else None,
            "answer_nll": float(np.mean(final_values)) if final_values else None,
            "policy_mean_calls": float(np.mean(calls)) if calls else None}


def train_pipeline(samples, backend, config, output_dir=None):
    """Run fixed-budget evidence fitting, independent calibration and DAgger.

Test samples are validated for split leakage but never used for fitting,
calibration, model selection, or teacher search. Saved output is a newly trained
model and its actual logs, not the historical paper checkpoint.
"""
    import torch
    if config.evidence_steps < 1 or config.policy_steps < 1:
        raise ValueError("A complete three-stage training run requires positive evidence_steps and policy_steps")
    validate_dataset(samples)
    for split in ("read", "route", "cal"):
        _partition(samples, split)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    report = {"configuration": config.to_dict(), "evidence": fit_evidence(samples, backend, config)}
    report["calibration"] = calibrate(samples, backend, config)
    report["policy"] = distill_policy(samples, backend, config, output_dir)
    report["validation"] = validation_loss(samples, backend, config)
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        backend.save(directory / "checkpoint.pt")
        (directory / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report
