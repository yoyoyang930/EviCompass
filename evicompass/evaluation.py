"""Transparent evaluation; never inserts manuscript scores into new results.

Accuracy and joint metrics are percentages. Brier, NLL, ECE and ROUGE-L are
reported on a 0--1 scale. ROUGE-L uses Unicode words and individual CJK symbols,
without stemming; adapt a dataset's official scorer explicitly when available.
"""
from collections import defaultdict
import math
import re
import unicodedata

import numpy as np

from .data import public_sample


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join("".join(" " if unicodedata.category(ch).startswith("P") else ch
                            for ch in text).split())


def _tokens(text):
    return re.findall(r"[\u3400-\u9fff]|[^\W_]+", normalize_text(text), flags=re.UNICODE)


def rouge_l(prediction, reference):
    """Longest-common-subsequence F1, with explicit empty-string behavior."""
    left, right = _tokens(prediction), _tokens(reference)
    if not left or not right:
        return float(left == right)
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for column, other in enumerate(right, 1):
            current.append(previous[column - 1] + 1 if token == other
                           else max(current[-1], previous[column]))
        previous = current
    return 2.0 * previous[-1] / (len(left) + len(right))


def probability_metrics(probabilities, targets, bins=10, floor=1e-6):
    """Normalized multiclass Brier = sum((p-onehot)^2)/(2N)."""
    if len(probabilities) != len(targets):
        raise ValueError("probability and target lengths differ")
    if bins < 1 or not 0 < floor < 1:
        raise ValueError("invalid probability metric parameters")
    if len(targets) == 0:
        return {"count": 0, "brier": None, "nll": None, f"ece{bins}": None}
    briers, nlls, confidences, correct = [], [], [], []
    for distribution, target in zip(probabilities, targets):
        p = np.asarray(distribution, dtype=float)
        if (p.ndim != 1 or len(p) < 2 or not np.isfinite(p).all() or (p < 0).any()
                or not np.isclose(p.sum(), 1.0, atol=1e-5)):
            raise ValueError("final answer probabilities must be a finite normalized distribution")
        if not isinstance(target, (int, np.integer)) or not 0 <= target < len(p):
            raise ValueError("probability target is outside the hypothesis set")
        one_hot = np.zeros(len(p))
        one_hot[target] = 1
        briers.append(float(np.square(p - one_hot).sum()) / 2)
        nlls.append(-math.log(max(floor, float(p[target]))))
        confidences.append(float(p.max()))
        correct.append(float(int(np.argmax(p)) == target))
    confidence = np.asarray(confidences)
    correctness = np.asarray(correct)
    assignment = np.minimum((confidence * bins).astype(int), bins - 1)
    ece = 0.0
    for index in range(bins):
        mask = assignment == index
        if mask.any():
            ece += float(mask.mean()) * abs(float(correctness[mask].mean() - confidence[mask].mean()))
    return {"count": len(targets), "brier": float(np.mean(briers)),
            "nll": float(np.mean(nlls)), f"ece{bins}": ece}


def _facts(prediction):
    facts = prediction.get("facts", prediction.get("fact_predictions", {}))
    if isinstance(facts, list):
        return {entry["claim_id"]: entry.get("hypothesis_id") for entry in facts}
    return facts if isinstance(facts, dict) else {}


def _answer_correct(sample, prediction):
    labels = sample["labels"]
    target_index = labels.get("answer_index")
    if target_index is not None and prediction.get("answer_index") is not None:
        return int(prediction["answer_index"]) == target_index
    if labels.get("numeric_answer") is not None:
        try:
            actual = float(prediction.get("answer", ""))
        except (ValueError, TypeError):
            return False
        return math.isclose(actual, float(labels["numeric_answer"]),
                            abs_tol=float(labels.get("absolute_tolerance", 0)),
                            rel_tol=float(labels.get("relative_tolerance", 0)))
    return normalize_text(prediction.get("answer", "")) == normalize_text(labels["answer"])


def _aggregate(pairs):
    accuracy, answer_accuracy, rouge, per_fact, all_fact, necessary_joint = [], [], [], [], [], []
    auxiliary_fact, initial_fact = [], []
    joint3, joint4, action_joint = [], [], []
    distributions, targets = [], []
    binary = []
    usage = defaultdict(list)
    for sample, prediction in pairs:
        measured = dict(prediction.get("budget") or {})
        measured.update(prediction.get("usage") or {})
        for name in ("calls", "new_raw", "returned", "initial_raw", "input_tokens", "output_tokens", "model_calls"):
            if isinstance(measured.get(name), (int, float)):
                usage[name].append(float(measured[name]))
        labels = sample.get("labels", {})
        if "answer" not in labels:
            continue
        correct = _answer_correct(sample, prediction)
        dataset = sample.get("dataset", "").casefold()
        answer_type = sample.get("evaluation_type", sample.get("answer_format"))
        closed = answer_type in ("closed", "closed_form", "multiple_choice") or labels.get("answer_index") is not None
        answer_included = dataset != "tsqa" or closed
        if answer_included:
            answer_accuracy.append(correct)
        if dataset != "tsqa" or not closed:
            rouge.append(rouge_l(prediction.get("answer", ""), labels["answer"]))
        predicted_facts = _facts(prediction)
        facts = [fact for fact in labels.get("facts", []) if fact.get("hypothesis_id") is not None]
        correctness = {fact["claim_id"]: predicted_facts.get(fact["claim_id"]) == fact["hypothesis_id"]
                       for fact in facts}
        auxiliary = prediction.get("auxiliary_facts", {})
        auxiliary_fact.extend(auxiliary.get(fact["claim_id"]) == fact["hypothesis_id"] for fact in facts)
        initial = prediction.get("initial_facts", prediction.get("initial_perception_facts", {}))
        initial_correctness = [initial.get(fact["claim_id"]) == fact["hypothesis_id"] for fact in facts]
        if dataset == "dbpa" and sample.get("capability") == "P":
            # The paper's P denominator is initial-perception fact slots. A final
            # branch or answer cannot silently stand in for a missing initial one.
            accuracy.extend(initial_correctness)
            initial_fact.extend(initial_correctness)
        elif dataset == "dbpa" and sample.get("capability") == "U":
            accuracy.extend(correctness.values())
        elif answer_included:
            accuracy.append(correct)
        per_fact.extend(correctness.values())
        if facts:
            all_fact.append(all(correctness.values()))
        necessary = [fact for fact in facts if fact.get("necessary", False)]
        if necessary and sample.get("capability") in ("R", "D"):
            necessary_joint.append(correct and all(correctness[fact["claim_id"]] for fact in necessary))
        # DBPA fact IDs are explicit schema fields, never inferred from text.
        triple_ids = labels.get("joint3_claim_ids", ["E", "P_rep", "L"])
        quadruple_ids = labels.get("joint4_claim_ids", [*triple_ids, "S"])
        if all(key in correctness for key in triple_ids):
            joint3.append(correct and all(correctness[key] for key in triple_ids))
        if all(key in correctness for key in quadruple_ids):
            joint4.append(correct and all(correctness[key] for key in quadruple_ids))
        if sample.get("capability") == "D" and "rationale" in labels:
            action_joint.append(correct and normalize_text(prediction.get("rationale", "")) == normalize_text(labels["rationale"]))
        if prediction.get("probabilities") is not None and labels.get("answer_index") is not None:
            distributions.append(prediction["probabilities"])
            targets.append(labels["answer_index"])
        if len(sample.get("options", [])) == 2 and labels.get("answer_index") is not None:
            binary.append((labels["answer_index"], prediction.get("answer_index")))
    percentage = lambda values: 100.0 * sum(values) / len(values) if values else None
    true_positive = sum(target == 1 and predicted == 1 for target, predicted in binary)
    false_positive = sum(target == 0 and predicted == 1 for target, predicted in binary)
    false_negative = sum(target == 1 and predicted != 1 for target, predicted in binary)
    denominator = 2 * true_positive + false_positive + false_negative
    return {"questions": len(pairs), "accuracy_count": len(accuracy), "accuracy": percentage(accuracy),
            "answer_accuracy_count": len(answer_accuracy), "answer_accuracy": percentage(answer_accuracy),
            "rouge_count": len(rouge), "rouge_l": float(np.mean(rouge)) if rouge else None,
            "fact_slots": len(per_fact), "fact_accuracy": percentage(per_fact),
            "auxiliary_fact_accuracy": percentage(auxiliary_fact),
            "initial_perception_fact_accuracy": percentage(initial_fact),
            "all_facts_accuracy": percentage(all_fact), "necessary_joint_count": len(necessary_joint),
            "J_E": percentage(necessary_joint), "Joint3": percentage(joint3), "Joint4": percentage(joint4),
            "positive_f1": 100.0 * 2 * true_positive / denominator if denominator else (0.0 if binary else None),
            "action_rationale_joint": percentage(action_joint),
            "probability": probability_metrics(distributions, targets),
            # Missing traces have unknown cost, not zero cost. Do not report an
            # apparently complete mean that silently drops failed/missing runs.
            "mean_usage": {key: float(np.mean(values)) if len(values) == len(pairs) else None
                           for key, values in usage.items()},
            "usage_coverage": {key: len(values) for key, values in usage.items()}}


def evaluate_predictions(samples, predictions):
    """Evaluate by sample ID, counting a missing prediction as an incorrect answer.

Joint correctness uses explicitly returned final-output facts. It never treats a
missing annotation as a negative, nor silently substitutes a branch opinion for
a fact that the final answer did not report.
"""
    sample_ids = [sample["sample_id"] for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample IDs in evaluation")
    lookup = {}
    for prediction in predictions:
        sample_id = prediction.get("sample_id")
        if sample_id in lookup:
            raise ValueError(f"duplicate prediction: {sample_id}")
        if sample_id not in sample_ids:
            raise ValueError(f"prediction has unknown sample ID: {sample_id}")
        lookup[sample_id] = prediction
    pairs = [(sample, lookup.get(sample["sample_id"], {})) for sample in samples]
    report = _aggregate(pairs)
    report["missing_predictions"] = len(samples) - len(lookup)
    report["by_capability"] = {capability: _aggregate([(sample, pred) for sample, pred in pairs
                                                       if sample.get("capability") == capability])
                               for capability in ("U", "P", "R", "D")
                               if any(sample.get("capability") == capability for sample, _ in pairs)}
    report["by_dataset"] = {dataset: _aggregate([(sample, pred) for sample, pred in pairs
                                                 if sample.get("dataset") == dataset])
                             for dataset in sorted({sample.get("dataset", "unknown") for sample, _ in pairs})}
    report["metric_units"] = "accuracy/joint/F1: percent; ROUGE-L/Brier/NLL/ECE: unscaled; DBPA U/P accuracy: fact slots"
    return report


def predict_dataset(samples, backend, config, split="test"):
    from .engine import Engine
    predictions = []
    backend.set_stage("inference")
    for sample in samples:
        if split is not None and sample.get("split") != split:
            continue
        prediction = Engine(public_sample(sample), backend, config).run()
        prediction["sample_id"] = sample["sample_id"]
        predictions.append(prediction)
    return predictions


def paired_accuracy(before_samples, before_predictions, after_samples, after_predictions):
    """Both answers must be correct; IDs must identify the same intervention pairs."""
    def scores(samples, predictions):
        lookup = {prediction["sample_id"]: prediction for prediction in predictions}
        return {sample["sample_id"]: _answer_correct(sample, lookup.get(sample["sample_id"], {})) for sample in samples}
    before, after = scores(before_samples, before_predictions), scores(after_samples, after_predictions)
    if set(before) != set(after):
        raise ValueError("paired intervention endpoints must share sample IDs")
    return 100 * sum(before[key] and after[key] for key in before) / len(before) if before else None


def cluster_bootstrap(contrasts, clusters, replicates=10000, confidence=0.95, seed=17, simultaneous=True):
    """Cluster-resampled paired means and centered max-deviation intervals.

``contrasts`` is [question, contrast] (or a single vector), in desired output
units, e.g. accuracy differences multiplied by 100. All contrasts use the same
cluster draws. Simultaneous coverage is within the supplied contrast family;
the fitted model/ensemble is held fixed, as in the manuscript protocol.
"""
    values = np.asarray(contrasts, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or len(values) != len(clusters) or not len(values) or not np.isfinite(values).all():
        raise ValueError("contrasts must be a finite nonempty matrix aligned with clusters")
    if replicates < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap settings")
    grouped = defaultdict(list)
    for index, cluster in enumerate(clusters):
        grouped[str(cluster)].append(index)
    indices = [np.asarray(rows) for _, rows in sorted(grouped.items())]
    sums = np.stack([values[rows].sum(axis=0) for rows in indices])
    sizes = np.asarray([len(rows) for rows in indices])
    rng = np.random.default_rng(seed)
    estimates = []
    # Bounded chunks avoid allocating replicates * questions for large datasets.
    for offset in range(0, replicates, 256):
        draws = rng.integers(0, len(indices), size=(min(256, replicates - offset), len(indices)))
        estimates.append(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None])
    boot = np.concatenate(estimates)
    point = values.mean(axis=0)
    if simultaneous:
        half_width = float(np.quantile(np.max(np.abs(boot - point), axis=1), confidence))
        lower, upper = point - half_width, point + half_width
    else:
        alpha = (1 - confidence) / 2
        lower, upper = np.quantile(boot, [alpha, 1 - alpha], axis=0)
    return {"mean": point.tolist(), "lower": lower.tolist(), "upper": upper.tolist(),
            "confidence": confidence, "replicates": replicates, "clusters": len(indices),
            "simultaneous": simultaneous, "method": "cluster max-centered-deviation" if simultaneous else "cluster percentile"}
