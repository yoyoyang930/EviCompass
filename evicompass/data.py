"""JSONL data contracts, source-disjoint partitions, and synthetic fixtures.

The synthetic generator is a software test fixture, never an OpsDetailQA replica.
All task answers, facts and annotated support intervals live under ``labels``.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import random

import numpy as np


SPLITS = ("read", "route", "cal", "val", "test")
PUBLIC_FIELDS = ("sample_id", "event_id", "source_group", "split", "dataset",
                 "capability", "question", "context", "options", "observations",
                 "claims", "answer_format", "evaluation_type")


def read_jsonl(path):
    """Read UTF-8 JSON objects; report the source line for malformed records."""
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def public_sample(sample):
    """Strip offline supervision before constructing an execution environment.

Observation values remain in this object for the private executor store; the
Engine is responsible for never exposing unobserved values to its public state.
The allowlist also discards accidentally exported teacher rewards and annotations.
"""
    return {key: deepcopy(sample[key]) for key in PUBLIC_FIELDS if key in sample}


class _UnionFind:
    def __init__(self, size):
        self.parents = list(range(size))

    def find(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def union(self, left, right):
        self.parents[self.find(right)] = self.find(left)


def source_groups(samples):
    """Conservatively connect common events, groups and physical measurements.

``source_id`` identifies a physical measurement, not a variable name or host.
Copies and reference aliases must retain that ID (or ``physical_source_id``).
Connecting an entire common source is conservative for disjoint windows and
avoids allowing an unrecorded overlap to cross a partition boundary.
"""
    union = _UnionFind(len(samples))
    owners = {}
    for index, sample in enumerate(samples):
        keys = []
        for field in ("event_id", "source_group"):
            if sample.get(field) not in (None, ""):
                keys.append((field, str(sample[field])))
        for observation in sample.get("observations", []):
            source = observation.get("physical_source_id", observation.get("source_id"))
            if source not in (None, ""):
                keys.append(("measurement", str(source)))
            for source in observation.get("parent_source_ids", []):
                keys.append(("measurement", str(source)))
        for key in keys:
            if key in owners:
                union.union(index, owners[key])
            else:
                owners[key] = index
    groups = {}
    for index in range(len(samples)):
        groups.setdefault(union.find(index), []).append(index)
    return sorted(groups.values(), key=lambda indices: min(str(samples[i].get("sample_id", i))
                                                          for i in indices))


def _validate_sample(sample, index):
    tag = str(sample.get("sample_id", f"row {index}"))
    for field in ("sample_id", "event_id", "source_group", "question", "dataset", "capability"):
        if not isinstance(sample.get(field), str) or not sample[field].strip():
            raise ValueError(f"{tag}: {field} must be a nonempty string")
    if sample["capability"] not in ("U", "P", "R", "D"):
        raise ValueError(f"{tag}: capability must be U, P, R or D")
    if sample.get("split") is not None and sample["split"] not in SPLITS:
        raise ValueError(f"{tag}: split must be one of {SPLITS}")
    observations = sample.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError(f"{tag}: observations must be a nonempty list")
    window_ids = set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError(f"{tag}: observation must be an object")
        for field in ("id", "variable", "source_id"):
            if not isinstance(observation.get(field), str) or not observation[field]:
                raise ValueError(f"{tag}: observation {field} must be a nonempty string")
        if observation["id"] in window_ids:
            raise ValueError(f"{tag}: duplicate observation ID {observation['id']}")
        window_ids.add(observation["id"])
        values = np.asarray(observation.get("values", []), dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError(f"{tag}: observations must contain finite 1D values; complete missing data explicitly")
        dt = observation.get("dt", 1.0)
        if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"{tag}: dt must be finite and positive")
        if not isinstance(observation.get("start", 0), int):
            raise ValueError(f"{tag}: start must be an integer native index")
        timestamps = observation.get("timestamps")
        if timestamps is not None:
            times = np.asarray(timestamps, dtype=float)
            if len(times) != len(values) or not np.isfinite(times).all() or not np.allclose(np.diff(times), dt):
                raise ValueError(f"{tag}: irregular sampling requires explicit legal completion")
        for interval in observation.get("initial_ranges", []):
            if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                    or not all(isinstance(x, int) for x in interval)
                    or not 0 <= interval[0] < interval[1] <= len(values)):
                raise ValueError(f"{tag}: invalid initial range {interval}")
    options = sample.get("options")
    if options is not None and (not isinstance(options, list) or len(options) < 2
                                or not all(isinstance(x, str) for x in options)):
        raise ValueError(f"{tag}: options must contain at least two strings")
    labels = sample.get("labels", {})
    if not isinstance(labels, dict):
        raise ValueError(f"{tag}: labels must be an object")
    if "answer" in labels and not isinstance(labels["answer"], str):
        raise ValueError(f"{tag}: reference answer must be a string")
    if labels.get("answer_index") is not None:
        answer_index = labels["answer_index"]
        if not isinstance(answer_index, int) or options is None or not 0 <= answer_index < len(options):
            raise ValueError(f"{tag}: answer_index is outside public options")
    seen_facts = set()
    observations_by_id = {observation["id"]: observation for observation in observations}
    for fact in labels.get("facts", []):
        if not isinstance(fact, dict) or not fact.get("claim_id"):
            raise ValueError(f"{tag}: each fact needs claim_id")
        if fact["claim_id"] in seen_facts:
            raise ValueError(f"{tag}: duplicate fact annotation {fact['claim_id']}")
        seen_facts.add(fact["claim_id"])
        if fact.get("hypothesis_id") is not None and not fact.get("annotation_source"):
            raise ValueError(f"{tag}: labeled facts need annotation_source")
        for interval in fact.get("support_intervals", []):
            if not isinstance(interval, dict) or interval.get("window_id") not in observations_by_id:
                raise ValueError(f"{tag}: fact support interval must reference an observation window")
            start, end = interval.get("start"), interval.get("end")
            if (not isinstance(start, int) or not isinstance(end, int)
                    or not 0 <= start < end <= len(observations_by_id[interval["window_id"]]["values"])):
                raise ValueError(f"{tag}: fact support interval is outside its observation window")
    return tag


def validate_dataset(samples, check_splits=True):
    """Validate records and source separation; raise instead of silently leaking."""
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("dataset must contain at least one sample")
    seen_ids = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"row {index}: expected an object")
        tag = _validate_sample(sample, index)
        if tag in seen_ids:
            raise ValueError(f"duplicate sample_id: {tag}")
        seen_ids.add(tag)
    groups = source_groups(samples)
    if check_splits:
        for indices in groups:
            partitions = {samples[i].get("split") for i in indices} - {None}
            if len(partitions) > 1:
                ids = [samples[i]["sample_id"] for i in indices]
                raise ValueError(f"source leakage between {sorted(partitions)}: {ids}")
    return {"samples": len(samples), "source_groups": len(groups),
            "splits": {split: sum(s.get("split") == split for s in samples) for split in SPLITS}}


def split_dataset(samples, ratios=None, seed=17):
    """Assign whole connected groups, preserving all existing partition labels.

Ratios are targets in *source groups*, not question counts. Existing fixed test,
validation or training subdivisions are never changed. Source conflicts fail.
"""
    validate_dataset(samples)
    ratios = dict(ratios or {"read": 64 / 133, "route": 32 / 133,
                             "cal": 9 / 133, "val": 10 / 133, "test": 18 / 133})
    if set(ratios) - set(SPLITS) or not ratios or any(not math.isfinite(v) or v < 0 for v in ratios.values()):
        raise ValueError("split ratios must be nonnegative finite weights for known splits")
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("at least one split ratio must be positive")
    ratios = {key: value / total for key, value in ratios.items()}
    result = deepcopy(samples)
    groups = source_groups(result)
    counts = {key: 0 for key in SPLITS}
    pending = []
    for group in groups:
        fixed = {result[i].get("split") for i in group} - {None}
        if fixed:
            partition = next(iter(fixed))
            counts[partition] += 1
            for i in group:
                result[i]["split"] = partition
        else:
            pending.append(group)
    random.Random(seed).shuffle(pending)
    target_pool = len(groups) - sum(count for key, count in counts.items() if ratios.get(key, 0) == 0)
    for group in pending:
        partition = max((key for key in SPLITS if ratios.get(key, 0) > 0),
                        key=lambda key: (ratios[key] * target_pool - counts[key], -SPLITS.index(key)))
        counts[partition] += 1
        for i in group:
            result[i]["split"] = partition
    validate_dataset(result)
    return result


def fit_rms_scales(samples, floor=1e-8):
    """Fit fixed variable RMS scales on read-only training measurements.

The same source/channel/native scalar is counted once across linked questions.
No centering is performed; physical offsets remain observable after scaling.
"""
    validate_dataset(samples)
    seen = set()
    squares, counts = {}, {}
    for sample in samples:
        if sample.get("split") != "read":
            continue
        for observation in sample["observations"]:
            variable = observation["variable"]
            for local_index, value in enumerate(observation["values"]):
                key = (observation["source_id"], variable,
                       observation.get("start", 0) + local_index)
                if key in seen:
                    continue
                seen.add(key)
                squares[variable] = squares.get(variable, 0.0) + float(value) ** 2
                counts[variable] = counts.get(variable, 0) + 1
    if not counts:
        raise ValueError("RMS fitting requires samples in the read partition")
    return {variable: max(float(floor), math.sqrt(squares[variable] / count))
            for variable, count in counts.items()}


def make_demo_dataset(events_per_split=2, seed=17):
    """Generate small, labeled, source-disjoint synthetic software fixtures."""
    if not isinstance(events_per_split, int) or events_per_split < 1:
        raise ValueError("events_per_split must be a positive integer")
    rng = np.random.default_rng(seed)
    rows = []
    for split in SPLITS:
        for event_number in range(events_per_split):
            event = f"fixture-{split}-{event_number:04d}"
            positive = bool(event_number % 2)
            values = (0.8 if positive else 0.2) + rng.normal(0, 0.02, 64)
            reference = 0.2 + rng.normal(0, 0.02, 64)
            for capability in ("U", "P", "R", "D"):
                claim = {"id": "level", "predicate_id": "state", "variables": ["metric"],
                         "temporal_roles": {"target": [{"window_id": "target", "start": 0, "end": 64}]},
                         "conditions": {"threshold": 0.5, "statistic": "mean"},
                         "condition_sources": {"threshold": "question", "statistic": "public_config"},
                         "hypothesis_ids": ["below_threshold", "above_threshold"],
                         "required_operands": ["target"]}
                options = ["The mean is below 0.5.", "The mean is above 0.5."]
                rows.append({"sample_id": f"{event}-{capability}", "event_id": event,
                             "source_group": event, "split": split, "dataset": "synthetic_fixture",
                             "capability": capability,
                             "question": "Is the mean of metric in the public target window above 0.5?",
                             "context": {"notice": "Synthetic software fixture; not a benchmark.", "unit": "ratio"},
                             "options": options, "evaluation_type": "closed", "claims": [claim],
                             "observations": [
                                 {"id": "target", "variable": "metric", "source_id": f"{event}-target",
                                  "version": 1, "start": 0, "dt": 1.0, "role": "target",
                                  "values": values.tolist(), "initial_ranges": [[0, 64]], "accessible": True},
                                 {"id": "reference", "variable": "metric", "source_id": f"{event}-reference",
                                  "version": 1, "start": 0, "dt": 1.0, "role": "reference",
                                  "values": reference.tolist(), "initial_ranges": [], "accessible": True}],
                             "labels": {"answer": options[int(positive)], "answer_index": int(positive),
                                        "facts": [{"claim_id": "level", "hypothesis_id": claim["hypothesis_ids"][int(positive)],
                                                   "necessary": True, "applicable_scales": ["A3"],
                                                   "annotation_source": "synthetic_generation_checked_mean"}]}})
    validate_dataset(rows)
    return rows
