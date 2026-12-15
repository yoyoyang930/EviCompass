"""Budgeted tools and the deployment/teacher-shared evidence feedback loop.

The private store is the only object allowed to see unvisited numerical values.
Controller state contains public metadata and actual returned evidence only.
"""
from __future__ import annotations

import copy
import math
import time
from collections import defaultdict

import numpy as np

from .config import Config
from .fusion import fuse, unique_winner
from .numeric import (b3_wavelet, dfrft, localization_energies,
                      ordered_cell_summaries, paired_readout, wavelet_raw_support)
from .schema import (canonical_json, claim_operands, observation_catalog,
                     stable_id, validate_claims)


class IllegalAction(ValueError):
    """Action cannot execute under public access, transform or budget rules."""


def contiguous_runs(indices):
    indices = sorted(set(indices))
    runs = []
    for i in indices:
        if runs and i == runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([i, i + 1])
    return runs


class ObservationStore:
    def __init__(self, observations):
        self.catalog = observation_catalog(observations)
        self.windows = {o["id"]: copy.deepcopy(o) for o in observations}
        self.visited = set()
        self.known_values = {}
        self.cache = {}
        for oid, window in self.windows.items():
            window.setdefault("version", "1")
            window.setdefault("start", 0)
            window.setdefault("dt", 1.0)
            window.setdefault("accessible", True)
            window.setdefault("role", "target")
            ranges = window.get("initial_ranges", [[0, len(window["values"])]])
            if not isinstance(ranges, list):
                raise ValueError("initial_ranges must be a list")
            for interval in ranges:
                if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                    raise ValueError("initial_ranges entries must be [start,end]")
                self.validate_interval({"window_id": oid, "start": interval[0], "end": interval[1]})
                self.read(oid, *interval)
        self.initial_count = len(self.visited)

    def coordinate(self, oid, index):
        window = self.windows[oid]
        # Unknown provenance still gets access accounting, but cannot enter fusion.
        source = window.get("source_id") or f"unverified:{oid}"
        return canonical_json([source, window["variable"], window["start"] + int(index)])

    def indices(self, oid):
        return [i for i in range(len(self.windows[oid]["values"]))
                if self.coordinate(oid, i) in self.visited]

    def validate_interval(self, operand):
        oid = operand.get("window_id")
        if oid not in self.windows:
            raise IllegalAction("Unknown observation identifier")
        window = self.windows[oid]
        a, b = operand.get("start"), operand.get("end")
        if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b <= len(window["values"]):
            raise IllegalAction("Interval is outside the declared public scope")
        if not window["accessible"]:
            raise IllegalAction("Observation is not publicly accessible")
        return window

    def values(self, oid, start, end, require_visited=True):
        window = self.validate_interval({"window_id": oid, "start": start, "end": end})
        if require_visited and any(self.coordinate(oid, i) not in self.visited for i in range(start, end)):
            raise IllegalAction("Transform would access unvisited raw values")
        try:
            values = np.asarray(window["values"][start:end], dtype=float)
        except (TypeError, ValueError) as exc:
            raise IllegalAction("Missing or nonnumeric data require an explicit completion step") from exc
        if values.ndim != 1 or not np.isfinite(values).all():
            raise IllegalAction("Missing/nonfinite values cannot enter transforms")
        if require_visited:
            for i, value in zip(range(start, end), values):
                coord = self.coordinate(oid, i)
                if not np.isclose(self.known_values[coord], value, rtol=0, atol=1e-10):
                    raise IllegalAction("Conflicting alias of an accessed physical measurement")
        if "timestamps" in window:
            stamps = np.asarray(window["timestamps"][start:end], dtype=float)
            if (len(stamps) != end - start or not np.isfinite(stamps).all() or
                    (len(stamps) > 1 and not np.allclose(np.diff(stamps), window["dt"], rtol=1e-7, atol=1e-10))):
                raise IllegalAction("Irregular sampling requires declared regular-grid observations")
        return values

    def read(self, oid, start, end):
        values = self.values(oid, start, end, require_visited=False)
        for i, value in zip(range(start, end), values):
            coord = self.coordinate(oid, i)
            if coord in self.known_values and not np.isclose(self.known_values[coord], value, rtol=0, atol=1e-10):
                raise IllegalAction("Conflicting aliases of one physical measurement")
            self.visited.add(coord)
            self.known_values[coord] = float(value)
        return values

    def parent(self, oid, start, end, min_points):
        for a, b in contiguous_runs(self.indices(oid)):
            if a <= start < end <= b and b - a >= min_points:
                return a, b
        raise IllegalAction("No fully observed contiguous parent window of sufficient length")

    def components(self, oid, start, end, levels):
        window = self.windows[oid]
        key = (oid, str(window["version"]), start, end, window["dt"],
               (1, 4, 6, 4, 1), levels, "reflect")
        if key not in self.cache:
            self.cache[key] = b3_wavelet(self.values(oid, start, end), levels)
        return self.cache[key]

    def replace_window(self, oid, values, version):
        """Explicit data revision invalidates ALL views of this parent source.

        Call Engine.refresh_window afterward. This is a maintenance API, not a
        controller action and must not be used to acquire free observations.
        """
        if len(values) != len(self.windows[oid]["values"]):
            raise ValueError("A revision cannot change native index geometry")
        if str(version) == str(self.windows[oid]["version"]):
            raise ValueError("A raw revision must change its source version")
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("A raw revision must be a finite regular channel")
        revised = {self.coordinate(oid, i): float(v) for i, v in enumerate(values)}
        changed = set()
        for alias in self.windows:
            for i in range(len(self.windows[alias]["values"])):
                coord = self.coordinate(alias, i)
                if coord in revised:
                    self.windows[alias]["values"][i] = revised[coord]
                    changed.add(alias)
            if alias in changed:
                self.windows[alias]["version"] = str(version)
        self.cache = {k: v for k, v in self.cache.items() if k[0] not in changed}
        for coord in self.visited & revised.keys():
            self.known_values[coord] = revised[coord]
        return changed


class Engine:
    def __init__(self, sample, backend, config=None):
        self.config = config or Config()
        self.backend = backend
        self.sample_id = str(sample.get("sample_id", "sample"))
        self.store = ObservationStore(sample.get("observations", []))
        self._provided_claims = copy.deepcopy(sample.get("claims"))
        self._initialized = False
        self._usage_start = copy.deepcopy(getattr(backend, "usage", {}))
        # Whitelist public fields: labels, annotated support and offline utility
        # can never be serialized into model state through an incidental key.
        self.state = {
            "sample_id": self.sample_id, "question": str(sample.get("question", "")),
            "context": copy.deepcopy(sample.get("context", {})),
            "options": copy.deepcopy(sample.get("options", [])),
            "catalog": self.store.catalog, "claims": [], "branches": [], "fusion": {},
            "localization": [], "history": [], "parse_calls": 0,
            "budget": {"calls": 0, "new_raw": 0, "returned": 0,
                       "initial_raw": self.store.initial_count,
                       "max_calls": self.config.max_calls,
                       "max_new_raw": self.config.max_new_raw,
                       "max_returned": self.config.max_returned},
        }

    def clone(self):
        other = object.__new__(type(self))
        other.config, other.backend = self.config, self.backend
        other.sample_id = self.sample_id
        other.store = copy.deepcopy(self.store)
        other.state = copy.deepcopy(self.state)
        other._provided_claims = copy.deepcopy(self._provided_claims)
        other._initialized = self._initialized
        other._usage_start = copy.deepcopy(self._usage_start)
        return other

    def initialize(self):
        if self._initialized:
            return self.state
        parsed = self._provided_claims
        if parsed is None:
            parsed = self.backend.parse_claims(self.state["question"], self.state["context"],
                                               self.state["catalog"], self.state["options"])
            self.state["parse_calls"] += 1
        claims = validate_claims(parsed, self.store.catalog, self.state["options"])
        if self._provided_claims is None and (not claims or any(not c["valid"] for c in claims)):
            error = [c["issues"] for c in claims] or ["No valid claims were returned"]
            parsed = self.backend.parse_claims(self.state["question"], self.state["context"],
                                               self.state["catalog"], self.state["options"], error=error)
            self.state["parse_calls"] += 1
            claims = validate_claims(parsed, self.store.catalog, self.state["options"])
        if not claims:
            claims = validate_claims([{"id": "unresolved"}], self.store.catalog)
        self.state["claims"] = claims
        self._initialized = True
        self._rebuild_initial()
        self._update_judgments()
        return self.state

    @property
    def scales(self):
        return [f"A{self.config.levels}"] + [f"D{j}" for j in range(1, self.config.levels + 1)]

    def _claim(self, cid):
        for claim in self.state["claims"]:
            if claim["id"] == cid and claim["valid"]:
                return claim
        raise IllegalAction("Action must bind to a valid public claim")

    def _record(self, oid, scale, values, coordinates, support, parent,
                kind="initial", domain="native_time", **extra):
        window = self.store.windows[oid]
        a, b = parent
        flat = np.asarray(values, dtype=float).reshape(-1).tolist()
        record = {"kind": kind, "values": flat, "coordinates": list(coordinates),
                  "window_id": oid, "variable": window["variable"],
                  "operand": window["role"], "scale": scale, "domain": domain,
                  "support": sorted({self.store.coordinate(oid, i) for i in support}),
                  "source_ids": [window["source_id"]] if window.get("source_id") else [],
                  "derivation_ids": [stable_id([window.get("source_id") or oid, window["variable"],
                                                window["start"] + a, window["start"] + b,
                                                window["version"], window["dt"], "reflect"], "parent_")],
                  "parent_version": str(window["version"]), "parent_interval": [a, b],
                  "boundary": "reflect", "dt": window["dt"], **extra}
        if len(record["coordinates"]) != len(flat):
            raise ValueError("Each returned scalar must retain a representation coordinate")
        record["id"] = stable_id(record, "readout_")
        return record

    def _initial_records(self, oid, cells=None):
        records = []
        for a, b in contiguous_runs(self.store.indices(oid)):
            if b - a < self.config.min_points:
                values = self.store.values(oid, a, b)
                records.append(self._record(oid, "native", values, range(a, b), range(a, b), (a, b)))
                continue
            components = self.store.components(oid, a, b, self.config.levels)
            q = min(cells or self.config.initial_cells, b - a)
            cells = np.array_split(np.arange(a, b), q)
            coordinates = [float(np.mean(cell)) for cell in cells for _ in range(4)]
            for scale in self.scales:
                records.append(self._record(oid, scale, ordered_cell_summaries(components[scale], q),
                                            coordinates, range(a, b), (a, b), cells=q,
                                            coefficient_interval=[a, b]))
        return records

    def _branch(self, claim_id, scale, operands):
        bid = stable_id([claim_id, scale, sorted(operands)], "branch_")
        for branch in self.state["branches"]:
            if branch["id"] == bid:
                return branch
        branch = {"id": bid, "claim_id": claim_id, "scale": scale,
                  "operands": sorted(operands), "records": [], "probabilities": None,
                  "logits": None, "coverage": 0.0, "provenance": {}, "version": 0}
        self.state["branches"].append(branch)
        return branch

    def _dispatch(self, record, claim_id=None):
        matched = False
        for claim in self.state["claims"]:
            if (claim["valid"] and record["window_id"] in claim["required_operands"] and
                    (claim_id is None or claim_id == claim["id"])):
                branch = self._branch(claim["id"], record["scale"], claim["required_operands"])
                if all(r["id"] != record["id"] for r in branch["records"]):
                    branch["records"].append(copy.deepcopy(record))
                matched = True
        if not matched and claim_id is None:
            branch = self._branch(None, record["scale"], [record["window_id"]])
            if all(r["id"] != record["id"] for r in branch["records"]):
                branch["records"].append(copy.deepcopy(record))

    def _rebuild_initial(self, changed=None, cells=None):
        changed = set(changed or self.store.windows)
        # Boundary changes invalidate previous transforms of the affected parent.
        for branch in self.state["branches"]:
            branch["records"] = [r for r in branch["records"] if r["window_id"] not in changed]
        rebuilt = []
        for oid in sorted(changed):
            for record in self._initial_records(oid, cells):
                self._dispatch(record)
                rebuilt.append(record)
        self.state["branches"] = [b for b in self.state["branches"] if b["records"]]
        return rebuilt

    def _coverage(self, claim, branch):
        supports = set().union(*(set(r["support"]) for r in branch["records"]))
        per_operand = defaultdict(set)
        for operand in claim_operands(claim):
            per_operand[operand["window_id"]].update(
                self.store.coordinate(operand["window_id"], i)
                for i in range(operand["start"], operand["end"]))
        return min((len(coords & supports) / len(coords) for coords in per_operand.values()), default=0.0)

    def _update_judgments(self):
        for branch in self.state["branches"]:
            records = branch["records"]
            branch["provenance"] = {
                key: sorted(set().union(*(set(r.get(key, [])) for r in records)))
                for key in ("support", "source_ids", "derivation_ids")}
            branch["eligible"] = all(r.get("source_ids") for r in records)
            if branch["claim_id"] is None:
                continue
            claim = self._claim(branch["claim_id"])
            branch["coverage"] = self._coverage(claim, branch)
            # An unresolved operand remains uncertainty, not a fabricated label.
            signature = stable_id([r["id"] for r in records])
            if signature != branch.get("memory_signature"):
                result = self.backend.judge(copy.deepcopy(branch), copy.deepcopy(claim),
                                            self.state["question"], self.state["context"])
                branch["logits"] = result.get("logits")
                branch["probabilities"] = result.get("probabilities")
                branch["version"] += 1
                branch["memory_signature"] = signature
        self.state["branches"].sort(key=lambda b: (str(b["claim_id"]), tuple(b["operands"]), b["scale"]))
        self.state["fusion"] = {}
        # Alias claim IDs with the same kappa share exactly one fusion result.
        by_key = defaultdict(list)
        for claim in self.state["claims"]:
            if claim["valid"]:
                by_key[claim["key"]].append(claim)
            else:
                self.state["fusion"][claim["id"]] = {"unknown": True, "probabilities": None,
                                                        "M": 0.0, "D": 0.0, "C": 0.0,
                                                        "groups": [], "issues": claim["issues"]}
        for claims in by_key.values():
            ids = {c["id"] for c in claims}
            records = [b for b in self.state["branches"] if b["claim_id"] in ids]
            summary = fuse(records, len(claims[0]["hypothesis_ids"]), self.config)
            for claim in claims:
                self.state["fusion"][claim["id"]] = copy.deepcopy(summary)

    def _plan(self, action):
        cfg, budget = self.config, self.state["budget"]
        if budget["calls"] >= cfg.max_calls:
            raise IllegalAction("Tool-call budget exhausted")
        kind = action.get("kind")
        if kind not in ("reread", "observe", "reference", "localize", "rotate"):
            raise IllegalAction("Unknown tool")
        claim = self._claim(action.get("claim_id"))
        operands = action.get("operands", [])
        if not isinstance(operands, list) or not operands:
            raise IllegalAction("Tool has no operands")
        if len({o.get("window_id") for o in operands}) != len(operands):
            raise IllegalAction("One operand per observation is required")
        public_scopes = claim_operands(claim)
        for op in operands:
            window = self.store.validate_interval(op)
            if not any(s["window_id"] == op["window_id"] and s["start"] <= op["start"] < op["end"] <= s["end"]
                       for s in public_scopes):
                raise IllegalAction("Tool interval is outside its claim scope")
            if kind == "reference" and window["role"] != "reference":
                raise IllegalAction("Reference inspection requires a declared reference")
        coords = {self.store.coordinate(op["window_id"], i)
                  for op in operands for i in range(op["start"], op["end"])}
        new = len(coords - self.store.visited)
        remaining = cfg.max_returned - budget["returned"]
        plan = {"new_raw": new, "parents": [], "q": None}
        if kind in ("localize", "rotate"):
            if new:
                raise IllegalAction("Observe the raw parent before applying a transform")
            for op in operands:
                parent = self.store.parent(op["window_id"], op["start"], op["end"], cfg.min_points)
                plan["parents"].append(parent)
            if kind == "localize":
                plan["bins"] = min(cfg.localization_bins, min(op["end"] - op["start"] for op in operands))
                returned = len(operands) * len(self.scales) * plan["bins"]
            else:
                if action.get("scale") not in self.scales or action.get("order") not in cfg.rotation_orders:
                    raise IllegalAction("Rotation parameters are outside the frozen public menu")
                lengths = [op["end"] - op["start"] for op in operands]
                if min(lengths) < cfg.min_points:
                    raise IllegalAction("Rotation interval is too short")
                for op, length in zip(operands, lengths):
                    allowed_lengths = {min(wanted, scope["end"] - scope["start"])
                                       for scope in public_scopes if scope["window_id"] == op["window_id"]
                                       for wanted in cfg.local_lengths}
                    if length not in allowed_lengths:
                        raise IllegalAction("Rotation length is outside the frozen local-length menu")
                # Comparisons must use matching geometry, length and readout.
                if len(operands) > 1:
                    dts = {self.store.windows[op["window_id"]]["dt"] for op in operands}
                    parent_lengths = {b - a for a, b in plan["parents"]}
                    offsets = {(op["start"] - parent[0], parent[1] - op["end"])
                               for op, parent in zip(operands, plan["parents"])}
                    if len(set(lengths)) != 1 or len(dts) != 1 or len(parent_lengths) != 1 or len(offsets) != 1:
                        raise IllegalAction("Paired operands have incompatible sampling or boundary geometry")
                per_cell = (4 if action["order"] == 0 else 8) * len(operands)
                q = min(min(lengths), remaining // per_cell)
                if q < 1:
                    raise IllegalAction("No complete readout cell fits the return budget")
                plan["q"] = q
                returned = per_cell * q
        else:
            # Candidate construction is metadata-only. Values, including missing
            # or irregular segments, are inspected only when the tool executes;
            # otherwise private future values could change the legal menu for free.
            if kind == "reread":
                if new:
                    raise IllegalAction("A reread cannot acquire unvisited coordinates")
                if action.get("scale") not in self.scales:
                    raise IllegalAction("A reread must specify one public scale")
                for op in operands:
                    plan["parents"].append(self.store.parent(op["window_id"], op["start"],
                                                             op["end"], cfg.min_points))
                returned = sum(op["end"] - op["start"] for op in operands)
            else:
                # New observations are returned as compressed scale values. Count
                # ALL such real scalars, including recomputed old parent values;
                # deterministic internal expansion never creates free readouts.
                future = self.store.visited | coords
                changed = {op["window_id"] for op in operands}
                new_coords = coords - self.store.visited
                for oid in self.store.windows:
                    if any(self.store.coordinate(oid, i) in new_coords
                           for i in range(len(self.store.windows[oid]["values"]))):
                        changed.add(oid)
                full_runs, short_scalars = [], 0
                for oid in changed:
                    indices = [i for i in range(len(self.store.windows[oid]["values"]))
                               if self.store.coordinate(oid, i) in future]
                    for a, b in contiguous_runs(indices):
                        if b - a < cfg.min_points:
                            short_scalars += b - a
                        else:
                            full_runs.append(b - a)
                q = min(cfg.initial_cells, min(full_runs, default=cfg.initial_cells),
                        (remaining - short_scalars) // (4 * len(self.scales) * len(full_runs))) if full_runs else 1
                if q < 1:
                    raise IllegalAction("No complete multiscale readout fits the return budget")
                returned = short_scalars + 4 * len(self.scales) * q * len(full_runs)
                plan["q"] = q
                plan["changed"] = sorted(changed)
        if budget["new_raw"] + new > cfg.max_new_raw or returned > remaining:
            raise IllegalAction("Raw-access or scalar-return budget exceeded")
        plan["returned"] = returned
        return plan

    def _candidate(self, kind, claim, operands, **kwargs):
        action = {"kind": kind, "claim_id": claim["id"], "operands": operands, **kwargs}
        action["id"] = stable_id(action, "tool_")
        try:
            plan = self._plan(action)
        except IllegalAction:
            return None
        action["cost"] = {"new_raw": plan["new_raw"], "returned": plan["returned"], "calls": 1}
        if plan["q"] is not None:
            action["cells"] = plan["q"]
        return action

    def legal_actions(self):
        self.initialize()
        if self.state["budget"]["calls"] >= self.config.max_calls:
            return []
        actions = {}
        used = {h["action"]["id"] for h in self.state["history"] if "action" in h}
        for claim in self.state["claims"]:
            if not claim["valid"]:
                continue
            scopes = claim_operands(claim)
            menus = []
            for scope in scopes:
                a, b = scope["start"], scope["end"]
                interval_set = set()
                for requested_length in self.config.local_lengths:
                    length = min(requested_length, b - a)
                    if length < self.config.min_points:
                        continue
                    starts = set(range(a, b - length + 1, self.config.grid_stride)) | {b - length}
                    # Only already returned localization results can add locations.
                    for loc in self.state["localization"]:
                        if loc["claim_id"] == claim["id"] and loc["window_id"] == scope["window_id"]:
                            energy = np.asarray(loc["energies"])
                            centers = [int((lo + hi) / 2) for lo, hi in loc["intervals"]]
                            for k in np.argsort(energy.max(axis=0))[-2:]:
                                starts.add(max(a, min(b - length, centers[int(k)] - length // 2)))
                    interval_set.update((start, start + length) for start in starts)
                # Public scope itself is also a localization/reread candidate.
                interval_set.add((a, b))
                windows = [{"window_id": scope["window_id"], "start": lo, "end": hi}
                           for lo, hi in sorted(interval_set)]
                menus.extend([[operand] for operand in windows])
            # Matched relative locations allow genuine target/reference comparison.
            if len(scopes) > 1 and len({s["window_id"] for s in scopes}) == len(scopes):
                length_max = min(s["end"] - s["start"] for s in scopes)
                for wanted in self.config.local_lengths:
                    length = min(wanted, length_max)
                    if length >= self.config.min_points:
                        for offset in sorted(set(range(0, length_max - length + 1, self.config.grid_stride)) | {length_max - length}):
                            menus.append([{"window_id": s["window_id"], "start": s["start"] + offset,
                                           "end": s["start"] + offset + length} for s in scopes])
            for operands in menus:
                kinds = ["observe", "reference", "localize"]
                for kind in kinds:
                    # Avoid duplicate observe vs reread; reference gets its own name.
                    has_new = any(self.store.coordinate(op["window_id"], i) not in self.store.visited
                                  for op in operands for i in range(op["start"], op["end"]))
                    is_reference = all(self.store.windows[op["window_id"]]["role"] == "reference" for op in operands)
                    if kind == "observe" and (not has_new or is_reference):
                        continue
                    if kind == "reference" and (not has_new or not is_reference):
                        continue
                    candidate = self._candidate(kind, claim, operands)
                    if candidate and candidate["id"] not in used:
                        actions[candidate["id"]] = candidate
                for scale in self.scales:
                    candidate = self._candidate("reread", claim, operands, scale=scale)
                    if candidate and candidate["id"] not in used:
                        actions[candidate["id"]] = candidate
                    for order in self.config.rotation_orders:
                        candidate = self._candidate("rotate", claim, operands, scale=scale, order=order)
                        if candidate and candidate["id"] not in used:
                            actions[candidate["id"]] = candidate
        ordered = sorted(actions.values(), key=lambda a: canonical_json({k: v for k, v in a.items() if k != "id"}))
        limit = self.config.max_action_candidates
        if limit and len(ordered) > limit:
            # A frozen finite-menu rule, independent of answers and hidden values.
            # Round-robin across claims/tool kinds avoids keeping only the first
            # lexical action family; stable hashes spread scopes/scales/orders.
            buckets = defaultdict(list)
            for action in ordered:
                buckets[(action["claim_id"], action["kind"])].append(action)
            for key in buckets:
                buckets[key].sort(key=lambda a: stable_id([self.config.seed,
                    self.state["budget"]["calls"], a["id"]]))
            chosen = []
            round_index = 0
            while len(chosen) < limit:
                for key in sorted(buckets):
                    if round_index < len(buckets[key]):
                        chosen.append(buckets[key][round_index])
                        if len(chosen) == limit:
                            break
                round_index += 1
            ordered = chosen
        return ordered

    def step(self, action):
        self.initialize()
        if isinstance(action, str):
            candidates = {a["id"]: a for a in self.legal_actions()}
            if action not in candidates:
                raise IllegalAction("Selected action is not in the current legal menu")
            action = candidates[action]
        # Even a dict must be in the frozen menu; callers cannot inject an oracle interval.
        expected = {a["id"]: a for a in self.legal_actions()}.get(action.get("id"))
        if expected is None or canonical_json(action) != canonical_json(expected):
            raise IllegalAction("Action does not match a public menu candidate")
        plan = self._plan(action)
        started = time.perf_counter()
        old_state = copy.deepcopy(self.state)
        old_store = copy.deepcopy(self.store)
        before = {b["id"]: {"version": b["version"], "probabilities": b["probabilities"]}
                  for b in self.state["branches"]}
        new_records = []
        try:
            kind = action["kind"]
            if kind in ("observe", "reference", "reread"):
                for op in action["operands"]:
                    self.store.read(op["window_id"], op["start"], op["end"])
                if kind != "reread":
                    new_records = self._rebuild_initial(plan["changed"], plan["q"])
                # Rereading returns only the selected subband. New raw windows
                # instead update all scales using the charged compact readout.
                for op in action["operands"] if kind == "reread" else []:
                    oid, a, b = op["window_id"], op["start"], op["end"]
                    try:
                        pa, pb = self.store.parent(oid, a, b, self.config.min_points)
                    except IllegalAction:
                        record = self._record(oid, "native", self.store.values(oid, a, b),
                                              range(a, b), range(a, b), (a, b), kind=kind)
                        new_records.append(record)
                        continue
                    components = self.store.components(oid, pa, pb, self.config.levels)
                    for scale in [action["scale"]]:
                        support = wavelet_raw_support(pb - pa, a - pa, b - pa, scale) + pa
                        new_records.append(self._record(oid, scale, components[scale][a - pa:b - pa],
                                                        range(a, b), support, (pa, pb), kind=kind,
                                                        coefficient_interval=[a, b]))
            elif kind == "localize":
                for op, (pa, pb) in zip(action["operands"], plan["parents"]):
                    oid, a, b = op["window_id"], op["start"], op["end"]
                    components = self.store.components(oid, pa, pb, self.config.levels)
                    cropped = {s: components[s][a - pa:b - pa] for s in self.scales}
                    scales, intervals, energy = localization_energies(cropped, plan["bins"])
                    absolute = [[int(lo) + a, int(hi) + a] for lo, hi in intervals]
                    self.state["localization"].append({"claim_id": action["claim_id"], "window_id": oid,
                                                       "scales": list(scales), "intervals": absolute,
                                                       "energies": energy.tolist()})
                    for i, scale in enumerate(scales):
                        support = wavelet_raw_support(pb - pa, a - pa, b - pa, scale) + pa
                        coords = [(lo + hi - 1) / 2 for lo, hi in absolute]
                        new_records.append(self._record(oid, scale, energy[i], coords, support, (pa, pb),
                                                        kind="localize", coefficient_interval=[a, b],
                                                        statistic="mean_square"))
            else:
                for op, (pa, pb) in zip(action["operands"], plan["parents"]):
                    oid, a, b = op["window_id"], op["start"], op["end"]
                    scale, order, q = action["scale"], action["order"], plan["q"]
                    component = self.store.components(oid, pa, pb, self.config.levels)[scale][a - pa:b - pa]
                    values = paired_readout(component, order, q)
                    support = wavelet_raw_support(pb - pa, a - pa, b - pa, scale) + pa
                    coords = [float(cell.mean()) for cell in np.array_split(np.arange(a, b), q) for _ in range(4)]
                    # Rotated axis units remain explicit; they are never native timestamps.
                    if order != 0:
                        coords += [float(cell.mean()) for cell in np.array_split(np.arange(b - a), q) for _ in range(4)]
                    new_records.append(self._record(oid, scale, values, coords, support, (pa, pb),
                                                    kind="rotate", domain="paired" if order else "native_time",
                                                    order=order, cells=q, temporal_scalar_count=4 * q,
                                                    coefficient_interval=[a, b],
                                                    rotated_axis="fractional_cell_index" if order else None))
            for record in new_records:
                self._dispatch(record, action["claim_id"])
            actual_returned = sum(len(record["values"]) for record in new_records)
            if actual_returned != plan["returned"]:
                raise RuntimeError(f"Return accounting mismatch: {actual_returned} != {plan['returned']}")
            budget = self.state["budget"]
            budget["calls"] += 1
            budget["new_raw"] = len(self.store.visited) - self.store.initial_count
            budget["returned"] += plan["returned"]
            self._update_judgments()
            entry = {"action": copy.deepcopy(action), "new_raw": plan["new_raw"],
                     "returned": plan["returned"], "readouts": new_records,
                     "previous_judgments": before, "elapsed_seconds": time.perf_counter() - started}
            self.state["history"].append(entry)
        except Exception:
            self.state, self.store = old_state, old_store
            raise
        return self.state

    def refresh_window(self, oid, values, version):
        old_state, old_store = copy.deepcopy(self.state), copy.deepcopy(self.store)
        try:
            changed = self.store.replace_window(oid, values, version)
            self._rebuild_initial(changed)
            self.state["localization"] = [loc for loc in self.state["localization"] if loc["window_id"] not in changed]
            self._update_judgments()
        except Exception:
            self.state, self.store = old_state, old_store
            raise

    def run(self):
        self.initialize()
        started = time.perf_counter()
        initial_response = self.backend.answer(copy.deepcopy(self.state)) if self.config.record_initial_answer else None
        reason = "budget_or_no_legal_actions"
        while True:
            actions = self.legal_actions()
            if not actions:
                break
            chosen = self.backend.choose_action(copy.deepcopy(self.state), copy.deepcopy(actions))
            if chosen == "STOP":
                reason = "policy_stop"
                break
            self.step(chosen)
        response = self.backend.answer(copy.deepcopy(self.state))
        auxiliary = {}
        for claim in self.state["claims"]:
            p = self.state["fusion"].get(claim["id"], {}).get("probabilities")
            if p is not None:
                winner = unique_winner(p, self.config.tie_tolerance)
                if winner is not None:
                    auxiliary[claim["id"]] = claim["hypothesis_ids"][winner]
        prediction = {"sample_id": self.sample_id, **response,
                "facts": response.get("facts", {}), "auxiliary_facts": auxiliary,
                "backend": getattr(self.backend, "name", type(self.backend).__name__),
                "budget": copy.deepcopy(self.state["budget"]), "stop_reason": reason,
                "usage": {key: value - self._usage_start.get(key, 0)
                          for key, value in getattr(self.backend, "usage", {}).items()},
                "elapsed_seconds": time.perf_counter() - started,
                "state": copy.deepcopy(self.state)}
        if initial_response is not None:
            prediction["initial_answer"] = initial_response.get("answer")
            prediction["initial_facts"] = initial_response.get("facts", {})
        return prediction
