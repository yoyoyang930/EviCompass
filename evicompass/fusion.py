"""Equations 4--6: deduplication, provenance-connected pooling and conflict."""
from __future__ import annotations

import math
import numpy as np

from .config import Config
from .schema import stable_id


def entropy(p):
    p = np.asarray(p, dtype=float)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))


def distribution(values, count=None):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or len(p) < 2 or (count is not None and len(p) != count):
        raise ValueError("Invalid hypothesis distribution shape")
    if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Probabilities must be finite, nonnegative and have positive mass")
    return p / p.sum()


def unique_winner(p, tolerance=1e-6):
    order = np.argsort(p)
    return int(order[-1]) if p[order[-1]] - p[order[-2]] > tolerance else None


def fuse(records, hypothesis_count, config=None):
    """Fuse records for ONE canonical claim key, never across distinct scopes.

    Each record has probabilities, coverage and provenance with native support,
    derivation_ids, source_ids. Unknown provenance is retained as ineligible.
    Native support identifiers must identify physical measurements, not views.
    """
    cfg = config or Config()
    if hypothesis_count < 2:
        raise ValueError("Fusion requires >=2 ordered hypotheses")
    accepted, rejected, duplicates = [], [], []
    seen = set()
    for record in records:
        provenance = record.get("provenance", {})
        probs = record.get("probabilities")
        if probs is None:
            rejected.append({"id": record.get("id"), "reason": "unknown judgment"})
            continue
        p = distribution(probs, hypothesis_count)
        coverage = float(record.get("coverage", 0.0))
        if not math.isfinite(coverage) or not 0 <= coverage <= 1:
            raise ValueError("coverage must be within [0, 1]")
        if (not provenance.get("source_ids") or not provenance.get("support") or
                not record.get("eligible", True)):
            rejected.append({"id": record.get("id"), "reason": "unverified provenance or conditions"})
            continue
        # ID and branch version are deliberately absent from the fingerprint.
        signature = stable_id({"probabilities": p.tolist(), "coverage": coverage,
                               "scale": record.get("scale"), "provenance": provenance,
                               "records": record.get("records", [])})
        if signature in seen:
            duplicates.append(record.get("id"))
            continue
        seen.add(signature)
        w = coverage * max(cfg.confidence_floor, 1 - entropy(p) / math.log(hypothesis_count))
        if w <= cfg.denominator_epsilon:
            rejected.append({"id": record.get("id"), "reason": "zero coverage"})
            continue
        accepted.append({"id": record.get("id"), "p": p, "w": w,
                         "coverage": coverage, "scale": record.get("scale"),
                         "support": set(provenance["support"]),
                         "derivations": set(provenance.get("derivation_ids", []))})
    n = len(accepted)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Connected components can merge when a new record reveals a shared input.
    by_dependency = {}
    for i, record in enumerate(accepted):
        dependencies = [("raw", x) for x in record["support"]]
        dependencies += [("derived", x) for x in record["derivations"]]
        for dep in dependencies:
            if dep in by_dependency:
                parent[root(i)] = root(by_dependency[dep])
            else:
                by_dependency[dep] = i
    components = {}
    for i in range(n):
        components.setdefault(root(i), []).append(i)
    groups, effective = [], np.zeros(n)
    for indices in components.values():
        total = sum(accepted[i]["w"] for i in indices)
        weight = max(accepted[i]["w"] for i in indices)
        pg = sum(accepted[i]["p"] * accepted[i]["w"] for i in indices) / total
        ids = sorted(str(accepted[i]["id"]) for i in indices)
        groups.append({"id": stable_id(ids, "source_"), "records": ids,
                       "probabilities": pg.tolist(), "weight": weight})
        for i in indices:
            effective[i] = weight * accepted[i]["w"] / total
    mass = sum(group["weight"] for group in groups)
    pooled, disagreement = None, 0.0
    if mass > cfg.denominator_epsilon:
        pbar = sum(np.array(g["probabilities"]) * g["weight"] for g in groups) / mass
        pooled = pbar.tolist()
        disagreement = (entropy(pbar) - sum(g["weight"] / mass * entropy(g["probabilities"])
                                           for g in groups)) / math.log(hypothesis_count)
        disagreement = float(np.clip(disagreement, 0, 1))
    numerator = denominator = 0.0
    conflicts = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = accepted[i]["p"], accepted[j]["p"]
            pair_weight = effective[i] * effective[j]
            denominator += pair_weight
            wa, wb = unique_winner(a, cfg.tie_tolerance), unique_winner(b, cfg.tie_tolerance)
            if wa is not None and wb is not None and wa != wb:
                js = max(0.0, entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2)
                numerator += pair_weight * js
                conflicts.append({"left": accepted[i]["id"], "right": accepted[j]["id"],
                                  "scales": [accepted[i]["scale"], accepted[j]["scale"]],
                                  "js": js})
    conflict = numerator / (math.log(2) * denominator) if denominator > cfg.denominator_epsilon else 0.0
    return {"probabilities": pooled, "M": float(mass), "D": disagreement,
            "C": float(np.clip(conflict, 0, 1)), "groups": groups,
            "conflicts": conflicts, "unknown": pooled is None,
            "uncertain": pooled is None or unique_winner(pooled, cfg.tie_tolerance) is None,
            "coverage": max((r["coverage"] for r in accepted), default=0.0),
            "branch_entropies": {str(r["id"]): entropy(r["p"]) for r in accepted},
            "ineligible": rejected, "duplicates": duplicates}
