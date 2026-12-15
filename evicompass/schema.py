"""Public claim templates, canonical keys, and validation without label access."""
from __future__ import annotations

import copy
import hashlib
import json
import math


TEMPLATES = {
    "state": {"min_variables": 1, "hypotheses": ["normal", "changed"]},
    "event": {"min_variables": 1, "hypotheses": ["absent", "present"]},
    "relation": {"min_variables": 2,
                 "hypotheses": ["preceding", "approximately_simultaneous", "following"]},
    "comparison": {"min_variables": 1, "hypotheses": ["different", "matching"]},
    "decision": {"min_variables": 1, "hypotheses": ["condition_not_met", "condition_met"]},
    "choice": {"min_variables": 1, "hypotheses": None},
}

# A saved, inspectable alias table. No aliases are learned at test time.
ALIASES = {"state_claim": "state", "event_localization": "event",
           "relational": "relation", "decision_condition": "decision",
           "comparative": "comparison", "multiple_choice": "choice"}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def stable_id(value, prefix=""):
    return prefix + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:20]


def canonical_key(claim):
    """The manuscript's kappa=(predicate, variables, temporal roles, conditions).

    Hypothesis order is checked separately; it is not an extra scope dimension.
    """
    return canonical_json({"predicate_id": claim["predicate_id"],
                           "variables": sorted(claim.get("variables", [])),
                           "temporal_roles": claim.get("temporal_roles", {}),
                           "conditions": claim.get("conditions", {})})


def observation_catalog(observations):
    result = []
    seen = set()
    for item in observations:
        oid = item.get("id")
        if not isinstance(oid, str) or not oid or oid in seen:
            raise ValueError("Every observation needs a unique nonempty string id")
        seen.add(oid)
        values = item.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError(f"{oid}: values must be a nonempty list")
        dt = item.get("dt", 1.0)
        if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"{oid}: dt must be positive and finite")
        if not isinstance(item.get("start", 0), int):
            raise ValueError(f"{oid}: start must be a native integer index")
        if not isinstance(item.get("variable"), str) or not item["variable"]:
            raise ValueError(f"{oid}: variable must be nonempty")
        source = item.get("source_id")
        if source is not None and (not isinstance(source, str) or not source):
            raise ValueError(f"{oid}: source_id must be a string or null")
        result.append({"id": oid, "variable": item["variable"],
                       "length": len(values), "dt": float(dt),
                       "role": item.get("role", "target"),
                       "unit": item.get("unit", ""),
                       "accessible": bool(item.get("accessible", True))})
    return result


def validate_claims(claims, catalog, options=None):
    """Validate typed public claims. Malformed claims remain explicit unknowns.

    Only public scope identifiers and types are validated here. Threshold source
    declarations are mandatory; dataset authors must not put annotation-derived
    thresholds into the public schema.
    """
    if not isinstance(claims, list):
        claims = [{"id": "unresolved", "parse_error": "parser did not return a list"}]
    windows = {o["id"]: o for o in catalog}
    variables = {o["variable"] for o in catalog}
    result = []
    seen_ids = set()
    seen_keys = {}
    for index, original in enumerate(claims):
        claim = copy.deepcopy(original) if isinstance(original, dict) else {}
        issues = []
        cid = claim.get("id", f"claim_{index}")
        if not isinstance(cid, str) or not cid or cid in seen_ids:
            issues.append("claim id must be a unique nonempty string")
            cid = f"unresolved_{index}"
        seen_ids.add(cid)
        claim["id"] = cid
        pred = claim.get("predicate_id", "")
        pred = ALIASES.get(pred, pred) if isinstance(pred, str) else ""
        claim["predicate_id"] = pred
        template = TEMPLATES.get(pred)
        if template is None:
            issues.append("unknown predicate template")
        names = claim.get("variables", [])
        if not isinstance(names, list) or any(not isinstance(v, str) or v not in variables for v in names):
            issues.append("variables must bind to public catalog identifiers")
            names = []
        names = sorted(set(names))
        claim["variables"] = names
        if template and len(names) < template["min_variables"]:
            issues.append("missing required variables")
        hypotheses = claim.get("hypothesis_ids", template.get("hypotheses") if template else None)
        if pred == "choice" and hypotheses is None:
            hypotheses = options
        if (not isinstance(hypotheses, list) or len(hypotheses) < 2 or
                any(not isinstance(h, str) or not h for h in hypotheses) or
                len(set(hypotheses)) != len(hypotheses)):
            issues.append("at least two distinct ordered hypotheses are required")
            hypotheses = []
        claim["hypothesis_ids"] = hypotheses
        roles = claim.get("temporal_roles")
        if roles is None and names:
            roles = {}
            for window in catalog:
                if window["variable"] in names:
                    roles.setdefault(window["role"], []).append(
                        {"window_id": window["id"], "start": 0, "end": window["length"]})
            claim["search_scope"] = True
        normalized = {}
        if not isinstance(roles, dict) or not roles:
            issues.append("missing temporal roles")
        else:
            for role, operands in roles.items():
                if not isinstance(role, str) or role not in ("target", "reference", "related", "first", "second", "scope"):
                    issues.append("unknown temporal role")
                    continue
                if isinstance(operands, dict):
                    operands = [operands]
                if not isinstance(operands, list) or not operands:
                    issues.append("temporal role must contain operands")
                    continue
                for operand in operands:
                    if not isinstance(operand, dict) or operand.get("window_id") not in windows:
                        issues.append("unresolved window identifier")
                        continue
                    window = windows[operand["window_id"]]
                    a, b = operand.get("start", 0), operand.get("end", window["length"])
                    if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b <= window["length"]:
                        issues.append("interval is outside public window")
                        continue
                    if window["variable"] not in names:
                        issues.append("interval variable is absent from claim variables")
                    normalized.setdefault(role, []).append({"window_id": window["id"], "start": a, "end": b})
        for role in normalized:
            normalized[role].sort(key=lambda x: (x["window_id"], x["start"], x["end"]))
        claim["temporal_roles"] = normalized
        bound = sorted({o["window_id"] for ops in normalized.values() for o in ops})
        required = claim.get("required_operands", bound)
        if (not isinstance(required, list) or any(x not in bound for x in required) or not required):
            issues.append("required operands must bind to temporal roles")
            required = bound
        # All operands in the claim scope are required; omitting the reference
        # must not give an unsupported comparison full coverage.
        if set(required) != set(bound):
            issues.append("required operands must include the complete claim scope")
        claim["required_operands"] = sorted(set(required))
        if pred == "comparison" and not (normalized.get("target") and normalized.get("reference")):
            issues.append("comparison requires target and reference")
        conditions = claim.get("conditions", {})
        if not isinstance(conditions, dict):
            issues.append("conditions must be an object")
            conditions = {}
        claim["conditions"] = conditions
        sources = claim.get("condition_sources", {})
        if not isinstance(sources, dict):
            sources = {}
        if any(sources.get(k) not in ("question", "public_config", "context") for k in conditions):
            issues.append("conditions require public provenance")
        if pred == "decision" and not conditions:
            issues.append("decision-condition claim requires public conditions")
        claim["condition_sources"] = sources
        try:
            key = canonical_key(claim)
            if key in seen_keys and seen_keys[key] != hypotheses:
                issues.append("same claim key has inconsistent hypothesis ordering")
            if not issues:
                seen_keys.setdefault(key, hypotheses)
            claim["key"] = key
        except (ValueError, TypeError):
            issues.append("claim contains non-JSON or nonfinite fields")
            claim["key"] = f"invalid:{cid}"
        claim["issues"] = issues
        claim["valid"] = not issues
        # Whitelist public schema fields instead of forwarding arbitrary parser data.
        allowed = ("id", "predicate_id", "variables", "temporal_roles", "conditions",
                   "condition_sources", "hypothesis_ids", "required_operands", "parent_id",
                   "search_scope", "key", "issues", "valid")
        result.append({k: claim[k] for k in allowed if k in claim})
    return result


def claim_operands(claim):
    """Deduplicated, stable half-open scope intervals."""
    found = {}
    for operands in claim.get("temporal_roles", {}).values():
        for operand in operands:
            found[(operand["window_id"], operand["start"], operand["end"])] = operand
    return [copy.deepcopy(found[key]) for key in sorted(found)]
