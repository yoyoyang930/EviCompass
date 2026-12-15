"""Dependency-aware aggregation invariants, independent of the neural model."""
import copy
import math
import unittest

import numpy as np

from evicompass.fusion import distribution, entropy, fuse
from evicompass.schema import canonical_key, observation_catalog, validate_claims


def record(rid, p=(0.8, 0.2), source="s1", support=None, scale="D1", coverage=1.0):
    return {"id": rid, "probabilities": list(p), "coverage": coverage, "scale": scale,
            "provenance": {"source_ids": [source] if source else [],
                           "support": support or [f"{source}:x:0"],
                           "derivation_ids": [f"{source}:parent"]}, "records": []}


class FusionTests(unittest.TestCase):
    def test_duplicate_has_no_effect_but_independent_source_adds_mass(self):
        first = record("first")
        baseline = fuse([first], 2)
        duplicate = dict(first, id="alias", version=987)
        result = fuse([first, duplicate], 2)
        self.assertAlmostEqual(result["M"], baseline["M"])
        np.testing.assert_allclose(result["probabilities"], baseline["probabilities"])
        self.assertEqual(result["duplicates"], ["alias"])
        independent = fuse([first, record("second", source="s2")], 2)
        self.assertAlmostEqual(independent["M"], 2 * baseline["M"])
        np.testing.assert_allclose(independent["probabilities"], baseline["probabilities"])

    def test_same_source_multiple_scales_cap_weight_keep_conflict(self):
        first = record("low", p=(0.9, 0.1), scale="A3")
        second = record("high", p=(0.1, 0.9), scale="D1")
        result = fuse([first, second], 2)
        self.assertEqual(len(result["groups"]), 1)
        self.assertAlmostEqual(result["M"], fuse([first], 2)["M"])
        np.testing.assert_allclose(result["probabilities"], [0.5, 0.5])
        self.assertAlmostEqual(result["D"], 0.0)
        self.assertGreater(result["C"], 0.0)

    def test_independent_disagreement_and_conservative_bridge_merge(self):
        a = record("a", p=(0.9, 0.1), source="a")
        b = record("b", p=(0.1, 0.9), source="b")
        result = fuse([a, b], 2)
        self.assertEqual(len(result["groups"]), 2)
        self.assertGreater(result["D"], 0.0)
        bridge = record("bridge", source="bridge", support=["a:x:0", "b:x:0"], scale="D2")
        merged = fuse([a, b, bridge], 2)
        self.assertEqual(len(merged["groups"]), 1)
        self.assertLess(merged["M"], result["M"])

    def test_coverage_entropy_floor_and_missing_provenance(self):
        flat = record("flat", p=(0.5, 0.5), coverage=0.5)
        self.assertAlmostEqual(fuse([flat], 2)["M"], 0.025)
        invalid = [record("missing", source=None), record("zero", coverage=0.0),
                   dict(record("unknown"), probabilities=None)]
        result = fuse(invalid, 2)
        self.assertTrue(result["unknown"])
        self.assertIsNone(result["probabilities"])
        self.assertEqual(result["M"], 0)
        self.assertEqual(len(result["ineligible"]), 3)

    def test_conflict_denominator_includes_agreeing_pairs_and_ties(self):
        records = [record("a", p=(1, 0), source="a"),
                   record("b", p=(1, 0), source="b"),
                   record("c", p=(0, 1), source="c")]
        self.assertAlmostEqual(fuse(records, 2)["C"], 2 / 3)
        self.assertEqual(fuse([record("a"), record("tie", p=(0.5, 0.5), source="b")], 2)["C"], 0)

    def test_invalid_probability_and_coverage_rejected(self):
        for p in ([np.nan, 1], [-1, 2], [0, 0], [1]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                distribution(p)
        for coverage in (-0.1, 1.1, np.inf):
            with self.subTest(coverage=coverage), self.assertRaises(ValueError):
                fuse([record("bad", coverage=coverage)], 2)


class ClaimValidationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = observation_catalog([{"id": "w", "variable": "x", "source_id": "s",
                                              "values": list(range(64))}])
        self.claim = {"id": "c", "predicate_id": "state", "variables": ["x"],
                      "temporal_roles": {"target": [{"window_id": "w", "start": 0, "end": 32}]},
                      "hypothesis_ids": ["normal", "changed"], "conditions": {}, "condition_sources": {}}

    def test_distinct_scope_distinct_key_and_alias_same_key(self):
        first = validate_claims([self.claim], self.catalog)[0]
        other = copy.deepcopy(self.claim)
        other["id"] = "alias"
        other["predicate_id"] = "state_claim"
        alias = validate_claims([other], self.catalog)[0]
        self.assertEqual(first["key"], alias["key"])
        other["temporal_roles"]["target"][0]["start"] = 32
        other["temporal_roles"]["target"][0]["end"] = 64
        other = validate_claims([other], self.catalog)[0]
        self.assertNotEqual(first["key"], other["key"])

    def test_inconsistent_hypothesis_alias_never_becomes_new_canonical_order(self):
        alternate = copy.deepcopy(self.claim)
        alternate.update(id="bad_order", hypothesis_ids=["changed", "normal"])
        third = dict(alternate, id="third")
        validated = validate_claims([self.claim, alternate, third], self.catalog)
        self.assertEqual([claim["valid"] for claim in validated], [True, False, False])

    def test_unknown_claim_fields_do_not_leak_annotations(self):
        claim = dict(self.claim, labels={"answer": "SECRET"}, event_support=[5, 9],
                     teacher_utility=123)
        validated = validate_claims([claim], self.catalog)[0]
        self.assertTrue(validated["valid"])
        self.assertNotIn("labels", validated)
        self.assertNotIn("event_support", validated)
        self.assertNotIn("teacher_utility", validated)

    def test_missing_scope_defaults_to_public_window_only(self):
        claim = dict(self.claim)
        del claim["temporal_roles"]
        validated = validate_claims([claim], self.catalog)[0]
        self.assertTrue(validated["valid"])
        self.assertTrue(validated["search_scope"])
        self.assertEqual(validated["temporal_roles"]["target"], [{"window_id": "w", "start": 0, "end": 64}])

    def test_missing_required_variable_and_private_threshold_are_unknown(self):
        for updates in ({"variables": ["absent"]},
                        {"conditions": {"threshold": 3.0}, "condition_sources": {"threshold": "annotation"}}):
            with self.subTest(updates=updates):
                result = validate_claims([dict(self.claim, **updates)], self.catalog)[0]
                self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
