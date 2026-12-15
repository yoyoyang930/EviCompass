"""End-to-end executor invariants with an explicit isolated test backend."""
import copy
import json
import unittest

import numpy as np

from evicompass.config import Config
from evicompass.engine import Engine, IllegalAction
from evicompass.models import NumpyBackend
from evicompass.numeric import wavelet_raw_support
from evicompass.schema import canonical_json


class FeedbackBackend(NumpyBackend):
    def __init__(self, config):
        super().__init__(config)
        self.seen = []
        self.fail = False

    def judge(self, branch, claim, question, context):
        if self.fail:
            raise RuntimeError("injected reader failure")
        self.seen.append(copy.deepcopy(branch))
        refined = any(r["kind"] != "initial" for r in branch["records"])
        p = [0.2, 0.8] if refined or claim["id"] == "right" else [0.9, 0.1]
        return {"logits": np.log(p).tolist(), "probabilities": p}


def sample(length=64, initial=None, source="s", second=False):
    initial = [[0, length]] if initial is None else initial
    observation = {"id": "w", "variable": "x", "source_id": source,
                   "values": np.linspace(-1, 3, length).tolist(), "dt": 1.0,
                   "initial_ranges": initial, "role": "target"}
    claim = {"id": "c", "predicate_id": "state", "variables": ["x"],
             "temporal_roles": {"target": [{"window_id": "w", "start": 0, "end": length}]},
             "conditions": {}, "condition_sources": {}, "hypothesis_ids": ["normal", "changed"]}
    result = {"sample_id": "fixture", "question": "Is x changed?", "context": {},
              "observations": [observation], "claims": [claim],
              "labels": {"answer": "SECRET_ANSWER", "facts": [{"support_intervals": [7, 11]}]},
              "teacher_utility": "SECRET_UTILITY", "event_support": "SECRET_SUPPORT"}
    if second:
        reference = copy.deepcopy(observation)
        reference.update(id="r", source_id="reference", role="reference")
        result["observations"].append(reference)
        claim["predicate_id"] = "comparison"
        claim["temporal_roles"]["reference"] = [{"window_id": "r", "start": 0, "end": length}]
    return result


def make_engine(data=None, **config):
    config.setdefault("max_action_candidates", 0)
    cfg = Config(**config)
    engine = Engine(data or sample(), FeedbackBackend(cfg), cfg)
    engine.initialize()
    return engine


def select(engine, kind, operands=1, **fields):
    for action in engine.legal_actions():
        if action["kind"] != kind or len(action["operands"]) != operands:
            continue
        if all(action.get(key) == value for key, value in fields.items()):
            return action
    raise AssertionError(f"no candidate for {kind} {fields}")


class EngineBudgetTests(unittest.TestCase):
    def test_global_localization_scope_does_not_expand_rotation_length_menu(self):
        engine = make_engine(sample(length=256))
        actions = engine.legal_actions()
        self.assertTrue(any(a["kind"] == "localize" and a["operands"][0]["end"] == 256 for a in actions))
        self.assertTrue(all(o["end"] - o["start"] in (32, 64, 128)
                            for a in actions if a["kind"] == "rotate" for o in a["operands"]))

    def test_bounded_public_menu_is_deterministic_and_has_multiple_tool_kinds(self):
        first = make_engine(sample(length=256), max_action_candidates=12)
        second = make_engine(sample(length=256), max_action_candidates=12)
        menu = first.legal_actions()
        self.assertEqual(len(menu), 12)
        self.assertEqual(menu, second.legal_actions())
        self.assertEqual({a["kind"] for a in menu}, {"localize", "reread", "rotate"})
        second.state["labels"] = {"answer": "a secret label that must not rank actions"}
        self.assertEqual(menu, second.legal_actions())

    def test_initial_raw_separate_from_budgeted_acquisition(self):
        engine = make_engine(sample(initial=[[0, 32]]))
        self.assertEqual(engine.state["budget"]["initial_raw"], 32)
        self.assertEqual(engine.state["budget"]["new_raw"], 0)
        action = select(engine, "observe")
        expected_new = action["cost"]["new_raw"]
        engine.step(action)
        self.assertEqual(engine.state["budget"]["new_raw"], expected_new)
        self.assertEqual(engine.state["budget"]["new_raw"], len(engine.store.visited) - 32)
        self.assertEqual(engine.state["budget"]["calls"], 1)
        entry = engine.state["history"][-1]
        self.assertEqual(entry["returned"], sum(len(r["values"]) for r in entry["readouts"]))

    def test_initial_aliases_count_shared_physical_coordinates_once(self):
        data = sample()
        alias = copy.deepcopy(data["observations"][0])
        alias["id"] = "alias"
        data["observations"].append(alias)
        engine = make_engine(data)
        self.assertEqual(engine.state["budget"]["initial_raw"], 64)
        self.assertEqual(len(engine.store.visited), 64)

    def test_reread_consumes_call_and_exact_return_count_not_new_raw(self):
        engine = make_engine()
        action = select(engine, "reread")
        engine.step(action)
        budget = engine.state["budget"]
        self.assertEqual(budget["calls"], 1)
        self.assertEqual(budget["new_raw"], 0)
        entry = engine.state["history"][-1]
        self.assertEqual(budget["returned"], sum(len(r["values"]) for r in entry["readouts"]))

    def test_zero_and_nonzero_readout_respect_common_q_budget(self):
        for order in (0.0, 0.5, 1.0, 1.25):
            engine = make_engine(sample(second=True))
            action = select(engine, "rotate", operands=2, order=order, scale="D2")
            q = action["cells"]
            expected = (4 if order == 0 else 8) * 2 * q
            self.assertEqual(action["cost"]["returned"], expected)
            engine.step(action)
            entry = engine.state["history"][-1]
            self.assertEqual(entry["returned"], expected)
            self.assertEqual(sum(len(r["values"]) for r in entry["readouts"]), expected)
            self.assertEqual({r["cells"] for r in entry["readouts"]}, {q})
            self.assertEqual(engine.state["budget"]["new_raw"], 0)

    def test_exhausted_return_and_call_budgets_remove_actions(self):
        engine = make_engine(max_calls=1)
        engine.step(select(engine, "localize"))
        self.assertEqual(engine.legal_actions(), [])
        engine = make_engine(max_returned=3)
        self.assertEqual(engine.legal_actions(), [])

    def test_remaining_return_not_original_return_budget_drives_q(self):
        engine = make_engine()
        engine.step(select(engine, "localize"))
        self.assertEqual(engine.state["budget"]["returned"], 32)
        action = select(engine, "rotate", order=1.0)
        self.assertEqual(action["cells"], 12)
        engine.step(action)
        self.assertEqual(engine.state["budget"]["returned"], 128)


class EngineEvidenceTests(unittest.TestCase):
    def test_requested_initial_facts_are_actual_initial_answer_output(self):
        engine = make_engine(record_initial_answer=True)
        expected = engine.backend.answer(copy.deepcopy(engine.state))["facts"]
        result = engine.run()
        self.assertEqual(result["initial_facts"], expected)
        self.assertIn("facts", result)

    def test_private_labels_unvisited_values_and_utilities_stay_out_of_state(self):
        data = sample(initial=[[0, 32]])
        data["observations"][0]["values"][50] = 987654321.123
        engine = make_engine(data)
        serialized = canonical_json(engine.state)
        for marker in ("SECRET_ANSWER", "SECRET_UTILITY", "SECRET_SUPPORT", "987654321.123", "support_intervals"):
            self.assertNotIn(marker, serialized)
        self.assertNotIn("values", engine.state["catalog"][0])

    def test_unknown_claim_and_missing_provenance_do_not_fuse(self):
        data = sample()
        data["claims"] = [{"id": "bad", "predicate_id": "unknown"}]
        engine = make_engine(data)
        self.assertTrue(engine.state["fusion"]["bad"]["unknown"])
        self.assertTrue(all(b["claim_id"] is None and b["probabilities"] is None
                            for b in engine.state["branches"]))
        self.assertEqual(engine.legal_actions(), [])
        unverified = make_engine(sample(source=None))
        self.assertTrue(unverified.state["fusion"]["c"]["unknown"])
        self.assertEqual(unverified.state["fusion"]["c"]["M"], 0)

    def test_partially_verified_comparison_cannot_hide_missing_operand_provenance(self):
        data = sample(second=True)
        data["observations"][1]["source_id"] = None
        engine = make_engine(data)
        self.assertTrue(engine.state["fusion"]["c"]["unknown"])
        self.assertEqual(engine.state["fusion"]["c"]["M"], 0)

    def test_parser_repairs_at_most_once_then_preserves_context_evidence(self):
        class UnresolvedParser(FeedbackBackend):
            def parse_claims(self, question, context, catalog, options, error=None):
                return []
        data = sample()
        del data["claims"]
        cfg = Config()
        engine = Engine(data, UnresolvedParser(cfg), cfg)
        engine.initialize()
        self.assertEqual(engine.state["parse_calls"], 2)
        self.assertTrue(engine.state["fusion"]["unresolved"]["unknown"])
        self.assertTrue(engine.state["branches"])
        self.assertTrue(all(b["claim_id"] is None for b in engine.state["branches"]))

    def test_distinct_claim_scopes_are_not_fused(self):
        data = sample()
        first, second = copy.deepcopy(data["claims"][0]), copy.deepcopy(data["claims"][0])
        first["id"], second["id"] = "left", "right"
        first["temporal_roles"]["target"][0]["end"] = 32
        second["temporal_roles"]["target"][0]["start"] = 32
        data["claims"] = [first, second]
        engine = make_engine(data)
        np.testing.assert_allclose(engine.state["fusion"]["left"]["probabilities"], [0.9, 0.1])
        np.testing.assert_allclose(engine.state["fusion"]["right"]["probabilities"], [0.2, 0.8])

    def test_same_key_alias_does_not_create_source_mass(self):
        baseline = make_engine()
        data = sample()
        data["claims"].append(dict(data["claims"][0], id="alias"))
        engine = make_engine(data)
        self.assertAlmostEqual(engine.state["fusion"]["c"]["M"], baseline.state["fusion"]["c"]["M"])
        self.assertEqual(engine.state["fusion"]["alias"], engine.state["fusion"]["c"])

    def test_feedback_replaces_selected_branch_judgment_and_keeps_other_scales(self):
        engine = make_engine()
        before = {b["scale"]: copy.deepcopy(b) for b in engine.state["branches"]}
        engine.step(select(engine, "rotate", scale="D1", order=0.5))
        after = {b["scale"]: b for b in engine.state["branches"]}
        self.assertEqual(after["D1"]["version"], before["D1"]["version"] + 1)
        self.assertEqual(after["D1"]["probabilities"], [0.2, 0.8])
        self.assertEqual(len(after["D1"]["records"]), len(before["D1"]["records"]) + 1)
        for scale in ("A3", "D2", "D3"):
            self.assertEqual(after[scale]["version"], before[scale]["version"])
            self.assertEqual(after[scale]["probabilities"], before[scale]["probabilities"])
        self.assertEqual(len({b["id"] for b in engine.state["branches"]}), len(engine.state["branches"]))
        previous = engine.state["history"][-1]["previous_judgments"][before["D1"]["id"]]
        self.assertEqual(previous["probabilities"], [0.9, 0.1])

    def test_transform_raw_support_includes_filter_neighborhood(self):
        engine = make_engine(sample(length=128))
        actions = [a for a in engine.legal_actions() if a["kind"] == "rotate" and a["scale"] == "D3"
                   and a["order"] == 0.5 and a["operands"] == [{"window_id": "w", "start": 32, "end": 64}]]
        self.assertTrue(actions)
        engine.step(actions[0])
        record = engine.state["history"][-1]["readouts"][0]
        expected = {engine.store.coordinate("w", i) for i in wavelet_raw_support(128, 32, 64, "D3")}
        self.assertEqual(set(record["support"]), expected)
        self.assertEqual(record["coefficient_interval"], [32, 64])
        self.assertEqual(record["domain"], "paired")
        self.assertEqual(record["rotated_axis"], "fractional_cell_index")

    def test_localization_updates_each_branch_only_with_its_own_scale(self):
        engine = make_engine()
        engine.step(select(engine, "localize"))
        self.assertEqual(len(engine.state["localization"][0]["scales"]), 4)
        for branch in engine.state["branches"]:
            for record in branch["records"]:
                self.assertEqual(record["scale"], branch["scale"])


class EngineValidityTests(unittest.TestCase):
    def test_injected_and_modified_actions_fail_without_state_mutation(self):
        engine = make_engine()
        before = copy.deepcopy(engine.state)
        action = select(engine, "rotate", scale="D1", order=0.5)
        bad = copy.deepcopy(action)
        bad["operands"][0]["start"] += 1
        with self.assertRaises(IllegalAction):
            engine.step(bad)
        with self.assertRaises(IllegalAction):
            engine.step("fabricated_action_id")
        self.assertEqual(engine.state, before)

    def test_incompatible_reference_sampling_or_parent_geometry_rejects_pair(self):
        for mismatch in ("dt", "parent"):
            data = sample(second=True)
            if mismatch == "dt":
                data["observations"][1]["dt"] = 2.0
            else:
                data["observations"][1]["initial_ranges"] = [[0, 32]]
            engine = make_engine(data)
            paired = [a for a in engine.legal_actions() if a["kind"] == "rotate" and len(a["operands"]) > 1]
            self.assertEqual(paired, [])

    def test_missing_nonfinite_and_irregular_initial_data_rejected(self):
        for bad in (None, float("nan"), float("inf")):
            data = sample()
            data["observations"][0]["values"][3] = bad
            with self.subTest(value=bad), self.assertRaises((IllegalAction, ValueError)):
                make_engine(data)
        data = sample()
        data["observations"][0]["timestamps"] = list(range(64))
        data["observations"][0]["timestamps"][5] += 0.25
        with self.assertRaises(IllegalAction):
            make_engine(data)

    def test_unobserved_bad_data_cannot_change_menu_and_fails_transactionally(self):
        data = sample(initial=[[0, 32]])
        valid = make_engine(data)
        data["observations"][0]["values"][40] = None
        engine = make_engine(data)
        self.assertEqual(valid.legal_actions(), engine.legal_actions())
        action = next(a for a in engine.legal_actions() if a["kind"] == "observe"
                      and any(o["start"] <= 40 < o["end"] for o in a["operands"]))
        before = copy.deepcopy(engine.state)
        with self.assertRaises(IllegalAction):
            engine.step(action)
        self.assertEqual(before, engine.state)

    def test_menu_enumeration_never_reads_private_future_values(self):
        engine = make_engine(sample(initial=[[0, 32]]))
        original = engine.store.values
        def guarded(oid, start, end, require_visited=True):
            self.assertTrue(require_visited, "menu must not access future values")
            return original(oid, start, end, require_visited)
        engine.store.values = guarded
        self.assertTrue(engine.legal_actions())

    def test_backend_failure_rolls_back_access_budget_and_evidence(self):
        engine = make_engine(sample(initial=[[0, 32]]))
        before = copy.deepcopy(engine.state)
        visited = copy.deepcopy(engine.store.visited)
        action = select(engine, "observe")
        engine.backend.fail = True
        with self.assertRaises(RuntimeError):
            engine.step(action)
        self.assertEqual(engine.state, before)
        self.assertEqual(engine.store.visited, visited)

    def test_revision_invalidates_cached_coefficients_and_old_visible_readouts(self):
        engine = make_engine()
        engine.step(select(engine, "localize"))
        old_a3 = engine.store.components("w", 0, 64, 3)["A3"].copy()
        old_budget = copy.deepcopy(engine.state["budget"])
        engine.refresh_window("w", np.linspace(8, 10, 64).tolist(), "2")
        self.assertFalse(np.allclose(old_a3, engine.store.components("w", 0, 64, 3)["A3"]))
        self.assertEqual(engine.state["localization"], [])
        self.assertEqual(engine.state["budget"], old_budget)
        self.assertTrue(all(record["parent_version"] == "2" for branch in engine.state["branches"]
                            for record in branch["records"]))

    def test_revision_updates_shared_alias_values_and_invalidates_alias_caches(self):
        data = sample()
        alias = copy.deepcopy(data["observations"][0])
        alias.update(id="alias", initial_ranges=[])
        data["observations"].append(alias)
        engine = make_engine(data)
        old_alias = engine.store.components("alias", 0, 64, 3)["A3"].copy()
        replacement = np.linspace(-4, -2, 64).tolist()
        engine.refresh_window("w", replacement, "2")
        self.assertEqual(engine.store.windows["alias"]["values"], replacement)
        self.assertEqual(engine.store.windows["alias"]["version"], "2")
        self.assertFalse(np.allclose(old_alias, engine.store.components("alias", 0, 64, 3)["A3"]))
        self.assertTrue(all(record["parent_version"] == "2" for branch in engine.state["branches"]
                            for record in branch["records"]))

    def test_invalid_revision_is_transactional(self):
        engine = make_engine()
        before = copy.deepcopy(engine.state)
        old_values = list(engine.store.windows["w"]["values"])
        values = [float("nan")] * 64
        with self.assertRaises((IllegalAction, ValueError)):
            engine.refresh_window("w", values, "bad")
        self.assertEqual(engine.state, before)
        np.testing.assert_array_equal(engine.store.windows["w"]["values"], old_values)

    def test_conflicting_unread_alias_cannot_use_another_alias_visited_status(self):
        data = sample()
        alias = copy.deepcopy(data["observations"][0])
        alias.update(id="alias", values=[99.0] * 64, initial_ranges=[])
        data["observations"].append(alias)
        with self.assertRaises((IllegalAction, ValueError)):
            make_engine(data)


if __name__ == "__main__":
    unittest.main()
