"""Behavioral tests for leakage boundaries, realized teacher gains and training."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import math
import tempfile
from pathlib import Path
import unittest

import numpy as np

from evicompass.config import Config
from evicompass.data import (fit_rms_scales, make_demo_dataset, public_sample,
                             read_jsonl, source_groups, split_dataset,
                             validate_dataset, write_jsonl)
from evicompass.evaluation import (cluster_bootstrap, evaluate_predictions,
                                   probability_metrics, rouge_l)
from evicompass.training import (calibrate, fact_loss, fit_evidence,
                                 fit_temperature, distill_policy, teacher_target, _state_key, _fact_applicable,
                                 _visible_answer_labels, _backward_evidence_batch, _backward_policy_batch)


class DataTests(unittest.TestCase):
    def test_source_groups_preserve_fixed_test_and_reject_leakage(self):
        rows = make_demo_dataset(1)
        test_ids = {row["sample_id"] for row in rows if row["split"] == "test"}
        for row in rows:
            if row["split"] != "test":
                row.pop("split")
        result = split_dataset(rows, seed=3)
        self.assertEqual(test_ids, {row["sample_id"] for row in result if row["split"] == "test"})
        self.assertEqual(len(source_groups(result)), 5)
        result[0]["split"] = "test" if result[1]["split"] != "test" else "read"
        with self.assertRaisesRegex(ValueError, "source leakage"):
            validate_dataset(result)

    def test_shared_reference_merges_different_events(self):
        rows = [make_demo_dataset(1)[0], make_demo_dataset(1)[4]]
        rows[1]["observations"][1]["source_id"] = rows[0]["observations"][1]["source_id"]
        self.assertEqual(len(source_groups(rows)), 1)
        with self.assertRaisesRegex(ValueError, "source leakage"):
            validate_dataset(rows)

    def test_no_offline_fields_and_training_only_rms(self):
        rows = make_demo_dataset(1)
        rms = fit_rms_scales(rows)
        for row in rows:
            if row["split"] == "test":
                for observation in row["observations"]:
                    observation["values"] = [1e6] * 64
        self.assertEqual(rms, fit_rms_scales(rows))
        rows[0]["teacher_utility"] = 999
        rows[0]["support_intervals"] = [[8, 16]]
        public = public_sample(rows[0])
        self.assertNotIn("labels", public)
        self.assertNotIn("teacher_utility", public)
        self.assertNotIn("support_intervals", public)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixtures.jsonl"
            write_jsonl(path, rows)
            self.assertEqual(rows, read_jsonl(path))


class _LossBackend:
    def answer_loss(self, state, labels):
        return 3.0 if state["node"] != "rotated" else 0.1


class _TeacherEnvironment:
    def __init__(self):
        self.backend = _LossBackend()
        self.state = {"node": "initial", "claims": [{"id": "fact", "hypothesis_ids": ["no", "yes"]}],
                      "fusion": {}, "budget": {"calls": 0, "max_calls": 2, "new_raw": 0, "returned": 0}}

    def clone(self):
        return deepcopy(self)

    def legal_actions(self):
        if self.state["budget"]["calls"] >= 2:
            return []
        if self.state["node"] == "initial":
            return [{"id": "LOCATE", "kind": "localize"}]
        if self.state["node"] == "localized":
            return [{"id": "ROTATE", "kind": "rotate"}]
        return []

    def step(self, action):
        self.state["node"] = "localized" if action["id"] == "LOCATE" else "rotated"
        self.state["budget"]["calls"] += 1
        self.state["budget"]["returned"] += 8
        if self.state["node"] == "rotated":
            self.state["fusion"] = {"fact": {"probabilities": [0.05, 0.95]}}


class TeacherTests(unittest.TestCase):
    def test_fact_supervision_requires_visible_support_and_operands(self):
        observation = {"id": "target", "source_id": "physical", "variable": "metric",
                       "start": 100, "values": [0.0] * 16}
        claim = {"required_operands": ["target"]}
        branch = {"scale": "A3", "records": [{"window_id": "target", "values": [0.0],
                                               "support": ['["physical","metric",100]', '["physical","metric",101]']}]}
        fact = {"applicable_scales": ["A3"], "support_intervals": [{"window_id": "target", "start": 0, "end": 2}]}
        self.assertTrue(_fact_applicable(branch, claim, fact, [observation]))
        fact["support_intervals"][0]["end"] = 3
        self.assertFalse(_fact_applicable(branch, claim, fact, [observation]))
        fact.pop("support_intervals")
        self.assertTrue(_fact_applicable(branch, claim, fact, [observation]))
        claim["required_operands"].append("unobserved_reference")
        self.assertFalse(_fact_applicable(branch, claim, fact, [observation]))

    def test_stage_one_final_fact_mask_does_not_mutate_teacher_targets(self):
        labels = {"answer": "correct", "facts": [{"claim_id": "f", "hypothesis_id": "yes", "necessary": True}]}
        state = {"claims": [{"id": "f", "valid": True, "required_operands": ["unseen"]}], "branches": []}
        masked = _visible_answer_labels(state, labels, [])
        self.assertEqual(masked["answer"], "correct")
        self.assertIsNone(masked["facts"][0]["hypothesis_id"])
        self.assertEqual(labels["facts"][0]["hypothesis_id"], "yes")

    def test_failed_calibration_restores_temperature_and_stage(self):
        from evicompass.models import NumpyBackend
        config = replace(Config(), max_calls=0)
        samples = make_demo_dataset(1)
        for sample in samples:
            sample["labels"]["facts"] = []
        backend = NumpyBackend(config)
        backend.temperature = 3.0
        backend.set_stage("inference")
        backend.policy_requires_redistillation = False
        with self.assertRaisesRegex(ValueError, "valid factual calibration"):
            calibrate(samples, backend, config)
        self.assertEqual(backend.temperature, 3.0)
        self.assertFalse(backend.policy_requires_redistillation)

    def test_teacher_initializes_nonempty_uninitialized_state(self):
        class LazyEnvironment(_TeacherEnvironment):
            def __init__(self):
                super().__init__()
                self.ready = False
            def initialize(self):
                self.ready = True
                return self.state
            def legal_actions(self):
                if not self.ready:
                    raise AssertionError("Teacher queried an uninitialized environment")
                return super().legal_actions()
        environment = LazyEnvironment()
        result = teacher_target(environment, {"answer": "yes"}, Config())
        self.assertTrue(environment.ready)
        self.assertEqual(result["target_id"], "LOCATE")

    def test_two_step_delayed_gain_and_stop(self):
        environment = _TeacherEnvironment()
        original = deepcopy(environment.state)
        labels = {"answer": "yes", "facts": [{"claim_id": "fact", "hypothesis_id": "yes", "necessary": True}]}
        one = teacher_target(environment, labels, Config(), depth=1)
        two = teacher_target(environment, labels, Config(), depth=2)
        self.assertEqual(one["target_id"], "STOP")
        self.assertEqual(two["target_id"], "LOCATE")
        self.assertEqual([action["id"] for action in two["trajectory"]], ["LOCATE", "ROTATE"])
        self.assertGreater(two["utility"], 0)
        self.assertEqual(original, environment.state)

    def test_uniform_unknown_is_offline_only_and_fixed(self):
        state = {"fusion": {}}
        before = deepcopy(state)
        score = fact_loss(state, [("missing", ("a", "b", "c", "d"), 2)])
        self.assertAlmostEqual(score, math.log(4))
        self.assertEqual(before, state)

    def test_fixed_fact_target_tracks_semantics_under_permutation(self):
        state = {"claims": [{"id": "fact", "hypothesis_ids": ["yes", "no"]}],
                 "fusion": {"fact": {"probabilities": [0.8, 0.2]}}}
        self.assertAlmostEqual(fact_loss(state, [("fact", ("no", "yes"), 1)]), -math.log(0.8))
        with self.assertRaisesRegex(ValueError, "hypothesis set"):
            fact_loss(state, [("fact", ("unrelated", "yes"), 1)])
        environment = _TeacherEnvironment()
        labels = {"answer": "yes", "facts": [{"claim_id": "fact", "hypothesis_id": "yes",
                                                "hypothesis_ids": ["yes", "no"], "necessary": True}]}
        self.assertEqual(teacher_target(environment, labels, Config())["target_id"], "LOCATE")

    def test_state_dedup_ignores_timing_but_retains_evidence(self):
        state = {"question": "Q", "branches": [{"records": [{"values": [1.0]}]}],
                 "history": [{"action": {"id": "one"}, "elapsed_seconds": 1.2}]}
        other = deepcopy(state)
        other["history"][0]["elapsed_seconds"] = 99.0
        other["usage"] = {"model_calls": 5}
        self.assertEqual(_state_key("sample", state), _state_key("sample", other))
        other["branches"][0]["records"][0]["values"][0] = 2.0
        self.assertNotEqual(_state_key("sample", state), _state_key("sample", other))

    def test_temperature_uses_per_question_weights(self):
        # One correct and one incorrect equally confident question; optimum T is
        # large. Repeating one question's views must not change its total weight.
        records = [[([4.0, 0.0], 0)], [([4.0, 0.0], 1)]]
        fit = fit_temperature(records)
        repeated = fit_temperature([records[0] * 20, records[1]])
        self.assertAlmostEqual(fit["temperature"], repeated["temperature"], places=5)
        self.assertLess(fit["nll_after"], fit["nll_before"])


class EvaluationTests(unittest.TestCase):
    def test_usage_merges_model_and_acquisition_costs(self):
        samples = make_demo_dataset(1)[:2]
        prediction = {"sample_id": samples[0]["sample_id"], "answer": samples[0]["labels"]["answer"],
                      "budget": {"calls": 2, "returned": 32},
                      "usage": {"model_calls": 5, "input_tokens": 100, "output_tokens": 8}}
        metrics = evaluate_predictions(samples[:1], [prediction])
        self.assertEqual(metrics["mean_usage"]["calls"], 2)
        self.assertEqual(metrics["mean_usage"]["input_tokens"], 100)
        incomplete = evaluate_predictions(samples, [prediction])
        self.assertIsNone(incomplete["mean_usage"]["input_tokens"])
        self.assertEqual(incomplete["usage_coverage"]["input_tokens"], 1)
    def test_brier_normalization_and_confidence_bins(self):
        metrics = probability_metrics([[1, 0], [0.5, 0.5]], [0, 1])
        self.assertAlmostEqual(metrics["brier"], 0.125)
        self.assertAlmostEqual(metrics["ece10"], 0.25)
        self.assertAlmostEqual(rouge_l("A local event", "A local event"), 1)

    def test_final_facts_required_and_missing_predictions_count(self):
        sample = make_demo_dataset(1)[2]
        prediction = {"sample_id": sample["sample_id"], "answer": sample["labels"]["answer"],
                      "answer_index": sample["labels"]["answer_index"],
                      "auxiliary_facts": {"level": "below_threshold"}}
        report = evaluate_predictions([sample], [prediction])
        self.assertEqual(report["accuracy"], 100)
        self.assertEqual(report["J_E"], 0)
        self.assertEqual(report["auxiliary_fact_accuracy"], 100)
        self.assertEqual(evaluate_predictions([sample], [])["accuracy"], 0)
        prediction["facts"] = {"level": "below_threshold"}
        self.assertEqual(evaluate_predictions([sample], [prediction])["J_E"], 100)

    def test_dbpa_perception_requires_initial_facts(self):
        sample = make_demo_dataset(1)[1]
        sample["dataset"] = "DBPA"
        prediction = {"sample_id": sample["sample_id"], "answer": sample["labels"]["answer"],
                      "answer_index": 0, "facts": {"level": "below_threshold"}}
        self.assertEqual(evaluate_predictions([sample], [prediction])["accuracy"], 0)
        prediction["initial_facts"] = {"level": "below_threshold"}
        self.assertEqual(evaluate_predictions([sample], [prediction])["accuracy"], 100)

    def test_cluster_bootstrap_pairs_and_zero_contrast(self):
        report = cluster_bootstrap([[1, 0], [1, 0], [-1, 0], [-1, 0]], ["a", "a", "b", "b"],
                                   replicates=500, seed=2, simultaneous=False)
        self.assertEqual(report["mean"], [0, 0])
        self.assertEqual(report["lower"][1], 0)
        self.assertEqual(report["upper"][1], 0)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "optional neural dependencies unavailable")
class NeuralTrainingTests(unittest.TestCase):
    def test_streamed_batch_gradients_equal_explicit_batch_objective(self):
        import torch
        class Backend:
            def __init__(self):
                self.weight = torch.nn.Parameter(torch.tensor([0.3, -0.2], dtype=torch.float64))
            def answer_loss(self, state, labels):
                return (self.weight[0] * state["x"] + self.weight[1] - labels["target"]).square()
            def evidence_loss(self, branch, claim, question, context, hypothesis_id, permute=True):
                return (self.weight[1] * branch["x"] - self.weight[0]).square()
            def policy_loss(self, state, actions, target_id, permute=True):
                return (self.weight[0] * state["x"] - self.weight[1] - 1).square()
        batch = []
        for x, view_values in ((1.0, [2.0]), (3.0, [4.0, 5.0])):
            claim = {"id": "f", "valid": True, "hypothesis_ids": ["no", "yes"], "required_operands": ["target"]}
            branches = [{"claim_id": "f", "scale": "A3", "x": value,
                         "records": [{"window_id": "target", "values": [value], "support": ['["s","v",0]']}]}
                        for value in view_values]
            state = {"question": "Q", "x": x, "claims": [claim], "branches": branches}
            sample = {"observations": [], "labels": {"answer": "yes", "target": x / 2,
                      "facts": [{"claim_id": "f", "hypothesis_id": "yes", "applicable_scales": ["A3"]}]}}
            batch.append((sample, state))
        streamed, explicit = Backend(), Backend()
        metrics = _backward_evidence_batch(batch, streamed, Config())
        answers = [explicit.answer_loss(state, sample["labels"]) for sample, state in batch]
        evidence = [explicit.evidence_loss(branch, state["claims"][0], "Q", {}, "yes")
                    for _, state in batch for branch in state["branches"]]
        objective = torch.stack(answers).mean() + 0.2 * torch.stack(evidence).mean()
        objective.backward()
        self.assertTrue(torch.allclose(streamed.weight.grad, explicit.weight.grad, atol=1e-12, rtol=1e-12))
        self.assertAlmostEqual(metrics["loss"], float(objective.detach()), places=12)
        self.assertEqual(metrics["labeled_views"], 3)
        streamed.weight.grad = explicit.weight.grad = None
        examples = [{"state": state, "actions": [], "target_id": "STOP"} for _, state in batch]
        measured = _backward_policy_batch(examples, streamed)
        objective = torch.stack([explicit.policy_loss(row["state"], [], "STOP") for row in examples]).mean()
        objective.backward()
        self.assertTrue(torch.allclose(streamed.weight.grad, explicit.weight.grad, atol=1e-12, rtol=1e-12))
        self.assertAlmostEqual(measured, float(objective.detach()), places=12)

    def test_tiny_actual_losses_and_stage_freezing(self):
        import torch
        from evicompass.models import TorchBackend
        torch.set_num_threads(1)
        config = replace(Config(), levels=1, local_lengths=(16,), rotation_orders=(0.0,),
                         localization_bins=2, initial_cells=2, grid_stride=16,
                         max_calls=1, max_returned=16, max_new_raw=0,
                         tokens_per_branch=2, adapter_width=16, adapter_heads=2,
                         adapter_ff=32, evidence_steps=1, policy_steps=1, batch_size=1,
                         aggregation_rounds=0, max_answer_tokens=8, max_context_tokens=8192)
        samples = []
        for sample in make_demo_dataset(1):
            if sample["capability"] != "U":
                continue
            sample["observations"] = sample["observations"][:1]
            sample["observations"][0]["values"] = sample["observations"][0]["values"][:16]
            sample["observations"][0]["initial_ranges"] = [[0, 16]]
            sample["claims"][0]["temporal_roles"]["target"][0]["end"] = 16
            sample["labels"]["facts"][0]["applicable_scales"] = ["A1"]
            samples.append(sample)
        backend = TorchBackend(config, tiny=True, device="cpu")
        # Base excludes the LoRA wrappers' own parameters.
        base_before = {name: parameter.detach().clone() for name, parameter in backend.model.named_parameters()
                       if not any(marker in name for marker in (".a.", ".b."))}
        adapter_before = {name: parameter.detach().clone() for name, parameter in backend.adapter.named_parameters()}
        evidence = fit_evidence(samples, backend, config)
        self.assertTrue(math.isfinite(evidence["history"][0]["loss"]))
        self.assertGreater(evidence["history"][0]["labeled_views"], 0)
        self.assertTrue(any(not torch.equal(adapter_before[name], parameter)
                            for name, parameter in backend.adapter.named_parameters()))
        self.assertTrue(all(torch.equal(base_before[name], parameter) for name, parameter in backend.model.named_parameters()
                            if name in base_before))
        calibration = calibrate(samples, backend, config)
        self.assertGreater(calibration["temperature"], 0)
        self.assertTrue(backend.policy_requires_redistillation)
        adapter_frozen = {name: parameter.detach().clone() for name, parameter in backend.adapter.named_parameters()}
        evidence_frozen = {name: (module.a["evidence"].detach().clone(), module.b["evidence"].detach().clone())
                           for name, module in backend.lora.items()}
        temperature = backend.temperature
        policy = distill_policy(samples, backend, config)
        self.assertFalse(backend.policy_requires_redistillation)
        self.assertTrue(math.isfinite(policy["history"][0]["loss"]))
        self.assertGreater(policy["history"][0]["gradient_norm"], 0)
        self.assertGreater(policy["state_origins"]["initial"], 0)
        self.assertGreater(policy["state_origins"]["exploration"], 0)
        self.assertEqual(temperature, backend.temperature)
        self.assertTrue(all(torch.equal(adapter_frozen[name], parameter) for name, parameter in backend.adapter.named_parameters()))
        for name, module in backend.lora.items():
            self.assertTrue(torch.equal(evidence_frozen[name][0], module.a["evidence"]))
            self.assertTrue(torch.equal(evidence_frozen[name][1], module.b["evidence"]))
        self.assertTrue(any(not torch.equal(evidence_frozen[name][1], module.b["policy"])
                            for name, module in backend.lora.items()))


if __name__ == "__main__":
    unittest.main()
