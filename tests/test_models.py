"""Model-boundary tests, including actual differentiable tiny-Qwen updates."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evicompass.config import Config
from evicompass.models import NumpyBackend, TorchBackend, _state_public, _compact_support, _intern_metadata


def fixture():
    claim = {"id": "c", "predicate_id": "state", "variables": ["cpu"],
             "temporal_roles": {"target": [{"window_id": "w", "start": 0, "end": 16}]},
             "hypothesis_ids": ["below_threshold", "above_threshold"],
             "required_operands": ["w"], "conditions": {"threshold": 0.5},
             "condition_sources": {"threshold": "public_config"}, "valid": True}
    branch = {"id": "b", "claim_id": "c", "scale": "A3", "operands": ["w"],
              "coverage": 1.0, "version": 1,
              "records": [{"kind": "initial_summary", "values": [0.8, 0.0, 0.8, 0.8] * 2,
                           "window_id": "w", "variable": "cpu", "operand": "target", "scale": "A3",
                           "domain": "time", "coordinates": [0] * 4 + [1] * 4,
                           "source_ids": ["s"], "derivation_ids": ["d"], "support": ["s:0", "s:1"]}],
              "probabilities": [0.2, 0.8], "provenance": {"source_ids": ["s"]}}
    state = {"question": "Is the mean above the public threshold?", "context": {},
             "options": ["below_threshold", "above_threshold"], "claims": [claim],
             "branches": [branch], "fusion": {}, "budget": {"calls": 0, "max_calls": 2},
             "catalog": [{"id": "w", "variable": "cpu", "length": 16}], "localization": []}
    actions = [{"id": "read", "kind": "reread", "claim_id": "c",
                "operands": [{"window_id": "w", "start": 0, "end": 16}]}]
    return claim, branch, state, actions


class NumpyModelTests(unittest.TestCase):
    def test_fixture_is_explicit_and_reads_means(self):
        claim, branch, state, _ = fixture()
        backend = NumpyBackend(Config())
        branch["records"][0]["values"] = [0.2, 999, 999, 999] * 2
        result = backend.judge(branch, claim, state["question"], {})
        self.assertGreater(result["probabilities"][0], result["probabilities"][1])
        branch["probabilities"] = result["probabilities"]
        final = backend.answer(state)
        self.assertEqual(final["answer"], "below_threshold")
        self.assertEqual(final["facts"], {"c": "below_threshold"})
        self.assertIn("not_paper_model", final["model_kind"])

    def test_private_payload_fields_do_not_enter_prompts(self):
        _, _, state, _ = fixture()
        state["labels"] = {"answer": "SECRET_REFERENCE"}
        state["teacher_utilities"] = "SECRET_UTILITY"
        state["observations"] = {"values": "SECRET_FUTURE"}
        state["claims"][0]["support_intervals"] = "SECRET_ANNOTATION"
        state["branches"][0]["labels"] = "SECRET_BRANCH_LABEL"
        text = json.dumps(_state_public(state))
        self.assertNotIn("SECRET", text)

    def test_native_time_paired_and_localization_keep_semantics(self):
        claim, branch, state, _ = fixture()
        backend = NumpyBackend(Config())
        record = branch["records"][0]
        record["domain"] = "native_time"
        record["values"] = [0.8, 0, 0.8, 0.8] * 2
        record["cells"] = 2
        first = backend.judge(branch, claim, state["question"], {})
        self.assertGreater(first["probabilities"][1], first["probabilities"][0])
        record["domain"] = "paired"
        record["temporal_scalar_count"] = 8
        record["values"] += [-999] * 8
        branch["records"].append(dict(record, kind="localize", values=[999] * 8))
        second = backend.judge(branch, claim, state["question"], {})
        np.testing.assert_array_equal(first["probabilities"], second["probabilities"])

    def test_native_support_compaction_is_lossless(self):
        support = [json.dumps(["source", "cpu", i]) for i in [0, 1, 3, 4, 5]]
        compact = _compact_support(support)
        self.assertEqual(compact, [{"source_id": "source", "variable": "cpu", "native_ranges": [[0, 2], [3, 6]]}])

    def test_shared_metadata_reconstructs_exactly(self):
        record = {"coordinates": list(range(100)), "source": "physical_measurement"}
        original = {"branches": [{"one": record}, {"two": record}], "other": list(range(100))}
        compact = _intern_metadata(original)
        table = compact["shared_metadata"]
        def expand(value):
            if isinstance(value, dict):
                if set(value) == {"$ref"}:
                    return expand(table[value["$ref"]])
                return {key: expand(item) for key, item in value.items() if key != "shared_metadata"}
            if isinstance(value, list):
                return [expand(item) for item in value]
            return value
        self.assertEqual(expand(compact), original)


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "Optional torch/transformers dependencies are not installed")
class TorchModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.torch = torch
        cls.backend = TorchBackend(Config(max_context_tokens=8192, max_answer_tokens=4), tiny=True, device="cpu")

    def setUp(self):
        self.backend.set_stage("inference")
        self.backend.model.zero_grad(set_to_none=True)
        self.backend.adapter.zero_grad(set_to_none=True)

    def test_fixed_tokens_per_branch_and_late_records_visible(self):
        _, branch, state, _ = fixture()
        a = self.backend.numerical_tokens([branch], state["question"])
        self.assertEqual(tuple(a.shape), (12, 64))
        branch2 = copy.deepcopy(branch)
        branch2["id"] = "b2"
        self.assertEqual(tuple(self.backend.numerical_tokens([branch, branch2], state["question"]).shape), (24, 64))
        changed = copy.deepcopy(branch)
        changed["records"].append(dict(changed["records"][0], values=[5.0] * 8))
        b = self.backend.numerical_tokens([changed], state["question"])
        self.assertFalse(self.torch.allclose(a, b))

    def test_energy_uses_squared_rms_units_and_distinct_statistic_identity(self):
        backend = self.backend
        previous = dict(backend.rms_scales)
        try:
            backend.rms_scales = {"energy_variable": 2.0}
            raw = {"records": [{"variable": "energy_variable", "values": [4.0],
                                 "coordinates": [0], "domain": "native_time"}]}
            energy = copy.deepcopy(raw)
            energy["records"][0]["statistic"] = "mean_square"
            raw_values, raw_ids = backend._branch_arrays(raw)
            energy_values, energy_ids = backend._branch_arrays(energy)
            self.assertEqual(raw_values[0][0], 2.0)
            self.assertEqual(energy_values[0][0], 1.0)
            self.assertNotEqual(raw_ids[0][-1], energy_ids[0][-1])
        finally:
            backend.rms_scales = previous

    def test_evidence_loss_updates_adapter_and_evidence_lora_only(self):
        claim, branch, state, _ = fixture()
        backend = self.backend
        backend.set_stage("evidence")
        loss = backend.evidence_loss(branch, claim, state["question"], {}, "above_threshold", permute=False)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in backend.adapter.parameters()))
        self.assertTrue(any(m.b["evidence"].grad is not None and m.b["evidence"].grad.abs().sum() > 0 for m in backend.lora.values()))
        self.assertTrue(all(m.a["policy"].grad is None and m.b["policy"].grad is None for m in backend.lora.values()))
        self.assertTrue(all(not p.requires_grad for name, p in backend.model.named_parameters()
                            if ".a." not in name and ".b." not in name))

    def test_policy_is_independent_and_cannot_change_frozen_judgments(self):
        claim, branch, state, actions = fixture()
        backend = self.backend
        backend.initialize_policy()
        first = next(iter(backend.lora.values()))
        self.assertNotEqual(first.a["evidence"].data_ptr(), first.a["policy"].data_ptr())
        before = backend.judge(branch, claim, state["question"], {})
        groups = backend.trainable_parameters("policy")
        optimizer = self.torch.optim.AdamW(groups)
        loss = backend.policy_loss(state, actions, "read", permute=False)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in backend.adapter.parameters()))
        self.assertTrue(all(m.a["evidence"].grad is None and m.b["evidence"].grad is None for m in backend.lora.values()))
        optimizer.step()
        after = backend.judge(branch, claim, state["question"], {})
        np.testing.assert_array_equal(before["logits"], after["logits"])
        self.assertTrue(all(module.active is None for module in backend.lora.values()))

    def test_judgment_never_reads_other_opinions_or_own_old_judgment(self):
        claim, branch, state, _ = fixture()
        a = self.backend.judge(branch, claim, state["question"], {})
        branch["probabilities"] = [1.0, 0.0]
        branch["logits"] = [999.0, -999.0]
        branch["other_branch_probabilities"] = [0.0, 1.0]
        b = self.backend.judge(branch, claim, state["question"], {})
        np.testing.assert_array_equal(a["logits"], b["logits"])

    def test_parser_uses_disabled_lora_and_no_observations(self):
        backend = self.backend
        original = backend._generate
        calls = []
        def fake(prompt, branches, question, mode, max_new_tokens):
            calls.append((prompt, branches, mode))
            return '[]'
        backend._generate = fake
        try:
            backend.parse_claims("Question", {}, [{"id": "w", "variable": "v", "length": 16,
                                                   "values": "SECRET", "labels": "SECRET"}], [])
        finally:
            backend._generate = original
        self.assertIsNone(calls[0][2])
        self.assertEqual(calls[0][1], [])
        self.assertNotIn("SECRET", calls[0][0])

    def test_final_facts_are_generated_not_copied_from_fusion(self):
        _, _, state, _ = fixture()
        state["fusion"] = {"c": {"probabilities": [0.0, 1.0]}}
        backend = self.backend
        original = backend._generate
        backend._generate = lambda *args, **kwargs: '{"c":"below_threshold","invented":"above_threshold"}'
        try:
            facts = backend._answer_facts(state, "The mean is below the threshold.")
        finally:
            backend._generate = original
        self.assertEqual(facts, {"c": "below_threshold"})

    def test_answer_loss_matches_deployed_option_scoring(self):
        _, _, state, _ = fixture()
        backend = self.backend
        loss = backend.answer_loss(state, {"answer": "above_threshold", "answer_index": 1})
        with self.torch.no_grad():
            logits = backend._candidate_logits(backend._answer_prompt(state), state["branches"], state["question"],
                                               state["options"], "evidence")
            expected = -self.torch.log_softmax(logits, dim=0)[1]
        self.assertAlmostEqual(float(loss), float(expected), places=6)

    def test_annotated_final_facts_train_same_prompt_with_token_weighting(self):
        _, _, state, _ = fixture()
        state["options"] = []
        labels = {"answer": "The mean is above the threshold.",
                  "facts": [{"claim_id": "c", "hypothesis_id": "above_threshold", "annotation_source": "SECRET_ANNOTATION"}]}
        backend = self.backend
        backend.set_stage("evidence")
        loss = backend.answer_loss(state, labels)
        answer, answer_count = backend._response_loss(backend._answer_prompt(state), state["branches"],
            state["question"], labels["answer"], return_count=True)
        target, ranges = backend._fact_supervision(state, labels)
        self.assertEqual(json.loads(target), {"c": "above_threshold"})
        self.assertIsNone(ranges)
        facts, fact_count = backend._response_loss(backend._fact_answer_prompt(state), state["branches"],
            state["question"], target, supervised_ranges=ranges, return_count=True)
        expected = (answer * answer_count + facts * fact_count) / (answer_count + fact_count)
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=6)
        self.assertNotIn("SECRET_ANNOTATION", backend._fact_answer_prompt(state))
        loss.backward()
        self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                            for parameter in backend.adapter.parameters()))

    def test_missing_final_fact_annotations_are_masked(self):
        claim, _, state, _ = fixture()
        state["claims"].append(dict(claim, id="unlabeled"))
        labels = {"facts": [{"claim_id": "c", "hypothesis_id": "above_threshold"}]}
        target, ranges = self.backend._fact_supervision(state, labels)
        self.assertIsNone(json.loads(target)["unlabeled"])
        self.assertEqual(len(ranges), 1)
        supervised_text = "".join(target[start:stop] for start, stop in ranges)
        self.assertNotIn("unlabeled", supervised_text)
        self.assertIn("above_threshold", supervised_text)
        loss, count = self.backend._response_loss(self.backend._fact_answer_prompt(state), state["branches"],
            state["question"], target, supervised_ranges=ranges, return_count=True)
        self.assertTrue(self.torch.isfinite(loss))
        self.assertLess(count, len(self.backend.tokenizer.encode(target)) + 1)

    def test_checkpoint_roundtrip_preserves_both_loras_temperature_and_tokens(self):
        claim, branch, state, _ = fixture()
        backend = self.backend
        backend.temperature = 1.7
        backend.rms_scales = {"cpu": 2.0}
        backend.policy_requires_redistillation = True
        before = backend.judge(branch, claim, state["question"], {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            backend.save(path)
            restored = TorchBackend(backend.config, tiny=True, device="cpu").load(path)
            self.assertEqual(restored.temperature, 1.7)
            self.assertEqual(restored.rms_scales, {"cpu": 2.0})
            self.assertTrue(restored.policy_requires_redistillation)
            after = restored.judge(branch, claim, state["question"], {})
            np.testing.assert_array_equal(before["logits"], after["logits"])
            for name, module in backend.lora.items():
                for mode in ("evidence", "policy"):
                    self.assertTrue(self.torch.equal(module.a[mode], restored.lora[name].a[mode]))
                    self.assertTrue(self.torch.equal(module.b[mode], restored.lora[name].b[mode]))

    def test_checkpoint_rejects_tokenizer_and_architecture_mismatch(self):
        backend = self.backend
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            backend.save(path)
            payload = self.torch.load(path, weights_only=True)
            payload["tokenizer_signature"] = "wrong-token-map"
            self.torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                backend.load(path)
            payload["tokenizer_signature"] = backend.tokenizer_signature
            payload["backbone_signature"]["hidden_size"] = -1
            self.torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "architecture"):
                backend.load(path)

    def test_context_overflow_fails_without_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "silently truncated"):
            self.backend._prompt_embeddings("x" * 9000, [], "x")


if __name__ == "__main__":
    unittest.main()
