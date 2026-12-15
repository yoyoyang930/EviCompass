"""Tiny handcrafted import fixtures; these do not convert or copy real datasets."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evicompass.data import public_sample, read_jsonl, split_dataset, validate_dataset, write_jsonl
from evicompass.importers import convert_long_csv, convert_named_baseline, NpzWaveformReader


class ImportFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def legacy_files(self, public=None, gold=None):
        values = np.arange(2 * 3 * 32, dtype=np.float32).reshape(2, 3, 32)
        np.savez_compressed(self.root / "waves.npz", x=values)
        rows = public or [{"id": "q0", "scene_id": "event0", "split": "train", "ability": "Perception",
                           "waveform_index": 0, "question": "Which state?", "choices": ["a", "b"],
                           "family": "HIDDEN_FAMILY", "variant": "HIDDEN_VARIANT", "subtype": "HIDDEN_SUBTYPE",
                           "query": {"intervals": {"current_A": [0, 0, 32]}, "target": 0,
                                     "hidden_label": "PRIVATE_QUERY_KEY"}},
                          {"id": "q1", "scene_id": "event0", "split": "train", "ability": "Reasoning",
                           "waveform_index": 0, "question": "Which relation?", "choices": ["b", "a"],
                           "query": {"target": 0}}]
        labels = gold or [{"id": "q1", "gold_index": 0, "observed_facts": {"secret": "GOLD_FACT"}},
                         {"id": "q0", "gold_index": 1, "expected_losses": [100, 2]}]
        write_jsonl(self.root / "public.jsonl", rows)
        write_jsonl(self.root / "gold.jsonl", labels)
        return self.root / "public.jsonl", self.root / "gold.jsonl", self.root / "waves.npz"

    def csv_files(self, rows=None, qa=None, gold=None):
        columns = ["window_id", "variable", "source_id", "index", "value", "dt", "role"]
        with (self.root / "values.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows or [{"window_id": "target", "variable": "cpu", "source_id": "physical-a",
                                      "index": i, "value": i / 10, "dt": 0.5, "role": "target"}
                                     for i in range(100, 116)])
        write_jsonl(self.root / "qa.jsonl", qa or [{"sample_id": "csv0", "event_id": "e", "source_group": "g",
                         "split": "train", "capability": "P", "question": "Is CPU high?",
                         "options": ["no", "yes"], "window_ids": ["target"],
                         "initial_ranges": {"target": [[0, 8]]}, "labels": {"answer": "PUBLIC_ACCIDENT"}}])
        write_jsonl(self.root / "answers.jsonl", gold or [{"sample_id": "csv0", "answer_index": 1,
                                                          "facts": [{"private": "GOLD_ONLY"}]}])
        return self.root / "values.csv", self.root / "qa.jsonl", self.root / "answers.jsonl"


class LegacyImporterTests(ImportFixture):
    def test_legacy_join_by_id_public_boundary_and_streaming_cache(self):
        paths = self.legacy_files()
        report = convert_named_baseline(*paths, self.root / "output.jsonl")
        data = read_jsonl(self.root / "output.jsonl")
        validate_dataset(data)
        self.assertEqual(report["samples"], 2)
        self.assertEqual(report["source_groups"], 1)
        self.assertEqual(report["waveform_rows_decompressed"], 1)
        self.assertEqual(report["waveform_shape"], [2, 3, 32])
        self.assertEqual(data[0]["labels"], {"answer_index": 1, "answer": "b", "facts": []})
        self.assertEqual(data[1]["labels"]["answer_index"], 0)
        self.assertIsNone(data[0]["split"])
        self.assertEqual(data[0]["source_group"], "event0")
        self.assertEqual(data[0]["observations"][0]["source_id"], data[1]["observations"][0]["source_id"])
        self.assertEqual(data[0]["observations"][0]["initial_ranges"], [[0, 32]])
        self.assertEqual(data[0]["context"]["channel_windows"], {"0": "channel_0", "1": "channel_1", "2": "channel_2"})
        self.assertNotIn("claims", data[0])
        serialized = json.dumps([public_sample(item) for item in data])
        for secret in ("GOLD_FACT", "expected_losses", "HIDDEN_FAMILY", "HIDDEN_VARIANT", "PRIVATE_QUERY_KEY"):
            self.assertNotIn(secret, serialized)
        self.assertFalse(report["paper_benchmark_reproduction"])

    def test_limit_reads_only_requested_waveforms_and_reports_unused_gold(self):
        paths = self.legacy_files()
        report = convert_named_baseline(*paths, self.root / "small.jsonl", limit=1)
        self.assertEqual(report["samples"], 1)
        self.assertEqual(report["waveform_rows_decompressed"], 1)
        self.assertEqual(report["unused_gold_records"], 1)
        self.assertTrue(report["limited"])

    def test_npz_reader_handles_backward_indices_and_rejects_object_array(self):
        paths = self.legacy_files()
        with NpzWaveformReader(paths[2]) as reader:
            row1 = reader.read(1).copy()
            row0 = reader.read(0)
            self.assertEqual(row1[0, 0], 96)
            self.assertEqual(row0[0, 0], 0)
            self.assertEqual(reader.rows_read, 2)
        np.savez_compressed(self.root / "object.npz", x=np.empty((1, 1, 1), dtype=object))
        with self.assertRaises(ValueError):
            NpzWaveformReader(self.root / "object.npz")

    def test_mismatched_gold_and_duplicate_ids_leave_no_partial_output(self):
        paths = self.legacy_files(gold=[{"id": "unrelated", "gold_index": 0}])
        output = self.root / "bad.jsonl"
        with self.assertRaises(ValueError):
            convert_named_baseline(*paths, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".import-*.jsonl")), [])

    def test_existing_fixed_dev_and_test_stay_fixed(self):
        paths = self.legacy_files()
        rows = read_jsonl(paths[0])
        rows[0].update(scene_id="train_event", split="train")
        rows[1].update(scene_id="dev_event", split="dev", waveform_index=1)
        write_jsonl(paths[0], rows)
        convert_named_baseline(*paths, self.root / "split.jsonl")
        data = read_jsonl(self.root / "split.jsonl")
        result = split_dataset(data, ratios={"read": 0.6, "route": 0.3, "cal": 0.1})
        self.assertIn(result[0]["split"], ("read", "route", "cal"))
        self.assertEqual(result[1]["split"], "val")

    def test_cross_train_dev_source_group_is_rejected_before_output(self):
        paths = self.legacy_files()
        rows = read_jsonl(paths[0])
        rows[1]["split"] = "dev"
        write_jsonl(paths[0], rows)
        with self.assertRaisesRegex(ValueError, "cross input partitions"):
            convert_named_baseline(*paths, self.root / "leak.jsonl")

    def test_reused_waveform_with_different_scene_names_still_is_one_source(self):
        paths = self.legacy_files()
        rows = read_jsonl(paths[0])
        rows[1].update(scene_id="different_name", split="dev")
        write_jsonl(paths[0], rows)
        with self.assertRaisesRegex(ValueError, "cross input partitions"):
            convert_named_baseline(*paths, self.root / "alias_leak.jsonl")


class CsvImporterTests(ImportFixture):
    def test_regular_long_csv_native_origin_initial_access_and_private_labels(self):
        csv_path, qa_path, gold_path = self.csv_files()
        report = convert_long_csv(csv_path, qa_path, self.root / "csv.jsonl", gold_path=gold_path)
        data = read_jsonl(self.root / "csv.jsonl")
        validate_dataset(data)
        observation = data[0]["observations"][0]
        self.assertEqual(observation["start"], 100)
        self.assertEqual(observation["dt"], 0.5)
        self.assertEqual(observation["initial_ranges"], [[0, 8]])
        self.assertEqual(data[0]["labels"]["answer"], "yes")
        self.assertNotIn("PUBLIC_ACCIDENT", json.dumps(data))
        self.assertNotIn("GOLD_ONLY", json.dumps(public_sample(data[0])))
        self.assertEqual(report["source_groups"], 1)

    def test_gaps_duplicates_and_nonfinite_data_rejected(self):
        csv_path, qa_path, gold_path = self.csv_files()
        with csv_path.open(encoding="utf-8") as handle:
            base = list(csv.DictReader(handle))
        for label, rows in (("gap", base[:2] + base[3:]), ("duplicate", base + [base[0]]),
                            ("nonfinite", [dict(base[0], value="nan")] + base[1:])):
            self.csv_files(rows=rows)
            with self.subTest(label=label), self.assertRaises(ValueError):
                convert_long_csv(csv_path, qa_path, self.root / f"{label}.jsonl", gold_path=gold_path)

    def test_claims_opt_in_only_from_public_qa_not_answers(self):
        csv_path, qa_path, gold_path = self.csv_files()
        qa = read_jsonl(qa_path)[0]
        qa["public_claims"] = [{"id": "level", "predicate_id": "state", "variables": ["cpu"],
                                "hypothesis_ids": ["normal", "changed"]}]
        write_jsonl(qa_path, [qa])
        convert_long_csv(csv_path, qa_path, self.root / "no_claim.jsonl", gold_path=gold_path)
        self.assertNotIn("claims", read_jsonl(self.root / "no_claim.jsonl")[0])
        convert_long_csv(csv_path, qa_path, self.root / "claim.jsonl", gold_path=gold_path, include_public_claims=True)
        self.assertTrue(read_jsonl(self.root / "claim.jsonl")[0]["claims"][0]["valid"])

    def test_gold_optional_and_output_not_overwritten(self):
        csv_path, qa_path, _ = self.csv_files()
        output = self.root / "unlabelled.jsonl"
        convert_long_csv(csv_path, qa_path, output)
        self.assertEqual(read_jsonl(output)[0]["labels"], {})
        with self.assertRaises(FileExistsError):
            convert_long_csv(csv_path, qa_path, output)


if __name__ == "__main__":
    unittest.main()
