"""CLI boundaries that could otherwise silently alter reported experiments."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from evicompass.cli import effective_config, main
from evicompass.config import Config
from evicompass.data import make_demo_dataset, read_jsonl, write_jsonl


class CLITests(unittest.TestCase):
    def test_evaluation_keeps_missing_test_questions_in_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            samples = make_demo_dataset(1)
            write_jsonl(base / "data.jsonl", samples)
            write_jsonl(base / "predictions.jsonl", [])
            with redirect_stdout(io.StringIO()):
                main(["evaluate", "--data", str(base / "data.jsonl"),
                      "--predictions", str(base / "predictions.jsonl"),
                      "--output", str(base / "result.json")])
            result = json.loads((base / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["questions"], 4)
            self.assertEqual(result["accuracy"], 0)

    def test_training_only_split_does_not_invent_new_test_partition(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            samples = make_demo_dataset(2)
            for sample in samples:
                if sample["split"] in ("read", "route", "cal"):
                    sample["split"] = None
            write_jsonl(base / "data.jsonl", samples)
            with redirect_stdout(io.StringIO()):
                main(["split", "--data", str(base / "data.jsonl"), "--output", str(base / "split.jsonl"), "--training-only"])
            result = read_jsonl(base / "split.jsonl")
            self.assertEqual({s["sample_id"] for s in result if s["split"] == "test"},
                             {s["sample_id"] for s in samples if s["split"] == "test"})
            self.assertTrue(all(s["split"] in ("read", "route", "cal", "val", "test") for s in result))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch is unavailable")
    def test_checkpoint_runtime_restored_and_explicit_mismatch_rejected(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            cfg = replace(Config(), levels=1, max_calls=1, seed=29)
            torch.save({"config": cfg.to_dict(), "tiny": True}, base / "checkpoint.pt")
            args = argparse.Namespace(checkpoint=base / "checkpoint.pt", backend=None,
                                      config=None, model_path=None, allow_config_override=False)
            restored = effective_config(args)
            self.assertEqual(restored, cfg)
            self.assertEqual(args.backend, "tiny")
            (base / "config.json").write_text("{}", encoding="utf-8")
            args.config = base / "config.json"
            with self.assertRaisesRegex(ValueError, "Runtime configuration differs"):
                effective_config(args)
            args.allow_config_override = True
            self.assertEqual(effective_config(args), Config())


if __name__ == "__main__":
    unittest.main()
