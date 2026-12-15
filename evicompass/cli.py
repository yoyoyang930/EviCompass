"""Portable command-line entry points; no repository-external import paths."""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
import importlib.util
import json
from pathlib import Path
import sys

from .config import Config
from .data import (make_demo_dataset, read_jsonl, split_dataset, validate_dataset,
                   write_jsonl)
from .evaluation import evaluate_predictions, predict_dataset


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_backend(args, config, require_checkpoint=False):
    from .models import NumpyBackend, TorchBackend
    if getattr(args, "backend", None) == "numpy":
        backend = NumpyBackend(config)
    else:
        if require_checkpoint and not getattr(args, "checkpoint", None) and not getattr(args, "allow_untrained", False):
            raise ValueError("Neural prediction requires --checkpoint; use --allow-untrained only for an explicit interface test")
        backend = TorchBackend(config, model_path=getattr(args, "model_path", None),
                               device=getattr(args, "device", None),
                               local_files_only=not getattr(args, "allow_download", False),
                               tiny=getattr(args, "backend", None) == "tiny")
    if getattr(args, "checkpoint", None):
        backend.load(args.checkpoint)
    if args.command in ("predict", "demo") and getattr(backend, "policy_requires_redistillation", False):
        raise ValueError("This temperature was changed after policy fitting. Run train-policy before deployment.")
    return backend


def effective_config(args):
    """Restore runtime geometry/budgets with weights, rather than silently reset."""
    if not getattr(args, "checkpoint", None) or getattr(args, "backend", None) == "numpy":
        args.backend = getattr(args, "backend", None) or "qwen"
        return Config.load(getattr(args, "config", None))
    import torch
    metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved = metadata.get("config")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint has no saved EviCompass configuration")
    unknown = set(saved) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unsupported checkpoint configuration fields: {sorted(unknown)}")
    for key in ("local_lengths", "rotation_orders"):
        if key in saved:
            saved[key] = tuple(saved[key])
    cfg = Config(**saved)
    expected_backend = "tiny" if metadata.get("tiny") else "qwen"
    if getattr(args, "backend", None) not in (None, expected_backend):
        raise ValueError(f"Checkpoint requires --backend {expected_backend}")
    args.backend = expected_backend
    if not getattr(args, "model_path", None) and expected_backend == "qwen":
        args.model_path = metadata.get("base_model") or cfg.base_model
    if getattr(args, "config", None):
        selected = Config.load(args.config)
        training_fields = {"evidence_steps", "policy_steps", "batch_size", "lora_lr", "adapter_lr",
                           "weight_decay", "adam_beta1", "adam_beta2", "adam_epsilon", "grad_clip",
                           "evidence_warmup", "policy_warmup", "lr_final_ratio", "aggregation_rounds"}
        changes = [f.name for f in fields(Config) if f.name not in training_fields
                   and getattr(cfg, f.name) != getattr(selected, f.name)]
        if changes and not args.allow_config_override:
            raise ValueError("Runtime configuration differs from the checkpoint: " + ", ".join(changes) +
                             ". Use its saved config or explicitly request --allow-config-override for a new experiment.")
        cfg = selected
    return cfg


def backend_arguments(parser, default=None):
    parser.add_argument("--backend", choices=("numpy", "tiny", "qwen"), default=default)
    parser.add_argument("--model-path", help="Local Qwen2.5-1.5B-Instruct directory or explicitly downloaded Hugging Face ID")
    parser.add_argument("--checkpoint", help="EviCompass checkpoint produced by this code")
    parser.add_argument("--device", help="cpu, cuda, or cuda:0")
    parser.add_argument("--allow-download", action="store_true", help="Explicitly allow model download; offline by default")
    parser.add_argument("--config", help="JSON config overrides; defaults match the final manuscript")
    parser.add_argument("--allow-config-override", action="store_true", help="Explicit new experiment with different runtime settings")


def parser():
    root = argparse.ArgumentParser(description="EviCompass final-manuscript reference implementation")
    commands = root.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Generate labelled synthetic fixtures and run inference; not a paper benchmark")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    demo.add_argument("--events-per-split", type=int, default=2)
    backend_arguments(demo, default="numpy")
    demo.add_argument("--allow-untrained", action="store_true")
    generate = commands.add_parser("make-demo", help="Write a small event-disjoint synthetic JSONL dataset")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--events-per-split", type=int, default=2)
    generate.add_argument("--seed", type=int, default=17)
    legacy = commands.add_parser("import-legacy", help="Convert existing public/gold JSONL and waveform NPZ without inventing claim labels")
    legacy.add_argument("--public", type=Path, required=True)
    legacy.add_argument("--gold", type=Path)
    legacy.add_argument("--waveforms", type=Path, required=True)
    legacy.add_argument("--output", type=Path, required=True)
    legacy.add_argument("--report", type=Path)
    legacy.add_argument("--limit", type=int)
    legacy.add_argument("--dataset", default="legacy_named_baseline_v1")
    csv = commands.add_parser("import-csv", help="Convert long-format observations plus public QA and separate gold")
    csv.add_argument("--csv", type=Path, required=True)
    csv.add_argument("--qa", type=Path, required=True)
    csv.add_argument("--gold", type=Path)
    csv.add_argument("--output", type=Path, required=True)
    csv.add_argument("--report", type=Path)
    csv.add_argument("--limit", type=int)
    csv.add_argument("--dataset", default="imported_long_csv")
    csv.add_argument("--include-public-claims", action="store_true", help="Explicitly retain independently authored public claims")
    validate = commands.add_parser("validate", help="Validate schemas and event/source split isolation")
    validate.add_argument("--data", type=Path, required=True)
    validate.add_argument("--output", type=Path)
    split = commands.add_parser("split", help="Assign unassigned connected source groups without moving existing test samples")
    split.add_argument("--data", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=17)
    split.add_argument("--training-only", action="store_true", help="Assign pending source groups only to read/route/cal; keep existing val/test")
    train = commands.add_parser("train", help="Evidence fitting -> calibration -> frozen-evidence policy distillation")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    backend_arguments(train)
    policy = commands.add_parser("train-policy", help="Distill a policy after independent calibration")
    policy.add_argument("--data", type=Path, required=True)
    policy.add_argument("--output", type=Path, required=True)
    backend_arguments(policy)
    predict = commands.add_parser("predict", help="Run only the chosen policy's tools and save complete evidence traces")
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--split", choices=("read", "route", "cal", "val", "test"), default="test")
    predict.add_argument("--allow-untrained", action="store_true")
    backend_arguments(predict)
    evaluate = commands.add_parser("evaluate", help="Score saved predictions against offline labels")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--split", choices=("read", "route", "cal", "val", "test", "all"), default="test")
    calibrate = commands.add_parser("calibrate", help="Refit positive temperature on cal split only")
    calibrate.add_argument("--data", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    backend_arguments(calibrate)
    teacher = commands.add_parser("teacher", help="Write offline realized-gain supervision on route split only")
    teacher.add_argument("--data", type=Path, required=True)
    teacher.add_argument("--output", type=Path, required=True)
    backend_arguments(teacher)
    smoke = commands.add_parser("smoke", help="Actual tiny-network three-stage integration test")
    smoke.add_argument("--output", type=Path, default=Path("runs/tiny_smoke"))
    smoke.add_argument("--device", default="cpu")
    commands.add_parser("doctor", help="Report installed packages and optional accelerator availability")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "doctor":
        report = {"python": sys.version, "executable": sys.executable,
                  "packages": {p: importlib.util.find_spec(p) is not None
                               for p in ("numpy", "torch", "transformers", "safetensors")}}
        if report["packages"]["torch"]:
            import torch
            report.update(torch_version=torch.__version__, cuda_available=torch.cuda.is_available())
            if torch.cuda.is_available():
                report["gpu"] = torch.cuda.get_device_name(0)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "make-demo":
        samples = make_demo_dataset(args.events_per_split, args.seed)
        write_jsonl(args.output, samples)
        print(f"Wrote {len(samples)} synthetic fixtures to {args.output}")
        return
    if args.command in ("import-legacy", "import-csv"):
        from .importers import convert_named_baseline, convert_long_csv
        if args.command == "import-legacy":
            result = convert_named_baseline(args.public, args.gold, args.waveforms, args.output,
                                           report_path=args.report, limit=args.limit, dataset=args.dataset)
        else:
            result = convert_long_csv(args.csv, args.qa, args.output, gold_path=args.gold,
                                      report_path=args.report, limit=args.limit, dataset=args.dataset,
                                      include_public_claims=args.include_public_claims)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command == "validate":
        report = validate_dataset(read_jsonl(args.data))
        if args.output:
            save_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.command == "split":
        ratios = {"read": 64, "route": 32, "cal": 9} if args.training_only else None
        samples = split_dataset(read_jsonl(args.data), ratios=ratios, seed=args.seed)
        write_jsonl(args.output, samples)
        print(f"Wrote {len(samples)} split-assigned samples to {args.output}")
        return
    if args.command == "evaluate":
        samples, predictions = read_jsonl(args.data), read_jsonl(args.predictions)
        scored = samples if args.split == "all" else [s for s in samples if s.get("split") == args.split]
        if not scored:
            raise ValueError("The requested evaluation split is empty")
        # Missing predictions remain in the denominator, never filtered away.
        report = evaluate_predictions(scored, predictions)
        save_json(args.output, report)
        print(f"Saved measured metrics to {args.output}")
        return
    if args.command == "smoke":
        from .models import TorchBackend
        from .training import train_pipeline
        cfg = replace(Config(), levels=1, localization_bins=2, local_lengths=(32,),
                      rotation_orders=(0.0,), max_calls=1, max_new_raw=32,
                      max_returned=16, initial_cells=2, evidence_steps=1, policy_steps=1,
                      batch_size=1, evidence_warmup=0, policy_warmup=0,
                      max_answer_tokens=8, max_context_tokens=16384, teacher_depth=1,
                      aggregation_rounds=1)
        samples = make_demo_dataset(events_per_split=1, seed=cfg.seed)
        # Keep one question per split for an economical gradient/integration test.
        samples = [next(s for s in samples if s["split"] == split)
                   for split in ("read", "route", "cal", "val", "test")]
        # Public scope and data are reduced together, before any model sees them.
        for sample in samples:
            for obs in sample["observations"]:
                obs["values"] = obs["values"][:32]
                obs["initial_ranges"] = [[0, 32]] if obs.get("initial_ranges") else []
            for claim in sample.get("claims", []):
                for operands in claim["temporal_roles"].values():
                    for operand in operands:
                        operand["end"] = 32
            for fact in sample.get("labels", {}).get("facts", []):
                fact["applicable_scales"] = ["A1"]
        backend = TorchBackend(cfg, tiny=True, device=args.device)
        report = train_pipeline(samples, backend, cfg, args.output)
        write_jsonl(args.output / "synthetic_fixture.jsonl", samples)
        save_json(args.output / "effective_config.json", cfg.to_dict())
        predictions = predict_dataset(samples, backend, cfg, split="test")
        write_jsonl(args.output / "predictions.jsonl", predictions)
        save_json(args.output / "metrics.json", evaluate_predictions(
            [s for s in samples if s["split"] == "test"], predictions))
        print(f"Tiny random-network training and inference completed: {args.output}")
        return
    cfg = effective_config(args)
    if args.command == "demo":
        samples = make_demo_dataset(args.events_per_split, cfg.seed)
        validate_dataset(samples)
        backend = build_backend(args, cfg, require_checkpoint=args.backend != "numpy")
        args.output.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.output / "synthetic_fixture.jsonl", samples)
        predictions = predict_dataset(samples, backend, cfg)
        write_jsonl(args.output / "predictions.jsonl", predictions)
        save_json(args.output / "metrics.json", evaluate_predictions(
            [s for s in samples if s["split"] == "test"], predictions))
        save_json(args.output / "effective_config.json", cfg.to_dict())
        print(f"Synthetic fixture run completed ({getattr(backend, 'model_kind', type(backend).__name__)}): {args.output}")
        return
    samples = read_jsonl(args.data)
    validate_dataset(samples)
    backend = build_backend(args, cfg, require_checkpoint=args.command in ("predict", "calibrate", "teacher", "train-policy"))
    if args.command == "train":
        if args.backend == "numpy":
            raise ValueError("The NumPy fixture has no trainable model; select qwen or tiny")
        from .training import train_pipeline
        train_pipeline(samples, backend, cfg, args.output)
        save_json(args.output / "effective_config.json", cfg.to_dict())
        print(f"Three-stage training completed: {args.output}")
    elif args.command == "predict":
        predictions = predict_dataset(samples, backend, cfg, split=args.split)
        write_jsonl(args.output, predictions)
        print(f"Wrote {len(predictions)} predictions and traces to {args.output}")
    elif args.command == "train-policy":
        if args.backend == "numpy":
            raise ValueError("The NumPy fixture has no trainable policy")
        from .training import distill_policy
        result = distill_policy(samples, backend, cfg, args.output)
        backend.save(args.output / "checkpoint.pt")
        save_json(args.output / "policy_training_report.json", result)
        save_json(args.output / "effective_config.json", cfg.to_dict())
        print(f"Policy distillation completed: {args.output}")
    elif args.command == "calibrate":
        from .training import calibrate
        result = calibrate(samples, backend, cfg)
        args.output.mkdir(parents=True, exist_ok=True)
        backend.save(args.output / "checkpoint.pt")
        save_json(args.output / "calibration.json", result)
        print(f"Saved calibration result to {args.output}")
    elif args.command == "teacher":
        from .engine import Engine
        from .data import public_sample
        from .training import teacher_target
        backend.set_stage("inference")
        rows = []
        for sample in samples:
            if sample["split"] == "route":
                engine = Engine(public_sample(sample), backend, cfg)
                engine.initialize()
                rows.append({"sample_id": sample["sample_id"],
                             **teacher_target(engine, sample.get("labels", {}), cfg)})
        if not rows:
            raise ValueError("No route samples are available")
        write_jsonl(args.output, rows)
        print(f"Saved {len(rows)} offline teacher labels to {args.output}")


if __name__ == "__main__":
    main()
