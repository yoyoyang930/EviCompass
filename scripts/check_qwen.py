"""Exercise the real local Qwen interface, without optimizer steps or training.

The evidence adapter and LoRA are freshly initialized. This check verifies only
loading, inference interfaces and gradient flow; it is not an accuracy result.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from evicompass.config import Config
from evicompass.data import make_demo_dataset
from evicompass.engine import Engine
from evicompass.models import TorchBackend


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-path", required=True, help="Local Qwen2.5-1.5B-Instruct directory")
    result.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device identifier")
    result.add_argument("--output", default=str(PROJECT / "verification" / "qwen_smoke.json"))
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {
        "check": "real_local_qwen_interface_and_gradient_smoke",
        "status": "running",
        "scope": "Fresh untrained evidence adapter and LoRA; no optimizer step, no checkpoint saved, no accuracy claim.",
        "python_version": platform.python_version(),
        "model_path": str(Path(args.model_path).resolve()),
        "optimizer_updates": 0,
        "accuracy_evaluated": False,
    }
    try:
        import torch
        import transformers
        torch.set_num_threads(2)
        device = None if args.device == "auto" else args.device
        config = Config(levels=1, initial_cells=2, max_calls=1, max_returned=16,
                        local_lengths=(32,), rotation_orders=(0.0,), max_context_tokens=16384,
                        max_answer_tokens=16)
        report["config"] = config.to_dict()
        report["torch_version"] = torch.__version__
        report["transformers_version"] = transformers.__version__
        report["cuda_runtime"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu_index = torch.device(device).index if device and device.startswith("cuda") else 0
            gpu_index = 0 if gpu_index is None else gpu_index
            properties = torch.cuda.get_device_properties(gpu_index)
            report["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                             "compute_capability": [properties.major, properties.minor]}
            torch.cuda.reset_peak_memory_stats(gpu_index)
        load_started = time.perf_counter()
        backend = TorchBackend(config, model_path=args.model_path, device=device, local_files_only=True)
        report["load_seconds"] = time.perf_counter() - load_started
        report["device"] = str(backend.device)
        report["base_dtype"] = str(next(backend.model.parameters()).dtype)
        report["backbone_class"] = type(backend.model).__name__
        report["hidden_size"] = backend.model.config.hidden_size
        report["lora_modules"] = len(backend.lora)
        report["base_parameters_frozen_at_inference"] = all(not parameter.requires_grad
                                                             for parameter in backend.model.parameters())
        sample = deepcopy(make_demo_dataset(events_per_split=1, seed=config.seed)[0])
        sample["observations"] = [sample["observations"][0]]
        sample["observations"][0]["values"] = sample["observations"][0]["values"][:32]
        sample["observations"][0]["initial_ranges"] = [[0, 32]]
        sample["claims"][0]["temporal_roles"]["target"][0]["end"] = 32
        sample["labels"]["facts"][0]["applicable_scales"] = ["A1"]
        environment = Engine(sample, backend, config)
        state = environment.initialize()
        branch = next(item for item in state["branches"] if item["scale"] == "A1")
        claim = state["claims"][0]
        judgment = backend.judge(branch, claim, state["question"], state["context"])
        report["initial_branch_count"] = len(state["branches"])
        report["single_branch_judgment"] = judgment
        report["probabilities_normalized"] = abs(sum(judgment["probabilities"]) - 1.0) < 1e-5
        actions = environment.legal_actions()
        action_id = backend.choose_action(state, actions)
        report["legal_action_count"] = len(actions)
        report["policy_choice"] = action_id
        report["policy_choice_legal"] = action_id == "STOP" or action_id in {action["id"] for action in actions}
        if action_id != "STOP":
            chosen = next(action for action in actions if action["id"] == action_id)
            environment.step(chosen)
            report["executed_action_kind"] = chosen["kind"]
        else:
            report["executed_action_kind"] = None
        prediction = backend.answer(environment.state)
        report["untrained_interface_output"] = {key: prediction[key] for key in
            ("answer", "answer_index", "facts", "facts_origin", "model_kind") if key in prediction}
        report["final_answer_interface_valid"] = isinstance(prediction.get("answer"), str) and isinstance(prediction.get("facts"), dict)
        report["inference_usage"] = dict(backend.usage)
        # Backpropagate exactly one branch loss. No optimizer is instantiated.
        backend.set_stage("evidence")
        backend.model.zero_grad(set_to_none=True)
        backend.adapter.zero_grad(set_to_none=True)
        loss = backend.evidence_loss(branch, claim, state["question"], state["context"],
                                     sample["labels"]["facts"][0]["hypothesis_id"], permute=False)
        loss.backward()
        report["single_backward_loss"] = float(loss.detach().cpu())
        report["adapter_gradient_nonzero"] = any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
                                                 for parameter in backend.adapter.parameters())
        report["evidence_lora_gradient_nonzero"] = any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
            for module in backend.lora.values() for parameter in (module.a["evidence"], module.b["evidence"]))
        report["policy_lora_gradients_absent"] = all(parameter.grad is None for module in backend.lora.values()
            for parameter in (module.a["policy"], module.b["policy"]))
        base_parameters = [parameter for name, parameter in backend.model.named_parameters()
                           if ".a." not in name and ".b." not in name]
        report["base_gradients_absent"] = all(parameter.grad is None for parameter in base_parameters)
        report["base_parameters_still_frozen"] = all(not parameter.requires_grad for parameter in base_parameters)
        report["usage_including_backward_forward"] = dict(backend.usage)
        if backend.device.type == "cuda":
            torch.cuda.synchronize(backend.device)
            report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(backend.device)
            report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(backend.device)
        checks = ("base_parameters_frozen_at_inference", "probabilities_normalized", "policy_choice_legal",
                  "final_answer_interface_valid", "adapter_gradient_nonzero", "evidence_lora_gradient_nonzero",
                  "policy_lora_gradients_absent", "base_gradients_absent", "base_parameters_still_frozen")
        report["status"] = "passed" if all(report[key] for key in checks) else "failed"
        backend.set_stage("inference")
    except Exception as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    report["elapsed_seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "elapsed_seconds": round(report["elapsed_seconds"], 3)}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
