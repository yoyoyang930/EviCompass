"""Frozen Qwen, independent evidence/policy LoRA, and numerical branch adapters.

Torch and Transformers are imported lazily: the explicitly labelled NumPy
fixture remains usable without either dependency.  No pretrained EviCompass
weights are bundled; ``tiny=True`` is a random-network integration test only.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _catalog_rows(catalog):
    if isinstance(catalog, dict):
        return [dict(value, id=value.get("id", key)) for key, value in catalog.items()]
    return list(catalog)


def _claim_public(claim):
    names = ("id", "predicate_id", "variables", "temporal_roles", "conditions",
             "condition_sources", "hypothesis_ids", "required_operands", "parent_id",
             "valid", "issues")
    return {key: claim[key] for key in names if key in claim}


def _compact_support(support):
    """Losslessly encode native coordinate IDs as source/variable interval runs."""
    grouped, unparsed = {}, []
    for coordinate in support:
        try:
            parts = json.loads(coordinate) if isinstance(coordinate, str) else coordinate
            if not isinstance(parts, (list, tuple)) or len(parts) != 3 or not isinstance(parts[2], int):
                raise ValueError("Not a native coordinate")
            grouped.setdefault((str(parts[0]), str(parts[1])), set()).add(parts[2])
        except (ValueError, TypeError):
            unparsed.append(coordinate)
    result = []
    for (source, variable), indices in sorted(grouped.items()):
        runs = []
        for index in sorted(indices):
            if runs and runs[-1][1] == index:
                runs[-1][1] = index + 1
            else:
                runs.append([index, index + 1])
        result.append({"source_id": source, "variable": variable, "native_ranges": runs})
    if unparsed:
        result.append({"literal_coordinate_ids": unparsed})
    return result


def _provenance_public(provenance):
    return {key: _compact_support(value) if key == "support" else value
            for key, value in provenance.items()
            if key in ("support", "source_ids", "derivation_ids", "verified", "parent_versions")}


def _record_public(record, include_values=False):
    names = ("kind", "window_id", "variable", "operand", "scale", "domain",
             "coordinates", "support", "source_ids", "derivation_ids",
             "parent_version", "order", "cells", "temporal_scalar_count",
             "parent_interval", "coefficient_interval", "boundary", "dt", "statistic")
    result = {key: record[key] for key in names if key in record}
    if "support" in result:
        result["support"] = _compact_support(result["support"])
    if include_values:
        result["values"] = record.get("values", [])
    else:
        result["scalar_count"] = len(record.get("values", []))
    return result


def _branch_public(branch):
    names = ("id", "claim_id", "scale", "operands", "probabilities", "coverage",
             "provenance", "version")
    result = {key: branch[key] for key in names if key in branch}
    if "provenance" in result:
        result["provenance"] = _provenance_public(result["provenance"])
    # Numerical values are supplied through the adapter, not duplicated in text.
    result["records"] = [_record_public(r) for r in branch.get("records", [])]
    return result


def _ordered_branches(branches):
    return sorted(branches, key=lambda b: (str(b.get("claim_id") or ""),
                   _json(b.get("operands", [])), str(b.get("scale", "")), str(b.get("id", ""))))


def _intern_metadata(value):
    """Lossless shared objects prevent repeated provenance from filling context."""
    counts, originals = {}, {}
    def count(item):
        if isinstance(item, (dict, list)):
            key = json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if len(key) >= 80:
                counts[key] = counts.get(key, 0) + 1
                originals[key] = item
            for child in (item.values() if isinstance(item, dict) else item):
                count(child)
    count(value)
    keys = [key for key, number in counts.items() if number > 1]
    aliases = {key: f"m{index}" for index, key in enumerate(keys)}
    if not aliases:
        return value
    def encode(item, skip_current=False):
        if isinstance(item, (dict, list)):
            key = json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if not skip_current and key in aliases:
                return {"$ref": aliases[key]}
            if isinstance(item, dict):
                return {k: encode(v) for k, v in item.items()}
            return [encode(child) for child in item]
        return item
    result = encode(value)
    result["shared_metadata"] = {aliases[key]: encode(originals[key], skip_current=True) for key in keys}
    return result


def _state_public(state):
    # Positive allow-list prevents labels, teacher utilities, private observations,
    # and endpoint losses from entering the model even if callers attach them.
    result = {key: state[key] for key in ("question", "context", "options", "budget",
              "fusion", "localization", "catalog") if key in state}
    result["claims"] = [_claim_public(c) for c in state.get("claims", [])]
    result["branches"] = [_branch_public(b) for b in _ordered_branches(state.get("branches", []))]
    return _intern_metadata(result)


class NumpyBackend:
    """Deterministic numerical test fixture; **not** the paper's learned model."""

    model_kind = "numpy_deterministic_fixture_not_paper_model"

    def __init__(self, config):
        self.config = config
        self.temperature = 1.0
        self.rms_scales = {}
        self.stage = "inference"
        self.usage = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.policy_requires_redistillation = False

    def parse_claims(self, question, context, catalog, options, error=None):
        rows = _catalog_rows(catalog)
        if not rows:
            return []
        row = rows[0]
        start = 0
        length = int(row.get("length", row.get("n_points", row.get("n", 0))))
        if length < 1:
            return []
        return [{"id": "trend", "predicate_id": "state", "variables": [row["variable"]],
                 "temporal_roles": {"target": [{"window_id": row["id"], "start": start,
                                                "end": start + length}]},
                 "conditions": {}, "condition_sources": {},
                 "hypothesis_ids": ["decreasing", "stable", "increasing"],
                 "required_operands": [row["id"]]}]

    def judge(self, branch, claim, question, context):
        hypotheses = claim.get("hypothesis_ids", [])
        if len(hypotheses) < 2 or claim.get("valid") is False:
            return {"logits": [], "probabilities": []}
        if claim.get("conditions", {}).get("statistic") == "mean" and str(branch.get("scale", "")).startswith("D"):
            # A high-pass component alone does not reveal the original signal's
            # absolute background mean. The fixture keeps that fact uncertain.
            return {"logits": [0.0] * len(hypotheses), "probabilities": [1.0 / len(hypotheses)] * len(hypotheses)}
        values = []
        for record in branch.get("records", []):
            if record.get("kind") == "localize":
                continue  # Mean-square scale energy is not a signed raw mean.
            if record.get("domain", "time") in ("time", "native", "temporal", "native_time", "paired"):
                arr = np.asarray(record.get("values", []), dtype=float)
                if record.get("domain") == "paired":
                    arr = arr[:int(record.get("temporal_scalar_count", len(arr) // 2))]
                if (record.get("cells") is not None or record.get("kind") in ("summary", "initial_summary", "temporal_readout") or
                        (record.get("kind") == "initial" and record.get("scale") != "native")) and len(arr) % 4 == 0:
                    arr = arr[::4]
                values.extend(arr.tolist())
        arr = np.asarray(values, dtype=float)
        trend = 0.0 if len(arr) < 2 else float(np.polyfit(np.linspace(-1, 1, len(arr)), arr, 1)[0])
        scale = max(float(np.std(arr)) if len(arr) else 0.0, 1e-6)
        z = trend / scale
        threshold = claim.get("conditions", {}).get("threshold")
        statistic = float(np.mean(arr)) if len(arr) else 0.0
        scores = []
        for hypothesis in hypotheses:
            name = str(hypothesis).lower()
            if threshold is not None and name in ("below_threshold", "above_threshold"):
                signed = (statistic - float(threshold)) / max(scale, 0.1)
                scores.append(2 * signed if name == "above_threshold" else -2 * signed)
            elif any(word in name for word in ("increas", "rising", "upward", "up")):
                scores.append(2 * z)
            elif any(word in name for word in ("decreas", "falling", "downward", "down")):
                scores.append(-2 * z)
            elif any(word in name for word in ("stable", "steady", "unchanged")):
                scores.append(1 - abs(2 * z))
            else:
                scores.append(0.0)
        scores = np.asarray(scores, dtype=float)
        p = np.exp((scores - scores.max()) / self.temperature)
        p /= p.sum()
        return {"logits": scores.tolist(), "probabilities": p.tolist()}

    def answer(self, state):
        options = state.get("options") or []
        prediction = None
        facts = {}
        for claim in state.get("claims", []):
            fusion = state.get("fusion", {}).get(claim["id"], {})
            p = fusion.get("probabilities", fusion.get("pooled", fusion.get("p_bar")))
            if p is None:
                branches = [b for b in state.get("branches", []) if b.get("claim_id") == claim["id"] and b.get("probabilities")]
                p = np.mean([b["probabilities"] for b in branches], axis=0).tolist() if branches else None
            if p:
                fact = claim["hypothesis_ids"][int(np.argmax(p))]
                facts[claim["id"]] = fact
                if prediction is None:
                    prediction = fact
        index = None
        if options:
            if prediction is not None:
                index = next((i for i, option in enumerate(options) if str(prediction).lower() in str(option).lower()), None)
                if index is None:
                    keyword = {"below_threshold": "below", "above_threshold": "above"}.get(str(prediction))
                    if keyword:
                        index = next((i for i, option in enumerate(options) if keyword in str(option).lower()), None)
            if index is None:
                index = 0
            return {"answer": options[index], "answer_index": index, "probabilities": None,
                    "facts": facts, "facts_origin": "final_answer", "model_kind": self.model_kind}
        return {"answer": prediction or "unknown", "answer_index": None, "probabilities": None,
                "facts": facts, "facts_origin": "final_answer", "model_kind": self.model_kind}

    def choose_action(self, state, actions):
        # Fixture explores the first stable legal action; it is not a learned policy.
        return str(actions[0]["id"]) if actions else "STOP"

    def answer_loss(self, state, labels):
        result = self.answer(state)
        return float(result["answer"] != str(labels.get("answer", "")))

    def evidence_loss(self, branch, claim, question, context, hypothesis_id, permute=True):
        if hypothesis_id not in claim.get("hypothesis_ids", []):
            return None
        p = self.judge(branch, claim, question, context)["probabilities"]
        return None if not p else -math.log(max(p[claim["hypothesis_ids"].index(hypothesis_id)], self.config.probability_floor))

    def policy_loss(self, state, actions, target_id, permute=True):
        return float(self.choose_action(state, actions) != target_id)

    def set_stage(self, stage):
        if stage not in ("evidence", "calibration", "policy", "inference"):
            raise ValueError(stage)
        self.stage = stage

    def trainable_parameters(self, stage):
        raise RuntimeError("The NumPy fixture has no trainable parameters; use TorchBackend")

    def initialize_policy(self):
        pass

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json({"model_kind": self.model_kind, "temperature": self.temperature,
                               "rms_scales": self.rms_scales}), encoding="utf-8")

    def load(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_kind") != self.model_kind:
            raise ValueError("Not a NumPy fixture checkpoint")
        self.temperature = float(payload["temperature"])
        self.rms_scales = dict(payload["rms_scales"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        return self


class _TinyTokenizer:
    """UTF-8 byte tokenizer plus explicit candidate tokens for random-model tests."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 4356
    all_special_ids = [0, 1, 2, 3]

    def encode(self, text, add_special_tokens=False):
        result = []
        for chunk in re.split(r"(@@\d{4}@@)", str(text)):
            match = re.fullmatch(r"@@(\d{4})@@", chunk)
            if match and int(match[1]) < 4096:
                result.append(260 + int(match[1]))
            else:
                result.extend(4 + value for value in chunk.encode("utf-8"))
        return result

    def decode(self, ids, skip_special_tokens=True):
        pieces, pending = [], bytearray()
        for value in ids:
            value = int(value)
            if 4 <= value < 260:
                pending.append(value - 4)
            else:
                if pending:
                    pieces.append(pending.decode("utf-8", errors="replace")); pending.clear()
                if value >= 260:
                    pieces.append(f"@@{value - 260:04d}@@")
        if pending:
            pieces.append(pending.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "\n".join(str(m["role"]).upper() + ": " + str(m["content"]) for m in messages)
        if add_generation_prompt:
            text += "\nASSISTANT:"
        return self.encode(text) if tokenize else text


_TORCH_TYPES = None


def _torch_types():
    global _TORCH_TYPES
    if _TORCH_TYPES is not None:
        return _TORCH_TYPES
    import torch
    from torch import nn
    from torch.nn import functional as F

    class DualLoRALinear(nn.Module):
        def __init__(self, base, rank, alpha):
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.scale = float(alpha) / rank
            self.active = None
            self.a = nn.ParameterDict()
            self.b = nn.ParameterDict()
            for name in ("evidence", "policy"):
                self.a[name] = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
                self.b[name] = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
                nn.init.kaiming_uniform_(self.a[name], a=math.sqrt(5))

        def forward(self, x):
            out = self.base(x)
            if self.active is not None:
                residual = F.linear(F.linear(x.float(), self.a[self.active]), self.b[self.active])
                out = out + (self.scale * residual).to(out.dtype)
            return out

    class RetrievalBlock(nn.Module):
        def __init__(self, width, heads, ff):
            super().__init__()
            self.query_norm = nn.LayerNorm(width)
            self.memory_norm = nn.LayerNorm(width)
            self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
            self.ff_norm = nn.LayerNorm(width)
            self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Linear(ff, width))

        def forward(self, query, memory, mask):
            q = self.query_norm(query)
            k = self.memory_norm(memory)
            attended, _ = self.attention(q, k, k, key_padding_mask=~mask, need_weights=False)
            query = query + attended
            return query + self.ff(self.ff_norm(query))

    class NumericalAdapter(nn.Module):
        def __init__(self, config, hidden_size):
            super().__init__()
            width = config.adapter_width
            self.value_projection = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Linear(width, width))
            self.identities = nn.ModuleList([nn.Embedding(1024, width) for _ in range(4)])
            self.queries = nn.Parameter(torch.randn(config.tokens_per_branch, width) * 0.02)
            self.question = nn.Linear(hidden_size, width)
            self.empty_memory = nn.Parameter(torch.zeros(width))
            self.blocks = nn.ModuleList([RetrievalBlock(width, config.adapter_heads, config.adapter_ff)
                                         for _ in range(config.adapter_layers)])
            self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden_size))

        def forward(self, values, identities, valid, question):
            memory = self.value_projection(values)
            for column, embedding in enumerate(self.identities):
                memory = memory + embedding(identities[:, :, column])
            empty = ~valid.any(dim=1)
            if empty.any():
                memory = memory.clone(); valid = valid.clone()
                memory[empty, 0] = self.empty_memory
                valid[empty, 0] = True
            query = self.queries.unsqueeze(0) + self.question(question).unsqueeze(1)
            for block in self.blocks:
                query = block(query, memory, valid)
            return self.output(query)

    _TORCH_TYPES = (torch, DualLoRALinear, NumericalAdapter)
    return _TORCH_TYPES


class TorchBackend:
    """A frozen causal LM with two independent rank-four q/v LoRA modules."""

    def __init__(self, config, model_path=None, device=None, local_files_only=True, tiny=False):
        torch, DualLoRALinear, NumericalAdapter = _torch_types()
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        self.torch = torch
        self.config = config
        self.tiny = bool(tiny)
        self.model_kind = "random_tiny_integration_model" if tiny else "qwen_evicompass_untrained_until_checkpoint"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.temperature = 1.0
        self.rms_scales = {}
        self.stage = "inference"
        self.usage = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.policy_requires_redistillation = False
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        if tiny:
            self.tokenizer = _TinyTokenizer()
            tiny_config = Qwen2Config(vocab_size=self.tokenizer.vocab_size, hidden_size=64,
                intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=max(config.max_context_tokens, 2048),
                pad_token_id=0, bos_token_id=1, eos_token_id=2, attention_dropout=0.0,
                tie_word_embeddings=True)
            tiny_config._attn_implementation = "sdpa"
            self.model = Qwen2ForCausalLM(tiny_config).to(self.device)
            self.model_path = "__random_tiny__"
        else:
            self.model_path = str(model_path or config.base_model)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=local_files_only)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path,
                local_files_only=local_files_only, torch_dtype=dtype, attn_implementation="sdpa").to(self.device)
        self.model.requires_grad_(False)
        architecture_fields = ("model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "max_position_embeddings", "tie_word_embeddings", "rope_theta")
        self.backbone_signature = {key: getattr(self.model.config, key, None) for key in architecture_fields}
        tokenizer_description = ({"type": "tiny_utf8_candidate_v1", "vocab_size": self.tokenizer.vocab_size}
            if self.tiny else {"vocabulary": sorted(self.tokenizer.get_vocab().items()),
                              "special_ids": self.tokenizer.all_special_ids,
                              "chat_template": self.tokenizer.chat_template,
                              "backend": self.tokenizer.backend_tokenizer.to_str() if self.tokenizer.is_fast else None})
        self.tokenizer_signature = hashlib.sha256(_json(tokenizer_description).encode("utf-8")).hexdigest()
        self.lora = {}
        for name, module in list(self.model.named_modules()):
            if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in ("q_proj", "v_proj"):
                parent, child = name.rsplit(".", 1)
                replacement = DualLoRALinear(module, config.lora_rank, config.lora_alpha)
                setattr(self.model.get_submodule(parent), child, replacement)
                self.lora[name] = replacement
        if not self.lora:
            raise ValueError("Base model has no q_proj/v_proj Linear modules; use the documented Qwen backbone")
        self.adapter = NumericalAdapter(config, self.model.config.hidden_size).to(self.device)
        self._identifiers = self._build_identifiers()
        self.initialize_policy()
        self.set_stage("inference")

    def _build_identifiers(self):
        if self.tiny:
            return [(f"@@{i:04d}@@", 260 + i) for i in range(4096)]
        result, seen = [], set()
        for label in list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"):
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen:
                result.append((label, ids[0])); seen.add(ids[0])
        special = set(self.tokenizer.all_special_ids)
        for token_id in sorted(set(self.tokenizer.get_vocab().values())):
            if len(result) >= 4096:
                break
            if token_id in seen or token_id in special:
                continue
            label = self.tokenizer.decode([token_id], skip_special_tokens=False)
            if not label or len(label) > 24 or not label.isprintable() or label.isspace() or "\ufffd" in label:
                continue
            if self.tokenizer.encode(label, add_special_tokens=False) == [token_id]:
                result.append((label, token_id)); seen.add(token_id)
        return result

    @contextmanager
    def _active(self, mode):
        prior = [module.active for module in self.lora.values()]
        try:
            for module in self.lora.values():
                module.active = mode
            yield
        finally:
            for module, old in zip(self.lora.values(), prior):
                module.active = old

    def _embedding(self, text):
        ids = self.tokenizer.encode(str(text), add_special_tokens=False)
        if not ids:
            ids = [self.tokenizer.eos_token_id]
        return self.model.get_input_embeddings()(self.torch.tensor(ids, dtype=self.torch.long, device=self.device))

    @staticmethod
    def _identity(value):
        return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:4], "little") % 1024

    @staticmethod
    def _coordinate(value):
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, (list, tuple)):
            return next((float(v) for v in reversed(value) if isinstance(v, (int, float))), 0.0)
        if isinstance(value, dict):
            for key in ("index", "position", "time", "start", "cell"):
                if isinstance(value.get(key), (int, float)):
                    return float(value[key])
        return 0.0

    def _branch_arrays(self, branch):
        features, identities = [], []
        records = branch.get("records", [])
        for record_index, record in enumerate(records):
            arr = np.asarray(record.get("values", []), dtype=np.float32).reshape(-1)
            if not np.isfinite(arr).all():
                raise ValueError("Visible numerical records must contain only finite scalars")
            variable = record.get("variable", "unknown")
            rms = float(self.rms_scales.get(variable, 1.0))
            if not math.isfinite(rms) or rms <= 0:
                raise ValueError("Training RMS factors must be finite and positive")
            coordinates = record.get("coordinates", [])
            mask = record.get("validity", record.get("mask", [True] * len(arr)))
            if len(mask) != len(arr):
                raise ValueError("Validity mask length differs from scalar count")
            meta = [self._identity(variable), self._identity(record.get("operand", record.get("window_id", ""))),
                    self._identity(record.get("scale", branch.get("scale", ""))), self._identity(record.get("domain", ""))]
            for i, value in enumerate(arr):
                if not mask[i]:
                    continue
                # Energy descriptors have squared physical units. This equals
                # computing the energy after fixed training-RMS normalization.
                divisor = rms * rms if record.get("statistic") == "mean_square" else rms
                scaled = float(value) / divisor
                coordinate = self._coordinate(coordinates[i]) if i < len(coordinates) else float(i)
                identity_row = list(meta)
                if record.get("statistic") == "mean_square":
                    identity_row[3] = self._identity(str(record.get("domain", "")) + ":mean_square")
                if record.get("domain") == "paired":
                    temporal_count = int(record.get("temporal_scalar_count", len(arr) // 2))
                    identity_row[3] = self._identity("native_time" if i < temporal_count else "fractional")
                statistic_slot = (i % 4) / 3.0 if record.get("cells") is not None else -1.0
                features.append([scaled, math.copysign(math.log1p(abs(scaled)), scaled),
                    math.copysign(math.log1p(abs(coordinate)), coordinate),
                    i / max(len(arr) - 1, 1), record_index / max(len(records) - 1, 1),
                    float(record.get("order", 0.0) or 0.0), math.log1p(rms), statistic_slot])
                identities.append(identity_row)
        return features, identities

    def numerical_tokens(self, branches, question):
        """All visible scalars, with exactly N_tok output tokens per branch."""
        torch = self.torch
        branches = _ordered_branches(branches)
        if not branches:
            return torch.empty(0, self.model.config.hidden_size, device=self.device)
        arrays = [self._branch_arrays(branch) for branch in branches]
        length = max(1, max(len(values) for values, _ in arrays))
        values = torch.zeros(len(branches), length, 8, device=self.device)
        identities = torch.zeros(len(branches), length, 4, dtype=torch.long, device=self.device)
        valid = torch.zeros(len(branches), length, dtype=torch.bool, device=self.device)
        for row, (feature_rows, identity_rows) in enumerate(arrays):
            if feature_rows:
                n = len(feature_rows)
                values[row, :n] = torch.tensor(feature_rows, device=self.device)
                identities[row, :n] = torch.tensor(identity_rows, dtype=torch.long, device=self.device)
                valid[row, :n] = True
        question_embedding = self._embedding(question).detach().float().mean(dim=0)
        question_batch = question_embedding.unsqueeze(0).expand(len(branches), -1)
        return self.adapter(values, identities, valid, question_batch).reshape(-1, self.model.config.hidden_size)

    def _prompt_embeddings(self, prompt, branches, question):
        messages = [{"role": "system", "content": "Answer from the supplied observed evidence. Distinguish derived views from independent sources. Never invent measurements. Follow the requested output format."},
                    {"role": "user", "content": prompt}]
        without = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        full = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not full.startswith(without):
            raise ValueError("Unsupported chat template: generation prefix is not appended")
        head = self._embedding(without)
        tail = self._embedding(full[len(without):])
        tokens = self.numerical_tokens(branches, question).to(head.dtype)
        embeddings = self.torch.cat((head, tokens, tail), dim=0)
        if len(embeddings) > self.config.max_context_tokens:
            raise ValueError(f"Context requires {len(embeddings)} tokens, exceeding {self.config.max_context_tokens}; no evidence was silently truncated")
        return embeddings

    def _candidate_logits(self, prompt, branches, question, candidates, mode, permute=False):
        if not candidates:
            raise ValueError("Candidate set cannot be empty")
        if len(candidates) > len(self._identifiers):
            raise ValueError("Candidate menu exceeds the available single-token identifiers")
        order = self.rng.permutation(len(candidates)).tolist() if permute else list(range(len(candidates)))
        selected = self._identifiers[:len(candidates)]
        table = [{"identifier": selected[position][0], "meaning": candidates[index]} for position, index in enumerate(order)]
        prompt = prompt + "\nCandidate identifier table: " + _json(table) + "\nReturn exactly one identifier token."
        with self._active(mode):
            embeddings = self._prompt_embeddings(prompt, branches, question)
            output = self.model(inputs_embeds=embeddings.unsqueeze(0), use_cache=False)
        self.usage["model_calls"] += 1
        self.usage["input_tokens"] += len(embeddings)
        self.usage["output_tokens"] += 1
        token_ids = self.torch.tensor([token_id for _, token_id in selected], device=self.device)
        logits = output.logits[0, -1, token_ids].float()
        inverse = np.argsort(order).tolist()
        return logits[inverse]

    def _judgment_prompt(self, branch, claim, question, context):
        # Deliberately exclude the branch's prior opinion as well as all other
        # branches: each replacement judgment is recomputed from observations.
        visible = {key: branch[key] for key in ("id", "claim_id", "scale", "operands", "coverage", "provenance", "version") if key in branch}
        if "provenance" in visible:
            visible["provenance"] = _provenance_public(visible["provenance"])
        visible["records"] = [_record_public(r) for r in branch.get("records", [])]
        return "Judge this claim from this branch alone. Question: " + str(question) + "\nPublic context: " + _json(context) + "\nClaim: " + _json(_claim_public(claim)) + "\nBranch: " + _json(visible)

    def branch_logits(self, branch, claim, question, context, permute=False):
        return self._candidate_logits(self._judgment_prompt(branch, claim, question, context),
            [branch], question, claim["hypothesis_ids"], "evidence", permute)

    def judge(self, branch, claim, question, context):
        if claim.get("valid") is False or len(claim.get("hypothesis_ids", [])) < 2:
            return {"logits": [], "probabilities": []}
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        with self.torch.no_grad():
            logits = self.branch_logits(branch, claim, question, context)
            probabilities = self.torch.softmax(logits / self.temperature, dim=-1)
        return {"logits": logits.cpu().tolist(), "probabilities": probabilities.cpu().tolist()}

    def _answer_prompt(self, state):
        return "Answer the original question using the current evidence and structured state. Objects with $ref refer to shared_metadata entries.\n" + _json(_state_public(state))

    def _response_loss(self, prompt, branches, question, response, mode="evidence", supervised_ranges=None,
                       return_count=False):
        torch = self.torch
        ids = self.tokenizer.encode(str(response), add_special_tokens=False) + [self.tokenizer.eos_token_id]
        token_mask = [True] * len(ids)
        if supervised_ranges is not None:
            if self.tiny:
                offsets = []
                cursor = 0
                for match in re.finditer(r"@@\d{4}@@|[\s\S]", str(response)):
                    piece = match.group()
                    encoded = self.tokenizer.encode(piece, add_special_tokens=False)
                    offsets.extend([(match.start(), match.end())] * len(encoded))
                    cursor = match.end()
            else:
                if not self.tokenizer.is_fast:
                    raise ValueError("Masked partial fact supervision requires a fast tokenizer")
                encoded = self.tokenizer(str(response), add_special_tokens=False, return_offsets_mapping=True)
                if encoded["input_ids"] != ids[:-1]:
                    raise ValueError("Tokenizer offset mapping changed response tokenization")
                offsets = encoded["offset_mapping"]
            if len(offsets) != len(ids) - 1:
                raise ValueError("Response offset count differs from token count")
            token_mask = [any(start < stop_label and stop > start_label for start_label, stop_label in supervised_ranges)
                          for start, stop in offsets] + [False]
            if not any(token_mask):
                raise ValueError("Valid fact labels produced no supervised response tokens")
        with self._active(mode):
            context = self._prompt_embeddings(prompt, branches, question)
            target = torch.tensor(ids, device=self.device, dtype=torch.long)
            if len(context) + len(target) > self.config.max_context_tokens:
                raise ValueError("Answer plus evidence exceeds context limit; target was not truncated")
            response_embedding = self.model.get_input_embeddings()(target)
            embeddings = torch.cat((context, response_embedding), dim=0).unsqueeze(0)
            output = self.model(inputs_embeds=embeddings, use_cache=False)
        self.usage["model_calls"] += 1
        self.usage["input_tokens"] += len(context)
        self.usage["output_tokens"] += len(target)
        logits = output.logits[0, len(context) - 1:len(context) - 1 + len(target)].float()
        per_token = torch.nn.functional.cross_entropy(logits, target, reduction="none")
        valid = torch.tensor(token_mask, dtype=torch.bool, device=self.device)
        loss = per_token[valid].mean()
        return (loss, int(valid.sum())) if return_count else loss

    def _fact_answer_prompt(self, state):
        return (self._answer_prompt(state) +
            "\nAs part of the final answer, give the supporting factual judgments for the public claims from the current numerical evidence. "
            "Return only a JSON object mapping claim IDs to their hypothesis IDs. Omit unresolved facts. "
            "Do not copy a fused judgment without checking the evidence; these are your final factual assertions.")

    def _fact_supervision(self, state, labels):
        public = {claim["id"]: claim for claim in state.get("claims", []) if claim.get("valid", True)
                  and len(claim.get("hypothesis_ids", [])) >= 2}
        targets = {}
        for fact in labels.get("facts", []):
            claim_id, hypothesis = fact.get("claim_id"), fact.get("hypothesis_id")
            if claim_id not in public or hypothesis not in public[claim_id]["hypothesis_ids"]:
                continue
            if claim_id in targets and targets[claim_id] != hypothesis:
                raise ValueError("Contradictory final fact supervision for one public claim")
            targets[claim_id] = hypothesis
        if not targets:
            return None
        # All public keys define the response skeleton. Unlabeled values are
        # placeholders with zero loss, never supervised negative/unknown facts.
        pieces, ranges, cursor = ["{"], [], 1
        for index, claim_id in enumerate(sorted(public)):
            prefix = "," if index else ""
            part = _json(claim_id) + ":" + _json(targets.get(claim_id))
            pieces.append(prefix + part)
            cursor += len(prefix)
            if claim_id in targets:
                ranges.append((cursor, cursor + len(part)))
            cursor += len(part)
        pieces.append("}")
        return "".join(pieces), None if len(targets) == len(public) else ranges

    def answer_loss(self, state, labels):
        options = state.get("options") or []
        target = labels.get("answer")
        if target is None and options and labels.get("answer_index") is not None:
            target = options[int(labels["answer_index"])]
        if target is None:
            raise ValueError("Answer supervision requires answer or a valid answer_index")
        if options:
            index = labels.get("answer_index")
            if index is None:
                if target not in options:
                    raise ValueError("Reference answer is absent from the public option set")
                index = options.index(target)
            if not 0 <= int(index) < len(options):
                raise ValueError("Reference answer_index is outside the public option set")
            logits = self._candidate_logits(self._answer_prompt(state), state.get("branches", []),
                state["question"], options, "evidence", permute=self.stage == "evidence")
            answer_term = self.torch.nn.functional.cross_entropy(logits.unsqueeze(0),
                self.torch.tensor([int(index)], device=self.device))
            answer_tokens = 1
        else:
            answer_term, answer_tokens = self._response_loss(self._answer_prompt(state), state.get("branches", []),
                state["question"], str(target), return_count=True)
        supervision = self._fact_supervision(state, labels)
        if supervision is None:
            return answer_term
        fact_response, ranges = supervision
        fact_term, fact_tokens = self._response_loss(self._fact_answer_prompt(state), state.get("branches", []),
            state["question"], fact_response, supervised_ranges=ranges, return_count=True)
        return (answer_term * answer_tokens + fact_term * fact_tokens) / (answer_tokens + fact_tokens)

    def evidence_loss(self, branch, claim, question, context, hypothesis_id, permute=True):
        if claim.get("valid") is False or hypothesis_id not in claim.get("hypothesis_ids", []):
            return None
        logits = self.branch_logits(branch, claim, question, context, permute=permute)
        target = self.torch.tensor([claim["hypothesis_ids"].index(hypothesis_id)], device=self.device)
        # Stage-one training always uses T=1. Calibration is a separate stage.
        return self.torch.nn.functional.cross_entropy(logits.unsqueeze(0), target)

    def _action_logits(self, state, actions, permute=False):
        clean_actions = [{key: action[key] for key in ("id", "kind", "claim_id", "operands", "scale", "order") if key in action} for action in actions if action.get("id") != "STOP"]
        choices = clean_actions + [{"id": "STOP", "kind": "stop"}]
        ids = [str(action["id"]) for action in choices]
        if len(set(ids)) != len(ids):
            raise ValueError("Action identifiers must be unique")
        logits = self._candidate_logits("Choose one legal action using the remaining budgets. Objects with $ref refer to shared_metadata entries.\n" + _json(_state_public(state)),
            state.get("branches", []), state["question"], choices, "policy", permute)
        return ids, logits

    def choose_action(self, state, actions):
        if not actions:
            return "STOP"
        with self.torch.no_grad():
            ids, logits = self._action_logits(state, actions)
            return ids[int(logits.argmax())]

    def policy_loss(self, state, actions, target_id, permute=True):
        ids, logits = self._action_logits(state, actions, permute=permute)
        if str(target_id) not in ids:
            raise ValueError("Policy target is not a legal action or STOP")
        target = self.torch.tensor([ids.index(str(target_id))], device=self.device)
        return self.torch.nn.functional.cross_entropy(logits.unsqueeze(0), target)

    def _generate(self, prompt, branches, question, mode, max_new_tokens):
        torch = self.torch
        with torch.no_grad(), self._active(mode):
            context = self._prompt_embeddings(prompt, branches, question)
            available = self.config.max_context_tokens - len(context)
            if available < 1:
                raise ValueError("No context capacity remains for response generation")
            # Explicit cached decoding works uniformly with inputs_embeds on
            # supported Transformers versions, including the local 4.40 runtime.
            output = self.model(inputs_embeds=context.unsqueeze(0), use_cache=True)
            generated = []
            consumed = 0
            for _ in range(min(max_new_tokens, available)):
                token = int(output.logits[0, -1].argmax())
                consumed += 1
                if token == self.tokenizer.eos_token_id:
                    break
                generated.append(token)
                output = self.model(input_ids=torch.tensor([[token]], device=self.device),
                                    past_key_values=output.past_key_values, use_cache=True)
        self.usage["model_calls"] += 1
        self.usage["input_tokens"] += len(context)
        self.usage["output_tokens"] += consumed
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def answer(self, state):
        options = state.get("options") or []
        if options:
            with self.torch.no_grad():
                logits = self._candidate_logits(self._answer_prompt(state), state.get("branches", []),
                                                state["question"], options, "evidence")
                probabilities = self.torch.softmax(logits, dim=-1).cpu().tolist()
            index = int(np.argmax(probabilities))
            facts = self._answer_facts(state, str(options[index]))
            return {"answer": options[index], "answer_index": index, "probabilities": probabilities,
                    "facts": facts, "facts_origin": "final_answer", "model_kind": self.model_kind}
        text = self._generate(self._answer_prompt(state), state.get("branches", []), state["question"],
                              "evidence", self.config.max_answer_tokens)
        facts = self._answer_facts(state, text)
        return {"answer": text, "answer_index": None, "probabilities": None,
                "facts": facts, "facts_origin": "final_answer", "model_kind": self.model_kind}

    def _answer_facts(self, state, answer):
        claims = [c for c in state.get("claims", []) if c.get("valid", True)]
        if not claims:
            return {}
        prompt = self._fact_answer_prompt(state)
        text = self._generate(prompt, state.get("branches", []), state["question"], "evidence",
                              min(32 if self.tiny else 256, self.config.max_answer_tokens))
        try:
            obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        except (ValueError, TypeError, json.JSONDecodeError):
            return {}
        if not isinstance(obj, dict):
            return {}
        valid = {c["id"]: c["hypothesis_ids"] for c in claims}
        return {key: value for key, value in obj.items() if key in valid and value in valid[key]}

    def parse_claims(self, question, context, catalog, options, error=None):
        # The engine owns type validation and exactly one repair. Base-only
        # parsing here cannot use evidence/policy LoRA or numerical observations.
        rows = [{key: row[key] for key in ("id", "variable", "length", "n_points", "n", "start", "dt", "role", "unit", "accessible") if key in row} for row in _catalog_rows(catalog)]
        prompt = ("Select typed auxiliary claim templates from the public question. Return only a JSON array. "
                  "Each claim needs id, predicate_id, variables, temporal_roles (role to a list of window_id/start/end objects), "
                  "conditions, condition_sources, hypothesis_ids, required_operands. Templates: state(normal,changed) or "
                  "state(decreasing,stable,increasing), event(absent,present), relation(preceding,approximately_simultaneous,following), "
                  "comparison(different,matching), decision(condition_not_met,condition_met), choice(public options). "
                  "Use only catalog IDs and explicit public thresholds. "
                  "An unspecified interval is the complete public window. Unresolved fields stay null. "
                  "Never guess event locations or reference answers.\nQuestion: " + str(question) +
                  "\nContext: " + _json(context) + "\nCatalog: " + _json(rows) + "\nPublic options: " + _json(options or []))
        if error is not None:
            prompt += "\nRepair the prior validation errors: " + _json(error)
        response = self._generate(prompt, [], question, None, min(1024, self.config.max_context_tokens // 2))
        try:
            start, stop = response.index("["), response.rindex("]") + 1
            result = json.loads(response[start:stop])
            return [row for row in result if isinstance(row, dict)] if isinstance(result, list) else []
        except (ValueError, TypeError, json.JSONDecodeError):
            return []

    def initialize_policy(self):
        with self.torch.no_grad():
            for module in self.lora.values():
                module.a["policy"].copy_(module.a["evidence"])
                module.b["policy"].copy_(module.b["evidence"])

    def set_stage(self, stage):
        if stage not in ("evidence", "calibration", "policy", "inference"):
            raise ValueError(stage)
        self.stage = stage
        self.model.eval()  # Frozen base has no dropout; LoRA remains differentiable.
        self.model.requires_grad_(False)
        self.adapter.requires_grad_(stage == "evidence")
        self.adapter.train(stage == "evidence")
        for module in self.lora.values():
            for name in ("evidence", "policy"):
                module.a[name].requires_grad_(stage == name)
                module.b[name].requires_grad_(stage == name)
        if stage == "evidence":
            self.temperature = 1.0

    def trainable_parameters(self, stage):
        self.set_stage(stage)
        if stage not in ("evidence", "policy"):
            return []
        parameters = [parameter for module in self.lora.values()
                      for parameter in (module.a[stage], module.b[stage])]
        groups = [{"params": parameters, "lr": self.config.lora_lr, "name": stage + "_lora"}]
        if stage == "evidence":
            groups.append({"params": list(self.adapter.parameters()), "lr": self.config.adapter_lr, "name": "numerical_adapter"})
        return groups

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "tiny": self.tiny, "base_model": self.model_path,
                   "base_seed": self.config.seed, "config": self.config.to_dict(), "temperature": float(self.temperature),
                   "rms_scales": dict(self.rms_scales), "model_kind": self.model_kind,
                   "backbone_signature": dict(self.backbone_signature), "tokenizer_signature": self.tokenizer_signature,
                   "policy_requires_redistillation": bool(self.policy_requires_redistillation),
                   "adapter": {key: value.detach().cpu() for key, value in self.adapter.state_dict().items()},
                   "lora": {name: {f"{matrix}.{mode}": getattr(module, matrix)[mode].detach().cpu()
                                    for matrix in ("a", "b") for mode in ("evidence", "policy")}
                            for name, module in self.lora.items()}}
        # Tiny bases are reproducible tests but saved explicitly, so restoring a
        # checkpoint remains exact if initialization behavior changes.
        if self.tiny:
            payload["tiny_base"] = {key: value.detach().cpu() for key, value in self.model.state_dict().items()}
        self.torch.save(payload, path)

    def load(self, path):
        payload = self.torch.load(Path(path), map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1 or bool(payload.get("tiny")) != self.tiny:
            raise ValueError("Checkpoint format or tiny/real backbone mismatch")
        if payload.get("backbone_signature") != self.backbone_signature:
            raise ValueError("Checkpoint backbone architecture signature differs from this model")
        if payload.get("tokenizer_signature") != self.tokenizer_signature:
            raise ValueError("Checkpoint tokenizer mapping or chat template signature differs")
        if set(payload.get("lora", {})) != set(self.lora):
            raise ValueError("Checkpoint LoRA module names do not match this backbone")
        for key in ("tokens_per_branch", "adapter_width", "adapter_heads", "adapter_layers", "adapter_ff", "lora_rank", "lora_alpha"):
            if payload["config"].get(key) != getattr(self.config, key):
                raise ValueError("Checkpoint configuration mismatch: " + key)
        temperature = float(payload["temperature"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid checkpoint temperature")
        rms_scales = {key: float(value) for key, value in payload["rms_scales"].items()}
        if any(not math.isfinite(value) or value <= 0 for value in rms_scales.values()):
            raise ValueError("Invalid checkpoint RMS factors")
        def check_finite(tree):
            if isinstance(tree, dict):
                for value in tree.values():
                    check_finite(value)
            elif self.torch.is_tensor(tree) and not self.torch.isfinite(tree).all():
                raise ValueError("Checkpoint contains nonfinite tensors")
        check_finite(payload)
        if self.tiny and "tiny_base" in payload:
            self.model.load_state_dict(payload["tiny_base"], strict=True)
        self.adapter.load_state_dict(payload["adapter"], strict=True)
        with self.torch.no_grad():
            for name, module in self.lora.items():
                expected = {f"{matrix}.{mode}" for matrix in ("a", "b") for mode in ("evidence", "policy")}
                if set(payload["lora"][name]) != expected:
                    raise ValueError("Incomplete evidence/policy LoRA checkpoint")
                for matrix in ("a", "b"):
                    for mode in ("evidence", "policy"):
                        value = payload["lora"][name][f"{matrix}.{mode}"]
                        target = getattr(module, matrix)[mode]
                        if value.shape != target.shape:
                            raise ValueError("Checkpoint LoRA tensor shape mismatch")
                        target.copy_(value.to(target.device))
        self.temperature = temperature
        self.rms_scales = rms_scales
        self.policy_requires_redistillation = bool(payload.get("policy_requires_redistillation", False))
        self.model_kind = "random_tiny_integration_model" if self.tiny else "qwen_evicompass_checkpoint"
        self.set_stage("inference")
        return self
