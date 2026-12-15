"""Explicit migration adapters, with answer labels isolated from public inputs.

These importers translate storage, not scientific claim semantics. Legacy fact
annotations never generate claims. Conversion is streaming for JSONL and NPZ
waveforms; no object arrays, pickle loading, or whole NPZ decompression occurs.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .data import SPLITS, _validate_sample, source_groups
from .schema import stable_id, validate_claims, observation_catalog


DEFAULT_SPLIT_MAP = {"train": None, "dev": "val", "val": "val", "test": "test",
                     "confirm": "test", **{key: key for key in SPLITS}}
CAPABILITIES = {"understanding": "U", "perception": "P", "reasoning": "R", "decision": "D",
                **{key.lower(): key for key in "UPRD"}}
LEGACY_QUERY_FIELDS = ("intervals", "context_rule", "event_measurements", "reference_sources",
                       "reference_rule", "mapping_rule", "task_rules", "risk_history",
                       "costs", "ability", "target", "choice_order")


def _json_rows(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, text in enumerate(handle, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            yield row


def _nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _mapped_split(value, mapping):
    if value is None:
        return None
    if value not in mapping or mapping[value] not in (*SPLITS, None):
        raise ValueError(f"Unmapped or invalid input split {value!r}; supply an explicit split_map")
    return mapping[value]


def _capability(value):
    try:
        return CAPABILITIES[str(value).lower()]
    except KeyError as exc:
        raise ValueError(f"Unrecognized public capability: {value!r}") from exc


def _gold_index(path, legacy=False):
    if path is None:
        return None
    result = {}
    for row in _json_rows(path):
        sid = _nonempty(row.get("id" if legacy else "sample_id", row.get("id")), "gold sample ID")
        if sid in result:
            raise ValueError(f"Duplicate gold ID: {sid}")
        # Only answer supervision is imported. Hidden observed_facts, support
        # intervals, generators and endpoint losses never enter public fields.
        if legacy:
            result[sid] = {"answer_index": row.get("gold_index")}
        else:
            labels = row.get("labels", row)
            if not isinstance(labels, dict):
                raise ValueError(f"{sid}: labels must be an object")
            result[sid] = {key: copy.deepcopy(labels[key]) for key in ("answer", "answer_index") if key in labels}
    return result


def _answer_labels(sid, options, gold):
    if gold is None:
        return {}
    if sid not in gold:
        raise ValueError(f"Public sample {sid} has no matching gold ID")
    labels = dict(gold[sid])
    index = labels.get("answer_index")
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, int) or options is None or not 0 <= index < len(options):
            raise ValueError(f"{sid}: gold answer_index is outside public choices")
        expected = options[index]
        if "answer" in labels and labels["answer"] != expected:
            raise ValueError(f"{sid}: answer text conflicts with answer_index")
        labels["answer"] = expected
    if not isinstance(labels.get("answer"), str):
        raise ValueError(f"{sid}: gold needs an answer string or valid answer_index")
    labels["facts"] = []
    return labels


class NpzWaveformReader:
    """Read one C-order ``[waveform, channel, sample]`` NPZ row at a time.

    Compressed NPZ is not memory-mappable. A ZipExtFile seeks/decompresses to the
    requested row and only that row is converted into an ndarray. The most recent
    waveform is cached for multiple QA records. Monotonic waveform indices avoid
    expensive backward re-decompression; unsorted indices remain correct.
    """
    def __init__(self, path, array_key="x"):
        self.archive = zipfile.ZipFile(path)
        self.stream = None
        try:
            member = f"{array_key}.npy"
            if member not in self.archive.namelist():
                raise ValueError(f"NPZ does not contain {member!r}")
            member_info = self.archive.getinfo(member)
            self.member_crc32 = member_info.CRC
            self.member_bytes = member_info.file_size
            self.stream = self.archive.open(member)
            version = np.lib.format.read_magic(self.stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(self.stream)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(self.stream)
            else:
                raise ValueError(f"Unsupported NPY format version {version}")
            if (len(shape) != 3 or any(size < 1 for size in shape) or fortran
                    or dtype.hasobject or dtype.kind not in "fiu"):
                raise ValueError("NPZ must contain a nonempty numeric C-order [N,C,T] array")
            self.shape, self.dtype = tuple(shape), dtype
            self.offset = self.stream.tell()
            self.row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
            self._index, self._waveform = None, None
            self.rows_read = 0
        except Exception:
            self.close()
            raise

    def read(self, index):
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.shape[0]:
            raise ValueError("waveform_index is outside the NPZ array")
        if index != self._index:
            self.stream.seek(self.offset + index * self.row_bytes)
            raw = self.stream.read(self.row_bytes)
            if len(raw) != self.row_bytes:
                raise ValueError("Truncated NPZ waveform array")
            values = np.frombuffer(raw, dtype=self.dtype).reshape(self.shape[1:])
            if not np.isfinite(values).all():
                raise ValueError(f"waveform {index} contains missing/nonfinite values")
            self._index, self._waveform = index, values
            self.rows_read += 1
        return self._waveform

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _convert(rows, output_path, report_path, report, gold, limit):
    output = Path(output_path)
    report_file = Path(report_path) if report_path else output.with_suffix(".conversion.json")
    if output.resolve() == report_file.resolve():
        raise ValueError("Data output and conversion report must use different paths")
    if output.exists() or report_file.exists():
        raise FileExistsError("Conversion outputs already exist; choose new output paths")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    output.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    seen, metadata = set(), []
    counts, capability_counts = Counter(), Counter()
    total_values = 0
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=output.parent, prefix=".import-", suffix=".jsonl", delete=False) as handle:
            temporary_path = Path(handle.name)
            iterator = iter(rows)
            while limit is None or len(seen) < limit:
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                import_partition = item.pop("_import_partition", item.get("split"))
                sid = _validate_sample(item, len(seen))
                if sid in seen:
                    raise ValueError(f"Duplicate public sample ID: {sid}")
                seen.add(sid)
                split = item.get("split")
                metadata.append({"sample_id": sid, "event_id": item["event_id"],
                                 "source_group": item["source_group"], "partition": import_partition,
                                 "observations": [{"source_id": obs["source_id"]} for obs in item["observations"]]})
                for obs in item["observations"]:
                    total_values += len(obs["values"])
                counts[str(split) if split is not None else "unassigned_train"] += 1
                capability_counts[item["capability"]] += 1
                handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        if not seen:
            raise ValueError("No public records were converted")
        groups = source_groups(metadata)
        for group in groups:
            partitions = {metadata[i]["partition"] for i in group} - {None}
            if len(partitions) > 1:
                raise ValueError(f"Connected physical sources cross input partitions: {sorted(partitions)}")
        unused = len(set(gold or {}) - seen)
        if limit is None and unused:
            raise ValueError(f"Gold contains {unused} IDs absent from public input; match the selected public/gold files")
        report.update(samples=len(seen), source_groups=len(groups),
                      scalar_values_written=total_values, output_bytes=temporary_path.stat().st_size,
                      splits=dict(counts), capabilities=dict(capability_counts),
                      gold_supplied=gold is not None, unused_gold_records=unused,
                      limited=limit is not None, output=str(output), report=str(report_file))
        os.replace(temporary_path, output)
        temporary_path = None
        report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
        return report
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def convert_named_baseline(public_path, gold_path, waveforms_path, output_path, *,
                           report_path=None, limit=None, dataset="legacy_named_baseline_v1",
                           split_map=None, array_key="x"):
    """Convert named_baseline_validation_v1 public/gold JSONL plus waveforms.npz.

    Each full waveform channel becomes a public, initially observed window,
    matching the legacy model_input contract. The original public query is
    preserved with explicit channel-to-window bindings. ``scene_id`` is retained
    as event/source group; per-waveform source identifiers are opaque hashes.
    Only the displayed gold answer is imported. No final-paper claims or facts
    are fabricated. Train remains unassigned; dev/confirm/test remain fixed.
    """
    _nonempty(dataset, "dataset")
    mapping = dict(DEFAULT_SPLIT_MAP if split_map is None else split_map)
    gold = _gold_index(gold_path, legacy=True)
    report = {"format": "named_baseline_public_gold_npz", "dataset": dataset,
              "public_input": str(public_path), "gold_input": str(gold_path) if gold_path else None,
              "waveforms_input": str(waveforms_path), "claims_generated": False,
              "fact_labels_imported": False, "paper_benchmark_reproduction": False,
              "initial_access": "all supplied waveform channels, matching the original public interface",
              "warnings": ["Legacy controlled synthetic data is not automatically final-paper DBPA/TSRBench/TSQA.",
                           "Only answer supervision was migrated; final claim/fact annotations need independent review.",
                           "Split unassigned training groups into read/route/cal only; retain fixed validation/test groups.",
                           "Unified JSONL embeds values per question and can exceed the compressed archive size."]}
    with NpzWaveformReader(waveforms_path, array_key) as waveforms:
        report["waveform_shape"] = list(waveforms.shape)
        report["waveform_dtype"] = str(waveforms.dtype)
        # Reused stored rows remain one source even under different scene IDs.
        # ZIP metadata is available without loading the waveform array.
        array_identity = [waveforms.member_crc32, waveforms.member_bytes,
                          list(waveforms.shape), str(waveforms.dtype)]

        def converted():
            for public in _json_rows(public_path):
                sid = _nonempty(public.get("id"), "public id")
                scene = _nonempty(public.get("scene_id"), "scene_id")
                question = _nonempty(public.get("question"), "question")
                options = public.get("choices")
                if not isinstance(options, list) or len(options) < 2 or not all(isinstance(v, str) for v in options):
                    raise ValueError(f"{sid}: choices must contain at least two strings")
                query = public.get("query")
                if not isinstance(query, dict):
                    raise ValueError(f"{sid}: public query must be an object")
                index = public.get("waveform_index")
                values = waveforms.read(index)
                source = stable_id([dataset, array_identity, index], "legacy_waveform_")
                observations = [{"id": f"channel_{channel}", "variable": f"channel_{channel}",
                                 "source_id": source, "version": "1", "start": 0, "dt": 1.0,
                                 "role": "target" if channel == 0 else "related", "unit": "legacy_signal_unit",
                                 "values": row.tolist(), "initial_ranges": [[0, len(row)]], "accessible": True}
                                for channel, row in enumerate(values)]
                yield {"sample_id": sid, "event_id": scene, "source_group": scene,
                       "split": _mapped_split(public.get("split"), mapping), "dataset": dataset,
                       "_import_partition": "train" if public.get("split") == "train" and mapping.get("train") is None
                                            else _mapped_split(public.get("split"), mapping),
                       "capability": _capability(public.get("ability")), "question": question,
                       "options": options, "evaluation_type": "closed",
                       "context": {"public_query": {k: copy.deepcopy(query[k]) for k in LEGACY_QUERY_FIELDS if k in query},
                                   "channel_windows": {str(c): f"channel_{c}" for c in range(values.shape[0])},
                                   "coordinate_convention": "Public triples are [channel, start, stop), indices within channel windows."},
                       "observations": observations, "labels": _answer_labels(sid, options, gold)}

        result = _convert(converted(), output_path, report_path, report, gold, limit)
        # Persist statistics before returning; the archive is closed by context.
        result["waveform_rows_decompressed"] = waveforms.rows_read
        Path(result["report"]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result


def _csv_windows(path):
    required = {"window_id", "variable", "source_id", "index", "value", "dt", "role"}
    windows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Long CSV needs columns: " + ", ".join(sorted(required)))
        for line_number, row in enumerate(reader, 2):
            oid = _nonempty(row.get("window_id"), "window_id")
            variable = _nonempty(row.get("variable"), "variable")
            source = _nonempty(row.get("source_id"), "source_id")
            role = row.get("role")
            if role not in ("target", "reference", "related"):
                raise ValueError(f"CSV line {line_number}: role must be target/reference/related")
            try:
                index, value, dt = int(row["index"]), float(row["value"]), float(row["dt"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV line {line_number}: invalid index/value/dt") from exc
            if not math.isfinite(value) or not math.isfinite(dt) or dt <= 0:
                raise ValueError(f"CSV line {line_number}: value/dt must be finite and dt positive")
            metadata = (variable, source, dt, role)
            if oid not in windows:
                windows[oid] = {"metadata": metadata, "points": {}}
            entry = windows[oid]
            if entry["metadata"] != metadata or index in entry["points"]:
                raise ValueError(f"CSV line {line_number}: inconsistent metadata or duplicate native index in {oid}")
            entry["points"][index] = value
    result = {}
    for oid, entry in windows.items():
        variable, source, dt, role = entry["metadata"]
        indices = sorted(entry["points"])
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"{oid}: missing native indices require explicit completion before import")
        result[oid] = {"id": oid, "variable": variable, "source_id": source, "version": "1",
                       "start": indices[0], "dt": dt, "role": role,
                       "values": [entry["points"][i] for i in indices], "accessible": True}
    return result


def convert_long_csv(csv_path, qa_path, output_path, *, gold_path=None, report_path=None,
                     limit=None, dataset="imported_long_csv", split_map=None, include_public_claims=False):
    """Convert regular long CSV windows plus separate public QA and gold JSONL.

    QA requires sample_id, event_id, source_group, question, capability and
    window_ids. Optional options/context/split/initial_ranges remain public.
    Gold has matching sample_id and answer/answer_index (possibly under labels).
    ``include_public_claims`` accepts only explicit ``public_claims`` from QA,
    validates them, and never infers claims from answer annotations. This adapter
    holds CSV windows in memory; use it for datasets that fit available RAM.
    """
    _nonempty(dataset, "dataset")
    mapping = dict(DEFAULT_SPLIT_MAP if split_map is None else split_map)
    windows = _csv_windows(csv_path)
    gold = _gold_index(gold_path)
    report = {"format": "long_csv_public_qa", "dataset": dataset, "csv_input": str(csv_path),
              "public_input": str(qa_path), "gold_input": str(gold_path) if gold_path else None,
              "claims_generated": False, "explicit_public_claims_enabled": bool(include_public_claims),
              "fact_labels_imported": False, "paper_benchmark_reproduction": False,
              "warnings": ["CSV windows are loaded into RAM; missing indices and nonfinite values are rejected.",
                           "Only answer supervision is imported; reviewed fact annotations require the unified schema.",
                           "Split unassigned training groups into read/route/cal only; retain fixed validation/test groups."]}

    def converted():
        for public in _json_rows(qa_path):
            sid = _nonempty(public.get("sample_id"), "sample_id")
            window_ids = public.get("window_ids")
            if (not isinstance(window_ids, list) or not window_ids or len(set(window_ids)) != len(window_ids)
                    or any(oid not in windows for oid in window_ids)):
                raise ValueError(f"{sid}: window_ids must reference distinct CSV windows")
            initial = public.get("initial_ranges", {})
            if not isinstance(initial, dict) or set(initial) - set(window_ids):
                raise ValueError(f"{sid}: initial_ranges must map selected window IDs to local intervals")
            observations = []
            for oid in window_ids:
                obs = copy.deepcopy(windows[oid])
                obs["initial_ranges"] = copy.deepcopy(initial.get(oid, [[0, len(obs["values"])]]))
                observations.append(obs)
            options = copy.deepcopy(public.get("options"))
            result = {"sample_id": sid, "event_id": _nonempty(public.get("event_id"), "event_id"),
                      "source_group": _nonempty(public.get("source_group"), "source_group"),
                      "question": _nonempty(public.get("question"), "question"), "dataset": dataset,
                      "capability": _capability(public.get("capability")),
                      "split": _mapped_split(public.get("split"), mapping),
                      "_import_partition": "train" if public.get("split") == "train" and mapping.get("train") is None
                                           else _mapped_split(public.get("split"), mapping),
                      "context": copy.deepcopy(public.get("context", {})), "observations": observations,
                      "evaluation_type": "closed" if options is not None else "open",
                      "labels": _answer_labels(sid, options, gold)}
            if options is not None:
                result["options"] = options
            if include_public_claims and "public_claims" in public:
                claims = validate_claims(public["public_claims"], observation_catalog(observations), options)
                if not claims or any(not claim["valid"] for claim in claims):
                    raise ValueError(f"{sid}: explicit public_claims did not validate")
                result["claims"] = claims
            yield result

    return _convert(converted(), output_path, report_path, report, gold, limit)
