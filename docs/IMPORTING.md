# Data Import Interfaces

These two adapters convert storage formats. They do not automatically identify
legacy data as final-paper experimental data or generate claims from answers.
They produce the project's unified JSONL format and a companion
`.conversion.json` report. Existing outputs are not overwritten.

## Existing named_baseline_validation_v1 Data

The actual files under
`research_summary_20261113/named_baseline_validation_v1/data_train_dev` were
inspected without modification:

- `train_public.jsonl` / `train_gold.jsonl`, and the corresponding `dev_` files.
- Public records provide `id, scene_id, split, ability, waveform_index, question, choices, query`.
- Gold records are joined by `id`. `gold_index` indexes the displayed choices;
  the two files do not need to have the same row order.
- `waveforms.npz` contains `x.npy`, a C-order float32 array with actual shape
  `[4752, 3, 4096]`. The file is ZIP-compressed and cannot be accessed directly
  through NumPy mmap for random reads.

Usage:

```python
from evicompass.importers import convert_named_baseline

report = convert_named_baseline(
    public_path="path/to/train_public.jsonl",
    gold_path="path/to/train_gold.jsonl",
    waveforms_path="path/to/waveforms.npz",
    output_path="runs/imported/train.jsonl",
    limit=8,  # Inspect a small batch first; omit for a full conversion.
)
```

Conversion uses the NPY header to locate and read one waveform, caching the most
recent waveform for related questions. It does not extract the entire NPZ to
disk or load it into memory. Increasing waveform_index order is most efficient;
backward access remains correct but requires decompressing the stream prefix
again. JSONL embeds numerical values for each question, so the output can be
substantially larger than the compressed NPZ. `limit` is a preview tool, not a
formal statistical sample or experimental subset.

Each complete channel becomes an observation named `channel_0`, `channel_1`, or
`channel_2`, with all its points initially observed. This preserves the original
interface in which the complete waveform is visible. Public query triples
`[channel,start,stop]` remain in `context.public_query`;
`context.channel_windows` provides channel bindings, and intervals are half-open
`[start,stop)`. Channel 0 has role target, and the others have role related.
Reference regions within channels remain identified by the public query. The
adapter does not use gold labels to select a reference or represent portions of
one channel as independent measurement sources.

`scene_id` is preserved as both event_id and source_group, keeping related scenes
and variants together. Waveform source_id values are stable hashes. Legacy
storage metadata such as family/subtype/variant does not enter model context.
Only the answer text selected by gold_index, answer_index, and an empty facts
list are placed in `labels`. Legacy observed_facts, event support intervals,
risk, and expected_losses do not generate final-paper claim/fact labels. Fact
supervision requires separately developed and reviewed public templates and fact
mappings. Until that review is complete, leave claims absent and let the frozen
base parser interpret the public question.

Waveform source_id uses the dataset name, the archived array's CRC/size/dtype,
and waveform_index. Renaming scene_id does not turn the same row in the same
archive into a new source. CRC is existing storage metadata, not a secure proof
of content identity. If the same measurement is reordered into another archive
or copied into a new row, reconcile its event/source group and validate the
merged data again. The adapter does not automatically detect external copies
with identical numerical values.

Default split mapping: train -> null; dev/val -> val; test/confirm -> test.
Existing read/route/cal/val/test assignments are preserved. Connected measurement
sources cannot cross the original train and dev/test partitions. Reports
explicitly record `paper_benchmark_reproduction=false`.

## General Long-Format CSV + Public QA + Separate Answers

Required CSV columns:

```csv
window_id,variable,source_id,index,value,dt,role
target,cpu,physical-run-001,100,0.31,1.0,target
target,cpu,physical-run-001,101,0.34,1.0,target
```

Each window_id corresponds to one variable, source_id, dt, and role. index values
are consecutive native integer indices and may start at a nonzero origin; CSV
rows may appear in a different order. dt must be positive and constant, and
value must be finite. Duplicate indices, missing points, and inconsistent
metadata raise errors; interpolation is not performed automatically. role must
be target/reference/related. All CSV windows are loaded into memory, so this
interface is intended for long tables that fit in available RAM.

Example public QA JSONL:

```json
{"sample_id":"q1","event_id":"event1","source_group":"event1","split":"train","capability":"P","question":"Has the target CPU increased?","options":["No","Yes"],"window_ids":["target"],"context":{"unit":"ratio"},"initial_ranges":{"target":[[0,16]]}}
```

initial_ranges uses window-local indices, independently of the CSV's native
index origin. If omitted, the entire window is initially visible. An explicit
empty list means the window is accessible but has not yet been observed. Each
question references only its own window_ids; other CSV windows do not enter its
observation catalog. source_id must identify a real measurement source.
Overlapping measurements, derivations, and shared references must not receive
new identifiers that falsely create independent sources.

Example separate gold JSONL:

```json
{"sample_id":"q1","answer_index":1}
```

Open-ended answers may provide only an `answer` string. If both answer and
answer_index are supplied, they must agree. gold_path may be None for unlabeled
inference. Facts in gold are not migrated automatically.

```python
from evicompass.importers import convert_long_csv

report = convert_long_csv(
    csv_path="data/windows.csv",
    qa_path="data/public_qa.jsonl",
    gold_path="data/gold.jsonl",
    output_path="runs/imported/qa.jsonl",
)
```

Claims are omitted by default. If the public QA already contains manually
prepared templates compatible with the final paper, place them in
`public_claims` and explicitly set `include_public_claims=True`. Every claim must
pass validation against the public catalog. The adapter does not consult gold
to modify these claims. `context` is explicitly designated as public by the
caller and must not contain hidden annotations.

## Subsequent Partitioning and Validation

Subdivide legacy train data only into read/route/cal; do not move existing
val/test assignments. These proportions can be specified explicitly in Python:

```python
from evicompass.data import read_jsonl, split_dataset, validate_dataset, write_jsonl

samples = read_jsonl("runs/imported/train.jsonl")
samples = split_dataset(samples, ratios={"read": 0.6, "route": 0.3, "cal": 0.1}, seed=17)
validate_dataset(samples)
write_jsonl("runs/imported/train_split.jsonl", samples)
```

After merging imported train/dev/test files, run `validate_dataset` on the
combined data to detect shared measurement sources across files. Successful
conversion of individual batches does not establish that the batches are
disjoint. Conversion reports contain sample counts, connected source-group
counts, split/capability distributions, actual output size, numerical-value
counts, and limitations. Limited imports explicitly report unused gold records.

Arbitrary original TSRBench/TSQA/DBPA release formats, missing-value completion,
irregular-time resampling, OCR of time-series images, and automatic final-paper
fact annotation are not directly supported. First convert such datasets to the
CSV/QA format above according to their public documentation, or implement a
separate adapter that can be reviewed. The repository's legacy named_baseline
data consists of controlled synthetic tasks and must not be renamed as real
DBPA data or reproduced final-paper results.
