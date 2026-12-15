# Data Format and Leakage Prevention

This project uses UTF-8 JSONL, with one question-answer sample per line. The
`synthetic_fixture` produced by `make_demo_dataset()` is for execution and testing
only; it is not DBPA, TSRBench, TSQA, or OpsDetailQA. Real datasets and the paper's
original unified-model weights must be supplied separately. This project does not
fabricate data from the paper's result tables.

## Sample Fields

Required fields are `sample_id`, `event_id`, `source_group`, `dataset`,
`capability`, `question`, and `observations`. Identifiers must be nonempty strings,
and `capability` must be U/P/R/D. `split` is one of `read`, `route`, `cal`, `val`,
and `test`.

`context` contains public metric semantics, units, operating conditions, and
constraints. `options` is a list of at least two public answer-option strings;
omit it for open-ended questions. `evaluation_type` can be `closed` or `open`.
TSQA must explicitly distinguish these two evaluation subsets.

A structural example reduced to 16 points:

```json
{
  "sample_id": "event-001-U",
  "event_id": "event-001",
  "source_group": "measurement-family-001",
  "split": "read",
  "dataset": "my_dataset",
  "capability": "U",
  "question": "Does the mean of metric in the target window exceed 0.5?",
  "context": {"unit": "ratio"},
  "options": ["Does not exceed 0.5", "Exceeds 0.5"],
  "evaluation_type": "closed",
  "observations": [{
    "id": "target",
    "variable": "metric",
    "source_id": "physical-measurement-001",
    "version": 1,
    "start": 0,
    "dt": 1.0,
    "role": "target",
    "accessible": true,
    "initial_ranges": [[0, 16]],
    "values": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8,
               0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
  }],
  "claims": [{
    "id": "level",
    "predicate_id": "state",
    "variables": ["metric"],
    "temporal_roles": {"target": [{"window_id": "target", "start": 0, "end": 16}]},
    "conditions": {"threshold": 0.5, "statistic": "mean"},
    "condition_sources": {"threshold": "question", "statistic": "public_config"},
    "hypothesis_ids": ["below_threshold", "above_threshold"],
    "required_operands": ["target"]
  }],
  "labels": {
    "answer": "Exceeds 0.5",
    "answer_index": 1,
    "facts": [{
      "claim_id": "level",
      "hypothesis_id": "above_threshold",
      "hypothesis_ids": ["below_threshold", "above_threshold"],
      "necessary": true,
      "applicable_scales": ["A3"],
      "annotation_source": "independently_verified_numeric_mean"
    }]
  }
}
```

## Observations, Intervals, and Sources

Each observation is a regularly sampled one-dimensional channel. Represent
multivariate data as multiple observations. `id` must be unique within a sample;
`variable` identifies the variable's semantics. `source_id` identifies the actual
physical measurement and must not simply be a metric or host name. Aliases,
copies, and repeated analyses of the same measurement must retain its source
identifier. Optional `physical_source_id` and `parent_source_ids` connect known
aliases and parent sources during partitioning.

`values` contains the complete accessible window and is held only in the
executor's private store. `initial_ranges` declares the intervals observed
initially; an empty list means no access has occurred. These are zero-based,
window-local, half-open intervals `[start,end)`. `observation.start` is the
window's absolute integer origin within the same physical measurement; raw
support identifiers incorporate this origin. Claim and tool
`window_id/start/end` fields use half-open indices within the corresponding
window. Measurements shared across intervals must use consistent origins,
sampling intervals, variables, and source identifiers.

`dt` must be positive. If `timestamps` is present, consecutive differences must
match `dt`. Missing values, nonfinite numbers, and irregular sampling raise
errors; the program does not silently interpolate. If completion is necessary,
first apply the rules permitted by the task and retain completion provenance and
new-observation costs. Interpolated values must not be represented as independent
measurements.

`role` is target/reference/related. Comparative tasks require compatible target
and reference observations. Rotational comparisons additionally require matching
sampling intervals, local lengths, boundary rules, subbands, orders, and Q.

## Public Claims and Offline Labels

`claims` may be omitted. In that case, the frozen base model parses the question,
public context, and catalog once, with at most one repair attempt. Explicit
`claims` must come from the question and public task definitions, never from event
ground truth, annotated anomaly support intervals, or answer labels. If the
question specifies no location, use the entire public window as the search scope.
`condition_sources` must truthfully identify question/context/public_config
sources.

`labels` is used only for offline supervision and evaluation. `public_sample()`
removes it and other nonpublic fields before constructing the executor. Fact
labels contain the claim ID, ordered hypotheses, correct hypothesis, necessity,
applicable scales, and annotation provenance. A missing `hypothesis_id` means the
fact is unannotated and its loss is masked; it is not a negative example.

If runtime parsing may omit a claim, its fact label must itself contain
`hypothesis_ids` so the teacher can keep the necessary-fact set fixed and compute
`1/K`. Otherwise, scoring is rejected to prevent artificial gains from dropping
difficult claims. `support_intervals` may be stored as annotations within
`labels.facts`; they must never generate test-time tool candidates. The format is
`[{"window_id":"target","start":8,"end":16}]`, again using window-local,
half-open indices. Training and calibration use these annotations only to check
whether all raw support required by a label is visible. If that interval has not
been read, the corresponding branch supervision is masked; the interval is not
passed to the model. Stage-one final-fact supervision uses the same visibility
check. The offline tool teacher always keeps its necessary-fact set fixed and
uses uniform probabilities when evidence is missing. Labels indicating
correlation or temporal precedence must not automatically become causal labels.

## Data Partitions

`source_groups()` connects samples that share an `event_id`, `source_group`,
physical measurement, or parent measurement into connected components. Each
component is assigned to one partition as a whole. Different windows from the
same source are conservatively grouped together, which can be stricter than
checking temporal overlap alone. Source identifiers must be complete; the
software cannot discover identical measurements deliberately assigned different
IDs.

`split_dataset()` preserves all existing split assignments, including fixed test
sets, and rejects source conflicts between assigned partitions. The default
target proportions follow the paper's OpsDetailQA source-group ratio of
64:32:9:10:18. This is only a default partitioning policy; it does not guarantee
that a new dataset will have the paper's sample counts. If an existing
training/validation/test protocol applies, subdivide only the available training
data into read/route/cal and leave validation and test unchanged.

`fit_rms_scales()` uses only the read partition to fit fixed per-variable RMS
scales, without subtracting the mean. When repeated questions reference the same
source/channel/native coordinate, that scalar is counted only once. Other
partitions do not contribute to scale fitting.

## Predictions and Evaluation

Prediction JSONL records are matched by `sample_id` and contain `answer`, optional
`answer_index`, final-answer `probabilities`, a `facts` dictionary, and `budget`.
`facts` contains facts actually expressed in the final answer; `auxiliary_facts`
contains fused auxiliary judgments. They are reported separately and cannot
substitute for each other. Missing predictions count as errors. Missing final
facts count as errors in fact metrics and J_E; unannotated facts are excluded from
the denominator.

Accuracy, fact accuracy, F1, and joint correctness are percentages. ROUGE-L,
Brier, NLL, and ECE retain their raw values. Normalized Brier is the sum of squared
errors per sample divided by 2; ECE uses 10 equal-width confidence bins.
Efficiency statistics combine acquisition costs in `budget` with model-call and
token costs in `usage`. If any evaluated sample lacks the corresponding trace,
that mean cost is null, and `usage_coverage` reports how many records are
available. Failed samples are not discarded to present a successful-subset mean
as the mean of all runs. By default, ROUGE-L tokenizes Unicode words and
individual Chinese characters, without stemming. The paper does not include a
unified original scorer; when integrating a public benchmark, use its official
scoring rules and document any differences.

TSQA accuracy covers only the closed subset, while ROUGE-L covers only the open
subset. DBPA U accuracy is computed over final fact slots. P requires predictions
to provide `initial_facts` or `initial_perception_facts`; missing initial
predictions count as errors and cannot be replaced by final outputs. DBPA Joint3
uses E/P_rep/L by default, and Joint4 additionally includes S. Labels may
explicitly set `joint3_claim_ids`/`joint4_claim_ids`. OpsDetailQA J_E includes only
R/D samples with complete necessary-fact annotations.

`cluster_bootstrap()` resamples each source cluster together with all paired
methods, using 10,000 repetitions by default. Default simultaneous intervals use
the 95th percentile of the maximum centered deviation within a family of
contrasts. This is an explicit implementation choice, not a guarantee of
reproducing historical table intervals whose code was not supplied.
