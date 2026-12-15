# EviCompass Complete Reference Implementation

This standalone Python project includes data interfaces, claim validation, numerical transforms, evidence coordination, budget-constrained tools, Qwen models, three-stage training, inference, evaluation, and tests.

## Quick Start

Open a terminal in this directory. Python 3.10 or later is required; the minimal demo depends only on NumPy.

```powershell
python -m pip install -r requirements.txt
python -m evicompass demo --output runs/demo
python -m evicompass validate --data runs/demo/synthetic_fixture.jsonl
python -m unittest discover -s tests -v
```

`demo` produces synthetic samples, individual predictions with complete execution traces, computed metrics, and the effective configuration. It uses the explicitly labeled `NumpyBackend` test fixture to verify data flow, transforms, budgets, and feedback. Its results do not represent the performance of the paper's model.

After installing the neural model dependencies, run a lightweight integration test with actual backpropagation:

```powershell
python -m pip install -r requirements-train.txt
python -m evicompass doctor
python -m evicompass smoke --output runs/tiny_smoke --device cpu
```

`smoke` creates a randomly initialized small Qwen model and executes evidence training, temperature calibration, policy distillation, checkpoint saving, and inference. It only validates the training code; its model size and update counts do not match the paper's experiments. You can also install the project with `pip install -e ".[train]"` and use the `evicompass` command.

## Training and Inference with a Pretrained Qwen Model

The default base model is `Qwen/Qwen2.5-1.5B-Instruct`. Models are loaded locally by default; explicitly add `--allow-download` to permit downloading. The model directory must contain the configuration, weights, and tokenizer.

```powershell
python -m evicompass validate --data data/dataset.jsonl
python -m evicompass train --data data/dataset.jsonl --model-path "D:/models/Qwen2.5-1.5B-Instruct" --config configs/paper.json --output runs/seed17
python -m evicompass predict --data data/dataset.jsonl --checkpoint runs/seed17/checkpoint.pt --output runs/seed17/test_predictions.jsonl
python -m evicompass evaluate --data data/dataset.jsonl --predictions runs/seed17/test_predictions.jsonl --output runs/seed17/test_metrics.json
```

By default, `predict` uses the model and runtime configuration saved in the checkpoint. Add `--model-path` if the base model has been moved. An explicit configuration that differs from the checkpoint's wavelet, readout, candidate menu, or budget settings raises an error. For a new controlled experiment, explicitly use `--allow-config-override` and retain that run's configuration. Neural inference without a checkpoint requires `--allow-untrained` so that a random adapter is not mistaken for a trained system.

`configs/dbpa.json` sets the batch size to 8 and enables `record_initial_answer`, which generates an additional set of initial facts for evaluating DBPA P. This call is included in the measured model cost. The default batch size for other configurations is 4. The second seed's configuration is in `configs/paper_seed29.json`. Training the two seeds separately does not automatically reproduce the paper's fixed-seed ensemble; rules for combining open-ended text and final facts must be specified in advance.

The current workspace already contains a usable base model at `synthetic_reasoning/models/Qwen2.5-1.5B-Instruct` under the workspace project root. It does not need to be copied into this directory. This path is a local convenience, not a hard-coded dependency. `scripts/check_qwen.py` can run actual interface and backpropagation checks against any local model directory.

## Data and Supervision

The common input format is UTF-8 JSONL, with one question per line. Public fields contain the question, context, observation catalog, accessible windows, and optional public claims. Answers and fact annotations belong only in `labels`. The tool executor privately stores complete raw windows; values that have not been accessed are not passed to the LLM. Data with missing values or irregular sampling must first be converted into regularly sampled windows with recorded provenance. This implementation does not silently fill missing values or treat them as zero.

See [Data Format](docs/DATA_FORMAT.md), [Training and Evaluation](docs/TRAINING.md), and [Importing Legacy Data](docs/IMPORTING.md). Generate an inspectable example of the complete format:

```powershell
python -m evicompass make-demo --output data/example.jsonl
python -m evicompass split --data data/unsplit.jsonl --output data/split.jsonl
```

If validation and test sets are already fixed, use `split --training-only` to subdivide only the original training pool. The splitter forms connected groups using events, source groups, shared measurements, and reference windows, and raises an error if sources are shared across partitions. Existing split assignments are never silently changed.

Use the following commands to migrate legacy project data or long-format CSV files. The importers produce separate conversion reports and do not automatically construct claims or fact labels from answers:

```powershell
python -m evicompass import-legacy --public data/train_public.jsonl --gold data/train_gold.jsonl --waveforms data/waveforms.npz --output data/imported_train.jsonl
python -m evicompass split --data data/imported_train.jsonl --training-only --output data/train_subsplits.jsonl
python -m evicompass import-csv --csv data/observations.csv --qa data/public_qa.jsonl --gold data/answers.jsonl --output data/imported_csv.jsonl
```

Complete three-stage training requires nonempty `read`, `route`, and `cal` partitions, and the calibration partition must contain valid fact labels. Missing fact labels are not treated as negative examples. Data with answer labels alone can support evidence-model answer training and policy-gain supervision, but cannot supply the missing supervision needed to fit a fact temperature. Provide a suitable independent calibration set, or explicitly run an experiment without fact calibration through the Python interface.

Recalibrating the temperature changes the state distribution expected by the existing policy, so the policy must be distilled again:

```powershell
python -m evicompass calibrate --data data/dataset.jsonl --checkpoint runs/seed17/checkpoint.pt --output runs/recalibrated
python -m evicompass train-policy --data data/dataset.jsonl --checkpoint runs/recalibrated/checkpoint.pt --output runs/retrained_policy
```

