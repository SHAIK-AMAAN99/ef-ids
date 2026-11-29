# EF-IDS

Explainable Federated Intrusion Detection System for IoT Networks, a B.E.
final-year project using N-BaIoT (Meidan et al., 2018).

The archived experiment trained a centralized baseline for 60 epochs and a
five-client Flower model for 20 rounds. Validation macro F1 selected centralized
epoch 48 and federated round 18. The dashboard serves the frozen round-18 model.
The score tables and execution evidence are in [RESULTS.md](RESULTS.md) and
[VERIFICATION.md](VERIFICATION.md).

## Setup and configuration

Use Python **3.11.9** and PowerShell from the repository root:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh environment: `py -3.11 -m venv .venv` with Python 3.11.9 installed.
Package metadata pins direct dependencies; `requirements.txt` locks the full
installed environment. Verified versions: PyTorch 2.5.1, Flower 1.13.1,
SHAP 0.46.0, scikit-learn 1.5.2 and Flask 3.1.0. Imports have smoke tests.

`efids.config.load_config("configs/experiment.yaml")` loads frozen typed
dataclasses. `config.to_dict()` returns a reloadable snapshot with absolute
paths. Unknown, duplicate or missing keys, incorrect types, non-finite values,
invalid ranges and inconsistent dimensions raise `ConfigError`. Numeric
strings/booleans are not accepted as numeric settings. Split ratios must sum
to one within `1e-9`. Relative paths inside YAML resolve against the repository
root; the config-file argument resolves against the working directory.
Loading reads no CSVs and creates no directories. Output paths in the raw
dataset are rejected. The default experiment is **`nbaiot_dedup_raw32`**.

## Dataset

Raw data remains at **`D:\nbaiot`**, read only. Never copy, extract, move, delete
or overwrite anything there. Nine device folders each contain
`benign_traffic.csv` and five CSVs in `gafgyt_attacks/`. Seven also contain five
CSVs in `mirai_attacks/`; Ennio_Doorbell and Samsung_SNH_1011_N_Webcam have no
Mirai folder. Ignore root `demonstrate_structure.csv`. Expected: 9 benign,
45 Gafgyt and 35 Mirai CSVs, with 115 numeric features. Folder names distinguish
Gafgyt/Mirai `scan.csv` and `udp.csv`. Subsampling is disabled.
Root `data/` and `runs/` are Git-ignored; source `efids/data/` is tracked.

## Preprocessing (IM1)

```powershell
.\.venv\Scripts\python.exe -m efids.preprocess --config configs/experiment.yaml
```

Validate the full layout, 115 features and matching column order before writing.
Read chunks bounded by 8,192 rows and `data.chunk_size`. Reject non-numeric,
missing, infinite and float32-overflow rows in that mutually exclusive priority
order. Infinity becomes missing; there is no imputation. Memory and free disk
are checked; no sampling is performed.

### Deduplication, splitting and scaling

Define duplicates by exact numeric **raw features cast to float32 before
scaling, across all devices**; signed zeros compare equal. Keep the first
accepted source row per **(vector, label)** in the `DEVICES` order in
`efids/data/preprocess.py`, then benign and alphabetically ordered attack
families/files. Externally sorted BLAKE2b fingerprints bound memory. Every
repeated fingerprint is checked against full feature bytes; true collisions
spill to SQLite. Hashes alone never decide equality. Temporary files are under
the new preprocessing run's `_scratch/`, removed on success.

The two vectors bearing both Gafgyt TCP and UDP labels retain one row per label.
**Both representatives of each vector go into the same split**. Identical
inputs with conflicting labels remain ambiguous for any deterministic classifier.
The model, cross-entropy loss, class weights and training settings are unchanged.

Freeze the split **after cleaning/deduplication and before fitting the scaler**.
PCG64 seed 42 supplies largest-remainder stratified class quotas: train is
`floor(N * 0.8)`, validation is `floor(N * 0.1)`, test receives the remainder.
Every class must occur in every split. Conflicting groups receive a seeded
preferred split with probabilities 0.8/0.1/0.1. A constrained binary assignment
using SciPy/HiGHS fits whole groups into exact class quotas; per-class seeded
singleton shuffles fill the remaining quotas. Impossible atomic assignments
raise `GlobalSplitError` instead of dividing groups.

The old scaler was fit with duplicates present. Fit a fresh `StandardScaler`
using `partial_fit` on **only the new deduplicated training rows**. Compaction,
fitting and scaling use bounded sequential reads with float32 storage.
Independently audit both **raw and scaled float32 inputs**, ignoring labels,
for train/validation, train/test and validation/test. Scaling may round distinct
raw vectors to identical inputs. **Raw cross-split overlap still raises
`GlobalSplitError`**. Scaled overlap is recorded as `ScaledCrossSplitOverlap`
in the manifest and log. This check preserves the deduplicated rows and their
frozen split assignments. This is the user-approved departure from the
earlier requirement of fully disjoint model inputs.

Fixed label order:

| ID | Class |
|---:|---|
| 0 | Benign |
| 1 | Gafgyt: Combo |
| 2 | Gafgyt: Junk |
| 3 | Gafgyt: Scan |
| 4 | Gafgyt: TCP |
| 5 | Gafgyt: UDP |
| 6 | Mirai: ACK |
| 7 | Mirai: Scan |
| 8 | Mirai: SYN |
| 9 | Mirai: UDP |
| 10 | Mirai: UDPplain |

`data/processed/nbaiot_dedup_raw32/` holds `X_raw.npy`, `X_scaled.npy`, `y.npy`,
frozen indices/membership, source file IDs, one-based logical source row
numbers, retained original accepted-row indices, scaler, fixed-order label
encoder and label map. The manifest records source/artifact SHA-256 hashes,
per-file input/rejected/retained/removed counts, per-class/split counts,
conflicting groups, equality audits, scaled-overlap warnings, runtime and
process peak memory. Four additional derived index arrays record test rows
matching training, matching validation, matching either, and matching neither.
`cleaning_accepted_rows` counts valid source rows; `accepted_rows` counts retained
rows after deduplication. Removed duplicates are not rejected invalid records.

`runs/nbaiot_dedup_raw32_preprocess/` holds the resolved config, manifest, scaler,
label artifacts, overlap report, summary and log. Repeat commands verify hashes
and source size/modification metadata before reuse. Changed processing settings
or incomplete output fail instead of overwriting.

After moving the checkout, use `configs/experiment.yaml`. Preprocessing and
partitioning locate artifacts under its current processed-data and run directories.
Saved manifests and config snapshots record the paths at the time of the run.
Preprocessing still checks the raw-data location and processing settings when
it reuses a cache.

Old `nbaiot_default` data, splits, scaler, partitions and diagnostics remain
intact. The new experiment replaces the keep-all-rows policy while retaining
the current raw-deduplicated split. `efids.data.unseen` remains available for
historical training-only comparisons; the current evaluation protocol also
excludes validation matches. Exact equality does not establish independent
flows, devices or times.

As a departure from the report, `nbaiot_dedup_raw32` deduplicates before the
split. From **7,062,606** accepted rows it removed **4,784,428** duplicates,
leaving **2,278,178** labeled rows. These represent **2,278,176 distinct raw
float32 vectors** because two vectors each have both TCP and UDP labels.
The earlier audit counted **2,277,013** distinct *scaled* inputs using the
scaler fitted on the original training split.

The first deduplicated run found zero raw vectors shared across splits and
**341 scaled float32 vectors (1,431 rows)** shared across splits. It exited
non-zero under the earlier policy. The finalized run records the scaled
collisions as a warning and preserves the frozen rows and splits.

### Full and filtered test evaluation

Use exact numeric equality of scaled float32 vectors, ignoring labels and
treating signed zeros as equal. Matching training and matching validation are
**inclusive, separate sets**; a test row may belong to both. All copies of a
matching test vector are recorded. Test-only duplicates are retained.

| Prepared index file | Meaning |
|---|---|
| `test_matches_training_indices.npy` | Test inputs appearing in global training |
| `test_matches_validation_indices.npy` | Test inputs appearing in validation |
| `test_matches_training_or_validation_indices.npy` | Union of those matches |
| `test_excluding_training_or_validation_indices.npy` | Full test minus that union |

These are row offsets into the prepared arrays, ordered as in the frozen
`test_indices.npy`. They never modify the full test set. `test_input_overlap`
in the dataset manifest records counts, per-class supports, intersection size
and index-file names. Evaluate the centralized model, the federated global
model and each client model on the same two test sets. The full
`test_indices.npy` has **227,819 rows**. The filtered
`test_excluding_training_or_validation_indices.npy` has **227,587 rows**
after excluding 232 benign rows that match training or validation.

For each model and each test set, report **accuracy, macro F1** (the unweighted
mean of the 11 class F1 scores), and **precision, recall, F1 and support for
every class**. Both test sets contain only 10 Gafgyt TCP and 11 Gafgyt UDP
rows, so individual predictions can noticeably change their scores.

### Finalizing the saved interrupted experiment

The explicit recovery command verifies the original config, all frozen-array
hashes, source hashes, row provenance, split coverage and training-only scaler.
It checks that the saved scaler reproduces every stored scaled input, reruns
the equality audit, and adds metadata and derived indices. It never reloads
CSVs for preprocessing, resplits, rescales stored data or falls back to a full
rerun if verification fails:

```powershell
python -m efids.preprocess --config configs/experiment.yaml --finalize-saved --verification-report runs/nbaiot_dedup_raw32_verification/diagnostic_report.json --saved-scaler runs/nbaiot_dedup_raw32_verification/reconstructed_scaler.pkl
python -m efids.data.partition --config configs/experiment.yaml --from-diagnostic runs/nbaiot_dedup_raw32_partition_diagnostic
```

The second command verifies and copies the saved diagnostic client indices
into the normal partition run without resampling. Diagnostic files and old
run outputs remain intact. Subsequent ordinary preprocessing/partition commands
verify and reuse the finalized outputs. Finalization logs distinguish its
measured runtime/memory from the original interrupted attempt.

### Cross-device repetition and scarce classes

The accepted local provenance audit checked 16 RARs against 80 extracted attack
CSVs: zero size/CRC32 mismatches and no missing CRC32 values. Nine benign CSVs
were not covered. Independent parsing of 2,838,272 Gafgyt rows found no cached
feature, label or source-provenance mismatches. Repetition exists in the source
files; these checks do not validate the authors' PCAP feature extraction.

Measured raw float32 vectors before scaling:

| Gafgyt class | Unique | Shared by ≥2 devices | Shared by all 9 |
|---|---:|---:|---:|
| Combo | 62,213 | 60,684 | 51,786 |
| Junk | 31,293 | 30,816 | 26,700 |
| Scan | 31,087 | 29,862 | 25,473 |
| TCP | 102 | 102 | 92 |
| UDP | 114 | 113 | 105 |

Full device-pair/class overlap and checksums remain in
`runs/nbaiot_gafgyt_provenance_check/`. Raw/scaled within-class counts agreed
there. TCP and UDP have **too few unique records for reliable scores**: small
validation/test supports mean individual predictions can move F1 substantially.
The two conflicting vectors add ambiguity. The results tables include support
for each class. Deduplication changes the original row-weighted distribution.

## Client partitioning (IM2 data side)

```powershell
.\.venv\Scripts\python.exe -m efids.data.partition --config configs/experiment.yaml
```

Read only the frozen training indices for assignment. Per class, PCG64 seed 42
shuffles indices and draws five client proportions from Dirichlet alpha 0.5.
Floored cumulative cuts assign indices; the final client receives the remainder.
Client order is shuffled. No balancing changes the draws. Retry the whole
assignment if any client has fewer than 100 rows or two classes, advancing the
same RNG, up to 1,000 retries after the initial attempt. Known impossibilities
fail before sampling. Manifests record both attempts and retries.

`runs/nbaiot_dedup_raw32_partition/` holds client indices/counts, retries,
runtime/memory, checksums, resolved config and dataset manifest. Checks prove
client disjointness, full training coverage, no held-out indices and unchanged
prepared-data checksums. Prepared data is read only during partitioning.

## Centralized baseline (step 5)

Run the one-epoch benchmark with the repository virtual environment:

```powershell
.\.venv\Scripts\python.exe -m efids.train_centralized --config configs/experiment.yaml --benchmark
```

The trainer verifies the deduplicated prepared artifacts, the partition's
dataset-manifest hash, each client checksum, and exact coverage of frozen
training. It reads `X_scaled.npy` with the saved scaler already applied.
The MLP produces logits for unweighted cross-entropy and Adam. Training uses
every client row exactly once per epoch. To bound RAM and disk seeks, it sorts
the union by row offset, shuffles blocks of one minibatch, then shuffles rows
within pools of up to 16,384 examples at the default batch size. Seed 42
controls initialization, dropout and the epoch ordering. Validation visits
every validation row once with dropout disabled.

Each invocation creates a separate directory under `runs/`. The benchmark
runs one epoch. The ordinary command runs the configured 60 epochs. Each
directory contains the resolved config, prepared and partition manifests,
copies of the fitted scaler and label artifacts, and these training outputs:

| File | Contents |
|---|---|
| `history.json` | Example-weighted mean training loss, training batch count, validation metrics and timings per epoch |
| `best_model.pt`, `metrics.json` | Checkpoint with the highest validation macro F1, its per-class scores and support, accuracy, and confusion matrix. Ties retain the earliest epoch. |
| `final_model.pt` | Checkpoint from the last epoch |
| `summary.json` | Run mode, epoch counts, split sizes, input manifest hashes, elapsed time and peak process working set. Benchmark summaries also include runtime estimates. |

The centralized estimate projects the measured training and validation time
across the configured epochs. The federated estimate assumes sequential clients
on the same device, three local epochs for every client in each of 20 rounds,
and one global validation pass per round. It accounts for each client's final
short batch. Startup, checkpoint I/O, aggregation, communication and any extra
client evaluation add time. The full and filtered test sets are reserved for
the final evaluation described above.

## Federated training (step 6)

Run the one-round benchmark from the repository root.

```powershell
.\.venv\Scripts\python.exe -m efids.run_federated --config configs/experiment.yaml --benchmark
```

The ordinary command uses the configured 20 rounds. Both modes read the
same verified partition, scaled features, fitted scaler and seed as the
centralized baseline. Each round starts all five clients from the same global
model. Each client starts a fresh Adam optimizer and trains three epochs on
every one of its assigned rows. Seed 42 initializes the global MLP and
determines the client/round streams for shuffling and dropout.

On this Windows machine, Flower 1.13.1's Ray simulation engine requires
the optional Ray 2.10.0 dependency. The approved **sequential in-process
simulation** keeps one client model and optimizer active at a time on a
7.78 GiB machine. It uses no Ray engine, network sockets or networked
deployment. Flower's `Server` dispatches to `NumPyClient` adapters with one
worker. A separate transport module round-trips fit and evaluation messages
through Flower's protobuf serialization. Timings cover local serialization
and exclude network latency and Ray scheduling.

The server checks the base model version, client example counts, tensor
counts, shapes, dtypes and finite values before invoking Flower's FedAvg.
A failed or invalid fit aborts the round. FedAvg weights each update by
the client's partition size. The clients then score the aggregated model on
disjoint slices of the frozen validation indices. Together they visit every
validation row once. The server sums the confusion matrices before computing
the 11-class macro F1 and per-class scores. Both test sets stay reserved.

Each new run creates a fresh directory under `runs/` with the resolved
config, dataset and partition manifests, fitted scaler and label artifacts.
`history.json` records client examples, local epochs, batch counts, losses,
timings and global validation results after each completed round.
`best_model.pt` and `metrics.json` retain the highest validation macro F1,
with the earliest round winning ties. The metrics file lists the local
client checkpoints from that round. `final_model.pt` contains the last
completed global round.

`summary.json` records runtime and the maximum sampled sum of resident bytes
across the training process tree, including the Windows virtual-environment
launcher. The nominal sampling interval is 50 ms. The benchmark estimate
counts setup once and projects the timed Flower round, including validation
and checkpoint writes, over the configured round count.

### Starting and resuming from PowerShell

Run the following in an ordinary Windows PowerShell window to launch the full
configured run as an independent background process. The virtual environment
is selected explicitly. Both output streams append to the same log, including
on resume. The PowerShell window and Codex can close after launch.

```powershell
Start-Process -FilePath $env:ComSpec -WorkingDirectory 'D:\ef-ids' -WindowStyle Hidden -PassThru -ArgumentList '/d /c .venv\Scripts\python.exe -u -m efids.run_federated --config configs\experiment.yaml --run-dir runs\nbaiot_dedup_raw32_federated_full >> runs\nbaiot_dedup_raw32_federated_full.log 2>&1'
```

After an interruption, use the same directory and log.

```powershell
Start-Process -FilePath $env:ComSpec -WorkingDirectory 'D:\ef-ids' -WindowStyle Hidden -PassThru -ArgumentList '/d /c .venv\Scripts\python.exe -u -m efids.run_federated --config configs\experiment.yaml --resume runs\nbaiot_dedup_raw32_federated_full >> runs\nbaiot_dedup_raw32_federated_full.log 2>&1'
```

Read progress with `Get-Content 'D:\ef-ids\runs\nbaiot_dedup_raw32_federated_full.log' -Tail 30 -Wait`.
The new-run command requires a fresh output directory. An operating-system
lock permits one trainer at a time and releases automatically when it exits.

The trainer atomically replaces `resume.pt` before the first fit and after
every validated round. It contains the latest global model and round, the
best global and associated local models, full history, and Python and PyTorch
random states. Client shuffling and dropout derive their seeds from the
experiment seed, absolute round and client ID. Each fit creates its own Adam
optimizer. Resume repeats any unfinished round in full and reconstructs the
public checkpoints and logs if an export was interrupted.

Resume verifies the full resolved config, current prepared artifacts and client
partition, the Git revision and a SHA-256 fingerprint of the working package's
Python source (including uncommitted files), plus the Python, Flower, PyTorch
and NumPy versions. An older benchmark without
`resume.pt` remains readable as a benchmark. A resumable benchmark retains its
one-round target. The summary identifies the round where the last invocation
started. Its wall time and process-tree peak cover that invocation, while
`sum_logged_round_seconds` covers all validated rounds in the history.

## Frozen evaluation and comparison (step 7)

Step 7 scored seven checkpoints on the full test and used the same predictions
for the filtered test. The two attempts, JSON metrics, comparison tables and
plots live under `runs/nbaiot_dedup_raw32_step7_evaluation/`. Each local model
came from round 18, before aggregation, and used the same global test cohorts.
[Evaluation commands, files and rerun protocol](docs/step7-evaluation.md)

## SHAP explanations and inference bundle (step 8)

Build from the validation-selected global checkpoint at federated round 18.
The builder checks its bytes against `configs/evaluation_manifest.json`,
verifies the matching run config and manifests, and copies the trained weights,
fitted scaler and label artifacts. It checks the prepared array hashes in
chunks and gathers only the sampled training features.

```powershell
.\.venv\Scripts\python.exe -m efids.build_bundle --run-dir runs\nbaiot_dedup_raw32_federated_full
```

The bundle lives in `runs/nbaiot_dedup_raw32_federated/bundle`, as configured
by `web.bundle_dir`. A build requires a fresh destination. To reproduce it
alongside the existing bundle, append `--output-dir runs/step8_reproduction/bundle`.
The builder publishes the directory after checking every file and reloading a
raw training prediction. The manifest lists a SHA-256 for each payload, and
`manifest.sha256` contains the digest of the manifest. To verify a transferred
bundle, compare that digest with the one printed by the original build.
Trial timings can vary between builds and are included in those checksums.

### Input and output

Load the bundle once and supply a single raw N-BaIoT record. A sequence uses
the 115-feature order in `bundle.features`. A mapping uses the exact feature
names in any order. Inference validates finite float32 values, applies the
bundled scaler once, and runs the model in evaluation mode. The EF-IDS package
and its pinned dependencies can use a copied bundle with the training
directories offline.

```python
from efids.inference import load_bundle, predict_and_explain

bundle = load_bundle("runs/nbaiot_dedup_raw32_federated/bundle")
# raw_record is one ordered sequence or a mapping from feature name to value.
result = predict_and_explain(raw_record, bundle)
print(result["predicted_class"], result["status"], result["confidence"])
print(result["base_value"], result["logit"], result["top_features"])
```

Confidence is the predicted class's softmax probability. SHAP explains its
**pre-softmax logit**, holding the selected class fixed across reference rows.
The base value is that class's mean logit over the background. Positive
contributions raise the logit from that base and negative ones lower it.
`contributions` contains all 115 signed values in descending order of absolute
magnitude. `top_features` contains the first 10. Every prediction checks
`abs(base + sum(all contributions) - logit) <= 0.001 + 0.001 * abs(logit)`
and raises an error if reconstruction fails. Benign maps to `NORMAL` and
each attack class maps to `ATTACK`.

### Explainer comparison and importance

NumPy's seeded generator (42) sampled 200 distinct positions without
replacement from the 1,822,542 frozen training indices. The first 100 rows
form the background and the next 100 supply the importance plot. Every
sampled row has training membership, and transforming its raw values with
the packaged scaler exactly reproduced the saved scaled features.
All three SHAP 0.46.0 methods used the same background and the same first
three importance rows, predicted as Mirai Scan, Gafgyt Combo and Mirai SYN.

| Explainer | Bounded calculation per prediction | Probes within tolerance | Largest absolute logit error |
|---|---|---:|---:|
| DeepExplainer | DeepLIFT rules for the MLP, 100 reference rows | 3/3 | 0.00001495 |
| GradientExplainer | 200 sampled reference rows and interpolation points | 0/3 | 137.598 |
| KernelExplainer | Up to 256 sampled coalitions, 100 reference rows, unregularized fit | 3/3 | 1.14 × 10⁻¹³ |

The bundle uses **DeepExplainer**. Its Linear and ReLU rules reconstruct the
selected logit with a single backward pass over the reference pairs per
record. KernelExplainer also reconstructed it, using sampled coalitions and
a weighted regression whose solution enforces the sum. GradientExplainer's
sampling error exceeded the tolerance at the tested budget. DeepExplainer
passed on **100/100** importance rows, with a maximum absolute error of
**0.00004318** logit units.

`verification.json` records global row indices, settings for the trials,
per-probe results and the 100 reconstruction checks. `shap_importance.json`
ranks all 115 features by the mean of their absolute predicted-class
contributions. `shap_importance.png` shows the top 10. This sample reflects
the training class mix. It contains nine predicted classes, with zero Gafgyt
TCP or UDP predictions, so the chart cannot characterize those two classes.

## Local analyst dashboard (step 9)

Start the Flask app in PowerShell from `D:\ef-ids`, then open
`http://127.0.0.1:5000/`. Press Ctrl+C in that terminal to stop it.

```powershell
.\.venv\Scripts\python.exe -m flask --app efids.web:create_app --no-debug run --host 127.0.0.1 --port 5000
```

The app loads `web.bundle_dir` from the experiment config. The current path is
`runs/nbaiot_dedup_raw32_federated/bundle`. Startup checks its manifest
against `configs/inference_bundle.sha256`, verifies every payload, and matches
the run, selected round and global checkpoint to the frozen evaluation manifest.
The source run is `nbaiot_dedup_raw32_federated_full`, round 18.

**Overview** displays the selected models' validation results from their
checksummed training histories. **Full test** and **Filtered test** display
the corresponding saved Step 7 reports for all seven models. The filtered
cohort excludes test records with a scaled input also present in training or
validation. Each client row represents its local checkpoint from the selected
round evaluated on that same global cohort. The checkpoint selector updates
accuracy, macro F1, support and class-wise scores together.

**Record analysis** accepts a JSON object with one `features` field. Supply an
array in bundle order or an object keyed by the exact feature names. The page
lists the schema, can open a local JSON file, and provides a synthetic all-zero
example. A successful request displays the predicted class, NORMAL/ATTACK status,
softmax confidence and the ten highest-magnitude signed SHAP values. Expand
the reconstruction to inspect the base, target logit and absolute error.

With the server running, try the endpoints in a second PowerShell window.

```powershell
$base = 'http://127.0.0.1:5000'
Invoke-RestMethod "$base/api/health"
$metrics = Invoke-RestMethod "$base/api/metrics"
$metrics.cohorts.validation.federated_global | Select-Object accuracy, macro_f1, rows
$metrics.cohorts.full_test.federated_global | Select-Object accuracy, macro_f1, rows
$metrics.cohorts.filtered_test.federated_global | Select-Object accuracy, macro_f1, rows
$body = @{ features = (@(0) * 115) } | ConvertTo-Json -Compress
Invoke-RestMethod "$base/api/predict" -Method Post -ContentType application/json -Body $body
```

An invalid request such as `{"features":[1,2]}` returns HTTP 400 with validation
details. An unavailable bundle gives HTTP 503 on health and prediction. Saved
metrics can be read independently. Unexpected prediction errors give HTTP 500
with a generic JSON message and a server-side traceback. Prediction requests
are stateless, their responses disable caching, and input records are never
written by the app.

## Reproducing the results

From `D:\ef-ids`, the following command regenerates the Markdown in memory
from the saved JSON and compares it byte for byte with the published report.
To write a separate copy, use `--output <new-file.md>` without `--check`.

```powershell
.\.venv\Scripts\python.exe -m scripts.make_results --check
```

Step 10 did **not** rerun the real pipeline from raw CSVs through training.
It verified the saved experiment to preserve the frozen models, the original
test attempts and the inference bundle. The only fresh held-out predictions
were the two preselected loopback requests. The full pytest suite also ran a
small synthetic CSV-to-dashboard experiment in a temporary directory.
[Verification log, test output and HTTP responses](VERIFICATION.md)

### Experiment order and output locations

The archived experiment used seed 42 and `configs/experiment.yaml`.
The table gives the original stage order. The evaluator and bundle builder
use the frozen run identities. Their historical commands require fresh output
destinations and are outside the saved-report procedure above.

| Order | Entrypoint or procedure | Archived output |
| --- | --- | --- |
| 1 | `python -m efids.preprocess --config configs/experiment.yaml`; the interrupted historical attempt used the finalization procedure above | `data/processed/nbaiot_dedup_raw32/` and `runs/nbaiot_dedup_raw32_preprocess/` |
| 2 | `python -m efids.data.partition --config configs/experiment.yaml`; the archived run reused verified diagnostic client files | `runs/nbaiot_dedup_raw32_partition/` |
| 3 | `python -m efids.train_centralized --config configs/experiment.yaml` | `runs/nbaiot_dedup_raw32_centralized_baseline_8e5yv5ol/` |
| 4 | `python -m efids.run_federated --config configs/experiment.yaml --run-dir runs/nbaiot_dedup_raw32_federated_full` | `runs/nbaiot_dedup_raw32_federated_full/` |
| 5 | `python -m efids.evaluation_manifest --centralized <central-run> --federated <federated-run> --output <new-manifest>` | `configs/evaluation_manifest.json` |
| 6 | `python -m efids.evaluate --run-dir <run>` once for each frozen training run, then `python -m efids.plots --reports <central-report> <federated-report> --output-dir <new-comparison>`. Exact paths appear in the Step 7 section. | `runs/nbaiot_dedup_raw32_step7_evaluation/{centralized,federated,comparison}/` |
| 7 | `python -m efids.build_bundle --run-dir runs/nbaiot_dedup_raw32_federated_full` | `runs/nbaiot_dedup_raw32_federated/bundle/` and the published digest `configs/inference_bundle.sha256` |
| 8 | `flask --app efids.web:create_app run --host 127.0.0.1 --port 5000` | Dashboard at `http://127.0.0.1:5000/` |

### Departures and implementation choices

- Raw float32 deduplication before splitting reduced 7,062,606 accepted rows
  to 2,278,178 labeled records (2,278,176 distinct vectors). Two vectors carry
  conflicting labels. Each retained label pair stays together within one split.
  The earlier 2,277,013 count used scaled inputs under the original scaler.
  Cleaning rejects incomplete records without imputation. Training uses every
  retained training row with unweighted cross-entropy and no resampling.
- Scaling introduced exact cross-split matches for 341 vectors across 1,431
  rows. The historical preprocessing stop led to saved-array finalization,
  verified diagnostic client reuse and the two-cohort evaluation. Filtering
  removes 232 benign test rows. Per-class metrics, support and macro F1
  accompany accuracy for both cohorts.
- Five logical clients run sequentially in one process on the 7.78 GiB Windows
  host. Flower handles serialization and example-weighted FedAvg. Ray and
  network transport are absent. Pooled client validation confusion counts
  cover the global validation set each round. The server can resume at a
  completed round.
- The prompt left several settings open. The baseline uses 60 epochs, dropout
  0.2, CPU minibatches with bounded shuffling, and the earliest maximum
  validation macro F1. Clients require 100 rows and two classes, with up to
  1,000 retries, and start fresh Adam state each round. SHAP uses DeepExplainer
  on the predicted logit with disjoint 100-row training samples for background
  and importance. The dashboard displays the top ten signed contributions.
- Outputs are stage-specific. Training directories hold validation histories
  and checkpoints, Step 7 holds test metrics and plots, and the pinned bundle
  holds the explainer artifacts. Separate commits cover deduplication,
  finalization and relocation. Historic absolute output paths are preserved.
  Step 10 used a saved-run audit and synthetic integration test in place of a
  fresh full-scale pipeline run.

### Limitations

Federated Mirai ACK recall was 0.463966 on both historical test cohorts,
compared with 0.991469 for the centralized model. Most missed ACK examples
were labeled Mirai UDP. Gafgyt TCP and UDP have only 10 and 11 test records
respectively. The training-sample SHAP chart has no predicted TCP or UDP rows.
[Per-class counts and confusion matrices](RESULTS.md)

N-BaIoT dates from 2018. Its nine devices contributed repeated traffic, and
deduplication changes the class frequencies. Record-level splits across
devices provide no measure of generalization to an unseen device, flow or
time period. Simulated clients provide no measurement of network cost or
privacy guarantees. The local dashboard is an academic prototype without
production security guarantees.
