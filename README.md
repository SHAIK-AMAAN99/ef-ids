# EF-IDS

Explainable Federated Intrusion Detection System for IoT Networks, a B.E.
final-year project using N-BaIoT (Meidan et al., 2018).

Implemented: **steps 1–4, preprocessing and client partitioning**.
Training, evaluation, SHAP and the dashboard await approved later steps.
No training or prediction results have been generated.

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
in the manifest and log; it does not fail preprocessing. Every original row
and frozen split is retained. This is the user-approved departure from the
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

Old `nbaiot_default` data, splits, scaler, partitions and diagnostics remain
intact. The new experiment replaces the keep-all-rows policy while retaining
the current raw-deduplicated split. `efids.data.unseen` remains available for
historical training-only comparisons; the current evaluation protocol also
excludes validation matches. Exact equality does not establish independent
flows, devices or times.

The first real `nbaiot_dedup_raw32` run retained 2,278,178 rows and found zero
raw cross-split vectors, but **341 scaled float32 vectors (1,431 rows) still
span splits**. It exited non-zero under the earlier policy. The current decision
accepts those scaled collisions as a warning, without regrouping, removing or
moving any row. The original failed-attempt logs are retained as history.

### Full and filtered test evaluation (required in step 7)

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
and index-file names. **Step 7 must report metrics on the full test set and
again on `test_excluding_training_or_validation_indices.npy`**, using the same
two global subsets for centralized, federated-global and every client model.
Report class supports for both views, including TCP and UDP. No test metrics
have been produced yet.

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
The two conflicting vectors add ambiguity. Publish class support with future
metrics. Deduplication changes distribution from the original row-weighted data.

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

## Planned experiment and run order

Defaults remain seed 42, stratified 80:10:10, five clients, alpha 0.5, MLP
115 → 128 → 64 → 11, ReLU, dropout 0.2, cross-entropy, Adam, learning rate
0.001, batch 256. FedAvg weights by examples for 20 rounds, three local epochs
and all clients. Centralized training uses the same union, scaler, model, seed
and test set for 60 epochs (20 × 3). The report left dropout, centralized epochs,
client minimums and SHAP bounds unspecified; these explicit defaults and the
100-record training-only SHAP background document those choices.
Deduplication/atomic groups and the warning policy for scaled collisions are
the user-approved preprocessing design changes. Full and filtered test metrics
must accompany future results.

Before any full step 5 training run, benchmark **one real-data epoch**, report
peak memory and estimated centralized/federated time, and await explicit
approval. No training has started.

After all remaining stages are implemented:

```powershell
.\.venv\Scripts\Activate.ps1
python -m efids.preprocess --config configs/experiment.yaml
python -m efids.data.partition --config configs/experiment.yaml
python -m efids.train_centralized --config configs/experiment.yaml
python -m efids.run_federated --config configs/experiment.yaml
python -m efids.evaluate --run-dir runs/<run_name>
python -m efids.build_bundle --run-dir runs/<run_name>
flask --app efids.web:create_app run --host 127.0.0.1 --port 5000
```

Use actual training directories for `<run_name>`, evaluate both runs and build
the dashboard bundle from the chosen federated run.

## Reproducing results and limitations

Use seed 42, `configs/experiment.yaml`, experiment `nbaiot_dedup_raw32`.
Resolved configs, source hashes, manifests and frozen indices document
preparation. Final `RESULTS.md` and `VERIFICATION.md` await actual
training/evaluation in step 10; no training metrics exist yet. SHAP selection
awaits a trained model and numerical reconstruction tests; explanations will
use training-only backgrounds and keep contribution signs.

Simulated clients, dataset age, scarce TCP/UDP support, conflicting labels,
changed class distributions and dependence beyond exact duplicates limit later
claims. This academic prototype has no production security guarantees.
