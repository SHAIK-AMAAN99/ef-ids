# EF-IDS

Explainable Federated Intrusion Detection System for IoT Networks, a B.E.
final-year project using the real N-BaIoT dataset (Meidan et al., 2018).

Implementation status: **step 4, preprocessing and client partitioning implemented**.
Training, evaluation, SHAP, and the web app will be implemented in subsequent
approved steps. Preprocessing, unseen-subset analysis, and client partitioning
commands are available; training and evaluation commands below are planned
interfaces. No training or prediction results have
been generated.

## Setup

Use Python **3.11.9** and PowerShell. From the repository root:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

If creating a virtual environment from scratch with an installed Python 3.11.9:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The package metadata pins direct runtime dependencies. `requirements.txt`
locks the complete installed environment, including transitive, test, build,
and pip dependencies, using `python -m pip freeze --all`.
The environment checks verified Python 3.11.9, PyTorch 2.5.1, Flower 1.13.1,
SHAP 0.46.0, scikit-learn 1.5.2, and Flask 3.1.0. Dependency imports are
covered by the step 1 smoke tests.

## Configuration

Load the supplied configuration in Python:

```python
from efids.config import load_config

config = load_config("configs/experiment.yaml")
print(config.federated.rounds)
snapshot = config.to_dict()
```

Each section is a frozen dataclass. All keys are required; unknown, duplicate,
or missing keys raise `ConfigError`, as do incorrect types, non-finite numbers,
invalid ranges, and inconsistent feature/class dimensions. Numeric strings
and booleans are not accepted as integers or learning rates. The loader requires
split ratios to sum to one within an absolute tolerance of `1e-9`.

A relative config-file argument is relative to the working directory.
Paths inside the YAML resolve against the repository root, even when the
config file is elsewhere. `load_config()` locates the default YAML independently
of the working directory. `to_dict()` returns a serializable config snapshot
with absolute paths that can be loaded again. Loading checks settings without
reading CSVs or creating directories; output paths inside the raw dataset
directory are rejected.

## Dataset

The dataset remains at **`D:\nbaiot`**. Treat that directory as read only.
Never copy it into this repository. The expected layout has nine device folders,
each with `benign_traffic.csv` and five CSVs in `gafgyt_attacks/`. Seven devices
also have five CSVs in `mirai_attacks/`; Ennio_Doorbell and
Samsung_SNH_1011_N_Webcam have no Mirai folder. Ignore the root
`demonstrate_structure.csv`.

Expected input: 9 benign, 45 Gafgyt, and 35 Mirai CSVs, with 115 numeric
features per record. The folder supplies the attack family so Gafgyt and Mirai
`scan.csv` and `udp.csv` receive distinct labels. The dataset contains millions
of records; memory must be checked before processing. Subsampling requires
the user's approval. The default configuration requests all eligible records.

Root `data/` and `runs/` are ignored by Git. The source package `efids/data/`
is tracked.

## Preprocessing (IM1)

```powershell
.\.venv\Scripts\python.exe -m efids.preprocess --config configs/experiment.yaml
```

The command verifies the entire expected directory layout and the 115-column
schema before writing artifacts. Every file must use the same column order.
It reads every record in chunks of at most 8,192 rows (also bounded by
`data.chunk_size`), retains float32 model inputs, and fits `StandardScaler`
using `partial_fit` on training records only. Non-numeric, missing, infinite,
and float32-overflow records are rejected. Infinity is converted to missing;
there is no imputation. The manifest records mutually exclusive rejection
reasons in that priority order, along with accepted and input counts per file.
No subsampling is implemented or enabled.

The global split is frozen **after cleaning and before scaler fitting**.
PCG64 with seed 42 shuffles each class, with largest-remainder stratified quotas.
Global train and validation sizes are the floors of their configured proportions;
test receives the remainder. Every class must appear in all three splits.
Step 4 will reuse these saved indices and add client partitioning only.

The fixed class IDs are:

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

An exact duplicate means equal numeric feature values as parsed to float64,
before float32 conversion; signed zeros compare equal. This compares numeric
records rather than CSV text formatting. The audit uses temporary canonical
float64 bytes, externally sorted fingerprints, and complete byte comparisons
for every repeated fingerprint. Hash collisions are resolved on disk and cannot
create false duplicates. The temporary audit data is removed after counting;
the final feature arrays are float32. Duplicates are **retained**.

The audit separately reports feature duplicates, duplicates including the
class ID, feature groups with multiple labels, and train/test overlap with and
without matching labels. "Excess rows" means the sum of group size minus one.
Shared-row counts include train and test members; pair counts enumerate
train/test matching pairs or differing-label pairs. These definitions avoid
confusing pairs, groups, and excess rows.

Prepared artifacts are under `data/processed/nbaiot_default/`:
`X_raw.npy`, `X_scaled.npy`, `y.npy`, `train_indices.npy`,
`validation_indices.npy`, `test_indices.npy`, `split_membership.npy`, source
file IDs and one-based logical CSV record numbers, the scaler, label encoder,
and label map. The manifest contains source SHA-256 hashes, per-file counts,
per-class split counts, duplicate counts, artifact checksums, runtime, and
measured process peak memory. Feature files are written sequentially; future
training can load them with NumPy memory mapping.

`runs/nbaiot_default_preprocess/` stores the resolved config, manifest, scaler,
label encoder, label map, summary JSON, and log. A repeat command verifies
artifact hashes and source size/modification metadata before reusing the cache;
it preserves the original frozen splits. Changed processing settings or an
incomplete cache produce a named error instead of overwriting results.

Exact duplicates across held-out splits and identical features with different
labels can affect later evaluation. Their measured counts must accompany
reported model results; removing them requires approval and a new experiment.

The duplicate decision is to **keep every row and the frozen split**. Step 7
must report metrics on both the full test set and the subset whose **scaled
float32 model-input features** do not occur in global training. Equality ignores
labels, treats signed zeros as equal, and excludes matches created by float32
conversion or scaling. This definition differs from step 3's original float64
duplicate audit. Validation-only matches are allowed; duplicates within the
unseen test subset are retained. The same global subset must be used when
comparing centralized, federated global, and client models.

These are two views of the same frozen test set; neither changes training or
removes records from the prepared data. The unseen subset addresses exact
input overlap but does not guarantee independent flows, devices, or times.
Its class distribution differs from the full test set and must accompany its
metrics. Counts are generated by this read-only analysis:

```powershell
python -m efids.data.unseen --config configs/experiment.yaml --update-readme
```

<!-- UNSEEN_COUNTS_START -->
Measured full test rows: **706,262**; unseen model-input rows: **107,471**.

| Class | Full test | Unseen test |
|---|---:|---:|
| Benign | 55,594 | 49,431 |
| Gafgyt: Combo | 51,515 | 179 |
| Gafgyt: Junk | 26,179 | 78 |
| Gafgyt: Scan | 25,511 | 154 |
| Gafgyt: TCP | 85,985 | 1 |
| Gafgyt: UDP | 94,637 | 1 |
| Mirai: ACK | 64,382 | 9,333 |
| Mirai: Scan | 53,798 | 10,216 |
| Mirai: SYN | 73,330 | 10,387 |
| Mirai: UDP | 123,000 | 19,695 |
| Mirai: UDPplain | 52,331 | 7,996 |

Generated from `unseen_test_manifest.json`; comparison uses scaled float32 inputs.
<!-- UNSEEN_COUNTS_END -->

Some classes have very few unseen test records. Their per-class scores can
change sharply with a single prediction and must be interpreted with their
reported support counts.

## Client partitioning (IM2 data side)

```powershell
python -m efids.data.partition --config configs/experiment.yaml
```

This command reads the existing `train_indices.npy`, label array and frozen
membership. It does not create or alter any global split. For each training
class, PCG64 seeded with 42 shuffles its indices and draws five client
proportions from Dirichlet alpha 0.5. Cumulative proportions determine floored
cut points; the final client receives the remainder. Client index order is
then shuffled. No balancing changes the sampled probabilities.

The whole assignment is retried when any client has fewer than 100 records
or two classes. The same seeded generator advances across retries. The config
allows up to 1,000 retries after the first attempt; impossibilities that can
be established from record or class counts fail before sampling. The saved
manifest reports both attempts and retries (first-attempt success is zero
retries).

Outputs are new files under `runs/nbaiot_default_partition/`: client index
arrays, class counts, retry count, measured memory/runtime, dependency and
client checksums, resolved config, and a copy of the dataset manifest. Existing
prepared arrays, scalers, labels, and frozen train/validation/test indices are
read only. Before completion the command verifies exact client disjointness,
full training coverage, and unchanged prepared-data checksums.

## Planned experiment

`configs/experiment.yaml` preserves the report defaults: seed 42, a frozen
stratified 80:10:10 train/validation/test split, five clients, Dirichlet
alpha 0.5, and an MLP with widths 115 → 128 → 64 → 11. Training uses ReLU,
dropout, cross-entropy, Adam, learning rate 0.001, and batch size 256.
FedAvg uses example-count weights, 20 rounds, three local epochs, and all
clients each round. The centralized baseline uses the same training union,
scaler, model, seed, and held-out test set.

Parameters the report leaves unspecified are explicit in the initial config:
dropout 0.2, centralized training for 60 epochs (20 × 3), at least 100 records
and two classes per client with up to 1,000 partition retries, and a SHAP
background bounded at 100 training records. These additional defaults are
recorded for reproducibility.

Before any full training run in step 5, benchmark **one epoch on the real
training data**, report peak memory and the estimated total centralized and
federated training times, and wait for explicit approval. No full training is
authorized by the preprocessing or partitioning steps.

## Required run order after implementation

```powershell
.\.venv\Scripts\Activate.ps1
python -m efids.preprocess --config configs/experiment.yaml
python -m efids.data.unseen --config configs/experiment.yaml
python -m efids.data.partition --config configs/experiment.yaml
python -m efids.train_centralized --config configs/experiment.yaml
python -m efids.run_federated --config configs/experiment.yaml
python -m efids.evaluate --run-dir runs/<run_name>
python -m efids.build_bundle --run-dir runs/<run_name>
flask --app efids.web:create_app run --host 127.0.0.1 --port 5000
```

Replace `<run_name>` with the actual directory printed by the training command.
Use the evaluation command for both training runs, and build the dashboard
bundle from the selected federated run.

## Reproducing the results

The seed is 42 and the configuration is `configs/experiment.yaml`.
Results will be generated by executing the real-data pipeline and recorded
with resolved configs, manifests, checkpoints, metrics, plots, and API responses.
`RESULTS.md` and `VERIFICATION.md` will be generated at the final verification
step. They do not exist yet because no experiment has run.

## SHAP and limitations

The SHAP explainer has not yet been selected. Selection requires testing the
installed explainers on a trained model and checking output reconstruction.
The eventual explanation will use training-only background records and keep
the signs of predicted-class feature contributions.

This project uses simulated federated clients and an older research dataset.
It is an academic prototype with no production security guarantees.
