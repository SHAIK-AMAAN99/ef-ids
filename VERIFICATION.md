# EF-IDS verification

**Step 10 did not rerun the full pipeline from raw CSVs through training.** The approved procedure verified the frozen experiment to preserve the archived runs, checkpoint selection, evaluation attempts and bundle. The historical preprocessing, partitioning, training, test metrics, plots and explainer trials come from Steps 3–8. Neither real test cohort was rescored. The two HTTP predictions below were the only fresh inference on real held-out records.

Base revision `47e3dbe4b86aa8887d0b5fa7f19a7f0287d6ae5a`. Evidence directory `runs/step10_verify_20261129_145227_06787c/`. The run log records UTC times, commands, exit codes and wall times. The sandbox initially denied access to the venv's base interpreter before any checks ran. The recorded commands used the same project interpreter, `D:\ef-ids\.venv\Scripts\python.exe`. [Run log](runs/step10_verify_20261129_145227_06787c/run.log)

## Historical experiment

The baseline trained for 60 epochs. FedAvg completed 20 rounds with all five logical clients and three local epochs. The selection statistic was the earliest maximum validation macro F1. Both saved training summaries record `test_evaluated: false`.

| Model | Historical training run | Selected | Validation accuracy | Validation macro F1 |
| --- | --- | --- | --- | --- |
| centralized | `runs/nbaiot_dedup_raw32_centralized_baseline_8e5yv5ol/` | epoch 48 | 0.984948 | 0.834226 |
| federated_global | `runs/nbaiot_dedup_raw32_federated_full/` | round 18 | 0.916964 | 0.794085 |

Step 7 produced both global-cohort scores for the seven frozen checkpoints. Step 8 built the training-only SHAP background, importance plot and round-18 bundle. Historic preprocessing stopped on scaled-input overlap and was finalized from verified arrays and client indices. Exact raw inputs were disjoint across splits. [Historical metrics and all confusion counts](RESULTS.md) · [Departures and limitations](README.md#departures-and-implementation-choices)

## Fresh artifact checks

- Raw CSV layout, headers, sizes and SHA-256
- Prepared file sizes and SHA-256
- Frozen splits, class supports and exact coverage
- Independent training-only scaler statistics and exact transform of all saved rows
- Client file hashes, disjointness and exact union of training indices
- Both frozen test-index hashes, membership, order and supports
- Centralized history and validation-only checkpoint selection
- Federated history and validation-only checkpoint selection
- Seven validation-selected checkpoint identities and SHA-256
- Step 7 attempts, metrics digests, class supports and metrics from confusion counts
- Pinned inference bundle, all member hashes, selected model and SHAP samples

Large-file hashes were streamed. The scaler check computed independent training-only statistics in bounded chunks and compared the saved transform with every scaled row. The evaluation check recomputed metrics from existing confusion counts. [Check details and digests](runs/step10_verify_20261129_145227_06787c/checks.jsonl)

## Full test suite

`251 passed, 925 warnings in 157.65s (0:02:37)`. JUnit recorded **0 failures, 0 errors, 0 skipped**. Process exit 0. The command took 166.07 s including interpreter startup and teardown.

The new integration test used temporary synthetic CSVs and exercised preprocessing, partitioning, centralized training, two real Flower rounds, checkpoint freeze, evaluation, plots, bundle and Flask routes. The warning breakdown is in pytest stdout. [pytest.stdout.txt](runs/step10_verify_20261129_145227_06787c/pytest.stdout.txt) · [pytest.stderr.txt](runs/step10_verify_20261129_145227_06787c/pytest.stderr.txt) · [pytest.xml](runs/step10_verify_20261129_145227_06787c/pytest.xml)

## Live dashboard

The actual Flask factory ran on a temporary 127.0.0.1 port. A standard-library HTTP client fetched health and saved metrics, then posted two raw 115-feature records. The application applied its bundled scaler. The following offsets are zero-based. Source row numbers below are one-based logical data rows.

Verify the live HTTP and SHAP path on exactly two held-out records. Take the first ground-truth benign and first ground-truth attack in frozen filtered-test order, before inference. No cohort metrics or replacement requests. [Timestamped selection and cohort digest](runs/step10_verify_20261129_145227_06787c/http/selection.json)

| True class | Filtered offset | Prepared row | HTTP | Prediction | Status | Confidence | Absolute SHAP logit error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Benign | 2 | 1373255 | 200 | Benign | NORMAL | 1.000000 | 7.1981612e-06 |
| Mirai: UDP | 0 | 520143 | 200 | Mirai: UDP | ATTACK | 0.902312 | 1.4525303e-06 |

| Sample | Raw source | Source row | Payload | Status and headers | Response |
| --- | --- | --- | --- | --- | --- |
| Benign | `Ennio_Doorbell/benign_traffic.csv` | 37153 | [Request](runs/step10_verify_20261129_145227_06787c/http/benign.request.json) | [HTTP](runs/step10_verify_20261129_145227_06787c/http/benign.http.json) | [Full response](runs/step10_verify_20261129_145227_06787c/http/benign.response.json) |
| Attack | `Danmini_Doorbell/mirai_attacks/udp.csv` | 28457 | [Request](runs/step10_verify_20261129_145227_06787c/http/attack.request.json) | [HTTP](runs/step10_verify_20261129_145227_06787c/http/attack.http.json) | [Full response](runs/step10_verify_20261129_145227_06787c/http/attack.response.json) |

Serving `nbaiot_dedup_raw32_federated_full`, checkpoint SHA-256 `9f0cc1cc23b38e5bc35f48a5a31fec4306e0322098782297ac8120ee3b6a01fc`. [Health response (HTTP 200)](runs/step10_verify_20261129_145227_06787c/http/health.response.json) · [Metrics response (HTTP 200)](runs/step10_verify_20261129_145227_06787c/http/metrics.response.json)

## Report generation and command log

Two independent invocations generated identical RESULTS.md bytes, SHA-256 `62ea8bedc932a2810d3383a76940824094e197b27761565c65cfd4b30ff2ce7b`. The second compared its output in memory. Both read the same saved JSON.

| Command stage | Started (UTC) | Elapsed seconds | Exit | Execution record |
| --- | --- | --- | --- | --- |
| artifacts | 2026-11-29T09:25:17.385233+00:00 | 187.53 | 0 | [Arguments and times](runs/step10_verify_20261129_145227_06787c/artifacts.execution.json) |
| pytest | 2026-11-29T09:32:59.640838+00:00 | 166.07 | 0 | [Arguments and times](runs/step10_verify_20261129_145227_06787c/pytest.execution.json) |
| live | 2026-11-29T09:36:42.667326+00:00 | 21.76 | 0 | [Arguments and times](runs/step10_verify_20261129_145227_06787c/live.execution.json) |
| results | 2026-11-29T09:39:12.837400+00:00 | 15.63 | 0 | [Arguments and times](runs/step10_verify_20261129_145227_06787c/results.execution.json) |
| repeat | 2026-11-29T09:41:25.402745+00:00 | 6.58 | 0 | [Arguments and times](runs/step10_verify_20261129_145227_06787c/repeat.execution.json) |

## Versions

| Runtime or library | Observed version |
| --- | --- |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cpu |
| flwr | 1.13.1 |
| shap | 0.46.0 |
| scikit-learn | 1.5.2 |
| Flask | 3.1.0 |
| numpy | 1.26.4 |
| pytest | 8.3.4 |
| Werkzeug | 3.1.9 |
| scipy | 1.14.1 |
| matplotlib | 3.9.2 |
| pandas | 2.2.3 |

[Complete installed package versions](runs/step10_verify_20261129_145227_06787c/pip-freeze.txt) · [Runtime environment](runs/step10_verify_20261129_145227_06787c/environment.json)
