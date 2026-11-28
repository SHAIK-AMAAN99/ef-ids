# Step 7 evaluation

The frozen definition in `configs/evaluation_manifest.json` covers centralized
epoch 48, federated global round 18 and the five local models from round 18.
Each client started from global round 17 and trained three local epochs on its
assigned partition. All seven checkpoints use the same global cohorts and
fixed order of 11 labels. Checkpoint selection used validation macro F1.

Stage A computed SHA-256 on the seven saved checkpoints. The two index hashes,
row counts and class supports come from the matching preparation manifests in
the completed training runs. The metadata-only freezer reads no prepared
arrays. The full test has 227,819 rows. The filtered test has 227,587 after
excluding 232 benign rows whose scaled inputs match training or validation.

## Commands for Stage B

Use PowerShell in `D:\ef-ids` after the evaluator is committed and the held-out
evaluation is approved. The first two commands score each checkpoint once.

```powershell
.\.venv\Scripts\python.exe -m efids.evaluate --run-dir runs\nbaiot_dedup_raw32_centralized_baseline_8e5yv5ol
.\.venv\Scripts\python.exe -m efids.evaluate --run-dir runs\nbaiot_dedup_raw32_federated_full
```

Build the combined comparison from the two saved reports.

```powershell
$out = 'runs\nbaiot_dedup_raw32_step7_evaluation'
.\.venv\Scripts\python.exe -m efids.plots --reports "$out\centralized" "$out\federated" --output-dir "$out\comparison"
```

The evaluator checks the saved run config, manifests, history, checkpoint
hashes, current prepared artifacts and both index hashes before inference.
It verifies test membership, unique row offsets, cohort order and class support.
It uses the saved model architecture and already-scaled features. CPU inference
runs in evaluation mode, with the saved batch size. A mask selects filtered
predictions during the same pass. Config defaults to the saved training snapshot.
After a checkout move, `--config configs/experiment.yaml` can supply current
artifact locations. Experiment settings must still match.

## Reports and plots

The two run-specific output directories contain `metrics.json` and
`attempt.json`. The metrics cover both cohorts and identify the selected
checkpoint for each model. The attempt records the frozen manifest digest,
evaluator revision, source hashes and metrics digest. Each directory also has
its own `plots/` folder. The plotting command accepts either or both reports,
verifies them against the freeze and writes to a fresh directory.

| Comparison output | Contents |
|---|---|
| `comparison.csv`, `comparison.png` | A row for each model and cohort with support, accuracy, macro precision, macro recall and macro F1. The grouped bar chart shows accuracy and macro F1 for both cohorts. |
| `per_class.csv`, `per_class_f1.png` | Precision, recall, F1 and support for every class, and side-by-side model scores by class for each cohort. |
| `confusion_<model>.png` | Full and filtered confusion counts for that model, with true classes on rows and predicted classes on columns. All cells are also in the metrics JSON. |
| `validation_convergence.png` | Saved validation accuracy and macro F1 across centralized epochs and federated rounds, with the selected checkpoint marked. |
| `sources.json` | Source metrics paths and SHA-256 digests for the figures and tables. |

Macro scores are unweighted means over all 11 labels. A zero denominator gives
zero for that class metric. Publish the class supports alongside the scores,
especially for Gafgyt TCP and UDP. The final comparison has 14 model/cohort
rows and 154 per-class rows.

## If a rerun is necessary

A repeated scoring command stops if its output directory already exists.
Plot changes can be regenerated from the saved reports in a new output folder.
If a scoring bug requires another pass, disclose it first. Supply
`--rerun-of <previous-evaluation-directory> --reason "<specific defect and fix>"`
to the relevant evaluator command. The new sibling attempt records the reason
and prior directory. Use its report path explicitly when rebuilding a
comparison. Keep the original attempt and the frozen model/cohort identities.
