# Major project report revision

The LaTeX archive contained a PDF byte-identical to the provided draft. The report retains its A4 page geometry, institutional typography and front matter, six chapters, four bibliography entries and Appendix A. The archive's source, PDF and draft artwork stayed in their original locations. The revised project includes the MVSR logo, regenerated technical figures, and no draft artwork.

## Sections changed

| Section | Revision |
| --- | --- |
| Front matter | Rewrote the abstract around the accepted and deduplicated N-BaIoT counts, five-client training, both test cohorts, the frozen round-18 model and the SHAP reconstruction result. Rebuilt the contents and lists from LaTeX. The title, certificate, declaration, acknowledgements, vision and mission, course objectives and outcomes, and logo were carried over. |
| Chapter 1 | Retained the problem and motivation, distinguished logical clients from source devices, and described the delivered pipeline and its scope. Table 1.1 now describes the observed Windows CPU host with 7.78 GiB RAM and the pinned software. Removed the draft Python 3.10-or-later range, 8/16 GB memory recommendations, 10 GB storage estimate, minimum CPU specification and the suggested training network. |
| Chapter 2 | Retained the four-work survey, comparison tables, research gap and applications. Corrected the median/epsilon transform to training-only StandardScaler, logits and unweighted cross-entropy, row-count-weighted FedAvg, within-interface data locality and class-based macro metrics. SHAP now targets the chosen logit. |
| Chapter 3 | Documented the five implemented modules, protobuf message fields, frozen artefacts and hashes, independent evaluation, stateless requests and the SQLite collision spill. Removed proposed database tables for dashboard events and metadata. Table 3.3 records the project sequence and flags the periods for department confirmation. |
| Chapter 4 | Updated Table 4.1 and the full CSV layout, float32 validation, BLAKE2b deduplication, atomic HiGHS split, scaler, approved scaled overlap, Dirichlet retry policy and client coverage. Documented the shared MLP, optimizer state boundaries, sequential Flower transport, validation aggregation, round-boundary resume, Step 7 evaluation, bundle checks and actual Flask routes and status codes. Removed speculative snippets and module commands. |
| Chapter 5 | Rebuilt the dataset and test tables. Reported validation selection, per-model accuracy and macro scores on both cohorts, and precision, recall, F1 and support for every class and checkpoint. Added convergence, row-normalised confusion matrices with exact counts, explainer trials, archived HTTP replies, Gafgyt provenance and limits. Distinguished Step 10's saved-run audit, two loopback predictions and synthetic integration test from the archived full experiment. |
| Chapter 6 | Rewrote the conclusions around the measured centralized and federated performance, Mirai ACK recall, scarce Gafgyt TCP/UDP support and the frozen SHAP dashboard. Refined future work around held-out groups, multi-host cost, privacy mechanisms, drift and production serving. |
| Appendix A | Used repository excerpts and documented the actual operation order for deduplication, splits, Dirichlet assignment, protobuf transport and FedAvg, inference, and Flask responses. Added the main SHA-256 identities for the frozen evaluation and bundle. |

## Reconciled values

| Former draft entry | Value in the revised report |
| --- | --- |
| 220,000 records | 7,062,606 accepted rows, 4,784,428 duplicates removed, 2,278,178 retained labelled rows, 2,278,176 distinct raw float32 vectors and two conflicting-label groups. |
| 176,000 train, 22,000 validation and 22,000 test | 1,822,542 train, 227,817 validation and 227,819 full test. The filtered test has 227,587 rows. |
| 80:10:10 applied to a balanced subset | The configured ratios remain 0.8/0.1/0.1. The report now gives global floor totals, largest-remainder class quotas and whole-group assignment. |
| 20,000 records per class and 2,000 test records per class | Table 5.2 gives all eleven accepted, retained and split counts. Full test supports in class-ID order are 51,349 / 6,222 / 3,129 / 3,108 / 10 / 11 / 28,015 / 25,615 / 31,712 / 55,597 / 23,051. Filtering changes Benign support to 51,117. |
| 42,000 / 38,000 / 35,000 / 32,000 / 29,000 training rows | Clients 0 to 4 have 320,094 / 493,710 / 471,548 / 352,231 / 184,959. The allocation was accepted on the first attempt. |
| 5,250 / 4,750 / 4,375 / 4,000 / 3,625 client test rows | Every client uses the same full and filtered global supports of 227,819 and 227,587. |
| MLP, 115 features, 11 labels, 128 and 64 hidden units, FedAvg, five clients, Dirichlet 0.5, seed 42, learning rate 0.001, batch size 256, 20 rounds and three local epochs | These values agree with the config and code and now reference that evidence. The report specifies hidden ReLU and 0.2 dropout, Adam, CPU, zero data-loader workers and unweighted cross-entropy. |
| Centralized accuracy/precision/recall/F1 0.986 / 0.987 / 0.986 / 0.986 | Full 0.984409 / 0.831118 / 0.911811 / 0.843408. Filtered 0.984393 / 0.831118 / 0.911810 / 0.843408. Selection is epoch 48 of 60. |
| Federated accuracy/precision/recall/F1 0.978 / 0.980 / 0.978 / 0.979 | Full 0.917518 / 0.880657 / 0.781979 / 0.788997. Filtered 0.917434 / 0.880657 / 0.781979 / 0.788997. Selection is round 18 of 20. |
| Client accuracies 0.982 / 0.979 / 0.976 / 0.973 / 0.970 and macro F1 0.981 / 0.978 / 0.975 / 0.972 / 0.969 | Full test accuracy in client-ID order is 0.847638 / 0.918782 / 0.884347 / 0.881884 / 0.940005. Full test macro F1 is 0.641599 / 0.753162 / 0.673645 / 0.761902 / 0.722746. Table 5.6 also gives filtered results and macro precision and recall. |
| Class F1 pairs, centralized/global | All eleven pairs below now come from the saved full-test confusion counts. The report includes filtered and local model class metrics and supports as well. |
| Twenty manually entered accuracy values and twenty loss values | Figure 5.3 reads every federated round and centralized epoch from the saved histories. The plotted measures are validation accuracy and validation macro F1. The selected epoch and round are marked. |
| 121 manually entered federated confusion counts with fixed row totals | Figures 5.4 and 5.5 use both actual full-test matrices, preserving the exact counts under row-normalised colour shading. The text documents the single-cell difference for filtered test. |
| SHAP values 0.412 / 0.367 / 0.331 / 0.296 / 0.271 / 0.238 / 0.211 / 0.196 / 0.181 / 0.165 | The top ten features and their means come from the round-18 bundle's importance JSON. The DeepExplainer error over 100 explanation rows is 0.00004318. The three-probe table uses the precision of the bundle's verification JSON. |
| Dashboard Mirai-UDP, ATTACK, 0.984, Client 3 | The two archived predictions use the global checkpoint. They returned Benign/NORMAL at 1.000000 and Mirai UDP/ATTACK at 0.902312, with logged reconstruction errors. |
| Twelve pre-filled pass rows and invented visual evidence | The suite table is grouped from archived JUnit cases. The execution log records 251 passed, 925 warnings, 157.65 seconds and exit code 0. The synthetic integration run and the two real HTTP predictions are documented separately. |
| Aug–Sep 2026, Oct–Nov 2026, Dec 2026–Jan 2027, Feb 2027, Mar 2027 and Apr 2027 | The six unapproved periods were removed. Table 3.3 identifies the work and leaves each period for confirmation. |

| Full-test class | Former centralized / federated F1 | Measured centralized / federated F1 |
| --- | --- | --- |
| Benign | 0.995 / 0.991 | 0.999056 / 0.999309 |
| Gafgyt Combo | 0.982 / 0.974 | 0.708690 / 0.780914 |
| Gafgyt Junk | 0.986 / 0.979 | 0.667652 / 0.561928 |
| Gafgyt Scan | 0.978 / 0.969 | 0.968404 / 0.974740 |
| Gafgyt TCP | 0.984 / 0.976 | 0.461538 / 0.181818 |
| Gafgyt UDP | 0.981 / 0.972 | 0.488889 / 0.695652 |
| Mirai ACK | 0.990 / 0.984 | 0.995235 / 0.624184 |
| Mirai Scan | 0.976 / 0.965 | 0.995778 / 0.996575 |
| Mirai SYN | 0.988 / 0.981 | 0.999211 / 0.999527 |
| Mirai UDP | 0.983 / 0.975 | 0.998319 / 0.876604 |
| Mirai UDPplain | 0.985 / 0.977 | 0.994722 / 0.987715 |

## Figure inventory

| Removed draft figure | Revised report destination |
| --- | --- |
| 3.1 `architecture.png` | 3.1, vector TikZ diagram of the implemented modules and Flower message boundary. |
| 4.1 `preprocessing_workflow.png` | 4.1, vector TikZ diagram with manifest counts and training-only scaler. |
| 4.2 `client_distribution.png` | 4.2, bars generated from the verified partition manifest. |
| 4.3 `flower_terminal.png` | The terminal picture was removed. Chapters 4 and 5 use the saved history, metrics and protocol behaviour, including round 18 selection. |
| 4.4 `dashboard_layout.png` | The dashboard layout image was removed. Chapter 4 describes the implemented views and routes. |
| 5.1 `metrics_comparison.png` | 5.1, four global measures from the actual full test. |
| 5.2 `per_class_f1.png` | 5.2, full-test class F1 for all seven checkpoints. |
| 5.3 `convergence.png` | 5.3, paired validation curves from both saved histories. |
| 5.4 `confusion_matrix.png` | 5.4 and 5.5, actual full-test matrices for the global and centralized models. |
| 5.5 `shap_top_features.png` | 5.6, global importance regenerated from the bundle with its nine-class coverage stated in the caption. |
| 5.6 `dashboard_screenshot.png` | 5.7 and 5.8, the author-supplied Benign and Mirai: Scan views from the running Flask app. |

The original draft value macros and artwork generator are omitted from the revised project. Figure captions identify the repository-relative source artefacts. Table and figure measures are traceable to the build script and saved archive.

## Dashboard and evidence revision

| Requested fix | Source change and verification |
| --- | --- |
| 1. Figure 5.6 and SHAP terminology | Regenerated `figures/shap-importance.pdf` with `scripts/make_major_report.py` from the bundle's `shap_importance.json`. Checked the top-ten order and mean magnitudes against that JSON. Used “explanation rows” and “background rows” in the abstract, Chapters 2–6 and the generated table. The bundle's `verification.json` confirms 100 rows of each kind, nine distinct predicted classes among the explanation rows and zero Gafgyt TCP/UDP predictions. |
| 2. Abstract | `frontmatter/abstract.tex` now states the DeepExplainer reconstruction scope and the two loopback prediction requests in Table 5.15. Verified the three probes are the first three explanation rows and that DeepExplainer met tolerance on all 100. Added file sources for data preparation, evaluation and verification. |
| 3. Figures 5.7 and 5.8 | `chapters/chapter5_testing.tex` now includes the two supplied record-analysis captures on individual landscape A4 pages. Sections 4.2.9 and 5.3 identify the visible predictions. The captures' SHAP values differ from the archived HTTP results. Their captions follow the screenshots, while Table 5.15 follows the saved JSON. See [screenshot verification](SCREENSHOT_VERIFICATION.md). |
| 4. Table 5.14 | Updated the caption and source in `chapters/chapter5_testing.tex` to identify the recorded local trial durations. The paragraph above states the shared 100 background rows and first three explanation rows. Counts, errors and durations match the bundle's `verification.json`. |
| 5. Filtered cohort | Section 5.2.2 and Table 5.2 record the only support change. All 232 excluded rows are Benign, lowering support from 51,349 to 51,117. Checked `configs/evaluation_manifest.json` and both Step 7 `metrics.json` files. Every checkpoint loses exactly 232 counts from the Benign-to-Benign cell. |
| 6. Figures 5.4 and 5.5 | Checked `confusion_chart` in `scripts/make_major_report.py`. It divides each count by its row sum for colour, formats the scale as a percentage, and annotates cells with the original counts. The existing captions describe that behaviour. |
| 7. Accuracy and macro scores | Section 2.2.6 in `chapters/chapter2_literature.tex` states that accuracy uses all test rows and macro scores average the 11 per-class values equally. Checked `efids/metrics.py` and `docs/step7-evaluation.md`. |
| 8. Contents and cross-references | Recompiled `main.tex` to regenerate the contents, list of tables and list of figures. Figure 3.1 keeps its architecture caption. Figures 5.7 and 5.8 link to the two dashboard captures. |
| 9. Client allocation | Section 4.2.3 in `chapters/chapter4_implementation.tex` identifies Figure 4.2 as the training assignment from `runs/nbaiot_dedup_raw32_partition/partition_manifest.json`. The recorded client counts agree with the plotted bars. |
| 10. Table 1.1 | The host's 7.78 GiB of RAM is author-reported in `README.md`. The software versions are sourced to `VERIFICATION.md`. |
| 11. Quantitative sources | Added file citations to `frontmatter/abstract.tex` and `chapters/chapter5_testing.tex`, including the preparation manifest, both training histories, frozen evaluation reports and bundle verification. The headline metrics in the abstract, Section 5.4 and Chapter 6 agree with `RESULTS.md` and the saved evidence. |

## Targeted consistency pass

| Check | Change and evidence |
| --- | --- |
| 1. Dashboard captures and archived records | In `chapters/chapter4_implementation.tex` (Section 4.2.9) and `chapters/chapter5_testing.tex` (Section 5.3 and Figures 5.7 and 5.8), identified the running-app captures as views of other records and moved the comparison to Section 5.3. Compared both PNGs with `selection.json` and the benign and attack request and response JSON under `runs/step10_verify_20261129_145227_06787c/http/`. Table 5.15 retains its archived values. The [screenshot verification note](SCREENSHOT_VERIFICATION.md) records the visible inputs, prediction values and top features. |
| 2. Table 5.14 wording | Used “three explanation probes” in `chapters/chapter5_testing.tex` and `frontmatter/abstract.tex`. The bundle's `verification.json` supplies the probe results and timings. |
| 3. Figure 5.6 coverage and ranking | Clarified the source note in `chapters/chapter5_testing.tex`. The bundle's `shap_importance.json` supplies the 100-row count and ranking. The ten plotted feature names appear in JSON order. The per-row predicted IDs in `verification.json` yield nine distinct classes, with no Gafgyt TCP or UDP predictions. |
| 4. Figure 5.2 rounding | Checked all 77 labels in `figures/class-f1.pdf` against the six-decimal full-test F1 entries in Tables 5.7–5.13 and the archived centralized and federated `metrics.json` files. Every label rounds correctly. |
| 5. Table 1.1 RAM source | `chapters/chapter1_introduction.tex` cites `README.md` for 7.78 GiB, and `scripts/make_major_report.py` reads that value directly from the author's text. Author confirmation is listed below. |
| 6. Contents and figure and table references | Rebuilt the contents and both lists with `main.tex`. Checked that Figures 5.7 and 5.8 use the same captions in the body and list of figures and that the entries lead to printed pages 38 and 39. |
| 7. Quantitative sources | Checked the abstract and Chapter 5 against the preparation manifest, the training histories, both Step 7 metrics reports, bundle verification and the Step 10 audit. The module counts in Table 5.3 total 251, matching the archived JUnit file and pytest output. The headline figures in the abstract, Section 5.4 and Chapter 6 match `RESULTS.md` and the JSON outputs. |

### Author checklist

- Capture the dashboard for filtered-test offsets 2 and 0 if Figures 5.7 and 5.8 should correspond to Table 5.15. Use the archived request JSON for each offset and expand the reconstruction panels.
- Confirm the 7.78 GiB RAM figure reported in `README.md`.
- Confirm the approved dates for Table 3.3.
- Verify the front matter, certificate and declaration with the college.
