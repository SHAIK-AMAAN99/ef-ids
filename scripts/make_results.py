"""Render the frozen experiment's saved JSON reports as deterministic Markdown."""

import argparse
import hashlib
from pathlib import Path

from efids.config import PROJECT_ROOT, load_config
from efids.data.preprocess import _sha256
from efids.evaluation_manifest import DEFAULT_MANIFEST
from efids.plots import COHORT_NAMES, SCORES, display
from efids.web.routes import saved_metrics


def table(headings, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *(line(row) for row in rows)])


def report(runs_dir, manifest_path):
    data = saved_metrics(runs_dir, manifest_path)
    cohorts = data["cohorts"]
    models = data["checkpoints"]
    labels = data["class_labels"]
    central = models["centralized"]
    global_model = models["federated_global"]
    sections = ["# EF-IDS results",
                f"Experiment `{data['experiment']}`. All test metrics below come from the saved Step 7 evaluations. "
                "Fractions are rounded to six decimals for display. Supports and confusion matrices are exact counts.",
                "## Checkpoint selection on validation",
                table(["Model", "Selected checkpoint", "Validation rows", "Accuracy", "Macro F1"], (
                    [display(name), f"{models[name]['unit']} {models[name]['selected']}", s["rows"],
                     f"{s['accuracy']:.6f}", f"{s['macro_f1']:.6f}"] for name, s in cohorts["validation"].items())),
                "Both trainers maximized validation macro F1, keeping the earliest tie. "
                f"Each client below is its local model after three epochs in round {global_model['selected']}, "
                "before aggregation. Its scores use the same global cohorts as the centralized and global models.",
                "## Held-out test results",
                "The full cohort contains every frozen test row. The filtered cohort excludes rows whose scaled "
                "float32 inputs also occurred in training or validation. Step 7 derived both reports from one "
                "prediction per full-test row per model. Macro scores average all 11 classes equally.",
                table(["Model", "Cohort", "Support", "Accuracy", "Macro precision", "Macro recall", "Macro F1"], (
                    [display(name), title, s["rows"], *(f"{s[k]:.6f}" for k in SCORES)]
                    for name in models for key, title in COHORT_NAMES.items() for s in [cohorts[key][name]]))]

    full = cohorts["full_test"]
    ack = "Mirai: ACK"
    ack_scores = full["federated_global"]["per_class"][ack]
    ack_counts = full["federated_global"]["confusion_matrix"][labels.index(ack)]
    sections.append(
        f"On the full test, the federated model recognized {ack_counts[labels.index(ack)]:,} of "
        f"{ack_scores['support']:,} Mirai ACK rows (recall {ack_scores['recall']:.6f}). "
        f"It labeled {ack_counts[labels.index('Mirai: UDP')]:,} of those rows Mirai UDP and "
        f"{ack_counts[labels.index('Mirai: UDPplain')]:,} Mirai UDPplain. Centralized ACK recall was "
        f"{full['centralized']['per_class'][ack]['recall']:.6f}. The full and filtered cohorts each have "
        f"{full['centralized']['per_class']['Gafgyt: TCP']['support']} Gafgyt TCP and "
        f"{full['centralized']['per_class']['Gafgyt: UDP']['support']} Gafgyt UDP examples.")

    sections += ["## Per-class results and confusion matrices",
                 "Each table of counts has true labels on rows and predicted class IDs on columns. "
                 "The same ID order applies to all matrices.",
                 table(["Class ID", "Label"], enumerate(labels))]
    for name in models:
        sections.append("### " + display(name))
        for key, title in COHORT_NAMES.items():
            s = cohorts[key][name]
            stats = s["per_class"]
            sections += [f"#### {title}",
                         table(["Class", "Precision", "Recall", "F1", "Support"], (
                             [label, *(f"{stats[label][k]:.6f}" for k in ("precision", "recall", "f1")),
                              stats[label]["support"]] for label in labels)),
                         table(["True class / predicted ID", *range(len(labels))],
                               ([label, *row] for label, row in zip(labels, s["confusion_matrix"], strict=True)))]
    parent = f"runs/{data['experiment']}_step7_evaluation"
    sections += ["## Sources",
                 f"[Comparison chart]({parent}/comparison/comparison.png) · "
                 f"[Per-class F1 plot]({parent}/comparison/per_class_f1.png) · "
                 f"[Validation convergence]({parent}/comparison/validation_convergence.png)",
                 table(["Saved JSON", "SHA-256"], (
                     [f"[{label}]({relative})", f"`{_sha256(path)}`"]
                     for label, relative, path in [
                         ("Frozen selection", "configs/evaluation_manifest.json", manifest_path),
                         *((role + " test", f"{parent}/{role}/metrics.json",
                            runs_dir / Path(parent).name / role / "metrics.json") for role in ("centralized", "federated")),
                         *((role + " validation history", f"runs/{run['run']}/history.json",
                            runs_dir / run["run"] / "history.json") for role, run in
                           (("Centralized", central), ("Federated", global_model))) ]))]
    return ("\n\n".join(sections) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "RESULTS.md")
    parser.add_argument("--check", action="store_true", help="Regenerate in memory and compare every byte")
    args = parser.parse_args()
    content = report(load_config().experiment.runs_dir, DEFAULT_MANIFEST)
    if args.check:
        if args.output.read_bytes() != content:
            raise ValueError(f"Generated Markdown differs from {args.output}")
    else:
        with args.output.open("xb") as stream:
            stream.write(content)
    print(f"{args.output.name} {len(content)} bytes SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
