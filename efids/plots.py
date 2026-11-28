"""Render classification reports and training-sample SHAP importance."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from efids.data.preprocess import _sha256, _write_json
from efids.evaluation_manifest import DEFAULT_MANIFEST, INDEX_FILES, check_hash, read_json
from efids.metrics import classification_report


COHORT_NAMES = {"full_test": "Full test", "filtered_test": "Filtered test"}
COLORS = ("#285783", "#bc642c")
SCORES = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def display(name):
    return name.replace("_", " ").capitalize()


def save_figure(fig, path):
    fig.savefig(path, dpi=130, facecolor="white")
    fig.clear()


def shap_importance(report, top_k, path):
    ranked = report["features"][:top_k][::-1]
    fig = Figure(figsize=(8, 2.3 + 0.34 * len(ranked)), layout="constrained")
    ax = fig.subplots()
    ax.barh([item["feature"] for item in ranked],
            [item["mean_abs_shap"] for item in ranked], color=COLORS[0])
    ax.set(xlabel="Mean absolute SHAP value (logit units)",
           title=f"Predicted-class importance · federated round {report['round']}\n"
                 f"{report['rows']} training predictions")
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    save_figure(fig, path)


def comparison_bars(models, title, path):
    fig = Figure(figsize=(9, max(3.2, 1.6 + 0.60 * len(models))), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(models))
    for ax, field in zip(axes, ("accuracy", "macro_f1")):
        for offset, (cohort, label), color in zip((-.18, .18), COHORT_NAMES.items(), COLORS):
            values = [model["cohorts"][cohort][field] for model in models.values()]
            ax.barh(y + offset, values, height=.32, color=color, label=label)
        ax.set(xlim=(0, 1), xlabel=display(field), yticks=y, yticklabels=[display(m) for m in models])
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    fig.suptitle(f"Model comparison · {title}")
    save_figure(fig, path)


def class_f1(models, labels, title, path):
    fig = Figure(figsize=(12, 3.5 + .62 * len(models)), layout="constrained")
    axes = fig.subplots(2, 1)
    for ax, (cohort, caption) in zip(axes, COHORT_NAMES.items()):
        data = np.array([[m["cohorts"][cohort]["per_class"][label]["f1"] for label in labels]
                         for m in models.values()])
        ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if value > .64 else "#15263a")
        ax.set(yticks=np.arange(len(models)), yticklabels=[display(m) for m in models],
               xticks=np.arange(len(labels)), xticklabels=[s.replace(": ", "\n") for s in labels], title=caption)
        ax.tick_params(length=0, labelsize=8)
    fig.suptitle(f"Per-class F1 · {title}")
    save_figure(fig, path)


def confusion_plot(name, model, labels, path):
    fig = Figure(figsize=(15, 6.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    counts = [np.asarray(model["cohorts"][c]["confusion_matrix"]) for c in INDEX_FILES]
    maximum = max(m.max() for m in counts)
    for ax, matrix, caption in zip(axes, counts, COHORT_NAMES.values()):
        ax.imshow(matrix, vmin=0, vmax=maximum, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            if value:
                ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=7,
                        color="white" if value > maximum * .64 else "#15263a")
        ax.set(xticks=np.arange(len(labels)), xticklabels=labels, yticks=np.arange(len(labels)),
               yticklabels=labels, xlabel="Predicted class", title=f"{caption} · {matrix.sum():,} rows")
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_ylabel("True class")
    fig.suptitle(f"Confusion counts · {display(name)}")
    save_figure(fig, path)


def convergence(reports, path):
    fig = Figure(figsize=(6 * len(reports), 3.8), layout="constrained")
    axes = fig.subplots(1, len(reports), squeeze=False, sharey=True)[0]
    for ax, (role, report) in zip(axes, reports.items()):
        unit = "epoch" if role == "centralized" else "round"
        history = report["validation_history"]
        steps = [r[unit] for r in history]
        for field, caption, color in zip(("accuracy", "macro_f1"), ("Accuracy", "Macro F1"), COLORS):
            ax.plot(steps, [r[field] for r in history], label=caption, color=color)
        best = report["selection"][unit]
        ax.axvline(best, color=".4", linestyle=":", label=f"Selected {unit} {best}")
        ax.set(title=display(role), xlabel=unit.capitalize(), ylim=(0, 1.02))
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    axes[0].set_ylabel("Validation score")
    fig.suptitle("Validation convergence")
    save_figure(fig, path)


def check_report(report, manifest, manifest_hash):
    role = report["role"]
    run = manifest["runs"][role]
    labels = manifest["class_labels"]
    if (report["format_version"] != 1 or report["manifest_sha256"] != manifest_hash
            or report["class_labels"] != labels or report["cohorts"] != manifest["cohorts"]
            or report["selection"] != run["selection"] or report["models"].keys() != run["models"].keys()):
        raise ValueError(f"Report differs from the frozen definition: {role}")
    for name, model in report["models"].items():
        if model["checkpoint_sha256"] != run["models"][name]["sha256"] or model["cohorts"].keys() != INDEX_FILES.keys():
            raise ValueError(f"Unexpected checkpoint or cohorts: {name}")
        for cohort, scores in model["cohorts"].items():
            counts = np.asarray(scores["confusion_matrix"])
            if (classification_report(counts, labels) != scores
                    or counts.sum(1).tolist() != manifest["cohorts"][cohort]["support"]):
                raise ValueError(f"Inconsistent scores or supports: {name}, {cohort}")


def render(directories, output, manifest_path=DEFAULT_MANIFEST):
    manifest = read_json(manifest_path)
    manifest_hash = _sha256(manifest_path)
    reports, sources = {}, {}
    for directory in directories:
        path = directory / "metrics.json"
        attempt = read_json(directory / "attempt.json")
        if attempt["manifest_sha256"] != manifest_hash or "metrics_sha256" not in attempt:
            raise ValueError(f"Missing scored result from this frozen manifest: {directory}")
        check_hash(path, attempt["metrics_sha256"])
        report = read_json(path)
        check_report(report, manifest, manifest_hash)
        role = report["role"]
        if role != attempt["role"]:
            raise ValueError(f"Run identity differs from the scored attempt: {directory}")
        if role in reports:
            raise ValueError(f"Duplicate evaluation report for {role}")
        reports[role] = report
        sources[role] = {"file": str(path.resolve()), "sha256": attempt["metrics_sha256"]}
    if not reports:
        raise ValueError("At least one evaluation report is required")
    # Use the manifest order even if the command listed federated results first.
    reports = {role: reports[role] for role in manifest["runs"] if role in reports}
    models = {name: report["models"][name] for role, report in reports.items() for name in manifest["runs"][role]["models"]}
    labels = manifest["class_labels"]
    output.mkdir(parents=True, exist_ok=False)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(("model", "cohort", "rows", *SCORES))
        for name, model in models.items():
            for cohort in INDEX_FILES:
                scores = model["cohorts"][cohort]
                table.writerow((name, cohort, scores["rows"], *(scores[key] for key in SCORES)))
    with (output / "per_class.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        fields = ("precision", "recall", "f1", "support")
        table.writerow(("model", "cohort", "class", *fields))
        for name, model in models.items():
            for cohort in INDEX_FILES:
                for label in labels:
                    row = model["cohorts"][cohort]["per_class"][label]
                    table.writerow((name, cohort, label, *(row[key] for key in fields)))
    comparison_bars(models, manifest["experiment"], output / "comparison.png")
    class_f1(models, labels, manifest["experiment"], output / "per_class_f1.png")
    for name, model in models.items():
        confusion_plot(name, model, labels, output / f"confusion_{name}.png")
    convergence(reports, output / "validation_convergence.png")
    _write_json(output / "sources.json", {"manifest_sha256": manifest_hash, "reports": sources})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    try:
        render(args.reports, args.output_dir, args.manifest)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Plotting failed: {exc}", file=sys.stderr)
        return 1
    print(f"Tables and plots: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
