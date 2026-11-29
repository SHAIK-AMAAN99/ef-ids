"""Publish Step 10 evidence without invoking a trainer, evaluator, server or test."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

from efids.config import PROJECT_ROOT
from efids.data.preprocess import _sha256
from efids.evaluation_manifest import read_json
from scripts.make_results import table


def verification(directory):
    prefix = directory.resolve().relative_to(PROJECT_ROOT).as_posix()

    def link(name, label=None):
        return f"[{label or name}]({prefix}/{name})"

    env = read_json(directory / "environment.json")
    stages = {name: read_json(directory / f"{name}.execution.json")
              for name in ("artifacts", "pytest", "live", "results", "repeat")}
    for name, stage in stages.items():
        if stage["exit_code"] != 0:
            raise ValueError(f"Recorded command failed: {name}")
    checks = [json.loads(line) for line in (directory / "checks.jsonl").read_text().splitlines()]
    pytest_log = (directory / "pytest.stdout.txt").read_text(encoding="utf-8")
    suite = ElementTree.parse(directory / "pytest.xml").getroot().find("testsuite").attrib
    pytest_summary = pytest_log.strip().splitlines()[-1]
    passed = int(suite["tests"]) - sum(int(suite[k]) for k in ("failures", "errors", "skipped"))
    if not re.match(fr"^{passed} passed\b", pytest_summary):
        raise ValueError("Pytest output differs from the JUnit counts")
    digest = _sha256(PROJECT_ROOT / "RESULTS.md")
    for name in ("results", "repeat"):
        if not (directory / f"{name}.stdout.txt").read_text().strip().endswith("SHA-256 " + digest):
            raise ValueError("Published results differ from the two generation records")

    health = read_json(directory / "http/health.response.json")
    metrics = read_json(directory / "http/metrics.response.json")
    selection = read_json(directory / "http/selection.json")
    requests = []
    provenance = []
    for row in selection["rows"]:
        name = row["name"]
        capture = read_json(directory / f"http/{name}.http.json")
        result = read_json(directory / f"http/{name}.response.json")
        if datetime.fromisoformat(selection["recorded_utc"]) >= datetime.fromisoformat(capture["started_utc"]):
            raise ValueError(f"Selection did not precede the request: {name}")
        requests.append([row["ground_truth"], row["filtered_position"], row["prepared_row"], capture["status"],
                         result["predicted_class"], result["status"], f"{result['confidence']:.6f}",
                         f"{result['absolute_error']:.8g}"])
        provenance.append([name.capitalize(), f"`{row['source_csv']}`", row["source_row"],
                           link(f"http/{name}.request.json", "Request"), link(f"http/{name}.http.json", "HTTP"),
                           link(f"http/{name}.response.json", "Full response")])
    historical = []
    for name in ("centralized", "federated_global"):
        checkpoint = metrics["checkpoints"][name]
        validation = metrics["cohorts"]["validation"][name]
        historical.append([name, f"`runs/{checkpoint['run']}/`", f"{checkpoint['unit']} {checkpoint['selected']}",
                           f"{validation['accuracy']:.6f}", f"{validation['macro_f1']:.6f}"])

    sections = ["# EF-IDS verification",
                "**Step 10 did not rerun the full pipeline from raw CSVs through training.** "
                "The approved procedure verified the frozen experiment to preserve the archived runs, checkpoint "
                "selection, evaluation attempts and bundle. The historical preprocessing, partitioning, training, "
                "test metrics, plots and explainer trials come from Steps 3–8. Neither real test cohort was "
                "rescored. The two HTTP predictions below were the only fresh inference on real held-out records.",
                f"Base revision `{env['revision']}`. Evidence directory `{prefix}/`. "
                "The run log records UTC times, commands, exit codes and wall times. The sandbox initially denied "
                "access to the venv's base interpreter before any checks ran. The recorded commands used the same "
                f"project interpreter, `{env['interpreter']}`. {link('run.log', 'Run log')}",
                "## Historical experiment",
                "The baseline trained for 60 epochs. FedAvg completed 20 rounds with all five logical clients and "
                "three local epochs. The selection statistic was the earliest maximum validation macro F1. "
                "Both saved training summaries record `test_evaluated: false`.",
                table(["Model", "Historical training run", "Selected", "Validation accuracy", "Validation macro F1"],
                      historical),
                "Step 7 produced both global-cohort scores for the seven frozen checkpoints. Step 8 built the "
                f"training-only SHAP background, importance plot and round-{health['model']['round']} bundle. "
                "Historic preprocessing stopped on scaled-input overlap and was finalized from verified arrays "
                "and client indices. Exact raw inputs were disjoint across splits. "
                "[Historical metrics and all confusion counts](RESULTS.md) · [Departures and limitations](README.md#departures-and-implementation-choices)",
                "## Fresh artifact checks",
                "\n".join("- " + item["check"] for item in checks),
                "Large-file hashes were streamed. The scaler check computed independent training-only statistics "
                "in bounded chunks and compared the saved transform with every scaled row. The evaluation check "
                "recomputed metrics from existing confusion counts. " + link("checks.jsonl", "Check details and digests"),
                "## Full test suite",
                f"`{pytest_summary}`. JUnit recorded **{suite['failures']} failures, {suite['errors']} errors, "
                f"{suite['skipped']} skipped**. Process exit {stages['pytest']['exit_code']}. "
                f"The command took {stages['pytest']['seconds']:.2f} s including interpreter startup and teardown.",
                "The new integration test used temporary synthetic CSVs and exercised preprocessing, partitioning, "
                "centralized training, two real Flower rounds, checkpoint freeze, evaluation, plots, bundle and "
                "Flask routes. The warning breakdown is in pytest stdout. "
                + " · ".join(link(path) for path in ("pytest.stdout.txt", "pytest.stderr.txt", "pytest.xml")),
                "## Live dashboard",
                "The actual Flask factory ran on a temporary 127.0.0.1 port. A standard-library HTTP client "
                "fetched health and saved metrics, then posted two raw 115-feature records. The application "
                "applied its bundled scaler. The following offsets are zero-based. Source row numbers below "
                "are one-based logical data rows.",
                selection["reason"] + " " + link("http/selection.json", "Timestamped selection and cohort digest"),
                table(["True class", "Filtered offset", "Prepared row", "HTTP", "Prediction", "Status",
                       "Confidence", "Absolute SHAP logit error"], requests),
                table(["Sample", "Raw source", "Source row", "Payload", "Status and headers", "Response"], provenance),
                f"Serving `{health['model']['run']}`, checkpoint SHA-256 `{health['model']['checkpoint_sha256']}`. "
                + " · ".join(link(f"http/{name}.response.json", f"{name.capitalize()} response "
                                  f"(HTTP {read_json(directory / f'http/{name}.http.json')['status']})")
                             for name in ("health", "metrics")),
                "## Report generation and command log",
                f"Two independent invocations generated identical RESULTS.md bytes, SHA-256 `{digest}`. "
                "The second compared its output in memory. Both read the same saved JSON.",
                table(["Command stage", "Started (UTC)", "Elapsed seconds", "Exit", "Execution record"], (
                    [name, row["started_utc"], f"{row['seconds']:.2f}", row["exit_code"],
                     link(f"{name}.execution.json", "Arguments and times")] for name, row in stages.items())),
                "## Versions",
                table(["Runtime or library", "Observed version"], env["versions"].items()),
                link("pip-freeze.txt", "Complete installed package versions") + " · " +
                link("environment.json", "Runtime environment")]
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "VERIFICATION.md")
    args = parser.parse_args()
    document = verification(args.evidence_dir)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(document)
    print(f"{args.output.name} SHA-256 {_sha256(args.output)}")


if __name__ == "__main__":
    main()
