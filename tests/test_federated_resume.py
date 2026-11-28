"""Round-boundary recovery, including abrupt process exit and incompatible inputs."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from efids import run_federated as runner
from efids.federated import checkpoint


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if not k.endswith("seconds")}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def test_process_death_mid_round_and_resume_matches_uninterrupted_run(prepared):
    cfg, _ = prepared
    # Sampling fewer clients also exercises Flower's saved client-selection RNG.
    cfg = replace(cfg, federated=replace(cfg.federated, rounds=3, fraction_fit=0.8))
    cfg.source_path.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    reference = runner.run_federated(cfg)
    interrupted = cfg.experiment.runs_dir / "interrupted"
    crash = """
import os, sys
from efids.federated.client import PartitionClient
from efids.run_federated import main
fit = PartitionClient.fit
def interrupt(self, parameters, config):
    result = fit(self, parameters, config)
    if config["model_version"] == 1:
        os._exit(73)
    return result
PartitionClient.fit = interrupt
sys.exit(main(sys.argv[1:]))
"""
    cwd = Path(runner.__file__).resolve().parents[1]
    args = ["--config", str(cfg.source_path)]
    result = subprocess.run([sys.executable, "-c", crash, *args, "--run-dir", str(interrupted)], cwd=cwd)
    assert result.returncode == 73
    saved = torch.load(interrupted / "resume.pt", weights_only=True)
    assert saved["round"] == saved["latest"]["round"] == 1
    assert [r["round"] for r in saved["history"]] == [1]
    # A fresh interpreter resumes using only the files in the run directory.
    subprocess.run([sys.executable, "-m", "efids.run_federated", *args, "--resume", str(interrupted)],
                   cwd=cwd, check=True)
    for filename in ("history.json", "metrics.json"):
        expected, actual = [json.loads((d / filename).read_text()) for d in (reference, interrupted)]
        assert without_timings(actual) == without_timings(expected)
    final = torch.load(interrupted / "resume.pt", weights_only=True)
    expected = torch.load(reference / "resume.pt", weights_only=True)
    assert final["history"][0] == saved["history"][0]
    assert final["python_rng"] == expected["python_rng"]
    assert torch.equal(final["torch_rng"], expected["torch_rng"])
    metrics = json.loads((reference / "metrics.json").read_text())
    for name in ["best_model.pt", "final_model.pt", *metrics["client_checkpoints"].values()]:
        a, b = [torch.load(d / name, weights_only=True) for d in (reference, interrupted)]
        assert a["round"] == b["round"]
        assert a["state_dict"].keys() == b["state_dict"].keys()
        assert all(torch.equal(tensor, b["state_dict"][key]) for key, tensor in a["state_dict"].items())
    summary = json.loads((interrupted / "summary.json").read_text())
    assert summary["resumed_after_round"] == 1 and summary["rounds_completed"] == 3


def test_last_boundary_repairs_interrupted_exports_without_retraining(prepared, monkeypatch):
    cfg, _ = prepared
    out = cfg.experiment.runs_dir / "exports"
    publish = checkpoint.RoundLog.publish

    def crash(log, *, best_changed):
        (out / "history.json").write_text("incomplete")
        raise OSError("interrupted export")

    monkeypatch.setattr(checkpoint.RoundLog, "publish", crash)
    with pytest.raises(OSError, match="interrupted export"):
        runner.run_federated(cfg, benchmark=True, run_dir=out)
    assert not (out / "summary.json").exists()
    monkeypatch.setattr(checkpoint.RoundLog, "publish", publish)
    monkeypatch.setattr(runner, "run_server", lambda *a, **kw: pytest.fail("Replayed completed benchmark"))
    assert runner.run_federated(cfg, resume=out) == out
    assert runner.run_federated(cfg, resume=out) == out
    assert json.loads((out / "summary.json").read_text())["rounds_completed"] == 1
    assert json.loads((out / "history.json").read_text())[0]["round"] == 1
    assert torch.load(out / "best_model.pt", weights_only=True)["round"] == 1


@pytest.mark.parametrize("change", ["config", "partition", "code"])
def test_resume_rejects_incompatible_inputs_before_writing(prepared, monkeypatch, change):
    cfg, _ = prepared
    out = cfg.experiment.runs_dir / "identity"

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before round one")

    monkeypatch.setattr(runner, "run_server", interrupt)
    with pytest.raises(RuntimeError, match="before round one"):
        runner.run_federated(cfg, run_dir=out)
    original = {p.name: p.read_bytes() for p in out.iterdir()}
    if change == "config":
        cfg = replace(cfg, training=replace(cfg.training, learning_rate=0.002))
    elif change == "partition":
        path = cfg.experiment.runs_dir / "s_partition" / "partition_manifest.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        version = checkpoint.code_version()
        monkeypatch.setattr(checkpoint, "code_version", lambda: {**version, "source_sha256": "a" * 64})
    with pytest.raises(ValueError, match=f"{change} differs"):
        runner.run_federated(cfg, resume=out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == original


def test_run_lock_and_new_run_collision(tmp_path, prepared):
    with checkpoint.exclusive_run(tmp_path):
        with pytest.raises(ValueError, match="in use"), checkpoint.exclusive_run(tmp_path):
            pytest.fail("Concurrent trainer acquired the same run directory")
    with checkpoint.exclusive_run(tmp_path):
        pass
    cfg, _ = prepared
    path = cfg.experiment.runs_dir / "existing"
    path.mkdir()
    with pytest.raises(FileExistsError):
        runner.run_federated(cfg, run_dir=path)
    with pytest.raises(ValueError, match="No round-boundary"):
        runner.run_federated(cfg, resume=path)
    assert not list(path.iterdir())


def test_code_version_detects_uncommitted_source_edits_and_additions(tmp_path, monkeypatch):
    package = tmp_path / "efids"
    package.mkdir()
    monkeypatch.setattr(checkpoint, "__file__", str(package / "federated" / "checkpoint.py"))
    source = package / "models.py"
    source.write_bytes(b"width = 64\n")
    first = checkpoint.code_version()
    source.write_bytes(b"width = 128\n")
    second = checkpoint.code_version()
    (package / "new.py").write_bytes(b"")
    third = checkpoint.code_version()
    assert len({v["source_sha256"] for v in (first, second, third)}) == 3


def test_interruption_during_atomic_save_preserves_previous_boundary(tmp_path, monkeypatch):
    path = tmp_path / "resume.pt"
    checkpoint.atomic_save(path, {"round": 1})
    def interrupted_save(value, stream):
        stream.write(b"partial archive")
        raise OSError("write interrupted")
    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="write interrupted"):
        checkpoint.atomic_save(path, {"round": 2})
    assert torch.load(path, weights_only=True) == {"round": 1}
