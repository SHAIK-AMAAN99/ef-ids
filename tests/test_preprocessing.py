"""IM1 checks on synthetic fixtures; the real dataset is never modified."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from efids.config import DEFAULT_CONFIG_PATH, load_config
from efids.data.audit import DuplicateAuditor, canonical_rows
from efids.data.errors import ArtifactError, DatasetLayoutError, GlobalSplitError, MissingSourceFileError, ResourceError, SchemaError, UnknownLabelError
from efids.data.preprocess import (
    ATTACK_LABELS, CLASS_LABELS, DEVICES, NO_MIRAI, clean_chunk,
    fit_training_scaler, fixed_label_encoder, freeze_global_split,
    inspect_sources, label_for_path, preprocess, verify_prepared,
)
from efids.preprocess import main


def fixture_config(tmp_path, raw_dir):
    document = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    document["experiment"].update(name="fixture", runs_dir=str(tmp_path / "runs"))
    document["data"].update(raw_dir=str(raw_dir), processed_dir=str(tmp_path / "processed"), chunk_size=17)
    path = tmp_path / "fixture.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return load_config(path)


@pytest.fixture
def dataset(tmp_path):
    raw = tmp_path / "raw"
    columns = [f"feature_{i}" for i in range(115)]
    paths = []
    for device in DEVICES:
        directory = raw / device
        directory.mkdir(parents=True)
        paths.append(directory / "benign_traffic.csv")
        for family in ATTACK_LABELS:
            if family == "mirai_attacks" and device in NO_MIRAI:
                continue
            folder = directory / family
            folder.mkdir()
            paths.extend(folder / (name + ".csv") for name in ATTACK_LABELS[family])
    for index, path in enumerate(paths):
        values = np.random.default_rng(index).normal(size=(12, 115))
        pd.DataFrame(values, columns=columns).to_csv(path, index=False)
    (raw / "demonstrate_structure.csv").write_text("ignored\n", encoding="utf-8")
    return raw, paths, columns


def test_layout_and_fixed_class_order(dataset):
    raw, paths, columns = dataset
    sources, actual_columns = inspect_sources(raw)
    assert len(sources) == len(paths)
    assert actual_columns == columns
    assert set(source.label_id for source in sources) == set(range(11))
    assert label_for_path(Path("gafgyt_attacks/scan.csv")) == 3
    assert label_for_path(Path("mirai_attacks/scan.csv")) == 7
    assert label_for_path(Path("gafgyt_attacks/udp.csv")) == 5
    assert label_for_path(Path("mirai_attacks/udp.csv")) == 9
    encoder = fixed_label_encoder()
    np.testing.assert_array_equal(encoder.transform(CLASS_LABELS), np.arange(11))
    np.testing.assert_array_equal(encoder.inverse_transform(np.arange(11)), CLASS_LABELS)


def test_missing_feature_is_a_schema_error(dataset):
    raw, paths, _ = dataset
    frame = pd.read_csv(paths[0]).iloc[:, :-1]
    frame.to_csv(paths[0], index=False)
    with pytest.raises(SchemaError, match="expected 115 features, got 114"):
        inspect_sources(raw)


def test_changed_column_order_is_a_schema_error(dataset):
    raw, paths, _ = dataset
    frame = pd.read_csv(paths[1])
    reordered = [frame.columns[1], frame.columns[0], *frame.columns[2:]]
    frame[reordered].to_csv(paths[1], index=False)
    with pytest.raises(SchemaError, match="column order differs"):
        inspect_sources(raw)


def test_missing_source_file_is_named(dataset):
    raw, paths, _ = dataset
    paths[0].unlink()
    with pytest.raises(MissingSourceFileError, match="Missing source file"):
        inspect_sources(raw)


def test_missing_dataset_folder(tmp_path):
    with pytest.raises(DatasetLayoutError, match="Dataset folder is missing"):
        inspect_sources(tmp_path / "missing")


def test_unknown_label_is_named(dataset):
    raw, paths, _ = dataset
    path = next(path for path in paths if path.parent.name == "gafgyt_attacks")
    (path.parent / "unknown.csv").write_text("unknown\n", encoding="utf-8")
    with pytest.raises(UnknownLabelError, match="Unknown attack"):
        inspect_sources(raw)


def test_non_finite_and_unrepairable_records_are_removed():
    frame = pd.DataFrame(np.ones((6, 115)), dtype=object)
    frame.iloc[1, 0] = np.nan
    frame.iloc[2, 1] = np.inf
    frame.iloc[3, 2] = "not_numeric"
    frame.iloc[4, 3] = 1e100
    values64, values32, keep, reasons = clean_chunk(frame)
    assert keep.tolist() == [True, False, False, False, False, True]
    assert reasons == {"non_numeric": 1, "missing_value": 1, "infinite_value": 1, "float32_overflow": 1}
    assert values32.shape == (2, 115)
    assert values32.dtype == np.float32
    assert values64.dtype == np.float64
    assert np.isfinite(values32).all()


def test_reason_counts_do_not_double_count_records():
    frame = pd.DataFrame([[np.nan, np.inf, "bad"]], dtype=object)
    _, _, keep, reasons = clean_chunk(frame)
    assert not keep.any()
    assert sum(reasons.values()) == 1
    assert reasons["non_numeric"] == 1


def make_split(tmp_path):
    config = fixture_config(tmp_path, tmp_path / "raw")
    labels = np.repeat(np.arange(11, dtype=np.uint8), 10)
    directory = tmp_path / "split"
    directory.mkdir()
    counts = freeze_global_split(labels, config, directory)
    return config, labels, directory, counts


def test_global_split_is_stratified_disjoint_complete_and_reproducible(tmp_path):
    config, labels, directory, counts = make_split(tmp_path)
    indices = [np.load(directory / f"{name}_indices.npy") for name in ("train", "validation", "test")]
    np.testing.assert_array_equal(np.sort(np.concatenate(indices)), np.arange(len(labels)))
    assert len(np.unique(np.concatenate(indices))) == len(labels)
    assert [len(value) for value in indices] == [88, 11, 11]
    for name, selection in zip(("train", "validation", "test"), indices):
        assert set(labels[selection]) == set(range(11))
        assert sum(counts[name].values()) == len(selection)
    second = tmp_path / "second"
    second.mkdir()
    freeze_global_split(labels, config, second)
    for name, selection in zip(("train", "validation", "test"), indices):
        np.testing.assert_array_equal(selection, np.load(second / f"{name}_indices.npy"))


def test_impossible_stratified_split_has_clear_error(tmp_path):
    config = fixture_config(tmp_path, tmp_path / "raw")
    with pytest.raises(GlobalSplitError, match="Every class needs records"):
        freeze_global_split(np.repeat(np.arange(11, dtype=np.uint8), 2), config, tmp_path)


def test_scaler_partial_fit_uses_training_rows_only(tmp_path):
    _, labels, directory, _ = make_split(tmp_path)
    tags = np.load(directory / "split_membership.npy")
    values = np.arange(len(labels) * 115, dtype=np.float32).reshape(-1, 115) / 1000
    values[tags != 0] = 1e6
    raw = tmp_path / "features.f32"
    values.tofile(raw)
    scaler = fit_training_scaler(raw, tags, 115, 7)
    training = values[tags == 0].astype(np.float64)
    np.testing.assert_allclose(scaler.mean_, training.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.var_, training.var(axis=0), rtol=1e-12, atol=1e-12)
    assert int(scaler.n_samples_seen_) == len(training)
    assert not np.allclose(scaler.mean_, values.astype(np.float64).mean(axis=0))


@pytest.mark.parametrize("force_collision", [False, True])
def test_exact_duplicates_conflicts_and_train_test_overlap(tmp_path, force_collision):
    values = np.array([[1, 2], [1, 2], [1, 2], [1, 2], [3, 4], [3, 4], [5, 6], [1 + 1e-8, 2]], dtype=np.float64)
    labels = np.array([0, 0, 1, 1, 0, 0, 2, 0], dtype=np.uint8)
    tags = np.array([0, 2, 2, 1, 0, 0, 2, 2], dtype=np.uint8)
    kwargs = {"digest_function": lambda value: bytes(16)} if force_collision else {}
    auditor = DuplicateAuditor(tmp_path, 2, sort_rows=2, **kwargs)
    auditor.append(values[:3])
    auditor.append(values[3:])
    stats = auditor.finish(labels, tags, 3)
    assert stats["feature_duplicate_groups"] == 2
    assert stats["feature_duplicate_excess_rows"] == 4
    assert stats["labeled_duplicate_groups"] == 3
    assert stats["labeled_duplicate_excess_rows"] == 3
    assert stats["train_test_shared_feature_groups"] == 1
    assert stats["train_test_shared_labeled_groups"] == 1
    assert stats["train_test_identical_feature_pairs"] == 2
    assert stats["train_test_identical_labeled_pairs"] == 1
    assert stats["cross_label_feature_groups"] == 1
    assert stats["cross_label_rows"] == 4
    assert stats["cross_label_pairs"] == 4
    assert stats["unique_feature_rows"] == 4
    assert stats["unique_labeled_rows"] == 5
    assert stats["fingerprint_collision_groups"] == int(force_collision)
    np.testing.assert_array_equal(values[0].astype(np.float32), values[-1].astype(np.float32))


def test_canonical_numeric_equality_handles_signed_zero():
    assert canonical_rows(np.array([[0.0, 1.0]])).tobytes() == canonical_rows(np.array([[-0.0, 1.0]])).tobytes()


def test_preprocessing_writes_verifiable_manifest_and_artifacts(tmp_path, dataset, monkeypatch):
    raw, paths, columns = dataset
    frame = pd.read_csv(paths[0], float_precision="round_trip")
    bad = pd.DataFrame(np.zeros((2, 115)), columns=columns)
    bad.iloc[0, 0] = np.nan
    bad.iloc[1, 0] = np.inf
    pd.concat([frame, bad], ignore_index=True).to_csv(paths[0], index=False)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    config = fixture_config(tmp_path, raw)
    result = preprocess(config)
    manifest = verify_prepared(result.processed_dir)
    assert manifest["source_file_count"] == len(paths)
    assert manifest["input_rows"] == len(paths) * 12 + 2
    assert manifest["accepted_rows"] == len(paths) * 12
    assert manifest["rejected_rows"] == 2
    assert manifest["rejected_by_reason"]["missing_value"] == 1
    assert manifest["rejected_by_reason"]["infinite_value"] == 1
    assert manifest["duplicates"]["removed_rows"] == 0
    assert manifest["split"]["frozen_before_scaler_fit"] is True
    assert manifest["scaler_fit"]["rows"] == manifest["split"]["counts"]["train"]
    assert manifest["resources"]["runtime_seconds"] > 0
    assert manifest["resources"]["peak_memory_bytes"] > 0
    for source in manifest["files"]:
        assert source["sha256"] == before[raw / source["path"]]
        assert source["input_rows"] == source["accepted_rows"] + source["rejected_rows"]
    for label in CLASS_LABELS:
        assert sum(manifest["split"]["per_class_counts"][name][label] for name in ("train", "validation", "test")) == manifest["per_class_counts"][label]
    for name in ("X_raw.npy", "X_scaled.npy"):
        values = np.load(result.processed_dir / name)
        assert values.dtype == np.float32
        assert values.shape == (manifest["accepted_rows"], 115)
        assert np.isfinite(values).all()
    scaler = joblib.load(result.processed_dir / "scaler.pkl")
    encoder = joblib.load(result.processed_dir / "label_encoder.pkl")
    assert scaler.n_features_in_ == 115
    np.testing.assert_array_equal(encoder.classes_, CLASS_LABELS)
    assert json.loads((result.run_dir / "dataset_manifest.json").read_text()) == manifest
    assert (result.run_dir / "resolved_config.yaml").is_file()
    assert not (result.processed_dir / "_scratch").exists()
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    train_path = result.processed_dir / "train_indices.npy"
    frozen_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    monkeypatch.setattr("efids.data.preprocess.fit_training_scaler", lambda *args: pytest.fail("Reused data must not refit the scaler"))
    reused = preprocess(config)
    assert reused.reused
    assert hashlib.sha256(train_path.read_bytes()).hexdigest() == frozen_hash
    with (result.processed_dir / "X_scaled.npy").open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        verify_prepared(result.processed_dir)


def test_no_unapproved_subsampling(tmp_path):
    config = fixture_config(tmp_path, tmp_path / "raw")
    config = replace(config, data=replace(config.data, subsample=100))
    with pytest.raises(ResourceError, match="Subsampling is disabled"):
        preprocess(config)


def test_command_returns_nonzero_for_missing_config(tmp_path):
    assert main(["--config", str(tmp_path / "missing.yaml")]) == 1


def test_end_to_end_dedup_conflicts_scaler_provenance_and_clients(tmp_path, dataset):
    from efids.data.partition import run_partition, validate_client_partition

    raw, paths, columns = dataset
    original = pd.read_csv(paths[0], float_precision="round_trip").iloc[[0]]
    # Duplicate the same benign vector in a second device and within a file.
    second_benign = next(p for p in paths if p.name == "benign_traffic.csv" and p != paths[0])
    for path in (paths[0], second_benign):
        frame = pd.read_csv(path, float_precision="round_trip")
        pd.concat([frame, original, original], ignore_index=True).to_csv(path, index=False)
    # Two vectors with both TCP and UDP labels, repeated across device files.
    conflict = pd.DataFrame(np.full((2, 115), 0.125), columns=columns)
    conflict.iloc[1, 0] = 0.25
    affected = [p for p in paths if p.parent.name == "gafgyt_attacks" and p.stem in {"tcp", "udp"}]
    for path in affected:
        frame = pd.read_csv(path, float_precision="round_trip")
        pd.concat([frame, conflict, conflict], ignore_index=True).to_csv(path, index=False)
    source_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    config = fixture_config(tmp_path, raw)
    config = replace(config, partition=replace(config.partition, min_records=20))
    result = preprocess(config)
    manifest = verify_prepared(result.processed_dir)
    assert manifest["duplicates"]["cross_label_feature_groups"] == 2
    assert manifest["duplicates"]["removed_rows"] == 4 + len(affected) * 4 - 4
    assert manifest["accepted_rows"] == len(paths) * 12 + 4
    assert sum(f["retained_rows"] for f in manifest["files"]) == manifest["accepted_rows"]
    assert sum(f["duplicate_rows_removed"] for f in manifest["files"]) == manifest["duplicate_rows_removed"]
    assert manifest["cleaning_accepted_rows"] == manifest["accepted_rows"] + manifest["duplicate_rows_removed"]
    tags = np.load(result.processed_dir / "split_membership.npy")
    labels = np.load(result.processed_dir / "y.npy")
    values = np.load(result.processed_dir / "X_raw.npy")
    source_ids = np.load(result.processed_dir / "source_file_ids.npy")
    source_rows = np.load(result.processed_dir / "source_row_numbers.npy")
    retained = np.load(result.processed_dir / "retained_source_indices.npy")
    assert np.all(np.diff(retained) > 0)
    # Verify the first benign source row was retained just once, with its provenance.
    matches = np.flatnonzero((values == original.to_numpy(dtype=np.float32)).all(axis=1) & (labels == 0))
    assert len(matches) == 1
    assert source_ids[matches[0]] == 0
    assert source_rows[matches[0]] == 1
    for group in manifest["duplicates"]["conflict_groups"]:
        assert set(group["labels"]) == {4, 5}
        assert len(np.unique(tags[group["row_indices"]])) == 1
    assert all(r["disjoint"] for r in manifest["split_overlap"].values())
    scaler = joblib.load(result.processed_dir / "scaler.pkl")
    training = values[tags == 0].astype(np.float64)
    np.testing.assert_allclose(scaler.mean_, training.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(scaler.var_, training.var(axis=0), atol=1e-12)
    assert int(scaler.n_samples_seen_) == len(training)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.processed_dir.iterdir()}
    report = run_partition(config)
    clients = [np.load(Path(report["output_dir"]) / c["index_file"]) for c in report["clients"]]
    validate_client_partition(clients, np.load(result.processed_dir / "train_indices.npy"), labels)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.processed_dir.iterdir()}
    assert source_hashes == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def test_raw_overlap_preserves_failure_artifacts_and_blocks_partition(tmp_path, dataset, monkeypatch):
    from efids.data.partition import run_partition
    from efids.data.deduplicate import audit_split_overlap

    raw, _, _ = dataset
    config = fixture_config(tmp_path, raw)
    def audit(path, *args):
        report = audit_split_overlap(path, *args)
        if path.name == "X_raw.npy":
            report.update(disjoint=False, cross_split_vectors=1, cross_split_rows=2)
        return report
    monkeypatch.setattr("efids.data.preprocess.audit_split_overlap", audit)
    with pytest.raises(GlobalSplitError, match="Raw float32 inputs overlap across splits"):
        preprocess(config)
    processed = config.data.processed_dir / config.experiment.name
    run = config.experiment.runs_dir / f"{config.experiment.name}_preprocess"
    manifest = json.loads((processed / "dataset_manifest.json").read_text())
    assert manifest["status"] == "failed_raw_overlap"
    assert not manifest["split_overlap"]["raw"]["disjoint"]
    assert manifest["split_overlap"]["raw"]["cross_split_vectors"] == 1
    assert (processed / "scaler.pkl").exists()
    failure = json.loads((run / "failure.json").read_text())
    assert failure["peak_memory_bytes"] > 0
    assert failure["runtime_seconds"] > 0
    with pytest.raises(ArtifactError, match="not complete"):
        run_partition(config)


def test_scaled_overlap_warning_allows_complete_preprocessing_and_partition(tmp_path, dataset, monkeypatch):
    from efids.data.partition import run_partition
    from efids.data.deduplicate import audit_test_input_overlap

    raw, _, _ = dataset
    config = fixture_config(tmp_path, raw)
    config = replace(config, partition=replace(config.partition, min_records=20))
    def audit(*args):
        report, matches = audit_test_input_overlap(*args)
        report.update(disjoint=False, cross_split_vectors=1, cross_split_rows=2)
        return report, matches
    monkeypatch.setattr("efids.data.preprocess.audit_test_input_overlap", audit)
    result = preprocess(config)
    manifest = verify_prepared(result.processed_dir)
    assert manifest["status"] == "complete"
    assert manifest["warnings"][0]["code"] == "ScaledCrossSplitOverlap"
    assert manifest["warnings"][0]["cross_split_vectors"] == 1
    assert manifest["evaluation_protocol"]["required_test_metrics"] == ["full_test", "test_excluding_training_or_validation"]
    assert manifest["split_overlap"]["raw"]["disjoint"]
    assert run_partition(config)["status"] == "complete"


@pytest.fixture
def interrupted_cache(tmp_path, dataset):
    from shutil import copyfile
    from efids.data.finalize import FROZEN_ARRAYS

    raw, _, _ = dataset
    config = fixture_config(tmp_path, raw)
    result = preprocess(config)
    manifest = result.manifest
    proof = {"prepared_artifact_sha256": {name: manifest["artifacts"][name]["sha256"] for name in FROZEN_ARRAYS},
             "files": manifest["files"], "per_split_class_counts": manifest["split"]["per_class_counts"],
             "retained_rows": manifest["accepted_rows"], "split_overlap": manifest["split_overlap"],
             "conflict_groups": manifest["duplicates"]["conflict_groups"]}
    proof_path = tmp_path / "recovery.json"
    proof_path.write_text(json.dumps(proof))
    scaler_path = tmp_path / "saved_scaler.pkl"
    copyfile(result.processed_dir / "scaler.pkl", scaler_path)
    for path in result.processed_dir.iterdir():
        if path.is_file() and path.name not in FROZEN_ARRAYS:
            path.unlink()
    return config, result.processed_dir, proof_path, scaler_path, proof


def test_finalize_verifies_and_preserves_all_saved_arrays(interrupted_cache):
    from efids.data.finalize import finalize_saved

    config, processed, proof_path, scaler_path, proof = interrupted_cache
    result = finalize_saved(config, proof_path, scaler_path)
    manifest = verify_prepared(processed)
    assert manifest["status"] == "complete"
    assert manifest["finalization"]["arrays_and_splits_unchanged"]
    assert manifest["scaler_fit"]["verified_saved_outputs"]
    assert result.manifest == manifest
    for name, digest in proof["prepared_artifact_sha256"].items():
        assert hashlib.sha256((processed / name).read_bytes()).hexdigest() == digest
    assert preprocess(config).reused
    assert finalize_saved(config, proof_path, scaler_path).reused


def test_finalize_refuses_changed_array_before_reading_sources(interrupted_cache, monkeypatch):
    from efids.data.finalize import finalize_saved

    config, processed, proof_path, scaler_path, _ = interrupted_cache
    with (processed / "train_indices.npy").open("ab") as stream:
        stream.write(b"changed")
    monkeypatch.setattr("efids.data.finalize.inspect_sources", lambda *args: pytest.fail("Must reject changed arrays first"))
    with pytest.raises(ArtifactError, match="checksum differs"):
        finalize_saved(config, proof_path, scaler_path)
    assert not (processed / "dataset_manifest.json").exists()


def test_finalize_refuses_changed_config(interrupted_cache):
    from efids.data.finalize import finalize_saved

    config, processed, proof_path, scaler_path, _ = interrupted_cache
    config = replace(config, experiment=replace(config.experiment, seed=43))
    with pytest.raises(ArtifactError, match="resolved config differs"):
        finalize_saved(config, proof_path, scaler_path)
    assert not (processed / "dataset_manifest.json").exists()


def test_finalize_refuses_scaler_not_fit_on_saved_training(interrupted_cache):
    from efids.data.finalize import finalize_saved

    config, processed, proof_path, scaler_path, _ = interrupted_cache
    scaler = joblib.load(scaler_path)
    scaler.mean_[0] += 1
    joblib.dump(scaler, scaler_path)
    with pytest.raises(ArtifactError, match="training-only fit: mean_"):
        finalize_saved(config, proof_path, scaler_path)
    assert not (processed / "dataset_manifest.json").exists()


def relocate_fixture_outputs(config, tmp_path):
    moved = tmp_path / "moved"
    moved.mkdir()
    processed = (tmp_path / "processed").rename(moved / "processed")
    runs = (tmp_path / "runs").rename(moved / "runs")
    return replace(config, data=replace(config.data, processed_dir=processed),
                   experiment=replace(config.experiment, runs_dir=runs),
                   web=replace(config.web, bundle_dir=runs / "fixture_federated" / "bundle"))


def test_reuse_after_relocation_preserves_files_and_checks_settings_and_hashes(tmp_path, dataset):
    from efids.data.finalize import finalize_saved
    from efids.data.partition import run_partition
    from efids.data.unseen import run_unseen_analysis

    config = fixture_config(tmp_path, dataset[0])
    original = preprocess(config)
    run_partition(config)
    run_unseen_analysis(config)
    hashes = {p.relative_to(tmp_path): hashlib.sha256(p.read_bytes()).digest()
              for folder in (config.data.processed_dir, config.experiment.runs_dir)
              for p in folder.rglob("*") if p.is_file()}

    moved = relocate_fixture_outputs(config, tmp_path)
    reused = preprocess(moved)
    assert reused.reused and reused.manifest == original.manifest
    assert reused.processed_dir == moved.data.processed_dir / "fixture"
    assert reused.run_dir == moved.experiment.runs_dir / "fixture_preprocess"
    assert finalize_saved(moved, tmp_path / "recovery.json", tmp_path / "scaler.pkl").reused
    assert Path(run_partition(moved)["output_dir"]) == moved.experiment.runs_dir / "fixture_partition"
    assert Path(run_unseen_analysis(moved)["output_dir"]) == moved.experiment.runs_dir / "fixture_unseen_test"
    moved_root = moved.data.processed_dir.parent
    assert hashes == {p.relative_to(moved_root): hashlib.sha256(p.read_bytes()).digest()
                      for p in moved_root.rglob("*") if p.is_file()}

    changed = replace(moved, data=replace(moved.data, chunk_size=moved.data.chunk_size + 1))
    with pytest.raises(ArtifactError, match="different processing config"):
        preprocess(changed)
    with (reused.processed_dir / "y.npy").open("r+b") as stream:
        stream.seek(-1, 2)
        last_byte = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([last_byte ^ 1]))
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        preprocess(moved)


def test_finalize_relocated_interrupted_cache_checks_full_settings(interrupted_cache, tmp_path):
    from efids.data.finalize import finalize_saved

    config, _, proof_path, scaler_path, proof = interrupted_cache
    moved = relocate_fixture_outputs(config, tmp_path)
    changed = replace(moved, training=replace(moved.training, batch_size=moved.training.batch_size + 1))
    with pytest.raises(ArtifactError, match="resolved config differs"):
        finalize_saved(changed, proof_path, scaler_path)
    result = finalize_saved(moved, proof_path, scaler_path)
    assert result.manifest["status"] == "complete"
    assert result.manifest["finalization"]["frozen_array_sha256"] == proof["prepared_artifact_sha256"]
