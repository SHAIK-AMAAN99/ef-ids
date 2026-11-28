"""Deduplication, atomic split assignment and exact input-leakage checks."""

import numpy as np
import pytest

from efids.config import load_config
from efids.data.deduplicate import Float32Index, audit_split_overlap, audit_test_input_overlap, canonical_float32, deduplicate, save_test_input_matches
from efids.data.errors import ArtifactError, GlobalSplitError
from efids.data.preprocess import freeze_grouped_split


@pytest.mark.parametrize("collision", [False, True])
def test_raw_float32_duplicates_keep_first_per_label_across_chunks(tmp_path, collision):
    # The first two vectors differ in float64 but are equal at model precision.
    values = np.array([[1, 0], [1 + 1e-8, -0.0], [1, 0], [2, 3], [2, 3], [9, 4]], dtype=np.float64)
    labels = np.array([4, 4, 5, 4, 4, 5], dtype=np.uint8)
    raw = tmp_path / "raw.f32"
    canonical_float32(values).tofile(raw)
    index = Float32Index(tmp_path, 2, sort_rows=2,
                         digest_function=(lambda b: bytes(16)) if collision else None)
    index.append(values[:2])
    index.append(values[2:])
    keep, groups, stats = deduplicate(index, raw, labels, 11)
    assert keep.tolist() == [True, False, True, True, False, True]
    assert groups == [[0, 2]]
    assert stats["removed_rows"] == 2
    assert stats["unique_feature_rows"] == 3
    assert stats["unique_labeled_rows"] == 4
    assert stats["cross_label_source_rows"] == 3
    assert stats["per_class_retained_rows"][4:6] == [2, 2]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["raw.f32"]


def test_canonical_float32_rejects_nonfinite_and_normalizes_zero():
    assert canonical_float32([[0, 1]]).tobytes() == canonical_float32([[-0.0, 1]]).tobytes()
    with pytest.raises(ArtifactError, match="finite inputs"):
        canonical_float32([[np.inf]])


def test_atomic_conflicts_preserve_exact_quotas_coverage_and_reproducibility(tmp_path):
    labels = np.repeat(np.arange(11, dtype=np.uint8), 20)
    groups = [[80, 100], [81, 101]]  # Two TCP/UDP vectors, two labels each.
    config = load_config()
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    report = freeze_grouped_split(labels, groups, config, first)
    assert freeze_grouped_split(labels, groups, config, second) == report
    tags = np.load(first / "split_membership.npy")
    for group in groups:
        assert len(np.unique(tags[group])) == 1
    indices = []
    for name in ("train", "validation", "test"):
        selection = np.load(first / f"{name}_indices.npy")
        np.testing.assert_array_equal(selection, np.load(second / f"{name}_indices.npy"))
        indices.append(selection)
        assert list(report[name].values()) == [16 if name == "train" else 2] * 11
        np.testing.assert_array_equal(np.bincount(labels[selection], minlength=11), list(report[name].values()))
    np.testing.assert_array_equal(np.sort(np.concatenate(indices)), np.arange(len(labels)))
    assert [len(i) for i in indices] == [176, 22, 22]


def test_impossible_atomic_group_fails_instead_of_splitting_it(tmp_path):
    labels = np.repeat(np.arange(11, dtype=np.uint8), 20)
    with pytest.raises(GlobalSplitError, match="Impossible grouped stratified split"):
        freeze_grouped_split(labels, [list(range(20))], load_config(), tmp_path)
    assert not (tmp_path / "train_indices.npy").exists()


@pytest.mark.parametrize("groups", [[[0, 1], [1, 2]], [[0, 0]], [[-1, 2]], [[9999, 2]]])
def test_invalid_atomic_indices_fail_clearly(tmp_path, groups):
    labels = np.repeat(np.arange(11, dtype=np.uint8), 20)
    with pytest.raises(GlobalSplitError, match="invalid or repeated row indices"):
        freeze_grouped_split(labels, groups, load_config(), tmp_path)


@pytest.mark.parametrize("collision", [False, True])
def test_overlap_check_reports_all_split_pairs_and_signed_zero(tmp_path, collision):
    values = np.array([[1, 0], [1, -0.0], [1, 0], [7, 8], [7, 8]], dtype=np.float32)
    tags = np.array([0, 1, 2, 0, 0], dtype=np.uint8)
    path = tmp_path / "X.npy"
    np.save(path, values)
    report = audit_split_overlap(path, tags, tmp_path, 2,
                                 digest_function=(lambda b: bytes(16)) if collision else None)
    assert not report["disjoint"]
    assert report["cross_split_vectors"] == 1
    assert report["cross_split_rows"] == 3
    assert report["unique_vectors"] == 2
    assert all(p == {"vectors": 1, "rows": 2} for p in report["pairs"].values())
    assert [p.name for p in tmp_path.iterdir()] == ["X.npy"]


def test_audit_detects_distinct_raw_inputs_merged_by_scaling_precision(tmp_path):
    # A training mean far from these two adjacent floats causes cancellation.
    from sklearn.preprocessing import StandardScaler

    raw = np.array([[1.0], [np.nextafter(np.float32(1), np.float32(2))], [1e10], [-1e10]], dtype=np.float32)
    tags = np.array([1, 2, 0, 0], dtype=np.uint8)
    # Construct an actual precision collision with an asymmetric training mean.
    scaler = StandardScaler().fit(np.array([[1e10], [2e10]], dtype=np.float32))
    scaled = scaler.transform(raw)
    np.save(tmp_path / "raw.npy", raw)
    np.save(tmp_path / "scaled.npy", scaled)
    assert audit_split_overlap(tmp_path / "raw.npy", tags, tmp_path, 2)["disjoint"]
    report = audit_split_overlap(tmp_path / "scaled.npy", tags, tmp_path, 2)
    assert not report["disjoint"]
    assert report["pairs"]["validation_test"]["vectors"] == 1


def test_model_and_training_defaults_are_unchanged():
    config = load_config()
    assert config.experiment.name == "nbaiot_dedup_raw32"
    assert (config.model.input_dim, config.model.hidden_dims, config.model.output_dim) == (115, (128, 64), 11)
    assert config.training.loss == "cross_entropy"
    assert config.training.learning_rate == 0.001
    assert config.training.batch_size == 256
    assert config.centralized.epochs == 60
    assert (config.federated.rounds, config.federated.local_epochs) == (20, 3)


@pytest.mark.parametrize("collision", [False, True])
def test_test_matches_ignore_labels_include_validation_and_keep_frozen_order(tmp_path, collision):
    import hashlib
    from efids.data.preprocess import CLASS_LABELS

    values = np.array([[1, 0], [1, -0.0], [1, 0], [1, -0.0], [3, 4], [3, 4], [5, 6], [7, 8], [7, 8]], dtype=np.float32)
    labels = np.array([0, 1, 2, 2, 4, 5, 5, 6, 6], dtype=np.uint8)
    tags = np.array([0, 1, 2, 2, 1, 2, 2, 2, 2], dtype=np.uint8)
    test = np.array([8, 3, 5, 2, 6, 7], dtype=np.int64)
    path = tmp_path / "X.npy"
    np.save(path, values)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    report, matches = audit_test_input_overlap(path, tags, test, tmp_path, 2,
                            digest_function=(lambda b: bytes(16)) if collision else None)
    assert not report["disjoint"]
    np.testing.assert_array_equal(matches["matching_training"], [3, 2])
    np.testing.assert_array_equal(matches["matching_validation"], [3, 5, 2])
    np.testing.assert_array_equal(matches["matching_both"], [3, 2])
    np.testing.assert_array_equal(matches["matching_training_or_validation"], [3, 5, 2])
    np.testing.assert_array_equal(matches["excluding_training_or_validation"], [8, 6, 7])
    output = tmp_path / "derived"
    output.mkdir()
    summary = save_test_input_matches(output, matches, labels, CLASS_LABELS)
    assert summary["counts"]["matching_validation"] == 3
    assert summary["per_class_counts"]["matching_training"]["Gafgyt: Junk"] == 2
    assert summary["per_class_counts"]["matching_validation"]["Gafgyt: UDP"] == 1
    for name, filename in summary["index_files"].items():
        np.testing.assert_array_equal(np.load(output / filename), matches[name])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    np.testing.assert_array_equal(test, [8, 3, 5, 2, 6, 7])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["X.npy", "derived"]


@pytest.mark.parametrize("bad", [np.array([1]), np.array([2, 2]), np.array([99]), np.array([2.0])])
def test_matching_indices_require_exact_frozen_test_membership(tmp_path, bad):
    np.save(tmp_path / "X.npy", np.arange(6, dtype=np.float32).reshape(3, 2))
    with pytest.raises(ArtifactError, match="Test ind|Test index"):
        audit_test_input_overlap(tmp_path / "X.npy", np.array([0, 1, 2], dtype=np.uint8), bad, tmp_path, 2)
