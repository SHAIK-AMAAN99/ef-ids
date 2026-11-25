"""Exact model-input comparisons, with frozen data preserved."""

import hashlib

import numpy as np
import pytest

from efids.data.errors import ArtifactError
from efids.data.unseen import find_unseen_test_indices


def test_unseen_ignores_labels_allows_validation_matches_and_keeps_test_duplicates(tmp_path):
    values = np.array([[1, 2], [1, 2], [3, 4], [3, 4], [-0.0, 5], [0.0, 5], [6, 7], [6, 7]], dtype=np.float32)
    tags = np.array([0, 2, 1, 2, 0, 2, 2, 2], dtype=np.uint8)
    test = np.array([7, 1, 3, 5, 6], dtype=np.int64)
    path = tmp_path / "X.npy"
    np.save(path, values)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = find_unseen_test_indices(path, tags, test, scratch, sort_rows=2)
    np.testing.assert_array_equal(result, [7, 3, 6])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    np.testing.assert_array_equal(test, [7, 1, 3, 5, 6])
    assert not list(scratch.iterdir())


def test_float32_rounding_match_is_excluded(tmp_path):
    values = np.array([[1.0, 2], [1.0 + 1e-8, 2]], dtype=np.float32)
    np.save(tmp_path / "X.npy", values)
    result = find_unseen_test_indices(tmp_path / "X.npy", np.array([0, 2]), np.array([1]), tmp_path, sort_rows=1)
    assert len(result) == 0


def test_absent_training_match_keeps_all_test_rows(tmp_path):
    values = np.array([[1, 2], [1, 2]], dtype=np.float32)
    np.save(tmp_path / "X.npy", values)
    result = find_unseen_test_indices(tmp_path / "X.npy", np.array([1, 2]), np.array([1]), tmp_path)
    np.testing.assert_array_equal(result, [1])


def test_incorrect_test_membership_is_rejected(tmp_path):
    np.save(tmp_path / "X.npy", np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ArtifactError, match="frozen test membership"):
        find_unseen_test_indices(tmp_path / "X.npy", np.array([0, 2]), np.array([0]), tmp_path)
