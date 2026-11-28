"""Exact raw-float32 deduplication and split-overlap checks with bounded memory."""

from __future__ import annotations

import hashlib
import heapq
import itertools
import sqlite3
from pathlib import Path

import numpy as np

from efids.data.audit import HASH_DTYPE, SORT_ROWS
from efids.data.errors import ArtifactError


def canonical_float32(values):
    """Numeric float32 equality: normalize signed zero, retain all other bits."""
    result = np.array(values, dtype="<f4", order="C", copy=True)
    if not np.isfinite(result).all():
        raise ArtifactError("Float32 equality requires finite inputs")
    result[result == 0] = 0.0
    return result


class Float32Index:
    """Externally sort fingerprints; verify complete bytes on every hash match.

    A true fingerprint collision spills to SQLite instead of keeping an
    unbounded dictionary in RAM. Hashes alone never decide vector equality.
    """

    def __init__(self, directory: Path, n_features: int, *, sort_rows=SORT_ROWS,
                 digest_function=None):
        self.directory = directory
        self.n_features = n_features
        self.sort_rows = sort_rows
        self.digest = digest_function or (lambda b: hashlib.blake2b(b, digest_size=16).digest())
        self.path = directory / "fingerprints.bin"
        self.stream = self.path.open("wb")
        self.rows = 0

    def append(self, values):
        canonical = canonical_float32(values)
        if canonical.ndim != 2 or canonical.shape[1] != self.n_features:
            raise ArtifactError("Fingerprint input has the wrong feature shape")
        records = np.empty(len(canonical), dtype=HASH_DTYPE)
        for i, row in enumerate(canonical):
            records[i] = (np.void(self.digest(row.tobytes())), self.rows + i)
        records.tofile(self.stream)
        self.rows += len(canonical)

    def close(self):
        self.stream.close()

    @staticmethod
    def _records(path):
        with path.open("rb") as stream:
            while True:
                block = np.fromfile(stream, dtype=HASH_DTYPE, count=4096)
                if not len(block):
                    return
                for record in block:
                    yield record["digest"].tobytes(), int(record["row_id"])

    def groups(self, raw_path, categories, n_categories, logger=None, *, target_category=None):
        """Yield (first source index per category, copy counts) for exact vectors.

        raw_path is a headerless float32 file in source order. Category can be
        a label (deduplication) or split ID (overlap auditing).
        """
        self.close()
        if target_category is not None and not 0 <= target_category < n_categories:
            raise ArtifactError("Invalid target category for exact equality groups")
        if len(categories) != self.rows:
            raise ArtifactError("Fingerprint and category row counts differ")
        runs = []
        with self.path.open("rb") as stream:
            while True:
                block = np.fromfile(stream, dtype=HASH_DTYPE, count=self.sort_rows)
                if not len(block):
                    break
                block.sort(order=["digest", "row_id"])
                path = self.directory / f"sort-{len(runs):04d}.bin"
                block.tofile(path)
                runs.append(path)
        self.path.unlink()
        readers = [self._records(path) for path in runs]
        merged = heapq.merge(*readers)
        collision_path = self.directory / "collisions.sqlite"
        connection = None
        processed = 0
        next_notice = 1_000_000
        try:
            with raw_path.open("rb") as source:
                def row_key(row_id):
                    source.seek(row_id * self.n_features * 4)
                    value = source.read(self.n_features * 4)
                    if len(value) != self.n_features * 4:
                        raise ArtifactError("Incomplete float32 equality cache")
                    # The stored cache may preserve a negative zero.
                    row = np.frombuffer(value, dtype="<f4")
                    return canonical_float32(row).tobytes() if (row == 0).any() else value

                for _, group in itertools.groupby(merged, key=lambda r: r[0]):
                    first = next(group)[1]
                    firsts = np.full(n_categories, -1, dtype=np.int64)
                    counts = np.zeros(n_categories, dtype=np.int64)
                    category = int(categories[first])
                    firsts[category], counts[category] = first, 1
                    target_rows = [first] if category == target_category else []
                    second = next(group, None)
                    size = 1
                    spilled = False
                    if second is not None:
                        key = row_key(first)
                        for _, row_id in itertools.chain([second], group):
                            other = row_key(row_id)
                            category = int(categories[row_id])
                            size += 1
                            if not spilled and key == other:
                                if not counts[category]:
                                    firsts[category] = row_id
                                counts[category] += 1
                                if category == target_category:
                                    target_rows.append(row_id)
                                continue
                            if not spilled:
                                if connection is None:
                                    connection = sqlite3.connect(collision_path)
                                    connection.execute("PRAGMA cache_size=-16384")
                                    connection.execute("CREATE TABLE bucket (features BLOB, category INTEGER, first_id INTEGER, n INTEGER, PRIMARY KEY(features,category)) WITHOUT ROWID")
                                    if target_category is not None:
                                        connection.execute("CREATE TABLE targets (features BLOB, row_id INTEGER PRIMARY KEY)")
                                for c in np.flatnonzero(counts):
                                    connection.execute("INSERT INTO bucket VALUES (?,?,?,?)", (key, int(c), int(firsts[c]), int(counts[c])))
                                if target_category is not None:
                                    connection.executemany("INSERT INTO targets VALUES (?,?)", ((key, r) for r in target_rows))
                                    target_rows.clear()
                                spilled = True
                            connection.execute("INSERT INTO bucket VALUES (?,?,?,1) ON CONFLICT(features,category) DO UPDATE SET first_id=min(first_id,excluded.first_id),n=n+1", (other, category, row_id))
                            if category == target_category:
                                connection.execute("INSERT INTO targets VALUES (?,?)", (other, row_id))
                    if spilled:
                        query = connection.execute("SELECT features,category,first_id,n FROM bucket ORDER BY features")
                        for exact_key, exact in itertools.groupby(query, key=lambda r: r[0]):
                            exact_firsts = np.full(n_categories, -1, dtype=np.int64)
                            exact_counts = np.zeros(n_categories, dtype=np.int64)
                            for _, c, row_id, count in exact:
                                exact_firsts[c], exact_counts[c] = row_id, count
                            if target_category is None:
                                yield exact_firsts, exact_counts
                            else:
                                targets = np.fromiter((r[0] for r in connection.execute("SELECT row_id FROM targets WHERE features=? ORDER BY row_id", (exact_key,))), dtype=np.int64)
                                yield exact_firsts, exact_counts, targets
                        connection.execute("DELETE FROM bucket")
                        if target_category is not None:
                            connection.execute("DELETE FROM targets")
                        connection.commit()
                    else:
                        if target_category is None:
                            yield firsts, counts
                        else:
                            yield firsts, counts, np.asarray(target_rows, dtype=np.int64)
                    processed += size
                    if logger and processed >= next_notice:
                        logger.info("Exact float32 groups: %s/%s rows checked", processed, self.rows)
                        next_notice = processed + 1_000_000
        finally:
            merged.close()
            for reader in readers:
                reader.close()
            if connection is not None:
                connection.close()
            for path in runs + [collision_path]:
                if path.exists():
                    path.unlink()


def deduplicate(index, raw_path, labels, n_classes, logger=None):
    """Keep the first occurrence of each (raw float32 vector, label)."""
    keep = np.zeros(len(labels), dtype=bool)
    conflicts = []
    unique_vectors = 0
    counts = np.zeros(n_classes, dtype=np.int64)
    original = np.bincount(labels, minlength=n_classes)
    cross_label_source_rows = 0
    for firsts, copies in index.groups(raw_path, labels, n_classes, logger):
        representatives = firsts[firsts >= 0]
        keep[representatives] = True
        counts += copies > 0
        unique_vectors += 1
        if len(representatives) > 1:
            conflicts.append(representatives.tolist())
            cross_label_source_rows += int(copies.sum())
    stats = {
        "comparison": "raw features cast to float32 before scaling; signed zeros equal",
        "scope": "all devices and classes; one representative per (vector,label)",
        "representative": "first accepted source row in documented device/file order",
        "input_rows": len(labels), "unique_feature_rows": unique_vectors,
        "unique_labeled_rows": int(keep.sum()), "removed_rows": int((~keep).sum()),
        "per_class_input_rows": original.tolist(), "per_class_retained_rows": counts.tolist(),
        "cross_label_feature_groups": len(conflicts),
        "cross_label_source_rows": cross_label_source_rows,
        "cross_label_retained_rows": sum(map(len, conflicts)),
    }
    return keep, conflicts, stats


def audit_split_overlap(path, tags, directory, chunk_size, logger=None, *, digest_function=None):
    """Independently check all three split pairs on final float32 inputs."""
    return _audit_split_overlap(path, tags, directory, chunk_size, logger,
                                digest_function=digest_function)[0]


def audit_test_input_overlap(path, tags, test_indices, directory, chunk_size, logger=None,
                             *, digest_function=None):
    """Return the audit and exact test matches, retaining frozen test order."""
    return _audit_split_overlap(path, tags, directory, chunk_size, logger,
                                digest_function=digest_function, test_indices=test_indices)


def _audit_split_overlap(path, tags, directory, chunk_size, logger=None, *, digest_function=None,
                         test_indices=None):
    if tags.ndim != 1 or tags.dtype.kind not in "iu" or not np.isin(tags, [0, 1, 2]).all():
        raise ArtifactError("Invalid split membership for equality audit")
    train_matches = validation_matches = None
    if test_indices is not None:
        if test_indices.ndim != 1 or test_indices.dtype.kind not in "iu":
            raise ArtifactError("Test indices must be a one-dimensional integer array")
        if len(test_indices) and (test_indices.min() < 0 or test_indices.max() >= len(tags)):
            raise ArtifactError("Test index is outside the dataset")
        selected = np.zeros(len(tags), dtype=bool)
        selected[test_indices] = True
        if int(selected.sum()) != len(test_indices) or not np.array_equal(selected, tags == 2):
            raise ArtifactError("Test indices must equal the frozen test membership")
        train_matches = np.zeros(len(tags), dtype=bool)
        validation_matches = np.zeros(len(tags), dtype=bool)
    header = np.load(path, mmap_mode="r", allow_pickle=False)
    shape, offset, dtype, c_order = header.shape, header.offset, header.dtype, header.flags.c_contiguous
    header._mmap.close()
    if len(shape) != 2 or dtype != np.float32 or shape[0] != len(tags) or not c_order:
        raise ArtifactError("Overlap audit requires aligned float32 features and split tags")
    raw_path = directory / "audit.f32"
    index = Float32Index(directory, shape[1], digest_function=digest_function)
    try:
        # Sequential reads keep the working set bounded; mapping the whole
        # feature matrix can retain gigabytes of recently touched file pages.
        with path.open("rb") as source, raw_path.open("wb") as stream:
            source.seek(offset)
            for start in range(0, shape[0], chunk_size):
                rows = min(chunk_size, shape[0] - start)
                block = np.fromfile(source, dtype=np.float32, count=rows * shape[1])
                if block.size != rows * shape[1]:
                    raise ArtifactError("Incomplete feature array during overlap audit")
                canonical = canonical_float32(block.reshape(-1, shape[1]))
                canonical.tofile(stream)
                index.append(canonical)
        pairs = {name: {"vectors": 0, "rows": 0} for name in ("train_validation", "train_test", "validation_test")}
        overlaps = shared_rows = unique_vectors = 0
        examples = []
        for group in index.groups(raw_path, tags, 3, logger,
                                  target_category=2 if test_indices is not None else None):
            firsts, counts = group[:2]
            if test_indices is not None and counts[2]:
                targets = group[2]
                if counts[0]:
                    train_matches[targets] = True
                if counts[1]:
                    validation_matches[targets] = True
            unique_vectors += 1
            if int((counts > 0).sum()) > 1:
                overlaps += 1
                shared_rows += int(counts.sum())
                if len(examples) < 20:
                    examples.append({"first_row_indices": firsts.tolist(), "split_row_counts": counts.tolist()})
            for name, (a, b) in zip(pairs, ((0, 1), (0, 2), (1, 2))):
                if counts[a] and counts[b]:
                    pairs[name]["vectors"] += 1
                    pairs[name]["rows"] += int(counts[a] + counts[b])
        report = {"comparison": "exact numeric float32; signed zeros equal; labels ignored",
                "audited_rows": shape[0], "unique_vectors": unique_vectors,
                "cross_split_vectors": overlaps, "cross_split_rows": shared_rows,
                "pairs": pairs, "examples": examples, "disjoint": overlaps == 0}
        matches = None
        if test_indices is not None:
            union = train_matches | validation_matches
            matches = {
                "matching_training": test_indices[train_matches[test_indices]],
                "matching_validation": test_indices[validation_matches[test_indices]],
                "matching_both": test_indices[(train_matches & validation_matches)[test_indices]],
                "matching_training_or_validation": test_indices[union[test_indices]],
                "excluding_training_or_validation": test_indices[~union[test_indices]],
            }
        return report, matches
    finally:
        index.close()
        raw_path.unlink(missing_ok=True)


TEST_MATCH_FILES = {
    "matching_training": "test_matches_training_indices.npy",
    "matching_validation": "test_matches_validation_indices.npy",
    "matching_training_or_validation": "test_matches_training_or_validation_indices.npy",
    "excluding_training_or_validation": "test_excluding_training_or_validation_indices.npy",
}


def save_test_input_matches(directory, matches, labels, class_labels):
    """Save derived indices only; report inclusive counts for each comparison."""
    for name, filename in TEST_MATCH_FILES.items():
        path = directory / filename
        values = np.asarray(matches[name], dtype=np.int64)
        if path.exists():
            if not np.array_equal(np.load(path, allow_pickle=False), values):
                raise ArtifactError(f"Existing test-match indices differ: {path}")
        else:
            np.save(path, values, allow_pickle=False)
    return {
        "comparison": "exact scaled float32 input equality; signed zeros equal; labels ignored",
        "index_space": "row offsets into the prepared arrays",
        "ordering": "frozen test_indices.npy order",
        "index_files": TEST_MATCH_FILES.copy(),
        "counts": {name: len(indices) for name, indices in matches.items()},
        "per_class_counts": {
            name: {label: int(n) for label, n in zip(class_labels, np.bincount(labels[indices], minlength=len(class_labels)))}
            for name, indices in matches.items()
        },
        "evaluation_protocol": {
            "required_test_metrics": ["full_test", "test_excluding_training_or_validation"],
            "full_test_indices": "test_indices.npy",
            "filtered_test_indices": TEST_MATCH_FILES["excluding_training_or_validation"],
            "same_global_test_subsets_for": ["centralized", "federated_global", "each_client"],
        },
    }


def scaled_overlap_warnings(report):
    if report["disjoint"]:
        return []
    return [{"code": "ScaledCrossSplitOverlap", "cross_split_vectors": report["cross_split_vectors"],
             "cross_split_rows": report["cross_split_rows"],
             "message": "Scaled collisions retained by user decision; report full and filtered test metrics."}]
