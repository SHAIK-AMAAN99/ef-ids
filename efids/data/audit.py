"""Bounded-memory, collision-checked auditing of exact numeric duplicates."""

from __future__ import annotations

import hashlib
import heapq
import itertools
import logging
import sqlite3
from pathlib import Path

import numpy as np


HASH_DTYPE = np.dtype([("digest", "V16"), ("row_id", "<i8")])
SORT_ROWS = 250_000


def canonical_rows(values: np.ndarray) -> np.ndarray:
    """Use little-endian float64 numeric equality, including -0 == +0."""
    result = np.array(values, dtype="<f8", order="C", copy=True)
    result[result == 0] = 0.0
    return result


class DuplicateAuditor:
    """Spool canonical values and sort short fingerprints on disk.

    Every repeated fingerprint is checked against complete canonical feature
    bytes. Hash collisions are resolved in a disk-backed SQLite bucket, so a
    digest match alone never establishes an exact duplicate.
    """

    def __init__(self, directory: Path, n_features: int, *, sort_rows=SORT_ROWS,
                 digest_function=None):
        self.directory = directory
        self.n_features = n_features
        self.sort_rows = sort_rows
        self.digest_function = digest_function or (
            lambda value: hashlib.blake2b(value, digest_size=16).digest()
        )
        self.canonical_path = directory / "canonical.f64"
        self.hash_path = directory / "fingerprints.bin"
        self._canonical = self.canonical_path.open("wb")
        self._hashes = self.hash_path.open("wb")
        self.rows = 0

    def append(self, values: np.ndarray) -> None:
        canonical = canonical_rows(values)
        canonical.tofile(self._canonical)
        records = np.empty(len(values), dtype=HASH_DTYPE)
        for index, row in enumerate(canonical):
            records[index] = (np.void(self.digest_function(row.tobytes())), self.rows + index)
        records.tofile(self._hashes)
        self.rows += len(values)

    def close(self) -> None:
        self._canonical.close()
        self._hashes.close()

    @staticmethod
    def _records(path):
        with path.open("rb") as stream:
            while True:
                block = np.fromfile(stream, dtype=HASH_DTYPE, count=4096)
                if not len(block):
                    break
                for record in block:
                    yield record["digest"].tobytes(), int(record["row_id"])

    def finish(self, labels: np.ndarray, split_tags: np.ndarray, n_classes: int,
               logger: logging.Logger | None = None) -> dict:
        self.close()
        runs = []
        with self.hash_path.open("rb") as stream:
            while True:
                block = np.fromfile(stream, dtype=HASH_DTYPE, count=self.sort_rows)
                if not len(block):
                    break
                block.sort(order=["digest", "row_id"])
                path = self.directory / f"hash-sort-{len(runs):04d}.bin"
                block.tofile(path)
                runs.append(path)
        self.hash_path.unlink()
        stats = dict.fromkeys([
            "feature_duplicate_groups", "feature_duplicate_excess_rows",
            "labeled_duplicate_groups", "labeled_duplicate_excess_rows",
            "train_test_shared_feature_groups", "train_test_shared_feature_rows",
            "train_test_shared_labeled_groups", "train_test_shared_labeled_rows",
            "train_test_identical_feature_pairs", "train_test_identical_labeled_pairs",
            "cross_label_feature_groups", "cross_label_rows", "cross_label_pairs",
            "fingerprint_collision_groups",
        ], 0)

        def accumulate(counts):
            label_counts = counts.sum(axis=1)
            split_counts = counts.sum(axis=0)
            total = int(label_counts.sum())
            if total < 2:
                return
            stats["feature_duplicate_groups"] += 1
            stats["feature_duplicate_excess_rows"] += total - 1
            stats["labeled_duplicate_groups"] += int((label_counts > 1).sum())
            stats["labeled_duplicate_excess_rows"] += int(np.maximum(label_counts - 1, 0).sum())
            train, _, test = (int(value) for value in split_counts)
            if train and test:
                stats["train_test_shared_feature_groups"] += 1
                stats["train_test_shared_feature_rows"] += train + test
                stats["train_test_identical_feature_pairs"] += train * test
            shared = (counts[:, 0] > 0) & (counts[:, 2] > 0)
            stats["train_test_shared_labeled_groups"] += int(shared.sum())
            stats["train_test_shared_labeled_rows"] += int(counts[shared, 0].sum() + counts[shared, 2].sum())
            stats["train_test_identical_labeled_pairs"] += sum(
                int(a) * int(b) for a, b in zip(counts[:, 0], counts[:, 2])
            )
            if int((label_counts > 0).sum()) > 1:
                stats["cross_label_feature_groups"] += 1
                stats["cross_label_rows"] += total
                stats["cross_label_pairs"] += (total * total - sum(int(n) ** 2 for n in label_counts)) // 2

        connection = None
        collision_path = self.directory / "hash-collisions.sqlite"
        processed = 0
        next_notice = 1_000_000
        readers = [self._records(path) for path in runs]
        merged = heapq.merge(*readers)
        try:
            with self.canonical_path.open("rb") as canonical_stream:
                def row_key(row_id):
                    canonical_stream.seek(row_id * self.n_features * 8)
                    value = canonical_stream.read(self.n_features * 8)
                    if len(value) != self.n_features * 8:
                        raise OSError("Incomplete canonical duplicate audit data")
                    return value

                for _, group in itertools.groupby(merged, key=lambda record: record[0]):
                    first = next(group)[1]
                    second_record = next(group, None)
                    if second_record is None:
                        processed += 1
                    else:
                        first_key = row_key(first)
                        counts = np.zeros((n_classes, 3), dtype=np.int64)
                        counts[int(labels[first]), int(split_tags[first])] += 1
                        spilled = False
                        group_size = 1
                        for _, row_id in itertools.chain([second_record], group):
                            key = row_key(row_id)
                            label, split = int(labels[row_id]), int(split_tags[row_id])
                            group_size += 1
                            if not spilled and key == first_key:
                                counts[label, split] += 1
                                continue
                            if not spilled:
                                if connection is None:
                                    connection = sqlite3.connect(collision_path)
                                    connection.execute("PRAGMA cache_size=-16384")
                                    connection.execute("CREATE TABLE bucket (features BLOB, label INTEGER, split INTEGER, n INTEGER, PRIMARY KEY(features,label,split)) WITHOUT ROWID")
                                for old_label, old_split in zip(*np.nonzero(counts)):
                                    connection.execute("INSERT INTO bucket VALUES (?,?,?,?)", (first_key, int(old_label), int(old_split), int(counts[old_label, old_split])))
                                stats["fingerprint_collision_groups"] += 1
                                spilled = True
                            connection.execute("INSERT INTO bucket VALUES (?,?,?,1) ON CONFLICT(features,label,split) DO UPDATE SET n=n+1", (key, label, split))
                        if spilled:
                            query = connection.execute("SELECT features,label,split,n FROM bucket ORDER BY features")
                            for _, bucket in itertools.groupby(query, key=lambda row: row[0]):
                                exact_counts = np.zeros((n_classes, 3), dtype=np.int64)
                                for _, label, split, count in bucket:
                                    exact_counts[label, split] = count
                                accumulate(exact_counts)
                            connection.execute("DELETE FROM bucket")
                            connection.commit()
                        else:
                            accumulate(counts)
                        processed += group_size
                    if logger and processed >= next_notice:
                        logger.info("Duplicate audit: %s/%s records checked", processed, self.rows)
                        next_notice = processed + 1_000_000
        finally:
            # Closing merged readers also releases Windows file handles before unlink.
            merged.close()
            for reader in readers:
                reader.close()
            if connection is not None:
                connection.close()
            for path in runs + [self.canonical_path, collision_path]:
                if path.exists():
                    path.unlink()
        stats.update({
            "audited_rows": self.rows,
            "unique_feature_rows": self.rows - stats["feature_duplicate_excess_rows"],
            "unique_labeled_rows": self.rows - stats["labeled_duplicate_excess_rows"],
            "removed_rows": 0,
            "comparison": "numeric float64 before float32 conversion; -0 equals +0",
            "scope": "all accepted records; identical labeled rows include the class ID",
            "excess_definition": "sum(group_size - 1); shared-row counts include train and test members only",
        })
        return stats
