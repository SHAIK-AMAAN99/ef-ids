"""Command entry point: python -m efids.preprocess --config <path>."""

import argparse
import logging
import sys

from efids.config import ConfigError, DEFAULT_CONFIG_PATH, load_config
from efids.data.errors import PreprocessingError
from efids.data.preprocess import CLASS_LABELS, preprocess


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess all N-BaIoT records and freeze the global split")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--finalize-saved", action="store_true", help="Verify and finalize a saved incomplete experiment without changing any arrays or splits")
    parser.add_argument("--verification-report", help="JSON diagnostic report containing the saved array hashes")
    parser.add_argument("--saved-scaler", help="Previously reconstructed scaler to verify against training rows and saved scaled values")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logger = logging.getLogger("efids.preprocess")
    try:
        config = load_config(args.config)
        if args.finalize_saved:
            if not args.verification_report or not args.saved_scaler:
                raise ConfigError("--finalize-saved requires --verification-report and --saved-scaler")
            from efids.data.finalize import finalize_saved
            result = finalize_saved(config, args.verification_report, args.saved_scaler, logger)
        else:
            if args.verification_report or args.saved_scaler:
                raise ConfigError("Recovery arguments require --finalize-saved")
            result = preprocess(config, logger)
    except (ConfigError, PreprocessingError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 1
    except Exception:
        logger.exception("Unexpected preprocessing failure")
        return 1
    manifest = result.manifest
    print(f"{'REUSED' if result.reused else 'COMPLETED'} preprocessing: sources={manifest['source_file_count']} input={manifest['input_rows']} accepted={manifest['accepted_rows']} rejected={manifest['rejected_rows']}")
    print(f"Deduplicated before splitting: removed={manifest['duplicates']['removed_rows']} conflicting_vectors={manifest['duplicates']['cross_label_feature_groups']}")
    print(f"Cross-split vectors: raw_float32={manifest['split_overlap']['raw']['cross_split_vectors']} scaled_float32={manifest['split_overlap']['scaled']['cross_split_vectors']}")
    counts = manifest["test_input_overlap"]["counts"]
    print(f"Test matches: training={counts['matching_training']} validation={counts['matching_validation']} both={counts['matching_both']} union={counts['matching_training_or_validation']} filtered_test={counts['excluding_training_or_validation']}")
    print("Class | Total | Train | Validation | Test")
    for label in CLASS_LABELS:
        counts = [manifest["split"]["per_class_counts"][name][label] for name in ("train", "validation", "test")]
        print(f"{label} | {manifest['per_class_counts'][label]} | {counts[0]} | {counts[1]} | {counts[2]}")
    resources = manifest["resources"]
    print(f"Recorded pipeline runtime={resources['runtime_seconds']:.3f}s peak_memory={resources['peak_memory_bytes']} bytes")
    print(f"Artifacts: {result.processed_dir}")
    print(f"Manifest and log: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
