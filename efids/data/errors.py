"""Named errors for the preprocessing command."""


class PreprocessingError(ValueError):
    """A preprocessing input or artifact is invalid."""


class DatasetLayoutError(PreprocessingError):
    pass


class MissingSourceFileError(DatasetLayoutError):
    pass


class UnknownLabelError(DatasetLayoutError):
    pass


class SchemaError(PreprocessingError):
    pass


class CSVReadError(PreprocessingError):
    pass


class GlobalSplitError(PreprocessingError):
    pass


class ArtifactError(PreprocessingError):
    pass


class ResourceError(PreprocessingError):
    pass


class PartitionError(PreprocessingError):
    """The frozen training set cannot satisfy the client partition requirements."""
