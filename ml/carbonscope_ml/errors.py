"""Exception types used across the ML module.

The backend catches these and maps them to HTTP status codes (see ml/README.md).
"""


class ParcelValidationError(ValueError):
    """The request or parcel GeoJSON is invalid. `errors` lists every problem found."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class ModelNotAvailableError(RuntimeError):
    """The trained model file is missing. Train the model first."""


class ModelFormatError(RuntimeError):
    """The model file exists but is not a valid CarbonScope model bundle."""


class FeatureMismatchError(ValueError):
    """Feature names or their order differ between training and inference."""


class TrainingDataError(ValueError):
    """Training data is empty, has unknown labels, or has too few samples per class."""


class EarthEngineError(RuntimeError):
    """Earth Engine is not installed, not initialised, or a request to it failed."""


class MLServiceError(RuntimeError):
    """Satellite data or model inference failed. The message is safe to show to users."""
