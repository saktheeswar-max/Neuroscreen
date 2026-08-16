"""Service-layer exceptions mapped to HTTP responses in API routes."""


class PatientAlreadyExistsError(Exception):
    """Raised when attempting to create a patient with a duplicate ID."""


class PatientNotFoundError(Exception):
    """Raised when a patient record cannot be found."""
