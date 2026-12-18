"""docscan: a deterministic, geometry-based document and receipt scanner.

Photo in, rectified top-down scan plus a JSON quality report out.
The pipeline is described in ``scanner.Scanner.scan``; wiring lives in ``factory``.
"""

from docscan.errors import DocscanError, InvalidImageError, UnknownModeError
from docscan.factory import MODES, default_scanner
from docscan.scanner import Scanner
from docscan.types import Detection, Quad, QualityReport, ScanResult, Thresholds

__version__ = "0.1.0"

__all__ = [
    "MODES",
    "Detection",
    "DocscanError",
    "InvalidImageError",
    "Quad",
    "QualityReport",
    "ScanResult",
    "Scanner",
    "Thresholds",
    "UnknownModeError",
    "default_scanner",
]
