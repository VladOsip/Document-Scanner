"""Exceptions for genuinely invalid input.

"Could not find the document" is *not* an error: it is a normal result with
``Detection.is_fallback = True``. Exceptions are reserved for input the tool
cannot work with at all.
"""


class DocscanError(Exception):
    """Base class for every error docscan raises on purpose."""


class InvalidImageError(DocscanError, ValueError):
    """The input is unreadable, not an image, or has an unusable shape."""


class UnknownModeError(DocscanError, ValueError):
    """The requested enhancement mode is not registered."""
