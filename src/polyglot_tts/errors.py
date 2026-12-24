"""Project-specific exceptions."""


class PolyglotTTSError(Exception):
    """Base class for every error raised by this package."""


class UnknownVoiceError(PolyglotTTSError):
    """Raised when a voice id is not in the preset registry."""


class UnsupportedLanguageError(PolyglotTTSError):
    """Raised when a language code is outside the eight target languages."""


class TextTooLongError(PolyglotTTSError):
    """Raised when a synthesis request exceeds the text length limit."""


class NothingToSayError(PolyglotTTSError):
    """Raised when a text has no letter or digit, so there is nothing to speak."""


class SampleRateError(PolyglotTTSError):
    """Raised when a scorer receives audio at the wrong sample rate."""
