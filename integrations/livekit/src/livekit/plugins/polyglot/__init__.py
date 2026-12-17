"""LiveKit Agents TTS plugin for the Polyglot TTS Lab streaming server."""

from .tts import DEFAULT_MODEL, DEFAULT_PROVIDER, TTS, split_text
from .version import __version__

__all__ = ["TTS", "DEFAULT_MODEL", "DEFAULT_PROVIDER", "split_text", "__version__"]
