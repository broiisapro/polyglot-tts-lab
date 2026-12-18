"""LiveKit Agents TTS plugin for the Polyglot TTS Lab streaming server."""

from livekit.agents import Plugin
from livekit.agents.log import logger

from .tts import DEFAULT_MODEL, DEFAULT_PROVIDER, TTS, split_text
from .version import __version__

__all__ = [
    "PolyglotPlugin",
    "TTS",
    "DEFAULT_MODEL",
    "DEFAULT_PROVIDER",
    "split_text",
    "__version__",
]


class PolyglotPlugin(Plugin):
    """LiveKit Agents plugin metadata for the Polyglot TTS plugin."""

    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(PolyglotPlugin())
