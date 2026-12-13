"""Ambient voice subsystem - wake-word listening, ported from the Halo
voice project. Not an upstream OpenJarvis capability: OpenJarvis's own
speech/voice_io.py gives push-to-talk/silence-triggered mic capture, with
no concept of listening in the background for a wake phrase at all. This
package adds that layer on top, then hands off to the existing speech/
STT and TTS backends and the chat/agent path for everything after the
wake word fires.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Registers VoiceChannel with ChannelRegistry. Optional: openwakeword and
# silero-vad (the `speech-wakeword` extra) aren't installed by default, so
# importing this package must not break a checkout that doesn't have them.
try:
    from . import channel  # noqa: F401
except ImportError as _exc:
    logger.debug("Voice channel not loaded (speech-wakeword extra missing?): %s", _exc)
