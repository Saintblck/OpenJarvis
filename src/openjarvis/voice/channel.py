"""VoiceChannel - the ambient wake-word listener as an OpenJarvis channel.

Modeled on the same BaseChannel contract every messaging connector (Slack,
WhatsApp, Discord, ...) implements, so voice plugs into ChannelAgent and
gets its quick/deep classification and threading for free rather than
needing a bespoke orchestration loop. "Receiving" means listening for the
wake word, recording the command, and transcribing it; "sending" means
synthesizing the reply and playing it back, pausing the mic stream while
it does (see WakeWordListener.pause_for_reply - mic and speaker fighting
over the same device is what cracked audio in the original Halo voice
project).

Text stays a first-class, independent path: this channel only ever
*adds* a spoken input/output surface. Nothing here replaces typing into
OpenJarvis's own chat UI or CLI.
"""

from __future__ import annotations

import logging
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from openjarvis.channels._stubs import (
    BaseChannel,
    ChannelHandler,
    ChannelMessage,
    ChannelStatus,
)
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.registry import ChannelRegistry

from .wake_word import SAMPLE_RATE, WakeWordListener, play_chime, samples_to_wav_bytes

if TYPE_CHECKING:
    from openjarvis.core.config import JarvisConfig
    from openjarvis.speech._stubs import SpeechBackend
    from openjarvis.speech.tts import TTSBackend

logger = logging.getLogger(__name__)


@ChannelRegistry.register("voice")
class VoiceChannel(BaseChannel):
    """Wake-word voice I/O, wired through OpenJarvis's own STT/TTS backends."""

    channel_id = "voice"

    def __init__(
        self,
        *,
        bus: Optional[EventBus] = None,
        config: Optional["JarvisConfig"] = None,
    ) -> None:
        self._bus = bus
        self._config = config
        self._handlers: List[ChannelHandler] = []
        self._status = ChannelStatus.DISCONNECTED
        self._listener: Optional[WakeWordListener] = None
        self._stt_backend: Optional["SpeechBackend"] = None
        self._tts_backend: Optional["TTSBackend"] = None
        self._voice_id = ""
        self._voice_speed = 1.0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- connection lifecycle ---------------------------------------------------

    def connect(self) -> None:
        from openjarvis.core.config import load_config
        from openjarvis.speech._discovery import get_speech_backend
        from openjarvis.speech._tts_discovery import get_tts_backend, voice_preferences

        config = self._config or load_config()
        self._config = config

        self._stt_backend = get_speech_backend(config)
        if self._stt_backend is None:
            raise RuntimeError(
                "No speech-to-text backend available for voice - check config.speech.backend"
            )

        tts_backend_key, self._voice_id, self._voice_speed = voice_preferences(config)
        self._tts_backend = get_tts_backend(preferred=tts_backend_key)
        if self._tts_backend is None:
            raise RuntimeError("No text-to-speech backend available for voice")

        self._listener = WakeWordListener()
        self._stop.clear()
        self._status = ChannelStatus.CONNECTED
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="voice-listener")
        self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        if self._listener is not None:
            self._listener.close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._status = ChannelStatus.DISCONNECTED

    # -- send / receive --------------------------------------------------------

    def _run_loop(self) -> None:
        listener = self._listener
        assert listener is not None
        while not self._stop.is_set():
            woke = listener.wait_for_wake(timeout=1.0)
            if not woke or self._stop.is_set():
                continue
            play_chime()
            samples = listener.record_command()
            if samples.size == 0:
                continue

            try:
                audio_bytes = samples_to_wav_bytes(samples, SAMPLE_RATE)
                transcription = self._stt_backend.transcribe(audio_bytes, format="wav")
            except Exception as exc:  # noqa: BLE001 - one bad transcription must not kill the listener
                print(f"\n[voice transcription error, recovering: {exc!r}]", flush=True)
                continue

            text = transcription.text.strip()
            if not text:
                continue

            self._publish_received(text)
            msg = ChannelMessage(
                channel="voice",
                sender="saint",
                content=text,
                conversation_id="voice",
            )
            for handler in list(self._handlers):
                try:
                    handler(msg)
                except Exception as exc:  # noqa: BLE001 - same reasoning as above
                    print(f"\n[voice handler error, recovering: {exc!r}]", flush=True)

    def send(
        self,
        channel: str,
        content: str,
        *,
        conversation_id: str = "",
        metadata: Dict[str, Any] | None = None,
    ) -> bool:
        """Speak *content* aloud. There's one local speaker, so unlike every
        other channel adapter `channel`/`conversation_id` name no real
        destination here - they're accepted only to satisfy BaseChannel."""
        listener = self._listener
        if listener is not None:
            listener.pause_for_reply()
        try:
            result = self._tts_backend.synthesize(
                content, voice_id=self._voice_id, speed=self._voice_speed
            )
            with tempfile.NamedTemporaryFile(
                suffix=f".{result.format or 'mp3'}", delete=False
            ) as f:
                tmp_path = Path(f.name)
            try:
                result.save(tmp_path)
                from openjarvis.speech.voice_io import play_audio_file

                play_audio_file(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        finally:
            if listener is not None:
                listener.resume_listening()
        self._publish_sent(channel, content, conversation_id)
        return True

    def status(self) -> ChannelStatus:
        return self._status

    def list_channels(self) -> List[str]:
        return ["voice"]

    def on_message(self, handler: ChannelHandler) -> None:
        self._handlers.append(handler)

    # -- internal helpers -------------------------------------------------------

    def _publish_received(self, text: str) -> None:
        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_RECEIVED,
                {"channel": "voice", "content": text},
            )

    def _publish_sent(self, channel: str, content: str, conversation_id: str) -> None:
        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_SENT,
                {"channel": channel, "content": content, "conversation_id": conversation_id},
            )


__all__ = ["VoiceChannel"]
