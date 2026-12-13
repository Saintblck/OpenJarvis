"""VoiceStudio (debpalash/VoiceStudio) text-to-speech backend.

VoiceStudio runs as its own locally installed app with an OpenAI-compatible
speech endpoint. This talks to it over plain local HTTP - the same
arm's-length pattern the ElevenLabs/Cartesia backends use for their own
remote APIs, except the server is local and (per `ensure_running`) will be
started headlessly if it isn't already up, so using this backend never
requires the VoiceStudio.app GUI to be open. None of VoiceStudio's own
(AGPL-3.0) code is linked into this project.

Ported from the Halo voice project's voicestudio_client.py, as a proper
TTSBackend so VoiceStudio is selectable the same way as every other voice
via `config.speech.tts_backend = "voicestudio"` - not a separate, parallel
voice path outside OpenJarvis's own config and backend-fallback machinery.
"""

from __future__ import annotations

import atexit
import io
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import List

import httpx

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

_DEFAULT_BASE_URL = "http://127.0.0.1:3900"
_DEFAULT_VOICE = "Halo"
_HEALTH_CHECK_TIMEOUT_S = 2.0
_REQUEST_TIMEOUT_S = 20.0
# OmniVoice (VoiceStudio's cloning engine, used by custom profiles like
# "Halo") measured at ~9-10s per short sentence even warm, ~17s+ cold -
# this is a real property of the engine on this hardware, not a hung
# request, so synthesis gets its own generous timeout separate from the
# lightweight /profiles lookups above.
_SYNTHESIS_TIMEOUT_S = 60.0
_STARTUP_WAIT_S = 45
_STARTUP_POLL_S = 0.5

# VoiceStudio's /v1/audio/speech with response_format="pcm" always returns
# raw 24kHz 16-bit little-endian mono, regardless of voice or engine.
_PCM_SAMPLE_RATE = 24000

# Where the installed VoiceStudio.app keeps its own backend and venv -
# confirmed by inspecting the process VoiceStudio.app's own Electron shell
# launches (`.venv/bin/python -m uvicorn main:app --app-dir backend
# --host 127.0.0.1 --port 3900`, cwd `.../project`).
_VOICESTUDIO_PROJECT_DIR = (
    Path.home() / "Library/Application Support/VoiceStudio/runtime/project"
)
_VOICESTUDIO_PYTHON = _VOICESTUDIO_PROJECT_DIR / ".venv/bin/python"

_managed_process: subprocess.Popen | None = None


def _pcm_to_wav(pcm: bytes, sample_rate: int = _PCM_SAMPLE_RATE) -> bytes:
    """Wrap raw 16-bit mono PCM in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def is_running(base_url: str) -> bool:
    try:
        httpx.get(f"{base_url}/profiles", timeout=_HEALTH_CHECK_TIMEOUT_S).raise_for_status()
        return True
    except httpx.HTTPError:
        return False


def ensure_running(base_url: str = _DEFAULT_BASE_URL) -> bool:
    """Start VoiceStudio's own backend directly if nothing's already
    answering on its port, so this backend never needs the separate app
    open. Only ever manages a process it started itself: if VoiceStudio's
    own app (or an earlier instance) is already up, this leaves it alone.
    Returns False (never raises) if VoiceStudio isn't installed here, or
    its backend doesn't come up within the startup window - either way,
    health() below reports the backend as unavailable so OpenJarvis's own
    TTS fallback takes over."""
    global _managed_process
    if is_running(base_url):
        return True
    if not _VOICESTUDIO_PYTHON.exists():
        return False
    try:
        _managed_process = subprocess.Popen(
            [
                str(_VOICESTUDIO_PYTHON), "-m", "uvicorn", "main:app",
                "--app-dir", "backend", "--host", "127.0.0.1", "--port", "3900",
            ],
            cwd=str(_VOICESTUDIO_PROJECT_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    atexit.register(_managed_process.terminate)

    deadline = time.monotonic() + _STARTUP_WAIT_S
    while time.monotonic() < deadline:
        if is_running(base_url):
            return True
        time.sleep(_STARTUP_POLL_S)
    return False


def _resolve_voice_id(base_url: str, name: str) -> str:
    """Voice profile names (shown in the app) aren't what the speech
    endpoint needs - that one wants the real profile id. Falls back to
    treating `name` as already being an id if no profile matches, so
    passing an id directly still works."""
    try:
        response = httpx.get(f"{base_url}/profiles", timeout=_REQUEST_TIMEOUT_S)
        response.raise_for_status()
        for profile in response.json():
            if profile.get("name", "").lower() == name.lower():
                return profile["id"]
    except (httpx.HTTPError, ValueError, KeyError):
        pass
    return name


@TTSRegistry.register("voicestudio")
class VoiceStudioTTSBackend(TTSBackend):
    """VoiceStudio TTS backend - a locally installed app, not a cloud API."""

    backend_id = "voicestudio"

    def __init__(self, *, base_url: str = "", default_voice: str = "") -> None:
        self._base_url = (
            base_url or os.environ.get("VOICESTUDIO_BASE_URL", "") or _DEFAULT_BASE_URL
        )
        self._default_voice = (
            default_voice or os.environ.get("VOICESTUDIO_VOICE", "") or _DEFAULT_VOICE
        )

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        if not ensure_running(self._base_url):
            raise RuntimeError("VoiceStudio backend is not running and could not be started")

        resolved_id = _resolve_voice_id(self._base_url, voice_id or self._default_voice)
        payload = {
            "model": "omnivoice",
            "input": text,
            "voice": resolved_id,
            "response_format": "pcm",
            "speed": speed,
        }
        try:
            response = httpx.post(
                f"{self._base_url}/v1/audio/speech",
                json=payload,
                timeout=_SYNTHESIS_TIMEOUT_S,
            )
            response.raise_for_status()
            pcm = response.content
        except httpx.HTTPError as exc:
            raise RuntimeError(f"VoiceStudio request failed ({type(exc).__name__})") from None

        if not pcm:
            raise RuntimeError("VoiceStudio returned no audio")

        return TTSResult(
            audio=_pcm_to_wav(pcm),
            format="wav",
            voice_id=resolved_id,
            sample_rate=_PCM_SAMPLE_RATE,
            metadata={"backend": "voicestudio"},
        )

    def available_voices(self) -> List[str]:
        if not ensure_running(self._base_url):
            return []
        try:
            response = httpx.get(f"{self._base_url}/profiles", timeout=_REQUEST_TIMEOUT_S)
            response.raise_for_status()
            return [p["name"] for p in response.json() if isinstance(p.get("name"), str)]
        except (httpx.HTTPError, ValueError, KeyError):
            return []

    def health(self) -> bool:
        return ensure_running(self._base_url)


__all__ = ["VoiceStudioTTSBackend", "ensure_running", "is_running"]
