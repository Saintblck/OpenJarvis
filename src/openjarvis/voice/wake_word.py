"""Listens in the background for the "Halo" wake word, then records the
command the same way push-to-talk does (Silero VAD decides when Saint's
stopped talking). Local, no cloud. Ported from the Halo voice project -
openWakeWord and silero-vad aren't upstream OpenJarvis dependencies, see
the `speech-wakeword` extra in pyproject.toml.

Uses a custom "Halo" model trained with openWakeWord, stored in this
repo's own models/ directory (gitignored - a personal, locally-trained
artifact, not something to publish).
"""

from __future__ import annotations

import io
import os
import struct
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from openwakeword.model import Model
from silero_vad import VADIterator, load_silero_vad

SAMPLE_RATE = 16000
SILENCE_TO_STOP_MS = 700
MAX_RECORD_S = 30
PREROLL_S = 0.4

CHUNK_SIZE = 1280  # 80ms at 16kHz; what openWakeWord expects per call
MODELS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "models"
WAKE_MODEL_NAME = str(MODELS_DIR / "halo.onnx")
# Trained on real clips of Saint's voice - optional, so this still runs
# before that's been done.
VERIFIER_PATH = MODELS_DIR / "halo_verifier.pkl"
WAKE_THRESHOLD = 0.25  # lowered from openWakeWord's 0.5 default: trained on only
# 1,000 synthetic examples (the training notebook's default, not the
# 30,000-50,000 it recommends for real robustness), so it under-fires on
# quieter or further-away "Halo"s at the usual threshold. Saint chose to
# trade some false-wake risk (untested against TV/music/background noise)
# for catching more real attempts; revisit if false wakes turn out to be
# a problem, or retrain with more examples for a model that needs less of
# this trade-off at all.
DEBUG_SCORES = bool(os.environ.get("HALO_DEBUG_SCORES"))
WAKE_COOLDOWN_S = 1.5  # ignore further wake triggers for a bit after one fires
FOLLOWUP_WINDOW_S = 8.0  # how long Saint can carry on without saying "Halo" again


def play_chime() -> None:
    """A short two-tone chime so Saint knows Halo woke up."""
    sr = 24000

    def tone(freq: float, dur: float) -> np.ndarray:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        envelope = np.minimum(1, np.minimum(t, dur - t) * 40)
        return (np.sin(2 * np.pi * freq * t) * envelope * 0.2).astype(np.float32)

    chime = np.concatenate([tone(880, 0.08), tone(1320, 0.1)])
    sd.play(chime, sr)
    sd.wait()


def samples_to_wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """16kHz mono float32 samples (record_command's return type) -> 16-bit
    PCM WAV bytes, for SpeechBackend.transcribe()."""
    int16 = (samples * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(int16)}h", *int16))
    return buf.getvalue()


class WakeWordListener:
    """One persistent mic stream for the whole session: listens for the
    wake word, then switches to VAD-gated command recording, then back."""

    def __init__(
        self, wake_model_name: str = WAKE_MODEL_NAME, preroll_s: float = PREROLL_S
    ) -> None:
        verifier_kwargs = {}
        if VERIFIER_PATH.exists() and os.environ.get("HALO_USE_VERIFIER"):
            # Off by default: checking its actual training data showed
            # more than half of the 12 "Halo" clips it was trained on
            # scored too low against the base model to count at all,
            # leaving only 4 real recordings against 301 negative-example
            # frames - too little, too lopsided a dataset to trust, and
            # plausibly why the wake word got harder to trigger rather
            # than easier after training it. Set HALO_USE_VERIFIER=1 to
            # try it anyway, or retrain with more/clearer clips first.
            verifier_kwargs["custom_verifier_models"] = {"halo": str(VERIFIER_PATH)}
            verifier_kwargs["custom_verifier_threshold"] = 0.1
        self._oww = Model(
            wakeword_models=[wake_model_name], inference_framework="onnx", **verifier_kwargs
        )
        self._vad_model = load_silero_vad(onnx=True)

        self.muted = threading.Event()
        # Instance attribute rather than a module constant, so a settings
        # UI can change it live - plain assignment, no lock needed, same
        # GIL-safety reasoning the rest of this module relies on.
        self._wake_threshold = WAKE_THRESHOLD
        self._mode = "wake"  # wake | recording | paused
        self._wake_leftover = np.array([], dtype=np.float32)
        self._last_wake_at = 0.0
        self._woke = threading.Event()

        self._recorded: list[np.ndarray] = []
        preroll_chunks = max(1, int(preroll_s * SAMPLE_RATE / CHUNK_SIZE))
        self._preroll: deque[np.ndarray] = deque(maxlen=preroll_chunks)
        self._vad_iter: VADIterator | None = None
        self._speech_started = threading.Event()
        self._stop_recording = threading.Event()

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=512,
            callback=self._audio_callback,
        )
        self._stream.start()

    def set_wake_threshold(self, value: float) -> None:
        self._wake_threshold = value

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()

    def __enter__(self) -> "WakeWordListener":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _audio_callback(self, indata, frame_count, time_info, status) -> None:
        # This runs on PortAudio's own native callback thread, not a
        # normal Python thread - an uncaught exception anywhere in here
        # doesn't print a traceback or kill a thread you'd notice. It
        # just makes sounddevice silently abort the input stream: the
        # process stays up, but the mic is gone and wait_for_wake() never
        # fires again. This try/except is the backstop for that. The
        # inner one around oww.predict stays, since it also resets the
        # model's state, which this outer one has no reason to know how
        # to do for every call it wraps.
        try:
            self._audio_callback_body(indata)
        except Exception as exc:  # noqa: BLE001 - see comment above; must not silently abort the stream
            print(f"\n[audio callback error, recovering: {exc!r}]", flush=True)

    def _audio_callback_body(self, indata) -> None:
        chunk = indata[:, 0].copy()

        if self._mode == "recording":
            self._recorded.append(chunk)
            if self._vad_iter is not None:
                vad_result = self._vad_iter(chunk, return_seconds=True)
                if vad_result and "start" in vad_result:
                    self._speech_started.set()
                if vad_result and "end" in vad_result and self._speech_started.is_set():
                    self._stop_recording.set()
            return

        self._preroll.append(chunk)
        if self.muted.is_set() or self._mode == "paused":
            return

        buf = np.concatenate([self._wake_leftover, chunk])
        while len(buf) >= CHUNK_SIZE:
            wake_chunk = buf[:CHUNK_SIZE]
            buf = buf[CHUNK_SIZE:]
            int16_chunk = (wake_chunk * 32767).clip(-32768, 32767).astype(np.int16)
            try:
                scores = self._oww.predict(int16_chunk)
                score = next(iter(scores.values()))
            except Exception as exc:
                # openWakeWord's streaming feature buffer has occasionally
                # thrown an internal ONNX Runtime error after running a
                # while. Drop this one frame and reset its state rather
                # than take down the whole background listener over it.
                print(f"\n[wake word hiccup, recovering: {exc}]")
                try:
                    self._oww.reset()
                except Exception:
                    pass
                buf = np.array([], dtype=np.float32)
                break
            if DEBUG_SCORES and score > 0.1:
                print(f"[wake score: {score:.2f}]")
            now = time.monotonic()
            if score > self._wake_threshold and (now - self._last_wake_at) > WAKE_COOLDOWN_S:
                self._last_wake_at = now
                self._oww.reset()
                self._woke.set()
        self._wake_leftover = buf

    def wait_for_wake(self, timeout: float | None = None) -> bool:
        """Block until the wake word fires, or `timeout` seconds pass
        first. Returns whether it actually fired - with no timeout this
        is always True, since it only returns once woken."""
        fired = self._woke.wait(timeout)
        if fired:
            self._woke.clear()
        return fired

    def record_command(
        self, max_s: float = MAX_RECORD_S, silence_ms: int = SILENCE_TO_STOP_MS
    ) -> np.ndarray:
        """Record right after a wake, stopping once Saint's done talking,
        and return the 16kHz mono float32 samples."""
        self._recorded = list(self._preroll)
        self._speech_started.clear()
        self._stop_recording.clear()
        self._vad_iter = VADIterator(
            self._vad_model, sampling_rate=SAMPLE_RATE, min_silence_duration_ms=silence_ms
        )
        self._mode = "recording"

        start = time.monotonic()
        while time.monotonic() - start < max_s:
            if self._stop_recording.is_set():
                break
            time.sleep(0.01)

        self._mode = "paused"
        self._vad_iter = None
        self._wake_leftover = np.array([], dtype=np.float32)
        recorded, self._recorded = self._recorded, []
        if not recorded:
            return np.array([], dtype=np.float32)
        return np.concatenate(recorded)

    def listen_for_followup(
        self, window_s: float = FOLLOWUP_WINDOW_S, max_s: float = MAX_RECORD_S,
        silence_ms: int = SILENCE_TO_STOP_MS
    ) -> np.ndarray:
        """Right after Halo's finished speaking, skip the wake word for
        `window_s` seconds so Saint can carry straight on. Reopens the mic
        itself. Returns an empty array if nothing's said before the window
        closes, in which case the caller should go back to wait_for_wake()."""
        self._recorded = []
        self._speech_started.clear()
        self._stop_recording.clear()
        self._vad_iter = VADIterator(
            self._vad_model, sampling_rate=SAMPLE_RATE, min_silence_duration_ms=silence_ms
        )
        self._mode = "recording"
        self._stream.start()

        start = time.monotonic()
        while time.monotonic() - start < max_s:
            if self._stop_recording.is_set():
                break
            if not self._speech_started.is_set() and time.monotonic() - start > window_s:
                break
            time.sleep(0.01)

        self._mode = "paused"
        self._vad_iter = None
        recorded, self._recorded = self._recorded, []
        if not self._speech_started.is_set() or not recorded:
            self._stream.stop()
            return np.array([], dtype=np.float32)
        return np.concatenate(recorded)

    def cancel_followup(self) -> None:
        """Cut a currently-open listen_for_followup() window short, as if
        Saint had gone silent."""
        self._stop_recording.set()

    def pause_for_reply(self) -> None:
        """Stop the mic stream outright while the reply is transcribed,
        thought about and spoken - nothing needs to listen during that
        stretch anyway. A mic input stream and the speaker output stream
        fighting over the same Mac audio device at the same time, not just
        the CPU cost of running wake-word inference on top, turned out to
        be what was cracking the spoken audio and slowing replies down in
        the original Halo voice project.

        Voice interruption (talking over the reply, picked up by the open
        mic) was tried there and dropped: even with echo cancellation in
        front of it, the assistant's own voice kept reading as an
        interruption, since the mic and speaker sharing one device at once
        needs proper acoustic echo cancellation to work reliably, and the
        free local option tried wasn't good enough in practice."""
        self._mode = "paused"
        self._stream.stop()

    def resume_listening(self) -> None:
        """Reopen the mic and go back to listening for the wake word."""
        self._stream.start()
        self._wake_leftover = np.array([], dtype=np.float32)
        self._mode = "wake"
