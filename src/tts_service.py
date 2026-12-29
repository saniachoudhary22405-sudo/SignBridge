"""Thread-safe offline text-to-speech service powered by pyttsx3."""

from __future__ import annotations

import queue
import threading
from typing import Optional

try:
    import pyttsx3
except Exception:  # pragma: no cover - optional runtime dependency fallback
    pyttsx3 = None


class TTSService:
    """Runs pyttsx3 speech synthesis on a dedicated worker thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, float]] = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return pyttsx3 is not None

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, daemon=True, name="SignBridgeTTS")
                self._worker.start()

    def _run(self) -> None:
        if pyttsx3 is None:
            return
        try:
            engine = pyttsx3.init()
            default_rate = int(engine.getProperty("rate") or 180)
        except Exception:
            return

        while True:
            text, rate_multiplier = self._queue.get()
            if not text:
                continue
            try:
                target_rate = max(90, min(320, int(default_rate * float(rate_multiplier))))
                engine.setProperty("rate", target_rate)
                engine.say(text)
                engine.runAndWait()
            except Exception:
                # Re-initialize cleanly on transient audio backend hiccups.
                try:
                    engine = pyttsx3.init()
                    default_rate = int(engine.getProperty("rate") or 180)
                except Exception:
                    return

    def speak(self, text: str, rate_multiplier: float = 1.0) -> bool:
        """Queue text to be spoken asynchronously."""
        cleaned = (text or "").strip()
        if not cleaned or not self.available:
            return False

        # Keep only the most recent utterance if user clicks Speak rapidly.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._ensure_worker()
        self._queue.put((cleaned, max(0.5, min(2.0, float(rate_multiplier)))))
        return True
