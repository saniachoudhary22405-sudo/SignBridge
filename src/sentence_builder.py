"""Sentence formation helper for SignBridge gesture-to-text output."""

from __future__ import annotations

import threading
import time


class SentenceBuilder:
    """Builds clean sentences from temporally stable recognized words.

    Prevents duplicate flooding by applying a per-word cooldown interval while
    still allowing manual edits, backspace, and full reset from the UI.
    """

    def __init__(self, duplicate_cooldown_sec: float = 1.6) -> None:
        self.duplicate_cooldown_sec = duplicate_cooldown_sec
        self._words: list[str] = []
        self._last_word: str | None = None
        self._last_added_at: float = 0.0
        self._lock = threading.Lock()

    def add_word(self, word: str) -> bool:
        """Append a recognized word if it clears the duplicate cooldown."""
        cleaned = (word or "").strip()
        if not cleaned:
            return False

        now = time.monotonic()
        with self._lock:
            if (
                self._last_word is not None
                and self._last_word.lower() == cleaned.lower()
                and (now - self._last_added_at) < self.duplicate_cooldown_sec
            ):
                return False

            self._words.append(cleaned)
            self._last_word = cleaned
            self._last_added_at = now
            return True

    def backspace(self) -> str:
        """Remove the last word from the current sentence."""
        with self._lock:
            if self._words:
                self._words.pop()
            self._last_word = self._words[-1] if self._words else None
            return " ".join(self._words)

    def clear(self) -> str:
        """Clear the entire sentence buffer."""
        with self._lock:
            self._words.clear()
            self._last_word = None
            self._last_added_at = 0.0
            return ""

    def set_text(self, text: str) -> str:
        """Synchronize the sentence buffer with user-edited text."""
        tokens = (text or "").strip().split()
        with self._lock:
            self._words = tokens
            self._last_word = tokens[-1] if tokens else None
            return " ".join(self._words)

    def get_text(self) -> str:
        """Return the current sentence as a single string."""
        with self._lock:
            return " ".join(self._words)

    def word_count(self) -> int:
        with self._lock:
            return len(self._words)
