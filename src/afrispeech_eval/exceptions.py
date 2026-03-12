"""Typed exceptions for AfriSpeech Eval."""

from __future__ import annotations


class AfriSpeechError(Exception):
    """Base exception for all AfriSpeech Eval errors."""


class AudioFormatError(AfriSpeechError):
    """Audio does not meet the mono float32 16kHz contract."""


class CodecUnavailableError(AfriSpeechError):
    """Required audio codec is not available in the current environment."""


class ModelLoadError(AfriSpeechError):
    """Failed to load a model. Carries an optional install hint."""

    def __init__(self, message: str, *, install_hint: str | None = None) -> None:
        self.install_hint = install_hint
        super().__init__(message)

    def __str__(self) -> str:
        base = super().__str__()
        if self.install_hint:
            return f"{base} (hint: {self.install_hint})"
        return base


class DatasetUnavailableError(AfriSpeechError):
    """Dataset could not be loaded. Carries optional instructions."""

    def __init__(self, message: str, *, instructions: str | None = None) -> None:
        self.instructions = instructions
        super().__init__(message)

    def __str__(self) -> str:
        base = super().__str__()
        if self.instructions:
            return f"{base} (instructions: {self.instructions})"
        return base


class InferenceTimeoutError(AfriSpeechError):
    """Model inference exceeded the allowed time budget."""


class APIConnectionError(AfriSpeechError):
    """Failed to connect to an external API (e.g., Intron)."""
