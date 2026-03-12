"""Audio loading, normalization, and contract validation.

Contract: mono float32 torch.Tensor at 16000 Hz in [-1.0, 1.0].
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torchaudio  # type: ignore[import-untyped]

from afrispeech_eval.exceptions import AudioFormatError

VALIDATE_AUDIO_ENV = "AFRISPEECH_VALIDATE_AUDIO"
TARGET_SAMPLE_RATE = 16000


def validate_audio(tensor: torch.Tensor, sample_rate: int) -> None:
    """Validate that audio meets the project contract.

    No-op when env var AFRISPEECH_VALIDATE_AUDIO is set to "0".
    """
    if os.environ.get(VALIDATE_AUDIO_ENV, "1") == "0":
        return

    if tensor.ndim != 1:
        raise AudioFormatError(
            f"Expected 1D tensor, got {tensor.ndim}D with shape {tensor.shape}"
        )
    if tensor.dtype != torch.float32:
        raise AudioFormatError(f"Expected float32, got {tensor.dtype}")
    if sample_rate != TARGET_SAMPLE_RATE:
        raise AudioFormatError(
            f"Expected sample rate {TARGET_SAMPLE_RATE}, got {sample_rate}"
        )
    if tensor.numel() > 0 and (tensor.min() < -1.0 or tensor.max() > 1.0):
        raise AudioFormatError(
            f"Expected values in [-1.0, 1.0], got [{tensor.min():.4f}, {tensor.max():.4f}]"
        )


def normalize_audio(
    array: npt.NDArray[np.floating[npt.NBitBase]] | torch.Tensor,
    source_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[torch.Tensor, int]:
    """Convert in-memory audio to the project contract format.

    Handles: numpy→torch, int16→float32, stereo→mono, resampling.
    No disk I/O — used by dataset loaders.
    """
    # Convert numpy to torch
    if isinstance(array, np.ndarray):
        tensor = torch.from_numpy(array.copy())
    else:
        tensor = array.clone()

    # int16 → float32
    if tensor.dtype == torch.int16:
        tensor = tensor.to(torch.float32) / 32768.0
    elif tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)

    # Ensure at least 2D for channel handling: (channels, samples)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)

    # Stereo → mono (mean across channels)
    if tensor.shape[0] > 1:
        tensor = tensor.mean(dim=0, keepdim=True)

    # Resample if needed
    if source_sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=source_sr, new_freq=target_sr
        )
        tensor = resampler(tensor)

    # Squeeze to 1D
    tensor = tensor.squeeze(0)

    # Normalize to [-1.0, 1.0]
    peak = tensor.abs().max()
    if peak > 1.0:
        tensor = tensor / peak

    return tensor, target_sr


def load_audio(
    path: Path, target_sr: int = TARGET_SAMPLE_RATE
) -> tuple[torch.Tensor, int]:
    """Load audio from disk and normalize to project contract format.

    Raises AudioFormatError if the file cannot be loaded.
    """
    try:
        waveform, sr = torchaudio.load(str(path))
    except Exception as exc:
        raise AudioFormatError(f"Failed to load audio from {path}: {exc}") from exc

    tensor, out_sr = normalize_audio(waveform, source_sr=sr, target_sr=target_sr)
    validate_audio(tensor, out_sr)
    return tensor, out_sr


def save_audio(tensor: torch.Tensor, sample_rate: int, path: Path) -> None:
    """Validate and save audio to disk."""
    validate_audio(tensor, sample_rate)
    # torchaudio.save expects (channels, samples)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    torchaudio.save(str(path), tensor, sample_rate)
