# IMPORTANT: This file must NEVER import from afrispeech_eval.
# A bug in any afrispeech_eval module must not prevent test collection.
# All fixtures use torch and torchaudio directly.

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torchaudio


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line("markers", "unit: no network, GPU, or optional deps")
    config.addinivalue_line("markers", "integration: may need network or codecs")
    config.addinivalue_line("markers", "gpu: requires CUDA")


@pytest.fixture
def sine_16k() -> torch.Tensor:
    """1-second 440Hz sine wave, mono float32 at 16000 Hz."""
    sr = 16000
    t = torch.linspace(0, 1, sr, dtype=torch.float32)
    return torch.sin(2 * math.pi * 440 * t).unsqueeze(0)


@pytest.fixture
def noise_16k() -> torch.Tensor:
    """1-second white noise, mono float32 at 16000 Hz."""
    generator = torch.Generator().manual_seed(42)
    return torch.randn(1, 16000, generator=generator, dtype=torch.float32)


@pytest.fixture
def tmp_wav_factory(tmp_path: Path) -> Callable[[torch.Tensor, int], Path]:
    """Factory fixture: saves a tensor to a temp .wav file, returns the path."""
    counter = 0

    def _save(tensor: torch.Tensor, sample_rate: int = 16000) -> Path:
        nonlocal counter
        path = tmp_path / f"test_{counter}.wav"
        counter += 1
        torchaudio.save(str(path), tensor, sample_rate)
        return path

    return _save
