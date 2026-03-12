"""Tests for exceptions, capabilities, and audio modules.

IMPORTANT: conftest fixtures use torch directly, NEVER import from afrispeech_eval.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torchaudio


# ── Capabilities ──────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_detect_all_returns_report() -> None:
    from afrispeech_eval.capabilities import CapabilityReport, detect_all

    report = detect_all()
    assert isinstance(report, CapabilityReport)
    assert isinstance(report.python_version, str)
    assert isinstance(report.torch_version, str)


@pytest.mark.unit
def test_codecs_type() -> None:
    from afrispeech_eval.capabilities import CodecSupport, detect_ffmpeg_codecs

    codecs = detect_ffmpeg_codecs()
    assert isinstance(codecs, CodecSupport)
    assert isinstance(codecs.amr_nb, bool)
    assert isinstance(codecs.gsm, bool)
    assert isinstance(codecs.pcm_s16le, bool)


@pytest.mark.unit
def test_optional_deps_type() -> None:
    from afrispeech_eval.capabilities import OptionalDeps, detect_optional_deps

    deps = detect_optional_deps()
    assert isinstance(deps, OptionalDeps)
    assert isinstance(deps.faster_whisper, bool)
    assert isinstance(deps.peft, bool)


# ── Audio — load_audio ────────────────────────────────────────────────────────


@pytest.mark.unit
def test_load_sine(sine_16k: torch.Tensor, tmp_wav_factory: object) -> None:
    from afrispeech_eval.audio import load_audio

    # tmp_wav_factory is a callable that saves a tensor to a .wav file
    save = tmp_wav_factory  # type: ignore[assignment]
    path: Path = save(sine_16k)  # type: ignore[operator]
    tensor, sr = load_audio(path)
    assert tensor.shape == (16000,)
    assert tensor.dtype == torch.float32
    assert sr == 16000


@pytest.mark.unit
def test_load_stereo_to_mono(tmp_path: Path) -> None:
    from afrispeech_eval.audio import load_audio

    stereo = torch.randn(2, 16000, dtype=torch.float32) * 0.5
    wav_path = tmp_path / "stereo.wav"
    torchaudio.save(str(wav_path), stereo, 16000)

    tensor, sr = load_audio(wav_path)
    assert tensor.ndim == 1
    assert sr == 16000


@pytest.mark.unit
def test_load_resample(tmp_path: Path) -> None:
    from afrispeech_eval.audio import load_audio

    sr_44k = 44100
    t = torch.linspace(0, 1, sr_44k, dtype=torch.float32)
    wave = (torch.sin(2 * math.pi * 440 * t) * 0.5).unsqueeze(0)
    wav_path = tmp_path / "hi_sr.wav"
    torchaudio.save(str(wav_path), wave, sr_44k)

    tensor, sr = load_audio(wav_path)
    assert sr == 16000
    assert abs(tensor.shape[0] - 16000) <= 1


@pytest.mark.unit
def test_load_missing_file() -> None:
    from afrispeech_eval.audio import load_audio
    from afrispeech_eval.exceptions import AudioFormatError

    with pytest.raises(AudioFormatError):
        load_audio(Path("/nonexistent/audio.wav"))


# ── Audio — normalize_audio ──────────────────────────────────────────────────


@pytest.mark.unit
def test_normalize_numpy() -> None:
    from afrispeech_eval.audio import normalize_audio

    arr = np.random.default_rng(42).standard_normal(16000).astype(np.float32) * 0.5
    tensor, sr = normalize_audio(arr, source_sr=16000)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.dtype == torch.float32
    assert sr == 16000


@pytest.mark.unit
def test_normalize_numpy_with_resample() -> None:
    from afrispeech_eval.audio import normalize_audio

    input_len = 44100
    arr = np.random.default_rng(42).standard_normal(input_len).astype(np.float32) * 0.5
    tensor, sr = normalize_audio(arr, source_sr=44100, target_sr=16000)
    assert sr == 16000
    expected_len = int(input_len * 16000 / 44100)
    assert abs(tensor.shape[0] - expected_len) <= 1


@pytest.mark.unit
def test_normalize_int16() -> None:
    from afrispeech_eval.audio import normalize_audio

    int16_tensor = torch.tensor([0, 16384, -16384, 32767, -32768], dtype=torch.int16)
    tensor, sr = normalize_audio(int16_tensor, source_sr=16000)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= -1.0
    assert tensor.max() <= 1.0


@pytest.mark.unit
def test_normalize_stereo() -> None:
    from afrispeech_eval.audio import normalize_audio

    stereo = torch.randn(2, 16000, dtype=torch.float32) * 0.5
    tensor, sr = normalize_audio(stereo, source_sr=16000)
    assert tensor.ndim == 1
    assert sr == 16000


@pytest.mark.unit
def test_normalize_already_correct() -> None:
    from afrispeech_eval.audio import normalize_audio

    mono = torch.randn(16000, dtype=torch.float32) * 0.5
    tensor, sr = normalize_audio(mono, source_sr=16000)
    assert tensor.ndim == 1
    assert sr == 16000
    assert tensor.dtype == torch.float32


# ── Audio — validate_audio ───────────────────────────────────────────────────


@pytest.mark.unit
def test_validate_wrong_rate() -> None:
    from afrispeech_eval.audio import validate_audio
    from afrispeech_eval.exceptions import AudioFormatError

    tensor = torch.randn(16000, dtype=torch.float32)
    with pytest.raises(AudioFormatError):
        validate_audio(tensor, sample_rate=8000)


@pytest.mark.unit
def test_validate_wrong_dtype() -> None:
    from afrispeech_eval.audio import validate_audio
    from afrispeech_eval.exceptions import AudioFormatError

    tensor = torch.randn(16000, dtype=torch.float64)
    with pytest.raises(AudioFormatError):
        validate_audio(tensor, sample_rate=16000)


@pytest.mark.unit
def test_validate_wrong_dims() -> None:
    from afrispeech_eval.audio import validate_audio
    from afrispeech_eval.exceptions import AudioFormatError

    tensor = torch.randn(1, 16000, dtype=torch.float32)
    with pytest.raises(AudioFormatError):
        validate_audio(tensor, sample_rate=16000)


@pytest.mark.unit
def test_validate_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from afrispeech_eval.audio import VALIDATE_AUDIO_ENV, validate_audio

    monkeypatch.setenv(VALIDATE_AUDIO_ENV, "0")
    # This tensor violates every rule — should not raise
    bad_tensor = torch.randn(2, 100, dtype=torch.float64)
    validate_audio(bad_tensor, sample_rate=8000)


# ── Audio — save ─────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_save_and_reload(sine_16k: torch.Tensor, tmp_path: Path) -> None:
    from afrispeech_eval.audio import load_audio, save_audio

    # sine_16k is (1, 16000) from fixture; squeeze to 1D for contract
    mono = sine_16k.squeeze(0)
    out_path = tmp_path / "saved.wav"
    save_audio(mono, 16000, out_path)

    loaded, sr = load_audio(out_path)
    assert sr == 16000
    assert loaded.shape == mono.shape
    assert torch.allclose(loaded, mono, atol=1e-4)


# ── Exceptions ───────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_model_load_error_hint() -> None:
    from afrispeech_eval.exceptions import ModelLoadError

    err = ModelLoadError("cannot load model", install_hint="pip install faster-whisper")
    assert "pip install faster-whisper" in str(err)
    assert err.install_hint == "pip install faster-whisper"


@pytest.mark.unit
def test_dataset_error_instructions() -> None:
    from afrispeech_eval.exceptions import DatasetUnavailableError

    err = DatasetUnavailableError(
        "dataset not found", instructions="run download_data.py first"
    )
    assert "run download_data.py first" in str(err)
    assert err.instructions == "run download_data.py first"
