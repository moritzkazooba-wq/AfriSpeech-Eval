"""Environment capability detection (ffmpeg codecs, CUDA, optional deps)."""

from __future__ import annotations

import subprocess
import sys

import structlog
import torch
from pydantic import BaseModel

logger = structlog.get_logger()


class CudaInfo(BaseModel):
    """CUDA availability and device details."""

    available: bool
    device_name: str | None = None
    device_count: int = 0


class CodecSupport(BaseModel):
    """ffmpeg codec availability for telephony degradation."""

    amr_nb: bool = False
    gsm: bool = False
    pcm_s16le: bool = False


class OptionalDeps(BaseModel):
    """Availability of optional Python packages."""

    faster_whisper: bool = False
    peft: bool = False
    bitsandbytes: bool = False
    onnxruntime: bool = False
    wandb: bool = False
    matplotlib: bool = False
    langdetect: bool = False


class CapabilityReport(BaseModel):
    """Full environment capability snapshot."""

    cuda: CudaInfo | None = None
    codecs: CodecSupport
    optional_deps: OptionalDeps
    python_version: str
    torch_version: str


def detect_ffmpeg_codecs() -> CodecSupport:
    """Probe ffmpeg for codec support. Returns all-False with a warning if ffmpeg is missing."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-codecs"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        output = result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.warning("ffmpeg_not_found", msg="ffmpeg not found; all codecs unavailable")
        return CodecSupport()

    return CodecSupport(
        amr_nb="libopencore_amrnb" in output,
        gsm="libgsm" in output,
        pcm_s16le="pcm_s16le" in output,
    )


def detect_cuda() -> CudaInfo | None:
    """Detect CUDA availability. Returns None if CUDA is not available."""
    if not torch.cuda.is_available():
        return None
    return CudaInfo(
        available=True,
        device_name=torch.cuda.get_device_name(0),
        device_count=torch.cuda.device_count(),
    )


def _try_import(module_name: str) -> bool:
    """Return True if a module can be imported."""
    try:
        __import__(module_name)
    except ImportError:
        return False
    return True


def detect_optional_deps() -> OptionalDeps:
    """Check availability of optional Python dependencies."""
    return OptionalDeps(
        faster_whisper=_try_import("faster_whisper"),
        peft=_try_import("peft"),
        bitsandbytes=_try_import("bitsandbytes"),
        onnxruntime=_try_import("onnxruntime"),
        wandb=_try_import("wandb"),
        matplotlib=_try_import("matplotlib"),
        langdetect=_try_import("langdetect"),
    )


def detect_all() -> CapabilityReport:
    """Run all capability probes and return a full report. Logs results once."""
    report = CapabilityReport(
        cuda=detect_cuda(),
        codecs=detect_ffmpeg_codecs(),
        optional_deps=detect_optional_deps(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        torch_version=torch.__version__,
    )
    logger.info(
        "capabilities_detected",
        cuda=report.cuda.available if report.cuda else False,
        amr_nb=report.codecs.amr_nb,
        gsm=report.codecs.gsm,
        python=report.python_version,
        torch=report.torch_version,
    )
    return report
