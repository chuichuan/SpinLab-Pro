"""Frozen-aware (PyInstaller) resource and data directory path utilities for SpinLab Pro 3.0."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_bundle_dir() -> Path:
    """Return read-only application bundle directory (works in dev and PyInstaller)."""
    if is_frozen():
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return writable runtime data/cache directory (portable next to EXE or LocalAppData)."""
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        # Prefer portable data folder next to EXE if directory is writable (not Program Files)
        portable = exe_dir / "SpinLabPro3_Data"
        try:
            portable.mkdir(parents=True, exist_ok=True)
            probe = portable / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return portable
        except OSError:
            local_app = os.environ.get("LOCALAPPDATA") or str(Path.home())
            fallback = Path(local_app) / "SpinLabPro3"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
    data = get_bundle_dir() / "cache"
    data.mkdir(parents=True, exist_ok=True)
    return data


def get_models_dir() -> Path:
    """Return writable ONNX models cache directory."""
    d = get_data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_model_path(filename: str) -> Path:
    """Return bundled read-only model path if packaged in EXE/repo, else writable cache path."""
    bundled_candidates = [
        get_bundle_dir() / "models" / filename,
    ]
    if is_frozen():
        bundled_candidates.insert(0, Path(sys.executable).resolve().parent / "models" / filename)
    for cand in bundled_candidates:
        if cand.exists() and cand.stat().st_size > 100_000:
            return cand
    return get_models_dir() / filename


def setup_bundled_binaries() -> None:
    """Prepend bundled bin/ directory (ffmpeg.exe / ffprobe.exe) to PATH if present."""
    candidates = [
        get_bundle_dir() / "bin",
        Path(sys.executable).resolve().parent / "bin" if is_frozen() else get_bundle_dir() / "bin",
    ]
    current_path = os.environ.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p]
    for cand in candidates:
        if cand.exists() and str(cand) not in parts:
            parts.insert(0, str(cand))
    os.environ["PATH"] = os.pathsep.join(parts)
