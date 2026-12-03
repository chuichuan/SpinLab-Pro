# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for SpinLab Pro 5.0 — Windows x64 Portable Folder Edition (Fast Startup)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent

datas = [
    (str(ROOT / "frontend"), "frontend"),
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "backend"), "backend"),
]
binaries = []
hiddenimports = [
    "main",
    "analyzer",
    "custom_models",
    "training_factory",
    "hw_scheduler",
    "table_tracker",
    "stroke_classifier",
    "llm_copilot",
    "scoreboard_ocr",
    "replay_detector",
    "wtt_catalog",
    "demo_generator",
    "video_cutter",
    "pose_racket_tracker",
    "player_identity",
    "coaching_engine",
    "paths",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "python_multipart",
    "multipart",
    "cv2",
    "scipy.ndimage",
    "scipy.signal",
    "clr_loader",
    "pythonnet",
]

# Bundle Windows FFmpeg, FFprobe & QuickJS (for yt-dlp YouTube JS solver) if downloaded into bin/
bin_dir = ROOT / "bin"
for exe_name in ("ffmpeg.exe", "ffprobe.exe", "qjs.exe"):
    p = bin_dir / exe_name
    if p.exists():
        binaries.append((str(p), "bin"))

# Bundle offline ONNX Pose (RTMO-s) & Hand (RTMDet-Nano-Hand) weights into models/
models_dir = ROOT / "models"
for model_name in ("rtmo-s.onnx", "rtmdet-nano-hand.onnx"):
    mp = models_dir / model_name
    if mp.exists():
        datas.append((str(mp), "models"))

for pkg in ("rapidocr_onnxruntime", "onnxruntime", "yt_dlp", "webview"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

try:
    d, b, h = collect_all("yt_dlp_ejs")
    datas += d
    binaries += b
    hiddenimports += h
except Exception:
    pass

# Strip ARM64/x86 WebView2Loader.dll so pywebview 6.x cannot hit BadImageFormatException on x64 Windows,
# and place x64 WebView2Loader.dll right in bundle root & webview/lib!
datas = [(s, d) for (s, d) in datas if "win-arm64" not in str(s).lower() and "win-x86" not in str(s).lower()]
binaries = [(s, d) for (s, d) in binaries if "win-arm64" not in str(s).lower() and "win-x86" not in str(s).lower()]
try:
    import webview as _wv
    _wv_x64 = Path(_wv.__file__).resolve().parent / "lib" / "runtimes" / "win-x64" / "native" / "WebView2Loader.dll"
    if _wv_x64.exists():
        binaries.append((str(_wv_x64), "."))
        binaries.append((str(_wv_x64), "webview/lib"))
except Exception:
    pass

hiddenimports += collect_submodules("uvicorn")
hiddenimports += collect_submodules("fastapi")
hiddenimports += collect_submodules("starlette")

icon_path = ROOT / "assets" / "SpinLabPro2.ico"

a = Analysis(
    [str(ROOT / "desktop_app.py")],
    pathex=[str(ROOT), str(ROOT / "backend")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest", "IPython"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SpinLabPro5",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(icon_path) if icon_path.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="SpinLabPro5",
)
