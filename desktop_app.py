"""SpinLab Pro 2.0 — Standalone Windows Desktop Application Launcher.

Starts the embedded FastAPI + RapidOCR + OpenCV + yt-dlp server on a free local port
and opens a native Windows Edge WebView2 window (falling back to the default browser
if WebView2 is unavailable). Also provides `--self-test` for automated CI verification
of frozen PyInstaller executables.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

# Ensure backend/ is importable both in dev mode and when frozen by PyInstaller
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    _BASE = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    _BASE = Path(__file__).resolve().parent

_BACKEND = _BASE / "backend"
if _BACKEND.exists() and str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

# Guard sys.stdout / sys.stderr when launched with PyInstaller console=False on Windows
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from paths import get_data_dir, is_frozen, setup_bundled_binaries  # noqa: E402

setup_bundled_binaries()


def find_free_port(preferred: int = 8765) -> int:
    for port in (preferred, 8766, 8767, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 8765


def start_backend_thread(port: int):
    import uvicorn
    from main import app  # noqa: E402

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, name="spinlab-uvicorn", daemon=True)
    t.start()
    return server, t


def wait_for_server(port: int, timeout_sec: float = 20.0) -> dict:
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.time() + timeout_sec
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"SpinLab Pro 後端啟動逾時：{last_err}")


def run_self_test() -> int:
    """Comprehensive frozen-EXE smoke test (used by GitHub Actions windows-latest CI)."""
    log_path = os.environ.get("SPINLAB_SELFTEST_LOG")
    log_lines = []

    def log(msg: str) -> None:
        log_lines.append(msg)
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if log_path:
            Path(log_path).write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    try:
        log("=== SpinLab Pro 2.1 Frozen Self-Test ===")
        log(f"Python: {sys.version}")
        log(f"Frozen: {is_frozen()} | DataDir: {get_data_dir()}")

        # 1. Verify bundled FFmpeg
        ffmpeg_path = shutil.which("ffmpeg")
        log(f"FFmpeg: {ffmpeg_path}")
        assert ffmpeg_path, "FFmpeg not found in bundled PATH!"

        # 2. Verify OpenCV + RapidOCR bundled ONNX models work cleanly
        import cv2
        import numpy as np
        from analyzer import map_point_to_zone
        from scoreboard_ocr import get_ocr_engine

        # Verify horizontal WTT & vertical club Short/Long mapping
        wtt_roi = {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
        assert "短" in map_point_to_zone(0.54, 0.52, wtt_roi, "horizontal_wtt")
        assert "長" in map_point_to_zone(0.62, 0.52, wtt_roi, "horizontal_wtt")
        club_roi = {"x": 0.20, "y": 0.20, "w": 0.60, "h": 0.60}
        assert "短" in map_point_to_zone(0.50, 0.44, club_roi, "vertical_club")
        assert "長" in map_point_to_zone(0.50, 0.26, club_roi, "vertical_club")
        log("Short/Long orientation mapping verified (horizontal_wtt & vertical_club).")

        mock = np.zeros((100, 420, 3), dtype=np.uint8)
        mock[:] = (22, 24, 30)
        mock[10:90, 270:335] = (45, 25, 210)
        mock[10:90, 340:405] = (240, 240, 245)
        cv2.putText(mock, "WANG CHUQIN", (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(mock, "LIN YUN-JU", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(mock, "2", (293, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(mock, "8", (362, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (15, 15, 20), 2, cv2.LINE_AA)
        ocr = get_ocr_engine()
        res, _ = ocr(mock)
        texts = [str(item[1]) for item in (res or [])]
        log(f"RapidOCR output: {texts}")
        assert any("WANG" in t.upper() for t in texts), f"RapidOCR failed to read WANG: {texts}"
        assert "8" in texts, f"RapidOCR failed to read score '8': {texts}"

        # 3. Verify yt_dlp import
        import yt_dlp

        log(f"yt-dlp version: {yt_dlp.version.__version__}")

        # 4. Verify FastAPI + Uvicorn HTTP endpoints
        port = find_free_port(18765)
        server, _ = start_backend_thread(port)
        health = wait_for_server(port, timeout_sec=20.0)
        log(f"Health endpoint: {health}")
        assert health.get("status") == "ok"
        assert health.get("version") == "2.1.0"
        assert health.get("ffmpegAvailable") is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
            assert "SpinLab Pro 2.1" in html, "Frontend HTML missing expected title!"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wtt/catalog", timeout=5.0) as r:
            cat = json.loads(r.read().decode("utf-8"))
            assert cat.get("count", 0) >= 15, f"Expected >=15 curated WTT matches, got {cat.get('count')}"
        log(f"Frontend & WTT Catalog verified ({cat['count']} matches).")

        # 5. Verify pywebview import on Windows
        if sys.platform == "win32":
            import webview  # noqa: F401

            log("pywebview imported cleanly on Windows.")

        server.should_exit = True
        log("=== ALL SELF-TESTS PASSED! ===")
        return 0
    except Exception as exc:
        import traceback

        log(f"SELF-TEST FAILED: {exc}\n{traceback.format_exc()}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SpinLab Pro 2.1 Desktop Application")
    parser.add_argument("--self-test", action="store_true", help="Run automated frozen-EXE smoke tests and exit")
    parser.add_argument("--browser", action="store_true", help="Launch in system web browser instead of native window")
    parser.add_argument("--port", type=int, default=8765, help="Preferred localhost port")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    port = find_free_port(args.port)
    server, server_thread = start_backend_thread(port)
    wait_for_server(port, timeout_sec=25.0)
    url = f"http://127.0.0.1:{port}/"

    opened_webview = False
    if not args.browser:
        try:
            import webview

            window = webview.create_window(
                title="SpinLab Pro 2.1 — AI 多視角桌球與 25fps 球體彈跳分析系統",
                url=url,
                width=1440,
                height=920,
                min_size=(1024, 680),
                background_color="#070b14",
            )
            opened_webview = True
            webview.start(debug=False)
        except Exception:
            opened_webview = False

    if not opened_webview:
        webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass

    server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
