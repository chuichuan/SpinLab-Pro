"""SpinLab Pro 3.0 — Standalone Windows Desktop Application Launcher.

Starts the embedded FastAPI + RapidOCR + RTMO-s ONNX Pose + RTMDet-Nano-Hand ONNX +
OpenCV + FFmpeg + yt-dlp server on a free local port and opens a native Windows Edge
WebView2 window (falling back to the default browser if WebView2 is unavailable).
Also provides `--self-test` for automated CI verification of frozen PyInstaller EXEs.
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

from paths import get_data_dir, is_frozen, resolve_model_path, setup_bundled_binaries  # noqa: E402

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
        log("=== SpinLab Pro 3.0 Frozen Self-Test ===")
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
        from coaching_engine import compute_tactical_analytics, generate_coaching_playbook
        from pose_racket_tracker import get_hand_detector, get_model_status, get_pose_detector
        from scoreboard_ocr import get_ocr_engine
        from video_cutter import (
            compute_categorized_segments,
            compute_fixed_table_segments,
            map_clean_to_raw_time,
            map_raw_to_clean_time,
        )

        # Verify horizontal WTT & vertical club Short/Long mapping
        wtt_roi = {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
        assert "短" in map_point_to_zone(0.54, 0.52, wtt_roi, "horizontal_wtt")
        assert "長" in map_point_to_zone(0.62, 0.52, wtt_roi, "horizontal_wtt")
        club_roi = {"x": 0.20, "y": 0.20, "w": 0.60, "h": 0.60}
        assert "短" in map_point_to_zone(0.50, 0.44, club_roi, "vertical_club")
        assert "長" in map_point_to_zone(0.50, 0.26, club_roi, "vertical_club")
        log("Short/Long orientation mapping verified (horizontal_wtt & vertical_club).")

        # 3. Verify bundled offline RTMO-s Pose + RTMDet-Nano-Hand ONNX models
        model_status = get_model_status()
        pose_path = resolve_model_path("rtmo-s.onnx")
        hand_path = resolve_model_path("rtmdet-nano-hand.onnx")
        log(f"ONNX Models: status={model_status} | pose={pose_path} | hand={hand_path}")
        assert model_status.get("poseModelReady") is True, f"Bundled rtmo-s.onnx missing: {pose_path}"
        assert model_status.get("handModelReady") is True, f"Bundled rtmdet-nano-hand.onnx missing: {hand_path}"

        pose_det = get_pose_detector(auto_download=False)
        hand_det = get_hand_detector(auto_download=False)
        assert pose_det is not None, "RTMOPoseDetector failed to initialize offline!"
        assert hand_det is not None, "RTMDetHandDetector failed to initialize offline!"

        blank_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        boxes, kps, kp_scores = pose_det.detect(blank_frame)
        hand_boxes = hand_det.detect(blank_frame[:160, :160])
        log(f"ONNX inference smoke test passed (pose_boxes={len(boxes)}, hand_boxes={len(hand_boxes)}).")

        # 4. Verify 6-Category Multi-Angle Video Cutter segment math & bidirectional time mapping
        sample_shots = [
            {"start": 0.0, "end": 8.0, "angle": "main_broadcast", "cutCategory": "fixed_table"},
            {"start": 8.0, "end": 10.5, "angle": "serve_eye_level", "cutCategory": "serve_eye_level"},
            {"start": 10.5, "end": 13.0, "angle": "oblique_side", "cutCategory": "oblique_side"},
            {"start": 13.0, "end": 16.5, "angle": "oblique_side", "cutCategory": "replay_slowmo", "isReplay": True},
            {"start": 16.5, "end": 18.8, "angle": "camera_pan", "cutCategory": "camera_pan"},
            {"start": 18.8, "end": 21.0, "angle": "closeup_break", "cutCategory": "closeup_reaction"},
            {"start": 21.0, "end": 26.0, "angle": "main_broadcast", "cutCategory": "fixed_table"},
        ]
        sample_rallies_cut = [
            {"id": 1, "start": 2.0, "end": 6.0},
            {"id": 2, "start": 21.5, "end": 25.0},
        ]
        segs = compute_fixed_table_segments(sample_rallies_cut, sample_shots, raw_duration=26.0)
        assert len(segs) == 2, f"Expected 2 fixed_table segments, got {len(segs)}"
        c_t = map_raw_to_clean_time(22.5, segs)
        assert c_t is not None and abs(map_clean_to_raw_time(c_t, segs) - 22.5) < 0.05
        cat_segs = compute_categorized_segments(
            sample_rallies_cut,
            [{"id": 1, "start": 13.0, "end": 16.5, "camera_angle": "斜面側拍視角"}],
            sample_shots,
            raw_duration=26.0,
        )
        for req_cat in ("fixed_table", "serve_eye_level", "oblique_side", "replay_slowmo", "camera_pan", "closeup_reaction"):
            assert len(cat_segs.get(req_cat) or []) >= 1, f"Missing category segments for {req_cat}"
        log(f"6-Category Video Cutter segment mapping verified (all 6 categories active).")

        # 5. Verify Tactical Analytics & AI Coaching Engine
        sample_rallies = [
            {"id": 1, "start": 1.0, "end": 5.0, "phase": "serve", "outcome": "win", "server": "A", "scoreBefore": "8-8", "strokes": 3, "peakSpeed": 68, "zone": "反手長", "shortBounces": 1, "longBounces": 2, "dominantSpin": "topspin_loop"},
            {"id": 2, "start": 6.0, "end": 11.0, "phase": "receive", "outcome": "loss", "server": "B", "scoreBefore": "9-8", "strokes": 4, "peakSpeed": 62, "zone": "正手短", "shortBounces": 2, "longBounces": 1, "dominantSpin": "backspin_push"},
        ]
        tactical = compute_tactical_analytics(sample_rallies, [], [], None)
        coach = generate_coaching_playbook({"A": "選手 A", "B": "選手 B"}, sample_rallies, tactical, None, "hd_25fps_pose_racket_measured")
        assert coach.get("ready") is True, "Coaching engine should be ready for measured provenance"
        assert len(coach.get("playerProfile", {}).get("radar", [])) == 6, "Coaching radar must have 6 dimensions"
        assert len(coach.get("matchStrategy", [])) == 4, "Coaching playbook must have 4 strategy cards"
        log(f"AI Coaching Engine verified (archetype={coach.get('playerProfile', {}).get('archetype')}).")

        # 6. Verify RapidOCR scoreboard reading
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

        # 7. Verify yt_dlp import
        import yt_dlp

        log(f"yt-dlp version: {yt_dlp.version.__version__}")

        # 8. Verify FastAPI + Uvicorn HTTP endpoints
        port = find_free_port(18765)
        server, _ = start_backend_thread(port)
        health = wait_for_server(port, timeout_sec=20.0)
        log(f"Health endpoint: {health}")
        assert health.get("status") == "ok"
        assert health.get("version") == "3.0.0"
        assert health.get("ffmpegAvailable") is True
        assert health.get("poseModelReady") is True
        assert health.get("handModelReady") is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
            assert "SpinLab Pro 3.0" in html, "Frontend HTML missing expected v3.0 title!"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wtt/catalog", timeout=5.0) as r:
            cat = json.loads(r.read().decode("utf-8"))
            assert cat.get("count", 0) >= 15, f"Expected >=15 curated WTT matches, got {cat.get('count')}"
        log(f"Frontend & WTT Catalog verified ({cat['count']} matches).")

        # 9. Verify pywebview import on Windows
        if sys.platform == "win32":
            import webview  # noqa: F401

            log("pywebview imported cleanly on Windows.")

        server.should_exit = True
        log("=== ALL SPINLAB PRO 3.0 SELF-TESTS PASSED! ===")
        return 0
    except Exception as exc:
        import traceback

        log(f"SELF-TEST FAILED: {exc}\n{traceback.format_exc()}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SpinLab Pro 3.0 Desktop Application")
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
                title="SpinLab Pro 3.0 — AI 固定球桌切割・骨架手拍球追蹤・生物力學與戰略教練系統",
                url=url,
                width=1480,
                height=940,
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
