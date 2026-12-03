"""SpinLab Pro 3.0 — Standalone Windows Desktop Application Launcher.

Starts the embedded FastAPI + RapidOCR + RTMO-s ONNX Pose + RTMDet-Nano-Hand ONNX +
OpenCV + FFmpeg + yt-dlp server on a free local port and opens a native Windows Edge
WebView2 window (with automatic x64 WebView2Loader.dll PATH fix, persistent WebView2
profile storage_path, live /api/ui-ready render watchdog, and seamless Edge/Chrome
standalone --app window fallback if WebView2 fails or black-screens).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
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

from paths import get_data_dir, is_frozen, resolve_model_path, setup_bundled_binaries  # noqa: E402

setup_bundled_binaries()

# Redirect stdout/stderr to a persistent startup log in frozen console=False mode (never hide errors in devnull!)
_STARTUP_LOG_FILE = get_data_dir() / "spinlab_startup.log"
if sys.stdout is None or sys.stderr is None:
    try:
        _log_fh = open(_STARTUP_LOG_FILE, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = _log_fh
        if sys.stderr is None:
            sys.stderr = _log_fh
    except OSError:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _log_startup(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(_STARTUP_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _prepare_windows_webview2_env() -> Path:
    """Fix pywebview 6.x Windows x64 WebView2Loader.dll search order & writable profile directory.

    pywebview 6.2.1 appends win-arm64 BEFORE win-x64 to PATH, which can cause BadImageFormatException
    on x64 Windows and leave WebView2 stuck on a solid black window. Prepending win-x64 first and
    using a persistent storage_path avoids both the DLL mismatch and pywebview's destroyed-tempdir bug.
    """
    wv_profile = get_data_dir() / "webview2_profile"
    wv_profile.mkdir(parents=True, exist_ok=True)

    if sys.platform != "win32":
        return wv_profile

    dll_dirs = [
        _BASE / "webview" / "lib" / "runtimes" / "win-x64" / "native",
        _BASE / "webview" / "lib",
        _BASE,
    ]
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        dll_dirs.insert(0, exe_dir)
        dll_dirs.insert(1, exe_dir / "_internal" / "webview" / "lib" / "runtimes" / "win-x64" / "native")
        dll_dirs.insert(2, exe_dir / "_internal" / "webview" / "lib")

    cur_path = os.environ.get("PATH", "")
    parts = [
        p for p in cur_path.split(os.pathsep)
        if p and "win-arm64" not in p.lower() and "win-x86" not in p.lower()
    ]
    for d in reversed(dll_dirs):
        if d.exists():
            ds = str(d)
            if ds not in parts:
                parts.insert(0, ds)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(ds)
                except OSError:
                    pass
    os.environ["PATH"] = os.pathsep.join(parts)
    os.environ["WEBVIEW2_USER_DATA_FOLDER"] = str(wv_profile)
    return wv_profile


def _find_chromium_app_browser() -> str | None:
    """Locate Microsoft Edge or Google Chrome on Windows for clean standalone --app window mode."""
    if sys.platform != "win32":
        return None
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pfx86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(pfx86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(pfx86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for name in ("msedge.exe", "chrome.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _launch_browser_app_mode(url: str, server_thread: threading.Thread) -> None:
    """Open SpinLab Pro 3.0 in clean Edge/Chrome standalone app window (zero tabs) or default browser."""
    browser_exe = _find_chromium_app_browser()
    if browser_exe:
        profile_dir = get_data_dir() / "app_browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            browser_exe,
            f"--app={url}",
            "--window-size=1480,940",
            f"--user-data-dir={profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-mode",
        ]
        _log_startup(f"Launching standalone browser app window: {browser_exe} --app={url}")
        try:
            proc = subprocess.Popen(cmd)
            proc.wait()
            return
        except Exception as exc:
            _log_startup(f"Standalone app launch failed ({exc}); falling back to default web browser.")

    _log_startup(f"Opening default web browser at {url}")
    webbrowser.open(url)
    try:
        while server_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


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


def run_self_test(gui_test: bool = False) -> int:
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
        log("=== SpinLab Pro 5.0.0 Frozen Self-Test ===")
        log(f"Python: {sys.version}")
        log(f"Frozen: {is_frozen()} | DataDir: {get_data_dir()}")

        # 1. Verify bundled FFmpeg & QuickJS (for YouTube HD yt-dlp JS solver)
        ffmpeg_path = shutil.which("ffmpeg")
        qjs_path = shutil.which("qjs") or shutil.which("qjs.exe")
        log(f"FFmpeg: {ffmpeg_path} | QuickJS: {qjs_path}")
        assert ffmpeg_path, "FFmpeg not found in bundled PATH!"
        if sys.platform == "win32" and is_frozen():
            assert qjs_path, "Bundled QuickJS (qjs.exe) not found in frozen PATH!"

        # 2. Verify OpenCV + RapidOCR bundled ONNX models + v5.0 Closeup Gate/Doubles/Serve/TrainingFactory/CustomONNX/MatchRadar
        import io
        import tempfile
        import zipfile
        import cv2
        import numpy as np
        from analyzer import map_point_to_zone
        from coaching_engine import compute_tactical_analytics, generate_coaching_playbook
        from custom_models import get_custom_models_status, predict_camera_class_onnx
        from hw_scheduler import compute_parallel_plan, detect_hardware_profile
        from llm_copilot import _extract_json_from_text, estimate_cost_usd, mask_llm_config
        from main import AnalyzeVideoRequest, UI_READY_EVENT, UI_READY_INFO, YouTubeDownloadAnalyzeRequest
        from player_identity import (
            compute_ittf_rule_swap,
            detect_match_format,
            extract_player_appearance,
            infer_dominant_hand_from_evidence,
            resolve_match_player_identities,
            resolve_match_servers,
        )
        from pose_racket_tracker import get_hand_detector, get_model_status, get_pose_detector
        from scoreboard_ocr import get_ocr_engine
        from stroke_classifier import classify_stroke_technique
        from table_tracker import (
            detect_table_quad_in_frame,
            is_closeup_person_frame,
            point_in_table_air_corridor,
            quad_to_table_uv,
            roi_to_default_quad,
        )
        from training_factory import (
            add_training_sample_from_frame,
            build_training_dataset_zip,
            get_dataset_summary,
            update_training_sample,
        )
        from video_cutter import (
            _ffmpeg_concat_segments,
            compute_categorized_segments,
            compute_fixed_table_segments,
            map_clean_to_raw_time,
            map_raw_to_clean_time,
        )
        from wtt_catalog import MATCH_SEARCH_PRESETS, _classify_match_tags_and_format

        # 2A. Verify v5.0 Closeup / Non-Table Hard Gate (Wooden-Floor Safe!) + Auto-Drop-In Custom ONNX Status
        wood_floor = np.full((360, 640, 3), (125, 165, 205), dtype=np.uint8)  # Tan wooden gym floor
        cu_wood = is_closeup_person_frame(wood_floor)
        assert cu_wood["isCloseup"] is False, f"Wooden gym floor falsely flagged as closeup: {cu_wood}"
        portrait_face = np.full((360, 640, 3), (38, 32, 42), dtype=np.uint8)
        cv2.ellipse(portrait_face, (320, 140), (62, 78), 0, 0, 360, (132, 165, 212), -1)  # Realistic closeup face blob
        cu_face = is_closeup_person_frame(portrait_face)
        assert cu_face["isCloseup"] is True, f"Portrait player closeup missed: {cu_face}"
        cm_stat = get_custom_models_status()
        assert "cameraCls" in cm_stat and "tablePose" in cm_stat and "ballTrack" in cm_stat
        assert predict_camera_class_onnx(portrait_face) is None or isinstance(predict_camera_class_onnx(portrait_face), dict)
        log("v5.0 Wooden-Floor-Safe Closeup Hard Gate & Custom ONNX auto-drop-in verified.")

        # 2B. Verify v5.0 Doubles 4-Player Format Detection + ITTF Singles & Doubles Serve-Rotation State Machine
        fmt_dbl = detect_match_format("2026 台灣國小自由盃 男雙決賽", "王小明/陳大華", "林小傑/張小軒", avg_court_players=3.8)
        assert fmt_dbl["matchFormat"] == "doubles" and len(fmt_dbl["roster"]) == 4
        dbl_rallies = [
            {"id": 1, "gameNum": 1, "scoreBefore": "0-0", "strokes": 4},
            {"id": 2, "gameNum": 1, "scoreBefore": "1-0", "strokes": 3},
            {"id": 3, "gameNum": 1, "scoreBefore": "1-1", "strokes": 5},
            {"id": 4, "gameNum": 1, "scoreBefore": "2-2", "strokes": 4},
            {"id": 5, "gameNum": 1, "scoreBefore": "10-10", "strokes": 6},
            {"id": 6, "gameNum": 1, "scoreBefore": "11-10", "strokes": 3},
        ]
        rot_dbl = resolve_match_servers(dbl_rallies, match_format="doubles", first_server_by_game_override={1: "A"})
        assert [r["serverPlayerSlot"] for r in dbl_rallies] == ["A1", "A1", "B1", "A2", "A2", "B2"], f"Doubles rotation mismatch: {[r['serverPlayerSlot'] for r in dbl_rallies]}"
        assert rot_dbl["ruleLockedCount"] == 6
        log("v5.0 Doubles 4-Player Format & ITTF Singles/Doubles Serve-Rotation State Machine verified.")

        # 2C. Verify v5.0 All-Web Multi-Tier Match Radar Presets (Taiwan Elementary/Youth/Club/Doubles/Team/WTT)
        assert len(MATCH_SEARCH_PRESETS) >= 6
        assert any("國小" in p["label"] for p in MATCH_SEARCH_PRESETS)
        assert any("團體" in p["label"] for p in MATCH_SEARCH_PRESETS)
        assert any("雙打" in p["label"] for p in MATCH_SEARCH_PRESETS)
        cat_tw, fmt_tw, tags_tw = _classify_match_tags_and_format("114年自由盃國小組桌球錦標賽 男雙團體決賽")
        assert cat_tw == "MD" and fmt_tw == "doubles" and any("國小" in t for t in tags_tw) and any("團體" in t for t in tags_tw)
        log("v5.0 All-Web Multi-Tier Match Radar Presets (Taiwan Elementary/Doubles/Team) verified.")

        # 2D. Verify v5.0 AI-Trains-AI Training Factory (Add -> Approve -> Export YOLO + Free Colab GPU Notebook ZIP)
        with tempfile.TemporaryDirectory(prefix="spinlab_train_test_") as t_ds:
            rec_pos = add_training_sample_from_frame(
                t_ds, wood_floor, category="main_table_play", status="pending",
                source_project_id="st", source_title="SelfTest", timestamp_sec=1.5,
                table_quad=[[0.25, 0.40], [0.75, 0.40], [0.80, 0.66], [0.20, 0.66]],
                ball_point=[0.50, 0.46], ai_confidence=0.9,
            )
            rec_neg = add_training_sample_from_frame(
                t_ds, portrait_face, category="closeup_player", status="approved",
                source_project_id="st", source_title="SelfTest", timestamp_sec=3.0, ai_confidence=0.92,
            )
            update_training_sample(t_ds, rec_pos["id"], {"status": "approved"})
            ds_sum = get_dataset_summary(t_ds)
            assert ds_sum["approved"] == 2 and ds_sum["approvedTableQuads"] == 1 and ds_sum["approvedBallPoints"] == 1 and ds_sum["approvedNegativeFrames"] == 1
            zbytes = build_training_dataset_zip(t_ds, include_pending=False)
            with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                znames = set(zf.namelist())
                assert "SpinLab_Pro_Train_ONNX_Colab.ipynb" in znames
                assert "table_pose/data.yaml" in znames
                assert "ball_det/data.yaml" in znames
                assert "ball_det/ball_coords.csv" in znames
                nb_json = json.loads(zf.read("SpinLab_Pro_Train_ONNX_Colab.ipynb").decode("utf-8"))
                assert len(nb_json.get("cells") or []) >= 4
        log("v5.0 AI-Trains-AI Training Factory & Colab GPU Exporter ZIP verified.")

        # Verify Optional Ultra-Low-Token LLM Co-Pilot helpers (default OFF = 0 Token!)
        assert _extract_json_from_text('```json\n{"ok": true, "hand": "right"}\n```')["hand"] == "right"
        assert estimate_cost_usd("custom", "qwen2.5vl:7b", 5000, 1000, base_url="http://localhost:11434/v1") == 0.0
        assert 0.0 < estimate_cost_usd("gemini", "gemini-2.5-flash", 2000, 500) < 0.002
        masked_demo = mask_llm_config({"enabled": False, "provider": "gemini", "model": "gemini-2.5-flash", "apiKey": "AIzaSySecretKey123456"})
        assert "SecretKey" not in masked_demo["apiKeyMasked"] and masked_demo["hasApiKey"] is True
        log("Optional Ultra-Low-Token LLM Co-Pilot helpers & key masking verified.")

        # Verify Hardware Auto-Scheduler (CPU / CUDA / DirectML) & Multi-Thread Parallel Plan
        hw = detect_hardware_profile()
        plan = compute_parallel_plan(5, hw)
        log(f"Hardware profile: {hw.get('label')} | Parallel plan(5): workers={plan['workers']}, intra={plan['intraOpThreads']}")
        assert plan["workers"] >= 1 and plan["intraOpThreads"] >= 1

        # Verify Dynamic 4-Corner Table Quad Tracker, Perspective Homography & Air-Corridor Gate
        synth_tbl = np.full((360, 640, 3), (118, 96, 138), dtype=np.uint8)  # Bright WTT court floor
        poly_tbl = np.array([[220, 152], [420, 152], [448, 224], [192, 224]], dtype=np.int32)
        cv2.fillConvexPoly(synth_tbl, poly_tbl, (64, 58, 60))  # Lit matte-charcoal WTT table top (L~58)
        cv2.polylines(synth_tbl, [poly_tbl], True, (185, 70, 165), 3)  # Purple LED table rim
        cv2.line(synth_tbl, (320, 144), (320, 226), (235, 235, 240), 2)  # Center net
        tbl_det = detect_table_quad_in_frame(synth_tbl, orientation="horizontal_wtt")
        assert tbl_det is not None and tbl_det.get("confidence", 0) >= 0.45, f"Table quad tracker failed: {tbl_det}"
        q_det = tbl_det["quad"]
        u_mid, v_mid = quad_to_table_uv(0.50, 0.52, q_det)
        assert 0.35 <= u_mid <= 0.65 and 0.25 <= v_mid <= 0.75, f"Homography center out of range: {(u_mid, v_mid)}"
        assert point_in_table_air_corridor(0.50, 0.44, q_det) is True, "Ball above net must pass air corridor!"
        assert point_in_table_air_corridor(0.50, 0.86, q_det) is False, "Floor logo below table must be rejected!"
        log(f"Dynamic Table Quad & Air-Corridor verified (conf={tbl_det['confidence']}, palette={tbl_det.get('palette')}).")

        # Verify 9-Technique Stroke Classifier (發/擰/撕/拉/殺/切/削/挑/防)
        st_flick = classify_stroke_technique(
            is_forehand=False, racket_speed_ms=4.1, wrist_speed_ms=3.4,
            dy_norm=-0.022, dx_toward_table=0.025, dist_table_m=0.85,
            elbow_deg=105.0, knee_deg=128.0, torso_twist_deg=18.0, prev_bounce_short=True,
        )
        assert st_flick["categoryZh"] == "擰", f"Expected 擰, got {st_flick}"
        st_loop = classify_stroke_technique(
            is_forehand=True, racket_speed_ms=6.1, wrist_speed_ms=4.2,
            dy_norm=-0.020, dx_toward_table=0.032, dist_table_m=1.15,
            elbow_deg=118.0, knee_deg=132.0, torso_twist_deg=26.0, ball_speed_kmh=74.0, ball_spin_type="heavy_topspin",
        )
        assert st_loop["categoryZh"] == "拉", f"Expected 拉, got {st_loop}"
        st_cut = classify_stroke_technique(
            is_forehand=False, racket_speed_ms=2.3, wrist_speed_ms=1.6,
            dy_norm=0.011, dx_toward_table=0.015, dist_table_m=0.78,
            elbow_deg=112.0, knee_deg=135.0, torso_twist_deg=10.0, prev_bounce_short=True, ball_spin_type="backspin_push",
        )
        assert st_cut["categoryZh"] == "切", f"Expected 切, got {st_cut}"
        st_chop = classify_stroke_technique(
            is_forehand=False, racket_speed_ms=3.5, wrist_speed_ms=2.5,
            dy_norm=0.018, dx_toward_table=0.010, dist_table_m=1.65,
            elbow_deg=135.0, knee_deg=140.0, torso_twist_deg=14.0, ball_spin_type="backspin_push",
        )
        assert st_chop["categoryZh"] == "削", f"Expected 削, got {st_chop}"
        log("9-Technique Skeleton+Racket Stroke Classifier verified (擰/拉/切/削).")

        # Verify unlimited full-match duration defaults (0.0 = entire 30-90+ minute match, never capped at 6 min!)
        assert YouTubeDownloadAnalyzeRequest(url="https://youtu.be/dQw4w9WgXcQ").maxDuration == 0.0
        assert AnalyzeVideoRequest(videoId="sample").maxDuration == 0.0
        log("Unlimited full-match maxDuration=0.0 API defaults verified.")

        # Verify horizontal WTT & vertical club Short/Long + Left/Right handedness zone mapping (with perspective quad!)
        wtt_roi = {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
        wtt_quad = roi_to_default_quad(wtt_roi, "horizontal_wtt")
        assert "短" in map_point_to_zone(0.54, 0.52, wtt_roi, "horizontal_wtt", table_quad=wtt_quad)
        assert "長" in map_point_to_zone(0.62, 0.52, wtt_roi, "horizontal_wtt", table_quad=wtt_quad)
        # Left player (rx<0.50) at far sideline (ry<0.34): righty=反手, lefty=正手!
        assert "反手" in map_point_to_zone(0.38, 0.43, wtt_roi, "horizontal_wtt", slot0_dom_hand="right")
        assert "正手" in map_point_to_zone(0.38, 0.43, wtt_roi, "horizontal_wtt", slot0_dom_hand="left")
        club_roi = {"x": 0.20, "y": 0.20, "w": 0.60, "h": 0.60}
        assert "短" in map_point_to_zone(0.50, 0.44, club_roi, "vertical_club")
        assert "長" in map_point_to_zone(0.50, 0.26, club_roi, "vertical_club")
        log("Perspective Short/Long + Left/Right handedness zone mapping verified.")

        # 2B. Verify ITTF Side-Swap Rules (End-of-Game & Deciding-Game 5-Point Swap), Jersey Re-ID & Unbiased Auto Handedness
        assert compute_ittf_rule_swap(0, 0, 3, 2, best_of=5)["swapped"] is False  # G1
        assert compute_ittf_rule_swap(1, 0, 2, 1, best_of=5)["swapped"] is True   # G2 swap
        assert compute_ittf_rule_swap(1, 1, 8, 7, best_of=5)["swapped"] is False  # G3 swap back
        assert compute_ittf_rule_swap(2, 2, 4, 4, best_of=5)["swapped"] is False  # G5 deciding before 5 pts
        d5_bo5 = compute_ittf_rule_swap(2, 2, 5, 4, best_of=5)
        assert d5_bo5["swapped"] is True and d5_bo5["isDeciding5Swap"] is True    # G5 deciding at 5 pts!
        d5_bo7 = compute_ittf_rule_swap(3, 3, 5, 3, best_of=7)
        assert d5_bo7["swapped"] is True and d5_bo7["isDeciding5Swap"] is True    # G7 deciding at 5 pts!

        # Verify Skeleton-Guided Jersey Re-ID + Multi-Game Identity Resolution (Blue A vs Red B swapping sides!)
        blue_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        blue_frame[40:140, 50:110] = (200, 45, 20)   # Blue jersey (BGR)
        blue_frame[40:140, 210:270] = (25, 35, 215)  # Red jersey (BGR)
        k_l = np.zeros((17, 2), dtype=np.float32)
        k_l[5], k_l[6], k_l[11], k_l[12] = [60, 55], [100, 55], [60, 125], [100, 125]
        k_r = np.zeros((17, 2), dtype=np.float32)
        k_r[5], k_r[6], k_r[11], k_r[12] = [220, 55], [260, 55], [220, 125], [260, 125]
        sc_ok = np.ones(17, dtype=np.float32)
        app_blue = extract_player_appearance(blue_frame, k_l, sc_ok, np.array([50, 30, 110, 190], dtype=np.float32))
        app_red = extract_player_appearance(blue_frame, k_r, sc_ok, np.array([210, 30, 270, 190], dtype=np.float32))
        assert app_blue is not None and app_red is not None
        assert "藍" in app_blue["colorLabel"] and "紅" in app_red["colorLabel"]

        id_test_rallies = [
            {"id": 1, "start": 10.0, "end": 14.0, "gameNum": 1, "gamesScore": "0-0", "scoreBefore": "2-1", "server": "A"},
            {"id": 2, "start": 400.0, "end": 405.0, "gameNum": 2, "gamesScore": "1-0", "scoreBefore": "1-0", "server": "B"},
            {"id": 3, "start": 1800.0, "end": 1806.0, "gameNum": 5, "gamesScore": "2-2", "scoreBefore": "4-4", "server": "A"},
            {"id": 4, "start": 1850.0, "end": 1856.0, "gameNum": 5, "gamesScore": "2-2", "scoreBefore": "5-4", "server": "B"},
        ]
        id_slot_stats = {
            1: {"slot0_embs": [app_blue["emb"]], "slot1_embs": [app_red["emb"]], "slot0_bgrs": [app_blue["bgr"]], "slot1_bgrs": [app_red["bgr"]], "slot0_early_motion": 35.0, "slot1_early_motion": 8.0},
            2: {"slot0_embs": [app_red["emb"]], "slot1_embs": [app_blue["emb"]], "slot0_bgrs": [app_red["bgr"]], "slot1_bgrs": [app_blue["bgr"]], "slot0_early_motion": 30.0, "slot1_early_motion": 6.0},
            3: {"slot0_embs": [app_blue["emb"]], "slot1_embs": [app_red["emb"]], "slot0_bgrs": [app_blue["bgr"]], "slot1_bgrs": [app_red["bgr"]], "slot0_early_motion": 28.0, "slot1_early_motion": 7.0},
            4: {"slot0_embs": [app_red["emb"]], "slot1_embs": [app_blue["emb"]], "slot0_bgrs": [app_red["bgr"]], "slot1_bgrs": [app_blue["bgr"]], "slot0_early_motion": 32.0, "slot1_early_motion": 9.0},
        }
        id_res = resolve_match_player_identities(id_test_rallies, id_slot_stats, orientation="horizontal_wtt")
        assert id_res["slotToPlayer"][1] == {"slot0": "A", "slot1": "B"}
        assert id_res["slotToPlayer"][2] == {"slot0": "B", "slot1": "A"}  # G2 swapped!
        assert id_res["slotToPlayer"][3] == {"slot0": "A", "slot1": "B"}  # G5 4-4!
        assert id_res["slotToPlayer"][4] == {"slot0": "B", "slot1": "A"}  # G5 5-4 deciding swap!
        assert id_res["swapCount"] == 3 and any(ev["swapType"] == "deciding_5_points" for ev in id_res["sideSwapEvents"])
        hd_left = infer_dominant_hand_from_evidence({
            "blade_left": 12.0, "blade_right": 1.0, "impact_left": 6.0, "impact_right": 0.0,
            "fast_swing_left": 90.0, "fast_swing_right": 12.0, "vis_left": 80.0, "vis_right": 80.0,
            "peak_speed_p90_left": 1.5, "peak_speed_p90_right": 0.4,
        })
        assert hd_left["dominantHand"] == "left" and hd_left["confidence"] >= 0.85
        # Crucial v4.0 occlusion-unbiased test: Right-side right-hander (like Truls Möregårdh) whose right hand is occluded ~55% of frames!
        hd_right_occluded = infer_dominant_hand_from_evidence({
            "vis_left": 120.0, "vis_right": 52.0,
            "motion_left": 38.0, "motion_right": 26.0,
            "fast_swing_left": 18.0, "fast_swing_right": 22.0,
            "peak_speed_p90_left": 0.38, "peak_speed_p90_right": 1.42,
            "blade_left": 3.0, "blade_right": 9.0,
            "impact_left": 1.0, "impact_right": 8.0,
            "racket_ext_left": 0.8, "racket_ext_right": 5.5,
        })
        assert hd_right_occluded["dominantHand"] == "right", f"Right-side occlusion bias regression: {hd_right_occluded}"
        log("ITTF Side-Swap, Jersey Re-ID & Occlusion-Unbiased Auto Handedness verified!")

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

        # 4. Verify 6-Category Multi-Angle Video Cutter segment math, bidirectional mapping & chunked fast-seek concat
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

        # Smoke-test fast-seek chunked FFmpeg concat path (used for 30-90+ min matches)
        import tempfile

        with tempfile.TemporaryDirectory(prefix="spinlab_chunk_test_") as td:
            src_mp4 = Path(td) / "src.mp4"
            out_mp4 = Path(td) / "out.mp4"
            subprocess.run(
                [
                    ffmpeg_path, "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=navy:s=320x180:d=2.0:r=25",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    str(src_mp4),
                ],
                check=True,
                timeout=30,
            )
            _ffmpeg_concat_segments(
                ffmpeg_path,
                str(src_mp4),
                [{"rawStart": 0.0, "rawEnd": 0.7}, {"rawStart": 1.0, "rawEnd": 1.8}],
                out_mp4,
                has_audio=False,
                raw_duration=2400.0,
                force_chunked=True,
            )
            assert out_mp4.exists() and out_mp4.stat().st_size > 1000, "Chunked FFmpeg concat output invalid!"
        log("6-Category Video Cutter + Long-Match Fast-Seek Chunked Concat verified.")

        # 5. Verify Tactical Analytics & AI Coaching Engine
        sample_rallies = [
            {"id": 1, "start": 1.0, "end": 5.0, "gameNum": 1, "phase": "serve", "outcome": "win", "server": "A", "scoreBefore": "8-8", "strokes": 3, "peakSpeed": 68, "zone": "反手長", "shortBounces": 1, "longBounces": 2, "dominantSpin": "topspin_loop"},
            {"id": 2, "start": 6.0, "end": 11.0, "gameNum": 1, "phase": "receive", "outcome": "loss", "server": "B", "scoreBefore": "9-8", "strokes": 4, "peakSpeed": 62, "zone": "正手短", "shortBounces": 2, "longBounces": 1, "dominantSpin": "backspin_push"},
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

        # 8. Verify FastAPI + Uvicorn HTTP endpoints, offline vendor scripts, Project Memory, /teach, /api/llm/config & /api/training/*
        port = find_free_port(18765)
        server, _ = start_backend_thread(port)
        health = wait_for_server(port, timeout_sec=20.0)
        log(f"Health endpoint: {health}")
        assert health.get("status") == "ok"
        assert health.get("version") == "5.0.0"
        assert isinstance(health.get("hardware"), dict)
        assert isinstance(health.get("llmCopilot"), dict)
        assert isinstance(health.get("customModels"), dict)
        assert isinstance(health.get("trainingSummary"), dict)
        assert health.get("ffmpegAvailable") is True
        assert health.get("poseModelReady") is True
        assert health.get("handModelReady") is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/teaching-memory", timeout=5.0) as r:
            tm = json.loads(r.read().decode("utf-8"))
            assert "playerHandedness" in tm and "tablePriors" in tm

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/training/summary", timeout=5.0) as r:
            tsum = json.loads(r.read().decode("utf-8"))
            assert "summary" in tsum and "customModels" in tsum

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/llm/config", timeout=5.0) as r:
            lcfg = json.loads(r.read().decode("utf-8"))
            assert lcfg.get("enabled") is False and "presets" in lcfg

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
            assert "SpinLab Pro 5.0" in html, "Frontend HTML missing expected v5.0 title!"
            assert "tab-training" in html and "training-review-canvas" in html, "Frontend HTML missing AI Training Factory tab!"
            assert "match-preset-chips" in html, "Frontend HTML missing All-Web Match Radar presets!"
            assert "btn-teach-first-server" in html and "btn-teach-match-format" in html
            assert "btn-open-llm-modal" in html and "llm-modal" in html
            assert "btn-llm-calibrate-opening" in html and "btn-llm-review-rally" in html and "btn-llm-generate-dossier" in html
            assert "live-telemetry-panel" in html, "Frontend HTML missing right-side live telemetry panel!"
            assert "teach-ai-panel" in html, "Frontend HTML missing interactive Teach AI correction bar!"
            assert "btn-teach-flip-a" in html and "btn-teach-swap-sides" in html and "btn-teach-table-quad" in html
            assert "select-max-duration" in html, "Frontend HTML missing full-match duration selector!"
            assert "auto-identity-panel" in html, "Frontend HTML missing AI auto-identity/handedness panel!"
            assert "select-style" not in html, "Manual handedness selector #select-style must be removed!"
            assert "/static/vendor/tailwindcss.min.js" in html, "Local offline Tailwind bundle missing!"
            assert "btn-load-wtt-demo" not in html, "Virtual demo button must be removed!"
        for vfile in ("tailwindcss.min.js", "chart.umd.min.js", "lucide.min.js"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/static/vendor/{vfile}", timeout=5.0) as r:
                assert r.status == 200 and len(r.read()) > 50_000, f"Vendor asset {vfile} failed!"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wtt/catalog", timeout=5.0) as r:
            cat = json.loads(r.read().decode("utf-8"))
            assert cat.get("count", 0) >= 15, f"Expected >=15 curated matches, got {cat.get('count')}"
            assert len(cat.get("presets") or []) >= 6, "Expected >=6 multi-tier match radar presets!"

        # 8B. Round-trip test for /api/projects import -> /teach (handedness, swap, first_server, match_format) -> lookup -> export -> delete
        import_payload = json.dumps({
            "schema": "spinlab-pro-project",
            "schemaVersion": "5.0",
            "project": {
                "title": "SelfTest WTT Match",
                "youtubeId": "ZZ99SelfTst",
                "youtubeUrl": "https://www.youtube.com/watch?v=ZZ99SelfTst",
            },
            "result": {
                "videoName": "SelfTest WTT Match",
                "duration": 30.0,
                "players": {"A": "Player A", "B": "Player B"},
                "dataProvenance": "hd_25fps_pose_racket_measured",
                "tableQuad": wtt_quad,
                "rallies": sample_rallies,
                "replays": [],
                "poseTracking": {
                    "enabled": True,
                    "poseTimeline": [],
                    "playerBiomechanics": {
                        "A": {"dominantHand": "right", "dominantHandLabel": "右手持拍", "dominantHandConfidence": 0.9},
                        "B": {"dominantHand": "left", "dominantHandLabel": "左手持拍", "dominantHandConfidence": 0.7},
                    },
                    "identityTracking": {"slotToPlayer": {"1": {"slot0": "A", "slot1": "B"}, "2": {"slot0": "A", "slot1": "B"}}},
                },
                "youtube": {"id": "ZZ99SelfTst", "url": "https://www.youtube.com/watch?v=ZZ99SelfTst", "title": "SelfTest WTT Match"},
            },
        }).encode("utf-8")
        req_imp = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/projects/import",
            data=import_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_imp, timeout=5.0) as r:
            imp_resp = json.loads(r.read().decode("utf-8"))
            assert imp_resp.get("ok") is True and imp_resp["project"]["projectId"] == "yt_ZZ99SelfTst"

        # Teach API test: flip player B handedness, swap sides, switch doubles, set first server
        teach_hand_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst/teach",
            data=json.dumps({"action": "set_handedness", "player": "B", "hand": "right"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(teach_hand_req, timeout=5.0) as r:
            tr = json.loads(r.read().decode("utf-8"))
            assert tr.get("ok") is True and tr["result"]["poseTracking"]["playerBiomechanics"]["B"]["dominantHand"] == "right"

        teach_swap_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst/teach",
            data=json.dumps({"action": "swap_sides", "gameNum": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(teach_swap_req, timeout=5.0) as r:
            tr2 = json.loads(r.read().decode("utf-8"))
            assert tr2.get("ok") is True and tr2["result"]["poseTracking"]["identityTracking"]["slotToPlayer"]["1"]["slot0"] == "B"

        teach_dbl_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst/teach",
            data=json.dumps({"action": "set_match_format", "matchFormat": "doubles"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(teach_dbl_req, timeout=5.0) as r:
            tr3 = json.loads(r.read().decode("utf-8"))
            assert tr3.get("ok") is True and tr3["result"]["matchFormat"] == "doubles"

        teach_srv_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst/teach",
            data=json.dumps({"action": "set_first_server", "gameNum": 1, "firstServer": "B"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(teach_srv_req, timeout=5.0) as r:
            tr4 = json.loads(r.read().decode("utf-8"))
            assert tr4.get("ok") is True and tr4["result"]["serveRotation"]["firstServerByGame"]["1"] == "B"

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/projects/lookup?url=https://youtu.be/ZZ99SelfTst?t=12",
            timeout=5.0,
        ) as r:
            lk = json.loads(r.read().decode("utf-8"))
            assert lk.get("found") is True and len(lk["result"]["rallies"]) == 2
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst/export", timeout=5.0) as r:
            exp_pkg = json.loads(r.read().decode("utf-8"))
            assert exp_pkg.get("schema") == "spinlab-pro-project" and len(exp_pkg["result"]["rallies"]) == 2
        req_del = urllib.request.Request(f"http://127.0.0.1:{port}/api/projects/yt_ZZ99SelfTst", method="DELETE")
        with urllib.request.urlopen(req_del, timeout=5.0) as r:
            assert json.loads(r.read().decode("utf-8")).get("ok") is True
        log(f"Frontend, Offline Vendor JS, Match Radar ({cat['count']} matches + {len(cat['presets'])} presets), Project Memory, /teach (v5.0) & /api/training/* verified.")

        # 9. Verify Windows WebView2 DLLs, EdgeChromium detection, & optional live GUI render check
        if sys.platform == "win32":
            import logging
            import struct

            wv_profile = _prepare_windows_webview2_env()

            class _MemHandler(logging.Handler):
                def emit(self, record):
                    log(f"[pywebview:{record.levelname}] {record.getMessage()}")

            wv_logger = logging.getLogger("pywebview")
            wv_logger.setLevel(logging.INFO)
            wv_logger.addHandler(_MemHandler())

            import webview
            from webview.platforms import winforms

            log(f"pywebview={getattr(webview, '__version__', '?')} | is_chromium={winforms.is_chromium} | renderer={winforms.renderer}")
            x64_loader = shutil.which("WebView2Loader.dll", mode=os.F_OK)
            log(f"WebView2Loader.dll resolved on PATH: {x64_loader}")
            assert x64_loader, "WebView2Loader.dll not found on PATH!"
            assert "win-arm64" not in x64_loader.lower(), f"WRONG ARM64 WebView2Loader.dll resolved first: {x64_loader}!"
            with open(x64_loader, "rb") as _df:
                _hdr = _df.read(512)
                _pe_off = struct.unpack_from("<I", _hdr, 0x3C)[0]
                _df.seek(_pe_off + 4)
                _machine = struct.unpack("<H", _df.read(2))[0]
            log(f"WebView2Loader.dll PE Machine=0x{_machine:04X} (expected 0x8664 AMD64)")
            assert _machine == 0x8664, f"WebView2Loader.dll is NOT x64 AMD64 (got 0x{_machine:04X}): {x64_loader}"

            if gui_test and winforms.is_chromium:
                UI_READY_EVENT.clear()
                UI_READY_INFO.clear()
                webview.settings["ALLOW_DOWNLOADS"] = True
                test_win = webview.create_window(
                    title="SpinLab Pro 5.0 GUI Render Smoke Test",
                    url=f"http://127.0.0.1:{port}/",
                    width=1280,
                    height=800,
                    background_color="#0f172a",
                )

                def _close_after_ready():
                    ok = UI_READY_EVENT.wait(timeout=15.0)
                    log(f"Live Windows WebView2 GUI UI_READY={ok} | info={UI_READY_INFO}")
                    time.sleep(0.35)
                    try:
                        test_win.destroy()
                    except Exception:
                        pass

                threading.Thread(target=_close_after_ready, daemon=True).start()
                webview.start(gui="edgechromium", private_mode=False, storage_path=str(wv_profile), debug=False)
                assert UI_READY_EVENT.is_set(), f"Windows WebView2 failed to paint UI within 15s! info={UI_READY_INFO}"
                assert UI_READY_INFO.get("tailwindReady") is True, f"Tailwind did not load in WebView2: {UI_READY_INFO}"
                assert UI_READY_INFO.get("chartReady") is True, f"Chart.js did not load in WebView2: {UI_READY_INFO}"
                assert UI_READY_INFO.get("lucideReady") is True, f"Lucide did not load in WebView2: {UI_READY_INFO}"
                log("LIVE WINDOWS WEBVIEW2 GUI RENDER VERIFIED 100% (NO BLACK SCREEN)!")

        server.should_exit = True
        log("=== ALL SPINLAB PRO 5.0.0 SELF-TESTS PASSED! ===")
        if sys.platform == "win32" and gui_test:
            # Flush streams and exit cleanly before pythonnet/WinForms CLR finalizer teardown race (0xE0434352)
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(0)
        return 0
    except Exception as exc:
        import traceback

        log(f"SELF-TEST FAILED: {exc}\n{traceback.format_exc()}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SpinLab Pro 5.0 Desktop Application")
    parser.add_argument("--self-test", action="store_true", help="Run automated frozen-EXE smoke tests and exit")
    parser.add_argument("--gui-test", action="store_true", help="Include live Windows WebView2 GUI render verification in --self-test")
    parser.add_argument("--browser", action="store_true", help="Launch directly in Edge/Chrome standalone app window instead of WebView2")
    parser.add_argument("--disable-gpu", action="store_true", help="Disable WebView2 GPU compositing (safe mode for older graphics drivers)")
    parser.add_argument("--port", type=int, default=8765, help="Preferred localhost port")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(gui_test=args.gui_test)

    _log_startup("=== SpinLab Pro 5.0.0 Desktop Startup ===")
    if args.disable_gpu:
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--disable-gpu --disable-gpu-compositing"

    port = find_free_port(args.port)
    server, server_thread = start_backend_thread(port)
    wait_for_server(port, timeout_sec=25.0)
    url = f"http://127.0.0.1:{port}/"
    _log_startup(f"Backend healthy at {url}")

    from main import UI_READY_EVENT  # noqa: E402

    UI_READY_EVENT.clear()

    if args.browser:
        _launch_browser_app_mode(url, server_thread)
        server.should_exit = True
        return 0

    fallback_to_browser = False
    used_webview = False
    try:
        wv_profile = _prepare_windows_webview2_env()
        import webview

        use_webview = True
        if sys.platform == "win32":
            from webview.platforms import winforms

            _log_startup(f"Windows pywebview renderer={winforms.renderer} is_chromium={winforms.is_chromium}")
            if not winforms.is_chromium:
                _log_startup("Edge WebView2 Runtime not detected (avoiding broken IE11 mshtml); switching to browser app mode.")
                use_webview = False
                fallback_to_browser = True

        if use_webview:
            used_webview = True
            webview.settings["ALLOW_DOWNLOADS"] = True
            window = webview.create_window(
                title="SpinLab Pro 5.0 — 特寫防假球閘門・雙打4人與ITTF發球輪轉・AI訓練AI工廠・全網賽事雷達",
                url=url,
                width=1480,
                height=940,
                min_size=(1024, 680),
                background_color="#0f172a",
            )

            def _render_watchdog() -> None:
                nonlocal fallback_to_browser
                if not UI_READY_EVENT.wait(timeout=8.0):
                    _log_startup("WebView2 render watchdog timed out after 8s (black screen protection triggered); switching to Edge/Chrome standalone app window!")
                    fallback_to_browser = True
                    try:
                        window.destroy()
                    except Exception:
                        pass
                else:
                    _log_startup("WebView2 live UI render confirmed (/api/ui-ready received).")

            threading.Thread(target=_render_watchdog, name="ui-watchdog", daemon=True).start()
            webview.start(
                gui="edgechromium" if sys.platform == "win32" else None,
                private_mode=False,
                storage_path=str(wv_profile),
                debug=False,
            )
    except Exception as exc:
        _log_startup(f"WebView2 startup exception ({exc}); falling back to browser app mode.")
        fallback_to_browser = True

    if fallback_to_browser:
        _launch_browser_app_mode(url, server_thread)

    server.should_exit = True
    if sys.platform == "win32" and used_webview:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
