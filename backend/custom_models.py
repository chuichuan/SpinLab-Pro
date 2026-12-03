"""Auto-Drop-In Custom Trained ONNX Model Manager for SpinLab Pro 5.0 ("AI Trains AI").

Automatically detects and loads user-trained (or downloaded) specialized ONNX models from
`models/` (bundled or writable data dir) without changing a single line of code:
  1. `camera_cls.onnx`  — 4-class shot gate (main_table_play / closeup_player / replay_slowmo / crowd_other)
  2. `table_pose.onnx`  — YOLO-pose 6-keypoint table quad (TL, TR, BR, BL) + center net (Top, Bot)
  3. `ball_tracknet.onnx` (or `ball_det.onnx`) — 3-frame stacked temporal ball tracker or YOLO ball detector

If any custom ONNX model is not present yet, returns clean `None` so the built-in
hybrid OpenCV + closeup-hard-gate engine runs smoothly with zero errors.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from hw_scheduler import create_onnx_session
from paths import get_data_dir, get_models_dir, resolve_model_path


CAMERA_CLASSES = ["main_table_play", "closeup_player", "replay_slowmo", "crowd_other"]
CAMERA_CLASS_LABELS_ZH = {
    "main_table_play": "正中球桌實戰",
    "closeup_player": "純人物特寫（無球桌）",
    "replay_slowmo": "斜拍／慢動作重播",
    "crowd_other": "觀眾／計分／過場",
}

_MODEL_LOCK = threading.Lock()
_LOADED_SESSIONS: Dict[str, Any] = {}
_LOADED_MTIMES: Dict[str, float] = {}


def _resolve_custom_model(filenames: Tuple[str, ...]) -> Optional[Path]:
    """Check writable data_dir/models FIRST (so newly uploaded user-trained ONNX wins), then bundled models/."""
    search_dirs = [get_models_dir(), get_data_dir() / "custom_models"]
    for fn in filenames:
        for d in search_dirs:
            p = d / fn
            if p.exists() and p.stat().st_size > 10_000:
                return p
        p_bundle = resolve_model_path(fn)
        if p_bundle.exists() and p_bundle.stat().st_size > 10_000:
            return p_bundle
    return None


def get_custom_models_status() -> Dict[str, Any]:
    cam_p = _resolve_custom_model(("camera_cls.onnx",))
    tbl_p = _resolve_custom_model(("table_pose.onnx",))
    ball_p = _resolve_custom_model(("ball_tracknet.onnx", "ball_det.onnx"))

    def _entry(p: Optional[Path], key: str, title: str, target_name: str) -> Dict[str, Any]:
        return {
            "key": key,
            "title": title,
            "filename": p.name if p else target_name,
            "ready": p is not None,
            "path": str(p) if p else None,
            "sizeMb": round(p.stat().st_size / (1024 * 1024), 2) if p else 0.0,
        }

    return {
        "cameraCls": _entry(cam_p, "camera_cls", "鏡頭 4 分類守門員（擋純拍人假球）", "camera_cls.onnx"),
        "tablePose": _entry(tbl_p, "table_pose", "球桌 4 角點＋中網關鍵點模型", "table_pose.onnx"),
        "ballTrack": _entry(ball_p, "ball_tracknet", "專用高速桌球偵測／追蹤模型", "ball_tracknet.onnx"),
    }


def _get_or_load_session(slot: str, filenames: Tuple[str, ...], intra_threads: int = 2):
    p = _resolve_custom_model(filenames)
    if p is None:
        return None
    mtime = p.stat().st_mtime
    with _MODEL_LOCK:
        if slot in _LOADED_SESSIONS and _LOADED_MTIMES.get(slot) == mtime:
            return _LOADED_SESSIONS[slot]
        try:
            sess = create_onnx_session(str(p), intra_threads=intra_threads)
            _LOADED_SESSIONS[slot] = sess
            _LOADED_MTIMES[slot] = mtime
            return sess
        except Exception:
            return None


def reload_custom_models() -> Dict[str, Any]:
    with _MODEL_LOCK:
        _LOADED_SESSIONS.clear()
        _LOADED_MTIMES.clear()
    return get_custom_models_status()


def predict_camera_class_onnx(frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
    """Run custom `camera_cls.onnx` (YOLO11n-cls / MobileNetV3) if installed."""
    sess = _get_or_load_session("camera_cls", ("camera_cls.onnx",), intra_threads=2)
    if sess is None or frame_bgr is None or frame_bgr.size == 0:
        return None
    try:
        inp = sess.get_inputs()[0]
        shape = inp.shape
        ih = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 224
        iw = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 224
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = sess.run(None, {inp.name: tensor})[0]
        logits = np.asarray(out, dtype=np.float32).reshape(-1)
        if logits.size < 2:
            return None
        # Convert to probabilities if not already normalized
        if float(np.min(logits)) < 0.0 or float(np.sum(logits)) > 1.05:
            ex = np.exp(logits - float(np.max(logits)))
            probs = ex / max(1e-6, float(np.sum(ex)))
        else:
            probs = logits
        idx = int(np.argmax(probs))
        cls_name = CAMERA_CLASSES[idx] if idx < len(CAMERA_CLASSES) else f"class_{idx}"
        return {
            "className": cls_name,
            "labelZh": CAMERA_CLASS_LABELS_ZH.get(cls_name, cls_name),
            "confidence": round(float(probs[idx]), 3),
            "isMainTable": cls_name == "main_table_play" and float(probs[idx]) >= 0.55,
            "source": "custom_onnx",
        }
    except Exception:
        return None


def predict_table_pose_onnx(frame_bgr: np.ndarray, conf_thresh: float = 0.45) -> Optional[Dict[str, Any]]:
    """Run custom YOLO11n-pose `table_pose.onnx` (4 table corners + 2 net endpoints) if installed.

    Expected YOLOv8/11-pose ONNX output shape: [1, 4 + 1 + 6*3, N] = [1, 23, N] (or [1, N, 23]).
    Keypoint order: 0=TL, 1=TR, 2=BR, 3=BL, 4=NetTop, 5=NetBot.
    Returns `{"found": False, ...}` if model is installed AND sees NO table (strong negative gate!),
    or `None` if model is not installed.
    """
    sess = _get_or_load_session("table_pose", ("table_pose.onnx",), intra_threads=2)
    if sess is None or frame_bgr is None or frame_bgr.size == 0:
        return None
    try:
        inp = sess.get_inputs()[0]
        shape = inp.shape
        ih = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
        iw = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

        h0, w0 = frame_bgr.shape[:2]
        scale = min(iw / float(w0), ih / float(h0))
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        pad_x = (iw - nw) // 2
        pad_y = (ih - nh) // 2
        canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        raw = np.asarray(sess.run(None, {inp.name: tensor})[0], dtype=np.float32)
        if raw.ndim == 3:
            raw = raw[0]
        # Normalize layout to [N, C] where C >= 17 (4 bbox + 1 conf + >=4*3 kpts)
        if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 64:
            raw = raw.T
        if raw.shape[1] < 17:
            return None

        confs = raw[:, 4]
        best_i = int(np.argmax(confs))
        best_c = float(confs[best_i])
        if best_c < conf_thresh:
            return {"found": False, "confidence": round(best_c, 3), "source": "custom_onnx"}

        kpts_flat = raw[best_i, 5:]
        n_kpts = len(kpts_flat) // 3
        if n_kpts < 4:
            return {"found": False, "confidence": round(best_c, 3), "source": "custom_onnx"}

        pts: List[List[float]] = []
        for k in range(min(6, n_kpts)):
            kx = (float(kpts_flat[k * 3]) - pad_x) / max(1.0, float(nw))
            ky = (float(kpts_flat[k * 3 + 1]) - pad_y) / max(1.0, float(nh))
            pts.append([round(float(np.clip(kx, 0.0, 1.0)), 4), round(float(np.clip(ky, 0.0, 1.0)), 4)])

        quad = pts[:4]
        if len(pts) >= 6:
            net_line = [pts[4], pts[5]]
        else:
            net_line = [
                [round((quad[0][0] + quad[1][0]) * 0.5, 4), round((quad[0][1] + quad[1][1]) * 0.5, 4)],
                [round((quad[2][0] + quad[3][0]) * 0.5, 4), round((quad[2][1] + quad[3][1]) * 0.5, 4)],
            ]
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        roi = {
            "x": round(min(xs), 4),
            "y": round(min(ys), 4),
            "w": round(max(0.05, max(xs) - min(xs)), 4),
            "h": round(max(0.05, max(ys) - min(ys)), 4),
        }
        return {
            "found": True,
            "quad": quad,
            "netLine": net_line,
            "roi": roi,
            "confidence": round(min(0.99, best_c), 3),
            "palette": "custom_onnx_pose",
            "source": "custom_onnx",
        }
    except Exception:
        return None


def predict_ball_onnx(
    frame_prev: Optional[np.ndarray],
    frame_cur: np.ndarray,
    frame_next: Optional[np.ndarray] = None,
    conf_thresh: float = 0.35,
) -> Optional[Dict[str, Any]]:
    """Run custom `ball_tracknet.onnx` (9-ch 3-frame heatmap) or `ball_det.onnx` (YOLO ball detector) if installed."""
    sess = _get_or_load_session("ball_tracknet", ("ball_tracknet.onnx", "ball_det.onnx"), intra_threads=2)
    if sess is None or frame_cur is None or frame_cur.size == 0:
        return None
    try:
        inp = sess.get_inputs()[0]
        shape = inp.shape
        ic = int(shape[1]) if len(shape) >= 4 and isinstance(shape[1], int) else 3
        ih = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 288
        iw = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 512

        def _prep(fr: np.ndarray) -> np.ndarray:
            rgb = cv2.cvtColor(cv2.resize(fr, (iw, ih), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)

        if ic == 9:
            f0 = frame_prev if frame_prev is not None else frame_cur
            f2 = frame_next if frame_next is not None else frame_cur
            tensor = np.concatenate([_prep(f0), _prep(frame_cur), _prep(f2)], axis=0)[None, ...]
            out = np.asarray(sess.run(None, {inp.name: tensor})[0], dtype=np.float32)
            # TrackNet/WASB heatmap: [1, C, H, W] -> take last or max channel heatmap
            hm = out[0, -1] if out.ndim == 4 else (out[0] if out.ndim == 3 else out)
            max_v = float(np.max(hm))
            if max_v < conf_thresh:
                return {"found": False, "confidence": round(max_v, 3), "source": "custom_onnx"}
            py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
            return {
                "found": True,
                "x": round(float(px) / max(1.0, float(hm.shape[1])), 4),
                "y": round(float(py) / max(1.0, float(hm.shape[0])), 4),
                "confidence": round(min(0.99, max_v), 3),
                "source": "custom_onnx_tracknet",
            }
        else:
            # Standard 3-ch YOLO ball detector: [1, 5, N]
            tensor = _prep(frame_cur)[None, ...]
            raw = np.asarray(sess.run(None, {inp.name: tensor})[0], dtype=np.float32)
            if raw.ndim == 3:
                raw = raw[0]
            if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 16:
                raw = raw.T
            if raw.shape[1] < 5:
                return None
            best_i = int(np.argmax(raw[:, 4]))
            best_c = float(raw[best_i, 4])
            if best_c < conf_thresh:
                return {"found": False, "confidence": round(best_c, 3), "source": "custom_onnx"}
            cx = float(raw[best_i, 0]) / float(iw)
            cy = float(raw[best_i, 1]) / float(ih)
            return {
                "found": True,
                "x": round(float(np.clip(cx, 0.0, 1.0)), 4),
                "y": round(float(np.clip(cy, 0.0, 1.0)), 4),
                "confidence": round(min(0.99, best_c), 3),
                "source": "custom_onnx_yolo",
            }
    except Exception:
        return None
