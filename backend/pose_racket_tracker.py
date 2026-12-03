"""Multi-Player Skeleton (RTMO-s ONNX), Hand (RTMDet-Nano-Hand ONNX),
Racket Blade & Swing-Arc Tracker, and Table Tennis Biomechanics Engine (SpinLab Pro 3.0).

Zero PyTorch / zero MMCV dependencies — runs purely on onnxruntime + OpenCV + NumPy.
Models are bundled inside models/ in the Windows EXE or auto-downloaded from the
Apache 2.0 HuggingFace Tau-J/RTMPose mirror on first dev run.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import math
import os
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from hw_scheduler import compute_parallel_plan, create_onnx_session, detect_hardware_profile
from paths import get_models_dir, resolve_model_path
from player_identity import (
    extract_player_appearance,
    infer_dominant_hand_from_evidence,
    resolve_match_player_identities,
)
from stroke_classifier import classify_stroke_technique
from table_tracker import quad_to_roi

# Apache 2.0 ONNX Model Zoo mirrors (OpenMMLab official exports mirrored on HuggingFace)
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "rtmo-s.onnx": {
        "url": "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip",
        "fallback_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip",
    },
    "rtmdet-nano-hand.onnx": {
        "url": "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
        "fallback_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
    },
}

# Standard COCO-17 Keypoint indices
KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16

_SESSION_LOCK = threading.Lock()
_POSE_SESSION: Optional["RTMOPoseDetector"] = None
_HAND_SESSION: Optional["RTMDetHandDetector"] = None


def _download_onnx_from_zip(filename: str) -> Optional[Path]:
    spec = MODEL_SPECS.get(filename)
    if not spec:
        return None
    dest = get_models_dir() / filename
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    for key in ("url", "fallback_url"):
        url = spec.get(key)
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SpinLabPro/4.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                onnx_files = [m for m in zf.namelist() if m.endswith(".onnx")]
                if not onnx_files:
                    continue
                tmp = dest.with_suffix(".tmp")
                tmp.write_bytes(zf.read(onnx_files[0]))
                tmp.replace(dest)
                return dest
        except Exception:
            continue
    return None


def ensure_onnx_model(filename: str, auto_download: bool = True) -> Optional[Path]:
    path = resolve_model_path(filename)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    if auto_download:
        return _download_onnx_from_zip(filename)
    return None


def get_model_status() -> Dict[str, Any]:
    pose_p = resolve_model_path("rtmo-s.onnx")
    hand_p = resolve_model_path("rtmdet-nano-hand.onnx")
    return {
        "poseModelReady": pose_p.exists() and pose_p.stat().st_size > 100_000,
        "handModelReady": hand_p.exists() and hand_p.stat().st_size > 100_000,
        "poseModelPath": str(pose_p),
        "handModelPath": str(hand_p),
    }


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.50) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thr]
    return keep


class RTMOPoseDetector:
    """Pure ONNX Runtime one-stage multi-person 17-keypoint detector (RTMO-s, 640x640)."""

    def __init__(
        self,
        onnx_path: str,
        input_size: int = 640,
        intra_threads: Optional[int] = None,
        providers: Optional[List[str]] = None,
    ):
        thr = intra_threads if intra_threads is not None else max(1, min(4, os.cpu_count() or 2))
        self.sess = create_onnx_session(
            onnx_path, intra_threads=thr, inter_threads=1, providers=providers
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.input_size = input_size

    def detect(
        self, frame_bgr: np.ndarray, score_thr: float = 0.28, nms_thr: float = 0.50
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (boxes [N, 5], keypoints [N, 17, 2], kpt_scores [N, 17]) in pixel coordinates."""
        h, w = frame_bgr.shape[:2]
        sz = self.input_size
        ratio = min(sz / float(h), sz / float(w))
        nw, nh = int(w * ratio), int(h * ratio)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((sz, sz, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = resized

        # RTMO-s ONNX expects BGR float32 in [0, 255] with shape (1, 3, 640, 640)
        blob = padded.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        dets_out, kpts_out = self.sess.run(None, {self.input_name: blob})

        dets = dets_out[0]  # (K, 5) -> x1, y1, x2, y2, score
        kpts = kpts_out[0]  # (K, 17, 3) -> x, y, score
        if dets.size == 0:
            return np.zeros((0, 5)), np.zeros((0, 17, 2)), np.zeros((0, 17))

        boxes = dets[:, :4] / ratio
        scores = dets[:, 4]
        valid = scores >= score_thr
        if not np.any(valid):
            return np.zeros((0, 5)), np.zeros((0, 17, 2)), np.zeros((0, 17))

        boxes = boxes[valid]
        scores = scores[valid]
        kpts = kpts[valid]
        keep = _nms_xyxy(boxes, scores, iou_thr=nms_thr)
        if not keep:
            return np.zeros((0, 5)), np.zeros((0, 17, 2)), np.zeros((0, 17))

        boxes_k = np.concatenate([boxes[keep], scores[keep, np.newaxis]], axis=1)
        xy_k = kpts[keep, :, :2] / ratio
        sc_k = kpts[keep, :, 2]
        return boxes_k, xy_k, sc_k


class RTMDetHandDetector:
    """Pure ONNX Runtime lightweight hand detector (RTMDet-Nano-Hand, 320x320, 3.8 MB)."""

    MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)

    def __init__(
        self,
        onnx_path: str,
        input_size: int = 320,
        intra_threads: Optional[int] = None,
        providers: Optional[List[str]] = None,
    ):
        thr = intra_threads if intra_threads is not None else max(1, min(4, os.cpu_count() or 2))
        self.sess = create_onnx_session(
            onnx_path, intra_threads=thr, inter_threads=1, providers=providers
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.input_size = input_size

    def detect(self, crop_bgr: np.ndarray, score_thr: float = 0.25) -> np.ndarray:
        """Return hand boxes [M, 5] (x1, y1, x2, y2, score) in crop pixel coordinates."""
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        h, w = crop_bgr.shape[:2]
        if h < 12 or w < 12:
            return np.zeros((0, 5), dtype=np.float32)
        sz = self.input_size
        ratio = min(sz / float(h), sz / float(w))
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((sz, sz, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = resized

        norm = (padded.astype(np.float32) - self.MEAN) / self.STD
        blob = norm.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        outs = self.sess.run(None, {self.input_name: blob})
        dets = outs[0][0]  # (M, 5)
        if dets.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        valid = dets[:, 4] >= score_thr
        if not np.any(valid):
            return np.zeros((0, 5), dtype=np.float32)
        boxes = dets[valid].copy()
        boxes[:, :4] /= ratio
        keep = _nms_xyxy(boxes[:, :4], boxes[:, 4], iou_thr=0.45)
        return boxes[keep]


def get_pose_detector(auto_download: bool = True) -> Optional[RTMOPoseDetector]:
    global _POSE_SESSION
    with _SESSION_LOCK:
        if _POSE_SESSION is not None:
            return _POSE_SESSION
        p = ensure_onnx_model("rtmo-s.onnx", auto_download=auto_download)
        if p is None:
            return None
        hw = detect_hardware_profile()
        _POSE_SESSION = RTMOPoseDetector(
            str(p), intra_threads=max(1, min(6, hw["cpuCores"])), providers=hw["providers"]
        )
        return _POSE_SESSION


def get_hand_detector(auto_download: bool = True) -> Optional[RTMDetHandDetector]:
    global _HAND_SESSION
    with _SESSION_LOCK:
        if _HAND_SESSION is not None:
            return _HAND_SESSION
        p = ensure_onnx_model("rtmdet-nano-hand.onnx", auto_download=auto_download)
        if p is None:
            return None
        hw = detect_hardware_profile()
        _HAND_SESSION = RTMDetHandDetector(
            str(p), intra_threads=max(1, min(4, hw["cpuCores"])), providers=hw["providers"]
        )
        return _HAND_SESSION


def create_worker_detectors(
    pose_path: Path,
    hand_path: Optional[Path],
    hw_plan: Dict[str, Any],
) -> Tuple[RTMOPoseDetector, Optional[RTMDetHandDetector]]:
    """Create dedicated thread-local ONNX sessions sized to the auto hardware plan (zero lock contention!)."""
    intra = int(hw_plan.get("intraOpThreads") or 2)
    providers = hw_plan.get("providers") or ["CPUExecutionProvider"]
    p_det = RTMOPoseDetector(str(pose_path), intra_threads=intra, providers=providers)
    h_det = RTMDetHandDetector(str(hand_path), intra_threads=max(1, min(2, intra)), providers=providers) if hand_path else None
    return p_det, h_det


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """Return interior angle ABC in degrees (0..180)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return None
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return round(math.degrees(math.acos(cos_val)), 1)


def _assign_players(
    boxes: np.ndarray,
    kpts: np.ndarray,
    scores: np.ndarray,
    frame_w: int,
    frame_h: int,
    table_roi: Dict[str, float],
    orientation: str,
    table_quad: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Filter spectators/umpires/ball-kids/closeups and assign active players (Singles A/B + Doubles A2/B2)."""
    result: Dict[str, Any] = {
        "A": None,
        "B": None,
        "A2": None,
        "B2": None,
        "isCloseup": False,
        "courtPlayerCount": 0,
    }
    if len(boxes) == 0:
        return result

    eff_roi = quad_to_roi(table_quad) if (table_quad and len(table_quad) == 4) else table_roi
    tx0 = eff_roi["x"] * frame_w
    ty0 = eff_roi["y"] * frame_h
    tw = eff_roi["w"] * frame_w
    th = eff_roi["h"] * frame_h
    tcx = tx0 + tw * 0.5
    tcy = ty0 + th * 0.5

    cand_a: List[Tuple[float, int]] = []
    cand_b: List[Tuple[float, int]] = []
    fallback_cands: List[Tuple[float, int, float, float]] = []
    giant_person_seen = False

    for i in range(len(boxes)):
        x1, y1, x2, y2, det_sc = boxes[i]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Detect zoomed-in closeup portrait filling most of the screen height/width
        if bh >= frame_h * 0.72 and bw >= frame_w * 0.34 and float(det_sc) >= 0.35:
            giant_person_seen = True

        # Reject tiny distant audience figures or upper crowd stands
        if bh < frame_h * 0.075 or bw < frame_w * 0.018:
            continue
        if y2 < frame_h * 0.18:
            continue

        # Require at least 2 reasonably confident upper-body keypoints (allows table-occluded lower bodies!)
        kp_conf = scores[i]
        upper_good = int(np.sum(kp_conf[[KP_L_SHOULDER, KP_R_SHOULDER, KP_L_ELBOW, KP_R_ELBOW, KP_L_WRIST, KP_R_WRIST, KP_L_HIP, KP_R_HIP]] >= 0.20))
        if upper_good < 2:
            continue

        if orientation == "horizontal_wtt":
            # Explicitly reject the Umpire seated directly behind the center net above the table!
            if abs(cx - tcx) < tw * 0.34 and y2 <= (ty0 + th * 0.25):
                continue
            vert_dist = abs(cy - tcy) / max(1.0, frame_h)
            if vert_dist > 0.38:
                continue
            horiz_dist = abs(cx - tcx) / max(1.0, frame_w)
            if horiz_dist > 0.50:
                continue
            if y2 < ty0 - th * 0.15:
                continue
            fb_score = float(det_sc) * 2.0 + (bh / frame_h) * 1.6
            fallback_cands.append((fb_score, i, cx, cy))
            ideal_dx = max(0.18, eff_roi["w"] * 0.85)
            rank = float(det_sc) * 2.2 + (bh / frame_h) * 1.4 - abs(horiz_dist - ideal_dx) * 1.6 - vert_dist * 1.4
            if cx < tcx:
                cand_a.append((rank, i))
            else:
                cand_b.append((rank, i))
        else:
            # Vertical club view: Side A = Near (bottom half), Side B = Far (top half)
            fb_score = float(det_sc) * 2.0 + (bh / frame_h) * 1.6
            fallback_cands.append((fb_score, i, cx, cy))
            horiz_dist = abs(cx - tcx) / max(1.0, frame_w)
            if horiz_dist > 0.50:
                continue
            rank = float(det_sc) * 2.0 + (bh / frame_h) * 1.1 - horiz_dist * 1.2
            if cy >= tcy:
                cand_a.append((rank, i))
            else:
                cand_b.append((rank, i))

    # Hard Closeup Rejection: a single giant portrait without opposite-side opponent = closeup!
    if giant_person_seen and (len(cand_a) == 0 or len(cand_b) == 0):
        result["isCloseup"] = True
        return result

    if cand_a:
        cand_a.sort(key=lambda x: x[0], reverse=True)
        idx = cand_a[0][1]
        result["A"] = (boxes[idx], kpts[idx], scores[idx])
        if len(cand_a) >= 2:
            idx2 = cand_a[1][1]
            # Require distinct partner bbox center (avoid duplicate overlapping detections)
            c1 = 0.5 * (boxes[idx][0] + boxes[idx][2])
            c2 = 0.5 * (boxes[idx2][0] + boxes[idx2][2])
            if abs(c1 - c2) >= frame_w * 0.035 or abs(boxes[idx][1] - boxes[idx2][1]) >= frame_h * 0.05:
                result["A2"] = (boxes[idx2], kpts[idx2], scores[idx2])
    if cand_b:
        cand_b.sort(key=lambda x: x[0], reverse=True)
        idx = cand_b[0][1]
        result["B"] = (boxes[idx], kpts[idx], scores[idx])
        if len(cand_b) >= 2:
            idx2 = cand_b[1][1]
            c1 = 0.5 * (boxes[idx][0] + boxes[idx][2])
            c2 = 0.5 * (boxes[idx2][0] + boxes[idx2][2])
            if abs(c1 - c2) >= frame_w * 0.035 or abs(boxes[idx][1] - boxes[idx2][1]) >= frame_h * 0.05:
                result["B2"] = (boxes[idx2], kpts[idx2], scores[idx2])

    # Fallback: if table-ROI-gated assignment missed everyone (e.g. uncalibrated ROI / oblique club camera),
    # assign the 1-2 most prominent foreground players (never on giant closeups!)
    if result["A"] is None and result["B"] is None and fallback_cands and not giant_person_seen:
        fallback_cands.sort(key=lambda x: x[0], reverse=True)
        top = fallback_cands[:2]
        if len(top) == 1:
            idx = top[0][1]
            result["A"] = (boxes[idx], kpts[idx], scores[idx])
        else:
            if orientation == "horizontal_wtt":
                top.sort(key=lambda x: x[2])
                result["A"] = (boxes[top[0][1]], kpts[top[0][1]], scores[top[0][1]])
                result["B"] = (boxes[top[1][1]], kpts[top[1][1]], scores[top[1][1]])
            else:
                top.sort(key=lambda x: x[3], reverse=True)
                result["A"] = (boxes[top[0][1]], kpts[top[0][1]], scores[top[0][1]])
                result["B"] = (boxes[top[1][1]], kpts[top[1][1]], scores[top[1][1]])

    result["courtPlayerCount"] = sum(1 for k in ("A", "B", "A2", "B2") if result[k] is not None)
    return result


def _detect_racket_near_wrist(
    frame_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    wrist_px: np.ndarray,
    elbow_px: np.ndarray,
    hand_box_px: Optional[np.ndarray],
    w: int,
    h: int,
) -> Dict[str, Any]:
    """Locate table tennis racket blade center & tilt angle around playing wrist + forearm extension."""
    forearm = wrist_px - elbow_px
    f_len = float(np.linalg.norm(forearm))
    if f_len < 4.0:
        dir_vec = np.array([1.0, 0.0], dtype=np.float32)
        f_len = 28.0
    else:
        dir_vec = forearm / f_len

    # Anchor search center at hand box center (if detected) shifted slightly along forearm extension
    if hand_box_px is not None:
        hx = 0.5 * (hand_box_px[0] + hand_box_px[2])
        hy = 0.5 * (hand_box_px[1] + hand_box_px[3])
        base_pt = 0.55 * np.array([hx, hy], dtype=np.float32) + 0.45 * wrist_px
    else:
        base_pt = wrist_px

    prior_pt = base_pt + dir_vec * min(34.0, max(12.0, f_len * 0.36))
    rad = int(max(24, min(62, f_len * 0.72)))

    x0 = max(0, int(prior_pt[0] - rad))
    y0 = max(0, int(prior_pt[1] - rad))
    x1 = min(w, int(prior_pt[0] + rad))
    y1 = min(h, int(prior_pt[1] + rad))

    rx, ry = float(prior_pt[0]), float(prior_pt[1])
    angle_deg = round(math.degrees(math.atan2(float(dir_vec[1]), float(dir_vec[0]))), 1)
    blade_detected = False
    blade_conf = 0.45
    blade_color = "prior"

    if x1 - x0 >= 14 and y1 - y0 >= 14:
        patch = frame_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

        # Classic red/crimson ITTF rubber mask
        red1 = cv2.inRange(hsv, np.array([0, 95, 65]), np.array([13, 255, 255]))
        red2 = cv2.inRange(hsv, np.array([166, 95, 65]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red1, red2)

        # Motion-gated dark rubber mask (black side of racket moving during swing)
        dark_mask = np.zeros_like(red_mask)
        if prev_gray is not None:
            cur_g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            prev_g = prev_gray[y0:y1, x0:x1]
            if prev_g.shape == cur_g.shape:
                mdiff = cv2.absdiff(cur_g, prev_g)
                dark_raw = cv2.inRange(hsv, np.array([0, 0, 8]), np.array([180, 100, 68]))
                dark_mask = cv2.bitwise_and(dark_raw, (mdiff > 14).astype(np.uint8) * 255)

        best_cnt = None
        best_score = 0.0
        best_col = "prior"
        px_local = prior_pt[0] - x0
        py_local = prior_pt[1] - y0

        for mask, col_name, weight in ((red_mask, "red", 1.25), (dark_mask, "black", 0.90)):
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 28.0 or area > (rad * rad * 1.4):
                    continue
                M = cv2.moments(c)
                if M["m00"] <= 1e-3:
                    continue
                cx_l = M["m10"] / M["m00"]
                cy_l = M["m01"] / M["m00"]
                dist = math.hypot(cx_l - px_local, cy_l - py_local)
                if dist > rad * 0.92:
                    continue
                # Score prefers compact paddle-sized blobs close to forearm extension
                sc = weight * math.sqrt(area) / (1.0 + dist / max(8.0, rad * 0.45))
                if sc > best_score:
                    best_score = sc
                    best_cnt = (c, cx_l, cy_l, area)
                    best_col = col_name

        if best_cnt is not None:
            c, cx_l, cy_l, area = best_cnt
            rx = float(x0 + cx_l)
            ry = float(y0 + cy_l)
            blade_detected = True
            blade_conf = round(min(0.94, 0.65 + min(0.28, area / 450.0)), 2)
            blade_color = best_col
            if len(c) >= 5:
                try:
                    (_, _), (ma, MA), ell_ang = cv2.fitEllipse(c)
                    if MA > 2.0:
                        # Map blade face tilt to [-85, 85] relative to vertical
                        tilt = ((ell_ang + 90.0) % 180.0) - 90.0
                        angle_deg = round(float(tilt), 1)
                except Exception:
                    pass

    return {
        "x": round(float(np.clip(rx / max(1, w), 0.0, 1.0)), 4),
        "y": round(float(np.clip(ry / max(1, h), 0.0, 1.0)), 4),
        "angleDeg": angle_deg,
        "bladeDetected": blade_detected,
        "bladeColor": blade_color,
        "confidence": blade_conf,
    }


def _group_rallies_for_parallel_games(
    rallies: List[Dict[str, Any]],
    max_chunks: int = 4,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Group rallies by gameNum (1 thread per Game); if single-game with many rallies, split into balanced chunks."""
    by_game: Dict[int, List[Dict[str, Any]]] = {}
    for r in rallies:
        gn = int(r.get("gameNum") or 1)
        by_game.setdefault(gn, []).append(r)

    if len(by_game) >= 2:
        return [(f"G{gn}", by_game[gn]) for gn in sorted(by_game.keys())]

    if len(rallies) >= 6 and max_chunks >= 2:
        n_split = min(max_chunks, max(2, len(rallies) // 3))
        chunks: List[Tuple[str, List[Dict[str, Any]]]] = []
        base = len(rallies) // n_split
        rem = len(rallies) % n_split
        idx = 0
        for ci in range(n_split):
            sz = base + (1 if ci < rem else 0)
            if sz > 0:
                chunks.append((f"P{ci + 1}", rallies[idx : idx + sz]))
                idx += sz
        return chunks

    return [("G1", list(rallies))]


def analyze_pose_and_racket_for_rallies(
    video_path: str,
    rallies: List[Dict[str, Any]],
    table_roi: Dict[str, float],
    orientation: str,
    frame_labels: Optional[List[Dict[str, Any]]] = None,
    ball_impacts_hint: Optional[List[Dict[str, Any]]] = None,
    ball_bounces_hint: Optional[List[Dict[str, Any]]] = None,
    score_timeline: Optional[List[Dict[str, Any]]] = None,
    ball_tracks_hint: Optional[List[Dict[str, Any]]] = None,
    table_timeline: Optional[List[Dict[str, Any]]] = None,
    taught_hands: Optional[Dict[str, Dict[str, Any]]] = None,
    target_fps: float = 6.0,
    max_pose_frames: int = 220,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Run Parallel Per-Game RTMO-s Multi-Player Skeleton + RTMDet-Nano-Hand + Racket Blade +
    Dynamic Table-Quad Gating + Jersey Re-ID + ITTF Side-Swap + Unbiased Auto Handedness +
    9-Technique FH/BH Stroke Classification (發/擰/撕/拉/殺/切/削/挑/防).
    """
    pose_path = ensure_onnx_model("rtmo-s.onnx", auto_download=True)
    hand_path = ensure_onnx_model("rtmdet-nano-hand.onnx", auto_download=True)
    if pose_path is None:
        return {
            "enabled": False,
            "reason": "RTMO-s 骨架 ONNX 模型尚未就緒（請檢查網路連線或 models/rtmo-s.onnx）",
            "poseTimeline": [],
            "playerBiomechanics": {},
            "strokeEvents": [],
        }

    cap_probe = cv2.VideoCapture(video_path)
    if not cap_probe.isOpened():
        return {
            "enabled": False,
            "reason": "無法開啟影片進行骨架與球拍追蹤",
            "poseTimeline": [],
            "playerBiomechanics": {},
            "strokeEvents": [],
        }
    native_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 25.0)
    if native_fps <= 1.0 or native_fps > 240.0:
        native_fps = 25.0
    w = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap_probe.release()

    total_rally_sec = sum(
        max(0.5, float(r.get("end", 0.0)) - float(r.get("start", 0.0)) + 0.80) for r in rallies
    )
    if total_rally_sec <= 90.0:
        eff_target_fps = min(float(target_fps), 5.5)
    elif total_rally_sec <= 240.0:
        eff_target_fps = min(float(target_fps), 3.5)
    elif total_rally_sec <= 500.0:
        eff_target_fps = min(float(target_fps), 2.5)
    else:
        eff_target_fps = min(float(target_fps), 2.0)
    if max_pose_frames > 0 and total_rally_sec > 0:
        eff_target_fps = min(eff_target_fps, max(2.0, max_pose_frames / total_rally_sec))
    step = max(1, int(round(native_fps / max(1.8, eff_target_fps))))
    eff_fps = native_fps / step

    # Hardware-aware parallel per-game execution plan (auto CPU / CUDA / DirectML!)
    hw_profile = detect_hardware_profile()
    game_groups = _group_rallies_for_parallel_games(rallies, max_chunks=max(1, min(4, hw_profile["cpuCores"] // 2 or 1)))
    hw_plan = compute_parallel_plan(len(game_groups), hw=hw_profile)

    # Pre-index camera labels & dynamic table quad timeline for O(log N) lookup inside workers
    label_times = [float(x["t"]) for x in (frame_labels or [])]
    label_types = [str(x.get("angle") or x.get("type") or "main_broadcast") for x in (frame_labels or [])]

    tbl_tl = sorted(table_timeline or [], key=lambda x: float(x.get("t", 0.0)))
    tbl_ts = [float(x["t"]) for x in tbl_tl]

    def _angle_at(t_sec: float) -> str:
        if not label_times:
            return "main_broadcast"
        idx = bisect_left(label_times, t_sec)
        idx = max(0, min(len(label_types) - 1, idx))
        return label_types[idx]

    def _table_quad_at(t_sec: float) -> Optional[List[List[float]]]:
        if not tbl_tl:
            return None
        idx = bisect_left(tbl_ts, t_sec)
        if idx >= len(tbl_tl):
            idx = len(tbl_tl) - 1
        elif idx > 0 and abs(tbl_ts[idx - 1] - t_sec) < abs(tbl_ts[idx] - t_sec):
            idx -= 1
        if abs(tbl_ts[idx] - t_sec) <= 4.0:
            return tbl_tl[idx].get("quad")
        return None

    # Shared thread-safe progress counter across parallel game threads
    total_rallies = max(1, len(rallies))
    done_lock = threading.Lock()
    done_counter = {"rallies": 0}

    def _run_game_worker(
        group_label: str,
        group_rallies: List[Dict[str, Any]],
        use_singleton: bool,
    ) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]], int]:
        if use_singleton:
            p_det = get_pose_detector(auto_download=True)
            h_det = get_hand_detector(auto_download=True)
        else:
            p_det, h_det = create_worker_detectors(pose_path, hand_path, hw_plan)

        if p_det is None:
            return [], {}, 0

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], {}, 0

        local_frames: List[Dict[str, Any]] = []
        local_slot_stats: Dict[int, Dict[str, Any]] = {}
        local_analyzed = 0

        for rally in group_rallies:
            rid = int(rally.get("id", 1))
            rs_orig = float(rally.get("start", 0.0))
            rs = max(0.0, rs_orig - 0.65)
            re = float(rally.get("end", rs + 2.0)) + 0.45
            start_f = int(round(rs * native_fps))
            end_f = int(round(re * native_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            lo_k = bisect_left(label_times, rs)
            hi_k = bisect_right(label_times, re)
            rally_has_main = any(label_types[k] == "main_broadcast" for k in range(lo_k, hi_k))

            local_slot_stats[rid] = {
                "slot0_embs": [],
                "slot1_embs": [],
                "slot0_bgrs": [],
                "slot1_bgrs": [],
                "slot0_early_motion": 0.0,
                "slot1_early_motion": 0.0,
                "slot0_toss": 0.0,
                "slot1_toss": 0.0,
                "court_counts": [],
            }
            ema_kpts: Dict[str, Optional[np.ndarray]] = {"slot0": None, "slot1": None}
            ema_alpha = 0.62
            prev_wrists_px: Dict[str, Dict[str, Optional[np.ndarray]]] = {
                "slot0": {"left": None, "right": None},
                "slot1": {"left": None, "right": None},
            }
            prev_slot_t: Dict[str, Optional[float]] = {"slot0": None, "slot1": None}
            prev_gray: Optional[np.ndarray] = None

            f_no = start_f
            while f_no <= end_f:
                if (f_no - start_f) % step != 0:
                    if not cap.grab():
                        break
                    f_no += 1
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                t_sec = round(f_no / native_fps, 3)
                ang = _angle_at(t_sec)
                if ang == "transition_wipe" or (rally_has_main and ang in ("closeup_break",)):
                    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    f_no += 1
                    continue

                local_analyzed += 1
                cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                cur_quad = _table_quad_at(t_sec)
                cur_roi = quad_to_roi(cur_quad) if (cur_quad and len(cur_quad) == 4) else table_roi

                # Dynamic per-frame meter calibration using tracked table quad width/height!
                tw_n = max(0.08, float(cur_roi["w"]))
                th_n = max(0.08, float(cur_roi["h"]))
                if orientation == "horizontal_wtt":
                    m_per_nx = 2.74 / tw_n
                    m_per_ny = 1.525 / th_n
                else:
                    m_per_nx = 1.525 / tw_n
                    m_per_ny = 2.74 / th_n

                boxes, kpts, scs = p_det.detect(frame, score_thr=0.22, nms_thr=0.50)
                assigned_raw = _assign_players(
                    boxes, kpts, scs, w, h, cur_roi, orientation, table_quad=cur_quad
                )
                # Hard Closeup Guard: NEVER draw court skeletons on zoomed-in player/face closeups!
                if assigned_raw.get("isCloseup"):
                    prev_gray = cur_gray
                    f_no += 1
                    continue
                local_slot_stats[rid]["court_counts"].append(int(assigned_raw.get("courtPlayerCount", 0)))
                slot_entries = {"slot0": assigned_raw["A"], "slot1": assigned_raw["B"]}

                frame_slots: Dict[str, Any] = {}
                for slot_k in ("slot0", "slot1"):
                    entry = slot_entries[slot_k]
                    if entry is None:
                        continue
                    box, kp_xy, kp_sc = entry

                    if ema_kpts[slot_k] is not None:
                        prev_xy = ema_kpts[slot_k]
                        blended = kp_xy.copy()
                        for j in range(17):
                            if kp_sc[j] >= 0.22:
                                blended[j] = ema_alpha * kp_xy[j] + (1.0 - ema_alpha) * prev_xy[j]
                            else:
                                blended[j] = prev_xy[j]
                        kp_xy = blended
                    ema_kpts[slot_k] = kp_xy.copy()

                    # Skeleton-guided Jersey & Shorts Appearance Fingerprint (Re-ID)
                    if len(local_slot_stats[rid][f"{slot_k}_embs"]) < 14:
                        app = extract_player_appearance(frame, kp_xy, kp_sc, box)
                        if app is not None:
                            local_slot_stats[rid][f"{slot_k}_embs"].append(app["emb"])
                            local_slot_stats[rid][f"{slot_k}_bgrs"].append(app["bgr"])

                    # Visibility-normalized unbiased hand cues (v4.0):
                    hand_motion = {"left": 0.0, "right": 0.0}
                    fast_swing = {"left": 0.0, "right": 0.0}
                    wrist_vis = {
                        "left": bool(kp_sc[KP_L_WRIST] >= 0.25),
                        "right": bool(kp_sc[KP_R_WRIST] >= 0.25),
                    }
                    h_speed_ms = {"left": 0.0, "right": 0.0}
                    racket_ext = {"left": 0.0, "right": 0.0}

                    dt_slot = (t_sec - prev_slot_t[slot_k]) if prev_slot_t[slot_k] is not None else 0.0
                    in_active_rally = (t_sec >= rs_orig + 0.85)
                    box_w_px = max(12.0, float(box[2] - box[0]))
                    sh_cx = (
                        0.5 * float(kp_xy[KP_L_SHOULDER][0] + kp_xy[KP_R_SHOULDER][0])
                        if (kp_sc[KP_L_SHOULDER] >= 0.20 and kp_sc[KP_R_SHOULDER] >= 0.20)
                        else 0.5 * float(box[0] + box[2])
                    )
                    sh_cy = (
                        0.5 * float(kp_xy[KP_L_SHOULDER][1] + kp_xy[KP_R_SHOULDER][1])
                        if (kp_sc[KP_L_SHOULDER] >= 0.20 and kp_sc[KP_R_SHOULDER] >= 0.20)
                        else float(box[1] + 0.25 * (box[3] - box[1]))
                    )

                    for hand_side, w_idx in (("left", KP_L_WRIST), ("right", KP_R_WRIST)):
                        if kp_sc[w_idx] >= 0.22:
                            cur_w = kp_xy[w_idx]
                            # Forward extension toward table relative to shoulder
                            if orientation == "horizontal_wtt":
                                ext_val = ((cur_w[0] - sh_cx) if slot_k == "slot0" else (sh_cx - cur_w[0])) / box_w_px
                            else:
                                ext_val = ((sh_cy - cur_w[1]) if slot_k == "slot0" else (cur_w[1] - sh_cy)) / max(16.0, float(box[3] - box[1]))
                            if in_active_rally and ext_val > 0.08:
                                racket_ext[hand_side] = min(1.5, float(ext_val))

                            pw = prev_wrists_px[slot_k][hand_side]
                            if pw is not None:
                                mv = float(np.linalg.norm(cur_w - pw))
                                if mv < w * 0.16:
                                    if t_sec <= rs_orig + 1.25:
                                        local_slot_stats[rid][f"{slot_k}_early_motion"] += mv
                                        # ITTF Serve Toss Detector: sharp vertical upward wrist motion before opening strike!
                                        up_dy = float(pw[1] - cur_w[1]) / max(1.0, float(h))
                                        if up_dy >= 0.015 and abs(float(cur_w[0] - pw[0])) / max(1.0, float(w)) <= 0.045:
                                            local_slot_stats[rid][f"{slot_k}_toss"] += up_dy
                                    if 0.04 <= dt_slot <= 0.65:
                                        dx_n = float(cur_w[0] - pw[0]) / max(1.0, float(w))
                                        dy_n = float(cur_w[1] - pw[1]) / max(1.0, float(h))
                                        vx_ms = abs(dx_n) * m_per_nx / dt_slot
                                        vy_ms = abs(dy_n) * m_per_ny / dt_slot
                                        v_ms = math.hypot(vx_ms, vy_ms)
                                        # Reject pure vertical serve toss (dy dominates dx during first 1.2s)
                                        is_serve_toss = (not in_active_rally) and (vy_ms > vx_ms * 1.45)
                                        if not is_serve_toss:
                                            hand_motion[hand_side] = mv
                                        toward_tbl = (
                                            (dx_n > 0.003 if slot_k == "slot0" else dx_n < -0.003)
                                            if orientation == "horizontal_wtt"
                                            else (dy_n < -0.003 if slot_k == "slot0" else dy_n > 0.003)
                                        )
                                        if in_active_rally and toward_tbl and 1.2 <= v_ms <= 34.0:
                                            # Horizontal-weighted attack speed (ignores vertical off-hand balance bounce)
                                            h_speed_ms[hand_side] = round(v_ms if orientation != "horizontal_wtt" else (vx_ms * 0.85 + v_ms * 0.15), 2)
                                            if v_ms >= 2.2:
                                                fast_swing[hand_side] = mv
                            prev_wrists_px[slot_k][hand_side] = cur_w.copy()
                    prev_slot_t[slot_k] = t_sec

                    # Hand detection inside padded player bbox (every 2nd pose frame)
                    hand_boxes_full: List[np.ndarray] = []
                    if h_det is not None and (local_analyzed % 2 == 1):
                        pbw = max(12.0, float(box[2] - box[0]))
                        pbh = max(20.0, float(box[3] - box[1]))
                        pad_x = max(24.0, pbw * 0.22)
                        pad_y = max(20.0, pbh * 0.14)
                        cx0 = max(0, int(box[0] - pad_x))
                        cy0 = max(0, int(box[1] - pad_y))
                        cx1 = min(w, int(box[2] + pad_x))
                        cy1 = min(h, int(box[3] + pad_y))
                        if cx1 - cx0 >= 24 and cy1 - cy0 >= 24:
                            hboxes = h_det.detect(frame[cy0:cy1, cx0:cx1], score_thr=0.26)
                            for hb in hboxes:
                                hbw = float(hb[2] - hb[0])
                                hbh = float(hb[3] - hb[1])
                                if hbw > max(64.0, pbh * 0.42) or hbh > max(64.0, pbh * 0.36):
                                    continue
                                hand_boxes_full.append(
                                    np.array([hb[0] + cx0, hb[1] + cy0, hb[2] + cx0, hb[3] + cy0, hb[4]], dtype=np.float32)
                                )

                    matched_hands: Dict[str, Optional[np.ndarray]] = {"left": None, "right": None}
                    for hand_side, w_idx in (("left", KP_L_WRIST), ("right", KP_R_WRIST)):
                        if kp_sc[w_idx] < 0.18 or not hand_boxes_full:
                            continue
                        wx, wy = kp_xy[w_idx]
                        best_hb = None
                        best_d = max(44.0, (box[3] - box[1]) * 0.32)
                        for hb in hand_boxes_full:
                            hcx = 0.5 * (hb[0] + hb[2])
                            hcy = 0.5 * (hb[1] + hb[3])
                            d = math.hypot(hcx - wx, hcy - wy)
                            if d < best_d:
                                best_d = d
                                best_hb = hb
                        matched_hands[hand_side] = best_hb

                    racket_cands: Dict[str, Dict[str, Any]] = {}
                    for hand_side, w_idx, e_idx in (
                        ("left", KP_L_WRIST, KP_L_ELBOW),
                        ("right", KP_R_WRIST, KP_R_ELBOW),
                    ):
                        if kp_sc[w_idx] >= 0.20 and kp_sc[e_idx] >= 0.20:
                            racket_cands[hand_side] = _detect_racket_near_wrist(
                                frame,
                                prev_gray,
                                kp_xy[w_idx],
                                kp_xy[e_idx],
                                matched_hands[hand_side],
                                w,
                                h,
                            )

                    knee_angles = []
                    for hip_i, kn_i, an_i in ((KP_L_HIP, KP_L_KNEE, KP_L_ANKLE), (KP_R_HIP, KP_R_KNEE, KP_R_ANKLE)):
                        if kp_sc[hip_i] >= 0.25 and kp_sc[kn_i] >= 0.25 and kp_sc[an_i] >= 0.25:
                            ang_k = _joint_angle_deg(kp_xy[hip_i], kp_xy[kn_i], kp_xy[an_i])
                            if ang_k is not None:
                                knee_angles.append(ang_k)
                    knee_deg = round(float(np.mean(knee_angles)), 1) if knee_angles else None

                    elbow_degs = {}
                    for hs, sh_i, el_i, wr_i in (
                        ("left", KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST),
                        ("right", KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST),
                    ):
                        if kp_sc[sh_i] >= 0.25 and kp_sc[el_i] >= 0.25 and kp_sc[wr_i] >= 0.25:
                            ang_e = _joint_angle_deg(kp_xy[sh_i], kp_xy[el_i], kp_xy[wr_i])
                            if ang_e is not None:
                                elbow_degs[hs] = ang_e

                    sh_width = None
                    torso_twist_deg = None
                    if kp_sc[KP_L_SHOULDER] >= 0.25 and kp_sc[KP_R_SHOULDER] >= 0.25:
                        sh_vec = kp_xy[KP_R_SHOULDER] - kp_xy[KP_L_SHOULDER]
                        sh_width = float(np.linalg.norm(sh_vec)) / max(1.0, (box[3] - box[1]))
                        if kp_sc[KP_L_HIP] >= 0.25 and kp_sc[KP_R_HIP] >= 0.25:
                            hip_vec = kp_xy[KP_R_HIP] - kp_xy[KP_L_HIP]
                            if np.linalg.norm(sh_vec) > 4.0 and np.linalg.norm(hip_vec) > 4.0:
                                a_sh = math.degrees(math.atan2(float(sh_vec[1]), float(sh_vec[0])))
                                a_hip = math.degrees(math.atan2(float(hip_vec[1]), float(hip_vec[0])))
                                diff_a = abs(((a_sh - a_hip + 180.0) % 360.0) - 180.0)
                                torso_twist_deg = round(min(90.0, diff_a), 1)

                    kpts_norm = [
                        [
                            round(float(np.clip(kp_xy[j, 0] / w, 0.0, 1.0)), 4),
                            round(float(np.clip(kp_xy[j, 1] / h, 0.0, 1.0)), 4),
                            round(float(np.clip(kp_sc[j], 0.0, 1.0)), 2),
                        ]
                        for j in range(17)
                    ]
                    box_norm = [
                        round(float(np.clip(box[0] / w, 0.0, 1.0)), 4),
                        round(float(np.clip(box[1] / h, 0.0, 1.0)), 4),
                        round(float(np.clip(box[2] / w, 0.0, 1.0)), 4),
                        round(float(np.clip(box[3] / h, 0.0, 1.0)), 4),
                    ]

                    frame_slots[slot_k] = {
                        "courtSlot": slot_k,
                        "bbox": box_norm,
                        "kpts": kpts_norm,
                        "kneeDeg": knee_deg,
                        "elbowDegs": elbow_degs,
                        "shWidthRatio": round(sh_width, 3) if sh_width is not None else None,
                        "torsoTwistDeg": torso_twist_deg,
                        "hasAnyHandBox": bool(hand_boxes_full),
                        "matchedHands": {
                            hs: (
                                [
                                    round(float(np.clip(hb[0] / w, 0.0, 1.0)), 4),
                                    round(float(np.clip(hb[1] / h, 0.0, 1.0)), 4),
                                    round(float(np.clip(hb[2] / w, 0.0, 1.0)), 4),
                                    round(float(np.clip(hb[3] / h, 0.0, 1.0)), 4),
                                ]
                                if hb is not None
                                else None
                            )
                            for hs, hb in matched_hands.items()
                        },
                        "racketCands": racket_cands,
                        "handMotion": hand_motion,
                        "fastSwing": fast_swing,
                        "wristVis": wrist_vis,
                        "hSpeedMs": h_speed_ms,
                        "racketExt": racket_ext,
                    }

                if frame_slots:
                    frame_partners: Dict[str, Any] = {}
                    for pk, slot_pk in (("A2", "slot0_p2"), ("B2", "slot1_p2")):
                        p_entry = assigned_raw.get(pk)
                        if p_entry is not None:
                            p_box, p_kp_xy, p_kp_sc = p_entry
                            p_norm_kpts = [
                                [
                                    round(float(np.clip(p_kp_xy[j][0] / w, 0.0, 1.0)), 4),
                                    round(float(np.clip(p_kp_xy[j][1] / h, 0.0, 1.0)), 4),
                                    round(float(np.clip(p_kp_sc[j], 0.0, 1.0)), 2),
                                ]
                                for j in range(17)
                            ]
                            frame_partners[slot_pk] = {
                                "bbox": [
                                    round(float(np.clip(p_box[0] / w, 0.0, 1.0)), 4),
                                    round(float(np.clip(p_box[1] / h, 0.0, 1.0)), 4),
                                    round(float(np.clip(p_box[2] / w, 0.0, 1.0)), 4),
                                    round(float(np.clip(p_box[3] / h, 0.0, 1.0)), 4),
                                ],
                                "kpts": p_norm_kpts,
                                "isDoublesPartner": True,
                            }
                    local_frames.append(
                        {
                            "t": t_sec,
                            "rallyId": rid,
                            "curRoi": cur_roi,
                            "slots": frame_slots,
                            "partners": frame_partners,
                        }
                    )

                prev_gray = cur_gray
                f_no += 1

            with done_lock:
                done_counter["rallies"] += 1
                done_now = done_counter["rallies"]
            if progress_cb:
                pct = 64 + int(24 * (done_now / total_rallies))
                progress_cb(
                    min(88, pct),
                    f"⚡ 並行骨架＋球拍＋動作解析 [{hw_plan['summary']}]（{group_label} 完成 {done_now}/{total_rallies} 回合）",
                )

        cap.release()
        return local_frames, local_slot_stats, local_analyzed

    # Launch parallel per-game execution!
    raw_frames_slots: List[Dict[str, Any]] = []
    rally_slot_stats: Dict[int, Dict[str, Any]] = {}
    analyzed_frames = 0

    if hw_plan["workers"] > 1 and len(game_groups) > 1:
        with ThreadPoolExecutor(max_workers=hw_plan["workers"], thread_name_prefix="spinlab_pose") as pool:
            futs = [
                pool.submit(_run_game_worker, grp_lbl, grp_rallies, False)
                for grp_lbl, grp_rallies in game_groups
            ]
            for fut in as_completed(futs):
                lf, ls, la = fut.result()
                raw_frames_slots.extend(lf)
                rally_slot_stats.update(ls)
                analyzed_frames += la
    else:
        for grp_lbl, grp_rallies in game_groups:
            lf, ls, la = _run_game_worker(grp_lbl, grp_rallies, True)
            raw_frames_slots.extend(lf)
            rally_slot_stats.update(ls)
            analyzed_frames += la

    raw_frames_slots.sort(key=lambda x: (float(x["t"]), int(x["rallyId"])))

    # Step 1B: Resolve Persistent Player A / Player B Identities across every game & side swap
    identity_info = resolve_match_player_identities(
        rallies=rallies,
        rally_slot_stats=rally_slot_stats,
        orientation=orientation,
        score_timeline=score_timeline,
        ball_tracks=ball_tracks_hint,
        table_roi=table_roi,
    )
    slot_to_player_map = identity_info["slotToPlayer"]
    player_court_side_map = identity_info["playerCourtSide"]
    rally_swapped_map = identity_info["rallySwapped"]
    player_jerseys = identity_info["playerJerseys"]

    raw_frames_data: List[Dict[str, Any]] = []
    detected_frames = {"A": 0, "B": 0}
    hand_detected_frames = {"A": 0, "B": 0}
    blade_detected_frames = {"A": 0, "B": 0}

    for fd in raw_frames_slots:
        rid = fd["rallyId"]
        smap = slot_to_player_map.get(rid, {"slot0": "A", "slot1": "B"})
        cmap = player_court_side_map.get(rid, {"A": "left", "B": "right"})
        mapped_players: Dict[str, Any] = {}
        for slot_k, pdata in fd["slots"].items():
            p_id = smap.get(slot_k, "A" if slot_k == "slot0" else "B")
            detected_frames[p_id] += 1
            if pdata.get("hasAnyHandBox"):
                hand_detected_frames[p_id] += 1
            mapped_players[p_id] = pdata
        mapped_partners: Dict[str, Any] = {}
        for slot_pk, prt in (fd.get("partners") or {}).items():
            base_slot = "slot0" if slot_pk == "slot0_p2" else "slot1"
            p_id = smap.get(base_slot, "A" if base_slot == "slot0" else "B")
            prt_out = dict(prt)
            prt_out["courtSide"] = cmap.get(p_id, "left" if p_id == "A" else "right")
            mapped_partners[f"{p_id}2"] = prt_out
        raw_frames_data.append(
            {
                "t": fd["t"],
                "rallyId": rid,
                "curRoi": fd.get("curRoi") or table_roi,
                "sidesSwapped": bool(rally_swapped_map.get(rid, False)),
                "players": mapped_players,
                "partners": mapped_partners,
            }
        )

    # Step 2: Visibility-Normalized Unbiased Dominant-Hand Inference (Zero Right-Side Occlusion Bias!)
    imp_list = sorted(ball_impacts_hint or [], key=lambda x: float(x.get("t", 0.0)))
    imp_ts = [float(x.get("t", 0.0)) for x in imp_list]
    bnc_list = sorted(ball_bounces_hint or [], key=lambda x: float(x.get("t", 0.0)))
    bnc_ts = [float(x.get("t", 0.0)) for x in bnc_list]
    rally_by_id = {int(r["id"]): r for r in rallies}

    hand_ev: Dict[str, Dict[str, Any]] = {
        side: {
            "blade_left": 0.0,
            "blade_right": 0.0,
            "impact_left": 0.0,
            "impact_right": 0.0,
            "fast_swing_left": 0.0,
            "fast_swing_right": 0.0,
            "wrist_motion_left": 0.0,
            "wrist_motion_right": 0.0,
            "hand_hits_left": 0.0,
            "hand_hits_right": 0.0,
            "vis_left": 0.0,
            "vis_right": 0.0,
            "h_speeds_left": [],
            "h_speeds_right": [],
            "racket_ext_left": [],
            "racket_ext_right": [],
        }
        for side in ("A", "B")
    }

    for fd in raw_frames_data:
        t_f = fd["t"]
        lo_i = bisect_left(imp_ts, t_f - 0.20) if imp_ts else 0
        hi_i = bisect_right(imp_ts, t_f + 0.20) if imp_ts else 0
        near_imps = imp_list[lo_i:hi_i] if hi_i > lo_i else []

        for side, pdata in fd["players"].items():
            ev = hand_ev[side]
            hm = pdata.get("handMotion") or {}
            fs = pdata.get("fastSwing") or {}
            wv = pdata.get("wristVis") or {}
            hs_spd = pdata.get("hSpeedMs") or {}
            rext = pdata.get("racketExt") or {}

            ev["wrist_motion_left"] += float(hm.get("left", 0.0))
            ev["wrist_motion_right"] += float(hm.get("right", 0.0))
            ev["fast_swing_left"] += float(fs.get("left", 0.0))
            ev["fast_swing_right"] += float(fs.get("right", 0.0))
            if wv.get("left"):
                ev["vis_left"] += 1.0
            if wv.get("right"):
                ev["vis_right"] += 1.0
            if float(hs_spd.get("left", 0.0)) > 0.5:
                ev["h_speeds_left"].append(float(hs_spd["left"]))
            if float(hs_spd.get("right", 0.0)) > 0.5:
                ev["h_speeds_right"].append(float(hs_spd["right"]))
            if float(rext.get("left", 0.0)) > 0.0:
                ev["racket_ext_left"].append(float(rext["left"]))
            if float(rext.get("right", 0.0)) > 0.0:
                ev["racket_ext_right"].append(float(rext["right"]))

            mh = pdata.get("matchedHands") or {}
            if mh.get("left") is not None:
                ev["hand_hits_left"] += 1.0
            if mh.get("right") is not None:
                ev["hand_hits_right"] += 1.0

            rc_map = pdata.get("racketCands") or {}
            for hs in ("left", "right"):
                rc = rc_map.get(hs)
                if rc and rc.get("bladeDetected"):
                    ev[f"blade_{hs}"] += max(0.5, float(rc.get("confidence", 0.7)))

            if near_imps:
                kpts_n = pdata["kpts"]
                l_pt = (rc_map["left"]["x"], rc_map["left"]["y"]) if "left" in rc_map else (
                    (kpts_n[KP_L_WRIST][0], kpts_n[KP_L_WRIST][1]) if kpts_n[KP_L_WRIST][2] >= 0.20 else None
                )
                r_pt = (rc_map["right"]["x"], rc_map["right"]["y"]) if "right" in rc_map else (
                    (kpts_n[KP_R_WRIST][0], kpts_n[KP_R_WRIST][1]) if kpts_n[KP_R_WRIST][2] >= 0.20 else None
                )
                if l_pt is not None and r_pt is not None:
                    for imp in near_imps:
                        ix, iy = float(imp["x"]), float(imp["y"])
                        dl = math.hypot(l_pt[0] - ix, l_pt[1] - iy)
                        dr = math.hypot(r_pt[0] - ix, r_pt[1] - iy)
                        if min(dl, dr) < 0.16:
                            if dl < dr * 0.80:
                                ev["impact_left"] += 1.0
                            elif dr < dl * 0.80:
                                ev["impact_right"] += 1.0

    hand_decisions: Dict[str, Dict[str, Any]] = {}
    for side in ("A", "B"):
        ev = hand_ev[side]
        ev["peak_speed_p90_left"] = float(np.percentile(ev["h_speeds_left"], 90)) if len(ev["h_speeds_left"]) >= 3 else (max(ev["h_speeds_left"]) if ev["h_speeds_left"] else 0.0)
        ev["peak_speed_p90_right"] = float(np.percentile(ev["h_speeds_right"], 90)) if len(ev["h_speeds_right"]) >= 3 else (max(ev["h_speeds_right"]) if ev["h_speeds_right"] else 0.0)
        ev["racket_ext_left"] = float(np.mean(ev["racket_ext_left"])) if ev["racket_ext_left"] else 0.0
        ev["racket_ext_right"] = float(np.mean(ev["racket_ext_right"])) if ev["racket_ext_right"] else 0.0
        taught_info = (taught_hands or {}).get(side)
        hand_decisions[side] = infer_dominant_hand_from_evidence(
            ev,
            taught_hand=taught_info.get("hand") if taught_info else None,
            taught_label=f"已學習 {taught_info.get('displayName', '')} 慣用手" if taught_info else None,
        )
    dominant_hand = {side: hand_decisions[side]["dominantHand"] for side in ("A", "B")}

    # Step 3: Kinematics + 9-Technique FH/BH Stroke Classifier + Active Telemetry Timeline!
    pose_timeline: List[Dict[str, Any]] = []
    stroke_events: List[Dict[str, Any]] = []
    rally_strokes_map: Dict[int, List[Dict[str, Any]]] = {}
    stats_acc: Dict[str, Dict[str, Any]] = {
        side: {
            "knee_degs": [],
            "elbow_degs": [],
            "torso_twists": [],
            "sh_widths": [],
            "shoulder_speeds": [],
            "elbow_speeds": [],
            "wrist_speeds": [],
            "racket_speeds": [],
            "racket_angles": [],
            "dist_table_m": [],
            "footwork_m": 0.0,
            "fh_swings": 0,
            "bh_swings": 0,
            "technique_counts": {},
            "swing_peaks_t": [],
            "recovery_secs": [],
            "prev_state": None,
            "prev_hip_center": None,
            "prev_t": None,
            "prev_rid": None,
            "last_swing_t": None,
            "last_swing_hip": None,
            "last_stroke_obj": None,
            "last_stroke_t": -9.0,
        }
        for side in ("A", "B")
    }

    for fd in raw_frames_data:
        t_sec = fd["t"]
        rid = fd["rallyId"]
        cur_roi = fd.get("curRoi") or table_roi
        r_obj = rally_by_id.get(rid) or {}
        rs_orig = float(r_obj.get("start", 0.0))
        r_server = r_obj.get("server")

        tw_n = max(0.08, float(cur_roi["w"]))
        th_n = max(0.08, float(cur_roi["h"]))
        if orientation == "horizontal_wtt":
            m_per_nx = 2.74 / tw_n
            m_per_ny = 1.525 / th_n
        else:
            m_per_nx = 1.525 / tw_n
            m_per_ny = 2.74 / th_n

        out_players: Dict[str, Any] = {}
        cmap_r = player_court_side_map.get(
            rid,
            {"A": "left" if orientation == "horizontal_wtt" else "near", "B": "right" if orientation == "horizontal_wtt" else "far"},
        )

        # Look up nearest recent bounce & impact for stroke physics fusion
        near_bnc = None
        if bnc_ts:
            bi = bisect_left(bnc_ts, t_sec)
            for cand_i in (bi - 1, bi):
                if 0 <= cand_i < len(bnc_list):
                    dt_b = t_sec - float(bnc_list[cand_i]["t"])
                    if -0.25 <= dt_b <= 0.65:
                        near_bnc = bnc_list[cand_i]
                        break
        near_imp = None
        if imp_ts:
            ii = bisect_left(imp_ts, t_sec)
            for cand_i in (ii - 1, ii):
                if 0 <= cand_i < len(imp_list):
                    if abs(t_sec - float(imp_list[cand_i]["t"])) <= 0.30:
                        near_imp = imp_list[cand_i]
                        break

        for side, pdata in fd["players"].items():
            dom = dominant_hand[side]
            off = "right" if dom == "left" else "left"
            court_slot = pdata.get("courtSlot", "slot0" if side == "A" else "slot1")
            is_slot0 = (court_slot == "slot0")
            kpts = pdata["kpts"]
            sh_i = KP_L_SHOULDER if dom == "left" else KP_R_SHOULDER
            el_i = KP_L_ELBOW if dom == "left" else KP_R_ELBOW
            wr_i = KP_L_WRIST if dom == "left" else KP_R_WRIST

            racket = pdata["racketCands"].get(dom) or pdata["racketCands"].get(off)
            if racket and racket.get("bladeDetected"):
                blade_detected_frames[side] += 1

            hand_box = pdata["matchedHands"].get(dom) or pdata["matchedHands"].get(off)
            elbow_deg = pdata["elbowDegs"].get(dom)

            acc = stats_acc[side]
            if pdata["kneeDeg"] is not None:
                acc["knee_degs"].append(pdata["kneeDeg"])
            if elbow_deg is not None:
                acc["elbow_degs"].append(elbow_deg)
            if pdata["torsoTwistDeg"] is not None:
                acc["torso_twists"].append(pdata["torsoTwistDeg"])
            if pdata["shWidthRatio"] is not None:
                acc["sh_widths"].append(pdata["shWidthRatio"])

            l_hip, r_hip = kpts[KP_L_HIP], kpts[KP_R_HIP]
            if l_hip[2] >= 0.25 and r_hip[2] >= 0.25:
                hip_c = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]))
            else:
                b = pdata["bbox"]
                hip_c = (0.5 * (b[0] + b[2]), b[1] + 0.52 * (b[3] - b[1]))

            if orientation == "horizontal_wtt":
                endline_x = cur_roi["x"] if is_slot0 else (cur_roi["x"] + cur_roi["w"])
                dist_m = abs(hip_c[0] - endline_x) * m_per_nx
            else:
                endline_y = (cur_roi["y"] + cur_roi["h"]) if is_slot0 else cur_roi["y"]
                dist_m = abs(hip_c[1] - endline_y) * m_per_ny
            dist_m = float(np.clip(dist_m, 0.0, 4.5))
            acc["dist_table_m"].append(dist_m)

            racket_speed_ms = 0.0
            wrist_speed_ms = 0.0
            swing_phase = "ready"
            stroke_side: Optional[str] = None
            new_stroke_obj: Optional[Dict[str, Any]] = None

            if acc["prev_t"] is not None and acc["prev_rid"] == rid:
                dt = t_sec - acc["prev_t"]
                if 0.025 <= dt <= 0.65:
                    prev_s = acc["prev_state"]
                    ph = acc["prev_hip_center"]
                    if ph is not None:
                        dh_m = math.hypot((hip_c[0] - ph[0]) * m_per_nx, (hip_c[1] - ph[1]) * m_per_ny)
                        if dh_m < 0.75:
                            acc["footwork_m"] += dh_m

                    def _pt_speed(cur_pt: Tuple[float, float], prev_pt: Optional[Tuple[float, float]]) -> float:
                        if prev_pt is None:
                            return 0.0
                        dm = math.hypot((cur_pt[0] - prev_pt[0]) * m_per_nx, (cur_pt[1] - prev_pt[1]) * m_per_ny)
                        v = dm / dt
                        return v if v < 36.0 else 0.0

                    v_sh = _pt_speed((kpts[sh_i][0], kpts[sh_i][1]), prev_s.get("sh"))
                    v_el = _pt_speed((kpts[el_i][0], kpts[el_i][1]), prev_s.get("el"))
                    v_wr = _pt_speed((kpts[wr_i][0], kpts[wr_i][1]), prev_s.get("wr"))
                    v_rk = _pt_speed((racket["x"], racket["y"]), prev_s.get("rk")) if racket else v_wr

                    wrist_speed_ms = round(v_wr, 2)
                    racket_speed_ms = round(v_rk, 2)
                    if v_sh > 0.2:
                        acc["shoulder_speeds"].append(v_sh)
                    if v_el > 0.2:
                        acc["elbow_speeds"].append(v_el)
                    if v_wr > 0.2:
                        acc["wrist_speeds"].append(v_wr)
                    if v_rk > 0.2:
                        acc["racket_speeds"].append(v_rk)

                    if racket:
                        acc["racket_angles"].append(racket["angleDeg"])
                        prev_rk = prev_s.get("rk")
                        if prev_rk is not None:
                            dx_rk = racket["x"] - prev_rk[0]
                            dy_rk = racket["y"] - prev_rk[1]
                            dx_toward = (dx_rk if is_slot0 else -dx_rk) if orientation == "horizontal_wtt" else (-dy_rk if is_slot0 else dy_rk)
                            toward_table = dx_toward > 0.004

                            if v_rk >= 2.2:
                                swing_phase = "forward" if toward_table else "backswing"
                                if v_rk >= 4.2 and toward_table:
                                    swing_phase = "contact"
                            elif v_rk >= 1.1:
                                swing_phase = "follow_through" if toward_table else "ready"

                            is_serve_window = (r_server == side) and ((t_sec - rs_orig) <= 1.25) and (len(rally_strokes_map.get(rid) or []) == 0)
                            if (v_rk >= 2.4 and toward_table) or (is_serve_window and v_rk >= 1.6 and toward_table):
                                if not acc["swing_peaks_t"] or (t_sec - acc["swing_peaks_t"][-1]) >= 0.42:
                                    acc["swing_peaks_t"].append(t_sec)
                                    if orientation == "horizontal_wtt":
                                        dy_rel = kpts[wr_i][1] - hip_c[1]
                                        if is_slot0:
                                            is_fh = (dy_rel >= 0) if dom == "right" else (dy_rel < 0)
                                        else:
                                            is_fh = (dy_rel < 0) if dom == "right" else (dy_rel >= 0)
                                    else:
                                        dx_rel = kpts[wr_i][0] - hip_c[0]
                                        if is_slot0:
                                            is_fh = (dx_rel >= 0) if dom == "right" else (dx_rel < 0)
                                        else:
                                            is_fh = (dx_rel < 0) if dom == "right" else (dx_rel >= 0)

                                    stroke_side = "FH" if is_fh else "BH"
                                    if is_fh:
                                        acc["fh_swings"] += 1
                                    else:
                                        acc["bh_swings"] += 1
                                    acc["last_swing_t"] = t_sec
                                    acc["last_swing_hip"] = hip_c

                                    # 9-Technique Skeleton + Physics Stroke Classification (發/擰/撕/拉/殺/切/削/挑/防)!
                                    tech = classify_stroke_technique(
                                        is_forehand=is_fh,
                                        racket_speed_ms=v_rk,
                                        wrist_speed_ms=v_wr,
                                        dy_norm=dy_rk,
                                        dx_toward_table=dx_toward,
                                        dist_table_m=dist_m,
                                        elbow_deg=elbow_deg,
                                        knee_deg=pdata["kneeDeg"],
                                        torso_twist_deg=pdata["torsoTwistDeg"],
                                        is_rally_start_serve=is_serve_window,
                                        prev_bounce_short=(bool(near_bnc["isShort"]) if near_bnc else None),
                                        ball_speed_kmh=(float(near_imp.get("outSpeedKmh") or near_bnc.get("speed") or 0.0) if (near_imp or near_bnc) else None),
                                        ball_spin_type=(near_bnc.get("spinType") if near_bnc else None),
                                        contact_timing=(near_imp.get("timingLabel") if near_imp else None),
                                    )
                                    cat = tech["categoryZh"]
                                    acc["technique_counts"][cat] = acc["technique_counts"].get(cat, 0) + 1
                                    new_stroke_obj = {
                                        "t": t_sec,
                                        "rallyId": rid,
                                        "player": side,
                                        "courtSide": cmap_r.get(side, "left" if is_slot0 else "right"),
                                        "handSide": stroke_side,
                                        "sideZh": tech["side"],
                                        "techniqueKey": tech["techniqueKey"],
                                        "techniqueLabel": tech["techniqueLabel"],
                                        "categoryZh": cat,
                                        "stanceZone": tech["stanceZone"],
                                        "distTableM": round(dist_m, 2),
                                        "racketSpeedMs": racket_speed_ms,
                                        "wristSpeedMs": wrist_speed_ms,
                                        "ballSpeedKmh": round(float(near_imp.get("outSpeedKmh") or (near_bnc.get("speed") if near_bnc else 0.0) or 0.0), 1),
                                        "spinLabel": (near_bnc.get("spinLabel") if near_bnc else None),
                                        "zone": (near_bnc.get("zone") if near_bnc else None),
                                        "contactTiming": (near_imp.get("timingLabel") if near_imp else None),
                                        "kneeDeg": pdata["kneeDeg"],
                                        "elbowDeg": elbow_deg,
                                    }
                                    stroke_events.append(new_stroke_obj)
                                    rally_strokes_map.setdefault(rid, []).append(new_stroke_obj)
                                    acc["last_stroke_obj"] = new_stroke_obj
                                    acc["last_stroke_t"] = t_sec

                    if acc["last_swing_t"] is not None and acc["last_swing_hip"] is not None:
                        dt_rec = t_sec - acc["last_swing_t"]
                        if 0.18 <= dt_rec <= 1.2:
                            tcy_norm = cur_roi["y"] + 0.5 * cur_roi["h"]
                            tcx_norm = cur_roi["x"] + 0.5 * cur_roi["w"]
                            if orientation == "horizontal_wtt":
                                d_now = abs(hip_c[1] - tcy_norm)
                                d_sw = abs(acc["last_swing_hip"][1] - tcy_norm)
                            else:
                                d_now = abs(hip_c[0] - tcx_norm)
                                d_sw = abs(acc["last_swing_hip"][0] - tcx_norm)
                            if d_now < d_sw * 0.65 or v_rk < 1.2:
                                acc["recovery_secs"].append(dt_rec)
                                acc["last_swing_t"] = None

            acc["prev_t"] = t_sec
            acc["prev_rid"] = rid
            acc["prev_hip_center"] = hip_c
            acc["prev_state"] = {
                "sh": (kpts[sh_i][0], kpts[sh_i][1]),
                "el": (kpts[el_i][0], kpts[el_i][1]),
                "wr": (kpts[wr_i][0], kpts[wr_i][1]),
                "rk": (racket["x"], racket["y"]) if racket else None,
            }

            racket_out = None
            if racket:
                racket_out = {
                    "x": racket["x"],
                    "y": racket["y"],
                    "angleDeg": racket["angleDeg"],
                    "speedMs": racket_speed_ms,
                    "blade": racket["bladeDetected"],
                    "color": racket["bladeColor"],
                    "phase": swing_phase,
                    "side": stroke_side,
                }

            active_stroke_out = None
            if acc["last_stroke_obj"] is not None and (t_sec - acc["last_stroke_t"]) <= 0.72:
                st_ref = acc["last_stroke_obj"]
                active_stroke_out = {
                    "handSide": st_ref["handSide"],
                    "sideZh": st_ref["sideZh"],
                    "techniqueLabel": st_ref["techniqueLabel"],
                    "categoryZh": st_ref["categoryZh"],
                    "stanceZone": st_ref["stanceZone"],
                    "racketSpeedMs": st_ref["racketSpeedMs"],
                }

            out_players[side] = {
                "bbox": pdata["bbox"],
                "kpts": kpts,
                "domHand": dom,
                "domHandConf": hand_decisions[side]["confidence"],
                "courtSide": cmap_r.get(side, "left" if is_slot0 else "right"),
                "jerseyHex": player_jerseys[side]["hex"],
                "kneeDeg": pdata["kneeDeg"],
                "elbowDeg": elbow_deg,
                "torsoTwistDeg": pdata["torsoTwistDeg"],
                "distTableM": round(dist_m, 2),
                "hipCenter": [round(hip_c[0], 4), round(hip_c[1], 4)],
                "playWrist": [kpts[wr_i][0], kpts[wr_i][1]],
                "handBox": hand_box,
                "wristSpeedMs": wrist_speed_ms,
                "racket": racket_out,
                "activeStroke": active_stroke_out,
            }

        for p2_key, p2_val in (fd.get("partners") or {}).items():
            out_players[p2_key] = p2_val

        pose_timeline.append(
            {
                "t": t_sec,
                "rallyId": rid,
                "sidesSwapped": fd["sidesSwapped"],
                "players": out_players,
            }
        )

    # Attach compact per-rally stroke sequence directly onto each rally dict for fast UI display!
    for r in rallies:
        rid = int(r["id"])
        r_stk = rally_strokes_map.get(rid) or []
        r["strokeSequence"] = [
            {
                "t": s["t"],
                "player": s["player"],
                "handSide": s["handSide"],
                "categoryZh": s["categoryZh"],
                "techniqueLabel": s["techniqueLabel"],
                "stanceZone": s["stanceZone"],
                "racketSpeedMs": s["racketSpeedMs"],
            }
            for s in r_stk[:16]
        ]

    # Step 4: Summarize Biomechanical & Technique Breakdown per Resolved Player Identity
    player_biomech: Dict[str, Any] = {}
    for side in ("A", "B"):
        acc = stats_acc[side]
        cov_pct = round(100.0 * detected_frames[side] / max(1, analyzed_frames), 1)
        hand_pct = round(100.0 * hand_detected_frames[side] / max(1, detected_frames[side]), 1)
        blade_pct = round(100.0 * blade_detected_frames[side] / max(1, detected_frames[side]), 1)

        avg_knee = round(float(np.mean(acc["knee_degs"])), 1) if acc["knee_degs"] else None
        min_knee = round(float(np.percentile(acc["knee_degs"], 15)), 1) if acc["knee_degs"] else None
        avg_elbow = round(float(np.mean(acc["elbow_degs"])), 1) if acc["elbow_degs"] else None
        std_elbow = round(float(np.std(acc["elbow_degs"])), 1) if len(acc["elbow_degs"]) >= 4 else None

        torso_rot = None
        if len(acc["torso_twists"]) >= 4:
            torso_rot = round(float(np.percentile(acc["torso_twists"], 90)), 1)

        sh_p85 = float(np.percentile(acc["shoulder_speeds"], 85)) if len(acc["shoulder_speeds"]) >= 3 else 0.0
        el_p85 = float(np.percentile(acc["elbow_speeds"], 85)) if len(acc["elbow_speeds"]) >= 3 else 0.0
        wr_p85 = float(np.percentile(acc["wrist_speeds"], 85)) if len(acc["wrist_speeds"]) >= 3 else 0.0
        rk_p90 = float(np.percentile(acc["racket_speeds"], 90)) if len(acc["racket_speeds"]) >= 3 else 0.0
        rk_avg = float(np.mean(acc["racket_speeds"])) if acc["racket_speeds"] else 0.0

        kinetic_score: Optional[int] = None
        if wr_p85 > 0.3 and el_p85 > 0.2:
            whip_ratio = min(2.4, wr_p85 / max(0.3, el_p85))
            arm_drive = min(2.0, el_p85 / max(0.25, sh_p85)) if sh_p85 > 0.1 else 1.2
            elbow_pen = max(0.0, (std_elbow - 26.0) * 0.7) if std_elbow is not None else 0.0
            raw_k = 42.0 + whip_ratio * 20.0 + arm_drive * 12.0 - elbow_pen
            kinetic_score = int(round(max(25.0, min(98.0, raw_k))))

        dists = acc["dist_table_m"]
        if dists:
            n_d = len(dists)
            near_p = round(100.0 * sum(1 for d in dists if d < 0.85) / n_d)
            mid_p = round(100.0 * sum(1 for d in dists if 0.85 <= d <= 1.80) / n_d)
            far_p = max(0, 100 - near_p - mid_p)
            avg_dist = round(float(np.mean(dists)), 2)
        else:
            near_p = mid_p = far_p = None
            avg_dist = None

        tot_sw = acc["fh_swings"] + acc["bh_swings"]
        fh_pct = round(100.0 * acc["fh_swings"] / tot_sw) if tot_sw > 0 else None
        bh_pct = (100 - fh_pct) if fh_pct is not None else None
        avg_rec = round(float(np.mean(acc["recovery_secs"])), 2) if acc["recovery_secs"] else None

        hd = hand_decisions[side]
        player_biomech[side] = {
            "dominantHand": hd["dominantHand"],
            "dominantHandLabel": hd["dominantHandLabel"],
            "dominantHandConfidence": hd["confidence"],
            "dominantHandEvidence": hd["evidenceText"],
            "dominantHandSource": hd.get("source", "ai_auto_unbiased"),
            "jerseyColorHex": player_jerseys[side]["hex"],
            "jerseyColorLabel": player_jerseys[side]["colorLabel"],
            "poseCoveragePct": cov_pct,
            "handDetectionPct": hand_pct,
            "racketBladeDetectPct": blade_pct,
            "avgKneeFlexionDeg": avg_knee,
            "minKneeFlexionDeg": min_knee,
            "avgElbowAngleDeg": avg_elbow,
            "elbowAngleStdDeg": std_elbow,
            "torsoRotationDeg": torso_rot,
            "kineticChainScore": kinetic_score,
            "shoulderSpeedP85Ms": round(sh_p85, 2) if sh_p85 > 0 else None,
            "elbowSpeedP85Ms": round(el_p85, 2) if el_p85 > 0 else None,
            "wristSpeedP85Ms": round(wr_p85, 2) if wr_p85 > 0 else None,
            "avgRacketSpeedMs": round(rk_avg, 2) if rk_avg > 0 else None,
            "peakRacketSpeedMs": round(rk_p90, 2) if rk_p90 > 0 else None,
            "forehandCount": acc["fh_swings"],
            "backhandCount": acc["bh_swings"],
            "forehandPct": fh_pct,
            "backhandPct": bh_pct,
            "techniqueBreakdown": acc["technique_counts"],
            "stanceDepth": {
                "nearPct": near_p,
                "midPct": mid_p,
                "farPct": far_p,
                "avgDistM": avg_dist,
            },
            "footworkDistanceM": round(acc["footwork_m"], 1) if detected_frames[side] > 0 else None,
            "avgRecoverySec": avg_rec,
        }

    identity_summary = {
        "bestOf": identity_info["bestOf"],
        "swapCount": identity_info["swapCount"],
        "sideSwapEvents": identity_info["sideSwapEvents"],
        "playerJerseys": player_jerseys,
        "jerseySeparability": identity_info["jerseySeparability"],
        "hasScoreboardRules": identity_info["hasScoreboardRules"],
        "anchor0IsPlayerA": identity_info["anchor0IsPlayerA"],
        "alignmentMethod": identity_info["alignmentMethod"],
        "rallyCourtSides": {
            str(rid): {
                "A": cmap["A"],
                "B": cmap["B"],
                "swapped": bool(rally_swapped_map.get(rid, False)),
            }
            for rid, cmap in player_court_side_map.items()
        },
        "slotToPlayer": {str(rid): smap for rid, smap in slot_to_player_map.items()},
    }

    all_court_counts: List[int] = []
    toss_evidence_by_rally: Dict[int, Dict[str, float]] = {}
    for rid_k, st_v in rally_slot_stats.items():
        cc_list = st_v.get("court_counts") or []
        if cc_list:
            all_court_counts.extend(cc_list)
        s0_t = float(st_v.get("slot0_toss") or 0.0)
        s1_t = float(st_v.get("slot1_toss") or 0.0)
        if s0_t > 0.0 or s1_t > 0.0:
            toss_evidence_by_rally[int(rid_k)] = {
                "slot0_toss": round(s0_t, 4),
                "slot1_toss": round(s1_t, 4),
            }
    avg_court_players = round(float(np.mean(all_court_counts)), 2) if all_court_counts else 0.0

    return {
        "enabled": True,
        "engine": f"RTMO-s (17-KP 雙打4人+防特寫) + RTMDet-Hand + 9技動作辨識 + 球衣Re-ID + ITTF換邊與發球輪轉 [{hw_plan['summary']}]",
        "sampleFps": round(eff_fps, 1),
        "analyzedFrames": analyzed_frames,
        "avgCourtPlayers": avg_court_players,
        "tossEvidenceByRally": toss_evidence_by_rally,
        "hardwarePlan": hw_plan,
        "poseTimeline": pose_timeline,
        "strokeEvents": stroke_events,
        "playerBiomechanics": player_biomech,
        "identityTracking": identity_summary,
    }

