"""Dynamic 4-Corner Table Quadrilateral + Center Net Tracker & Perspective Homography (SpinLab Pro 4.0).

Handles moving/zooming/tilting broadcast cameras and diverse WTT/Club table palettes:
  - WTT 2024-2026 Matte Black / Charcoal tables with Purple/Magenta/Cyan LED borders (e.g. WTT Macao!)
  - Classic ITTF Blue / Navy tables
  - Classic Green / Teal club tables
  - User-Taught Table Color & Shape Priors (when user corrects the 4 corners interactively!)

Outputs per-frame normalized 4-corner quad `[[tl_x, tl_y], [tr_x, tr_y], [br_x, br_y], [bl_x, bl_y]]`,
center net line `[[nt_x, nt_y], [nb_x, nb_y]]`, tight bounding box `roi`, confidence, and exact
perspective homography `quad_to_table_uv(nx, ny, quad)` -> ITTF real-world `(u, v) in [0..1]^2`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def roi_to_default_quad(roi: Dict[str, float], orientation: str = "horizontal_wtt") -> List[List[float]]:
    """Convert an axis-aligned ROI into a slightly perspective-tapered 4-corner trapezoid [TL, TR, BR, BL]."""
    x = float(roi.get("x", 0.34))
    y = float(roi.get("y", 0.41))
    w = float(roi.get("w", 0.32))
    h = float(roi.get("h", 0.22))
    taper = 0.08 if orientation == "horizontal_wtt" else 0.14
    return [
        [round(x + w * taper, 4), round(y, 4)],
        [round(x + w * (1.0 - taper), 4), round(y, 4)],
        [round(x + w, 4), round(y + h, 4)],
        [round(x, 4), round(y + h, 4)],
    ]


def quad_to_roi(quad: List[List[float]]) -> Dict[str, float]:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    return {
        "x": round(x0, 4),
        "y": round(y0, 4),
        "w": round(max(0.05, x1 - x0), 4),
        "h": round(max(0.04, y1 - y0), 4),
    }


def default_net_from_quad(quad: List[List[float]], orientation: str = "horizontal_wtt") -> List[List[float]]:
    """Compute default center net line endpoints from a 4-corner table quad [TL, TR, BR, BL]."""
    tl, tr, br, bl = quad
    if orientation == "horizontal_wtt":
        nt = [round(0.5 * (tl[0] + tr[0]), 4), round(0.5 * (tl[1] + tr[1]), 4)]
        nb = [round(0.5 * (bl[0] + br[0]), 4), round(0.5 * (bl[1] + br[1]), 4)]
    else:
        nt = [round(0.5 * (tl[0] + bl[0]), 4), round(0.5 * (tl[1] + bl[1]), 4)]
        nb = [round(0.5 * (tr[0] + br[0]), 4), round(0.5 * (tr[1] + br[1]), 4)]
    return [nt, nb]


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points strictly as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(d))]
    bl = pts[int(np.argmax(d))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def sample_table_color_prior(frame_bgr: np.ndarray, quad: List[List[float]]) -> Dict[str, Any]:
    """Sample interior CIE-Lab & HSV color statistics inside a user-corrected 4-corner table quad."""
    fh, fw = frame_bgr.shape[:2]
    poly = np.array([[int(round(p[0] * fw)), int(round(p[1] * fh))] for p in quad], dtype=np.int32)
    # Shrink slightly inward by 12% around centroid so border lines/net don't skew surface color
    c = np.mean(poly, axis=0)
    inner = np.round(c + (poly - c) * 0.76).astype(np.int32)
    mask = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, inner, 255)
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    pts_lab = lab[mask > 0]
    pts_hsv = hsv[mask > 0]
    if len(pts_lab) < 20:
        return {"quad": quad}
    lab_med = np.median(pts_lab, axis=0)
    lab_std = np.std(pts_lab, axis=0)
    hsv_med = np.median(pts_hsv, axis=0)
    roi = quad_to_roi(quad)
    return {
        "quad": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in quad],
        "roi": roi,
        "labMean": [round(float(x), 1) for x in lab_med],
        "labStd": [round(float(max(10.0, min(42.0, x * 2.2))), 1) for x in lab_std],
        "hsvMed": [round(float(x), 1) for x in hsv_med],
    }


def _extract_trapezoid_from_contour(cnt: np.ndarray) -> Optional[np.ndarray]:
    """Fit a crisp 4-corner trapezoid [TL, TR, BR, BL] to a table contour (aspect-invariant!)."""
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    if peri < 40:
        return None
    bx, by, bw, bh = cv2.boundingRect(hull)
    if bw < 20 or bh < 10:
        return None

    def _is_well_formed(q: np.ndarray) -> bool:
        tl, tr, br, bl = q
        # Top and bottom edges of a ping-pong table should be roughly horizontal (within 24% of table height)
        if abs(float(tl[1] - tr[1])) > max(6.0, bh * 0.28):
            return False
        if abs(float(bl[1] - br[1])) > max(6.0, bh * 0.28):
            return False
        top_w = float(tr[0] - tl[0])
        bot_w = float(br[0] - bl[0])
        if min(top_w, bot_w) < bw * 0.55:
            return False
        # Perspective invariant: near table edge (BL..BR) cannot taper sharply inward past far edge (TL..TR)
        if float(bl[0]) > float(tl[0]) + bw * 0.08 or float(br[0]) < float(tr[0]) - bw * 0.08:
            return False
        return True

    # Try progressive Douglas-Peucker simplification first
    for eps_frac in (0.02, 0.035, 0.05, 0.07):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) == 4:
            q = order_quad_points(approx.reshape(4, 2))
            if _is_well_formed(q):
                return q

    # Aspect-invariant normalized extrema on hull vertices (works accurately even on 4.5:1 foreshortened WTT tables!)
    pts = hull.reshape(-1, 2).astype(np.float32)
    if len(pts) < 4:
        return None
    nx = (pts[:, 0] - float(bx)) / float(bw)
    ny = (pts[:, 1] - float(by)) / float(bh)
    tl = pts[int(np.argmin(nx + ny))]
    br = pts[int(np.argmax(nx + ny))]
    tr = pts[int(np.argmax(nx - ny))]
    bl = pts[int(np.argmin(nx - ny))]
    q = order_quad_points(np.array([tl, tr, br, bl], dtype=np.float32))
    if _is_well_formed(q):
        return q

    # Last-resort clean perspective trapezoid from upper/lower 25% contour bands
    top_pts = pts[ny <= 0.35]
    bot_pts = pts[ny >= 0.65]
    if len(top_pts) >= 2 and len(bot_pts) >= 2:
        y_top = float(np.percentile(top_pts[:, 1], 20))
        y_bot = float(np.percentile(bot_pts[:, 1], 80))
        q_trap = np.array(
            [
                [float(np.min(top_pts[:, 0])), y_top],
                [float(np.max(top_pts[:, 0])), y_top],
                [float(np.max(bot_pts[:, 0])), y_bot],
                [float(np.min(bot_pts[:, 0])), y_bot],
            ],
            dtype=np.float32,
        )
        return order_quad_points(q_trap)
    return q


def _refine_net_line(
    gray: np.ndarray,
    quad_px: np.ndarray,
    orientation: str,
) -> List[List[float]]:
    """Locate the actual center net line near the table midpoint using local edge contrast."""
    gh, gw = gray.shape[:2]
    tl, tr, br, bl = quad_px
    if orientation == "horizontal_wtt":
        # Search u in [0.43, 0.57] along top & bottom edges for strongest vertical net contrast
        best_u = 0.50
        best_score = -1.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        abs_gx = np.abs(gx)
        for u in np.linspace(0.44, 0.56, 13):
            p_top = tl * (1.0 - u) + tr * u
            p_bot = bl * (1.0 - u) + br * u
            xs = np.linspace(p_top[0], p_bot[0], 18)
            ys = np.linspace(p_top[1], p_bot[1], 18)
            vals = []
            for px, py in zip(xs, ys):
                ix, iy = int(round(px)), int(round(py))
                if 1 <= ix < gw - 1 and 1 <= iy < gh - 1:
                    # Prefer bright net tape + horizontal gradient
                    vals.append(float(abs_gx[iy, ix]) * 0.65 + float(gray[iy, ix]) * 0.25)
            if vals:
                # Slight prior toward exact center 0.50
                sc = float(np.mean(vals)) * (1.0 - abs(u - 0.50) * 1.6)
                if sc > best_score:
                    best_score = sc
                    best_u = float(u)
        nt = tl * (1.0 - best_u) + tr * best_u
        nb = bl * (1.0 - best_u) + br * best_u
        # Extend net top slightly upward (15.25cm net height above surface)
        net_rise = max(3.0, (nb[1] - nt[1]) * 0.14)
        return [
            [round(float(np.clip(nt[0] / gw, 0.0, 1.0)), 4), round(float(np.clip((nt[1] - net_rise) / gh, 0.0, 1.0)), 4)],
            [round(float(np.clip(nb[0] / gw, 0.0, 1.0)), 4), round(float(np.clip(nb[1] / gh, 0.0, 1.0)), 4)],
        ]

    # Vertical club view: horizontal net near v = 0.50
    nl = 0.5 * (tl + bl)
    nr = 0.5 * (tr + br)
    return [
        [round(float(np.clip(nl[0] / gw, 0.0, 1.0)), 4), round(float(np.clip(nl[1] / gh, 0.0, 1.0)), 4)],
        [round(float(np.clip(nr[0] / gw, 0.0, 1.0)), 4), round(float(np.clip(nr[1] / gh, 0.0, 1.0)), 4)],
    ]


def is_closeup_person_frame(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """Fast closeup / player-only frame gate (blocks false table & false ball detections on player closeups!).

    Uses custom `camera_cls.onnx` FIRST if trained/installed; otherwise combines YCrCb portrait
    skin-blob dominance (faces/necks/arms filling the center frame) so zoomed-in player closeups
    are cleanly rejected without ever rejecting distant main-broadcast players!
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return {"isCloseup": False, "score": 0.0, "reason": ""}

    # 1. Custom trained ONNX shot gate (if user trained & dropped camera_cls.onnx into models/)
    try:
        from custom_models import predict_camera_class_onnx

        cls_pred = predict_camera_class_onnx(frame_bgr)
        if cls_pred is not None:
            is_cu = not bool(cls_pred.get("isMainTable", True))
            return {
                "isCloseup": is_cu,
                "score": float(cls_pred.get("confidence", 0.0)),
                "reason": f"自訓鏡頭模型：{cls_pred.get('labelZh', cls_pred.get('className'))}",
                "className": cls_pred.get("className"),
            }
    except Exception:
        pass

    # 2. Built-in zero-dependency YCrCb compact face-blob closeup gate (wooden-floor-safe!)
    sw, sh = 320, 180
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    skin = (y_ch >= 52) & (cr_ch >= 134) & (cr_ch <= 176) & (cb_ch >= 77) & (cb_ch <= 127)

    # Compact face/head/neck blob check (rejects wide wooden gym floors covering >25% or bottom floor!)
    skin_u8 = (skin.astype(np.uint8) * 255)
    skin_u8 = cv2.morphologyEx(skin_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(skin_u8, connectivity=8)
    best_face_frac = 0.0
    for i in range(1, num_lbl):
        area = float(stats[i, cv2.CC_STAT_AREA])
        frac = area / float(sw * sh)
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[i][0]) / float(sw)
        cy = float(centroids[i][1]) / float(sh)
        asp = bw / max(1.0, bh)
        fill = area / max(1.0, bw * bh)
        if (
            0.0135 <= frac <= 0.24
            and 0.10 <= cy <= 0.68
            and 0.12 <= cx <= 0.88
            and 0.42 <= asp <= 2.10
            and fill >= 0.36
            and bw < sw * 0.72
        ):
            best_face_frac = max(best_face_frac, frac)

    if best_face_frac >= 0.0135:
        sc = min(0.98, max(0.74, 0.65 + best_face_frac * 9.0))
        return {
            "isCloseup": True,
            "score": round(sc, 2),
            "reason": f"人像特寫（臉部／上半身區塊 {best_face_frac * 100:.1f}%）",
        }
    return {"isCloseup": False, "score": 0.0, "reason": ""}


def detect_table_quad_in_frame(
    frame_bgr: np.ndarray,
    *,
    orientation: str = "horizontal_wtt",
    prev_quad: Optional[List[List[float]]] = None,
    user_prior: Optional[Dict[str, Any]] = None,
    is_broadcast: bool = True,
) -> Optional[Dict[str, Any]]:
    """Detect the exact 4-corner table surface trapezoid + center net in a single video frame.

    Priority order (SpinLab Pro 5.0):
      0. Hard Closeup Gate (`camera_cls.onnx` or portrait skin-blob gate) -> returns None immediately!
      1. Custom user-trained `table_pose.onnx` (YOLO-pose 6-keypoint neural model) if installed!
      2. User-taught Lab color + quad prior (highest OpenCV priority when user calibrated 4 corners!)
      3. Modern WTT Matte Black / Dark Charcoal tables, ITTF Blue, and Club Green tables.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    # 0. Hard Closeup Gate: NEVER hallucinate a table on zoomed-in player/face closeups!
    cu = is_closeup_person_frame(frame_bgr)
    if cu["isCloseup"]:
        return None

    # 1. Auto-drop-in custom trained table_pose.onnx (replaces OpenCV automatically once user trains!)
    try:
        from custom_models import predict_table_pose_onnx

        onnx_tbl = predict_table_pose_onnx(frame_bgr)
        if onnx_tbl is not None:
            if not onnx_tbl.get("found"):
                return None
            return {
                "quad": onnx_tbl["quad"],
                "netLine": onnx_tbl["netLine"],
                "roi": onnx_tbl["roi"],
                "confidence": onnx_tbl["confidence"],
                "palette": onnx_tbl.get("palette", "custom_onnx_pose"),
            }
    except Exception:
        pass

    dw, dh = 400, 225
    small = cv2.resize(frame_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Measure surrounding court floor brightness (bands flanking center) so dark tables pop against gray/red floors!
    floor_band = lab[int(dh * 0.42) : int(dh * 0.84), :]
    floor_l_med = float(np.median(floor_band[:, :, 0])) if floor_band.size else 100.0

    # Compute Sobel gradient to prevent flat table top from merging across crisp borders into top arena barriers or dark table bases!
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    smooth_wtt = (np.abs(gy) < 36.0) & (gmag < 56.0)

    # Candidate masks with priority weights: (name, raw_bool, weight, use_smooth_split)
    mask_specs: List[Tuple[str, np.ndarray, float, bool]] = []

    # 1. User-taught Lab color prior (if user manually calibrated table corners!)
    if user_prior and user_prior.get("labMean") and user_prior.get("labStd"):
        lm = np.array(user_prior["labMean"], dtype=np.float32)
        ls = np.array(user_prior["labStd"], dtype=np.float32)
        diff = np.abs(lab.astype(np.float32) - lm.reshape(1, 1, 3))
        u_mask = (diff[:, :, 0] <= max(18.0, ls[0])) & (diff[:, :, 1] <= max(14.0, ls[1])) & (diff[:, :, 2] <= max(14.0, ls[2]))
        mask_specs.append(("user_taught", u_mask, 1.55, is_broadcast and orientation == "horizontal_wtt"))

    # 2. Classic ITTF Blue / Navy table (playing surface only — exclude pitch-black under-table shadow!)
    blue_mask = (h_ch >= 90) & (h_ch <= 136) & (s_ch >= 38) & (v_ch >= 44) & (v_ch <= 215) & (lab[:, :, 0] >= 36)
    mask_specs.append(("ittf_blue", blue_mask, 1.25, False))

    # 3. Classic Green / Teal club table
    green_mask = (h_ch >= 50) & (h_ch <= 90) & (s_ch >= 34) & (v_ch >= 38) & (v_ch <= 198) & (lab[:, :, 0] >= 32)
    mask_specs.append(("club_green", green_mask, 1.15, False))

    # 4. Modern WTT Matte Black / Dark Slate / Charcoal playing top (e.g. WTT Macao 2026!)
    # Crucial separation: table top has L in [36 .. floor_l - 15], low vertical gradient,
    # cleanly separated from pitch-black under-table shadow (L < 34) AND lighter court floor!
    dark_cap = min(104.0, max(68.0, floor_l_med - 15.0))
    dark_wtt = (lab[:, :, 0] >= 36) & (lab[:, :, 0] <= dark_cap) & (s_ch <= 88) & (v_ch >= 42) & (v_ch <= 112)
    mask_specs.append(("wtt_dark", dark_wtt, 1.35, True))

    # Purple/magenta WTT LED frame + dark base shadow map directly underneath a real table!
    under_table_cue = (
        ((h_ch >= 124) & (h_ch <= 170) & (s_ch >= 55) & (v_ch >= 40)) | (lab[:, :, 0] <= 32)
    ).astype(np.uint8)

    # Previous quad center/size prior for smooth tracking across camera zoom & pan
    prev_cx = prev_cy = prev_w = prev_h = None
    if prev_quad is not None and len(prev_quad) == 4:
        pr = quad_to_roi(prev_quad)
        prev_cx = pr["x"] + 0.5 * pr["w"]
        prev_cy = pr["y"] + 0.5 * pr["h"]
        prev_w = pr["w"]
        prev_h = pr["h"]

    best_cand: Optional[Tuple[float, np.ndarray, str]] = None
    min_area = dw * dh * (0.011 if is_broadcast else 0.032)
    max_area = dw * dh * (0.28 if (is_broadcast and orientation == "horizontal_wtt") else 0.60)

    k_close_std = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    k_open_std = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k_open_split = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    k_close_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    k_dilate_recover = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))

    for m_name, raw_bool, weight, use_split in mask_specs:
        if use_split:
            mask = ((raw_bool & smooth_wtt).astype(np.uint8)) * 255
        else:
            mask = (raw_bool.astype(np.uint8)) * 255

        # Mask out top arena barriers/banners (top 36% in broadcast!) and bottom scoreboard (bottom 16%)
        top_cut = 0.36 if (is_broadcast and orientation == "horizontal_wtt") else 0.16
        mask[: int(dh * top_cut), :] = 0
        mask[int(dh * 0.84) :, :] = 0
        if is_broadcast and orientation == "horizontal_wtt":
            mask[:, : int(dw * 0.14)] = 0
            mask[:, int(dw * 0.86) :] = 0

        if use_split:
            # Open FIRST to sever vertical bridges to top barrier/shorts, then horizontal-close across thin center net!
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open_split)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close_horiz)
            # Recover ~2-3px shaved off outer perimeter by opening, strictly constrained to raw surface color!
            raw_clean = (raw_bool.astype(np.uint8)) * 255
            raw_clean[: int(dh * top_cut), :] = 0
            raw_clean[int(dh * 0.84) :, :] = 0
            mask = cv2.bitwise_and(cv2.dilate(mask, k_dilate_recover, iterations=1), raw_clean)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close_horiz)
        else:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close_std)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open_std)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            bx, by, bw_px, bh_px = cv2.boundingRect(c)
            w_n = bw_px / float(dw)
            h_n = bh_px / float(dh)
            if w_n < 0.14 or h_n < 0.08:
                continue
            if is_broadcast and orientation == "horizontal_wtt":
                # Real broadcast WTT table spans ~16%-56% width and ~9%-36% height (rejects 80%-wide arena barriers!)
                if w_n > 0.58 or h_n > 0.38:
                    continue
            aspect = bw_px / max(1.0, float(bh_px))
            if orientation == "horizontal_wtt":
                # Wide-angle low-elevation WTT cameras foreshorten the table top up to aspect ~5.4!
                if not (1.25 <= aspect <= 5.4):
                    continue
            else:
                if not (0.85 <= aspect <= 3.6):
                    continue

            quad_px = _extract_trapezoid_from_contour(c)
            if quad_px is None:
                continue
            tl, tr, br, bl = quad_px
            top_w = float(np.linalg.norm(tr - tl))
            bot_w = float(np.linalg.norm(br - bl))
            left_h = float(np.linalg.norm(bl - tl))
            right_h = float(np.linalg.norm(br - tr))
            if min(top_w, bot_w) < 22.0 or min(left_h, right_h) < 11.0:
                continue
            if top_w > bot_w * 1.24:
                continue

            quad_area = float(cv2.contourArea(quad_px.astype(np.int32)))
            fill = area / max(1.0, quad_area)
            if fill < 0.58:
                continue

            cx_n = float(np.mean(quad_px[:, 0])) / dw
            cy_n = float(np.mean(quad_px[:, 1])) / dh
            if is_broadcast and (abs(cx_n - 0.50) > 0.28 or not (0.38 <= cy_n <= 0.72)):
                continue

            # Check interior smoothness (playing top is very uniform, low std!)
            poly_mask = np.zeros((dh, dw), dtype=np.uint8)
            cv2.fillConvexPoly(poly_mask, quad_px.astype(np.int32), 255)
            interior_std = float(np.std(gray[poly_mask > 0])) if np.any(poly_mask > 0) else 50.0
            uniformity = max(0.35, 1.20 - interior_std / 62.0)

            # Bonus if dark base / purple WTT LED trim sits directly below the table's near edge!
            by_lo = min(dh - 1, int(max(bl[1], br[1])))
            by_hi = min(dh, by_lo + int(dh * 0.12))
            bx_lo = max(0, int(min(bl[0], tl[0])))
            bx_hi = min(dw, int(max(br[0], tr[0])))
            base_bonus = 1.0
            if by_hi > by_lo and bx_hi > bx_lo:
                u_ratio = float(np.mean(under_table_cue[by_lo:by_hi, bx_lo:bx_hi]))
                if u_ratio > 0.18:
                    base_bonus = 1.32

            # Bonus if flanked on left & right by open court floor (separates table from wall strips!)
            flank_bonus = 1.0
            if is_broadcast and orientation == "horizontal_wtt":
                f_y0, f_y1 = max(0, by), min(dh, by + bh_px)
                l_x0, l_x1 = max(0, bx - 22), max(1, bx - 4)
                r_x0, r_x1 = min(dw - 1, bx + bw_px + 4), min(dw, bx + bw_px + 22)
                if f_y1 > f_y0 and l_x1 > l_x0 and r_x1 > r_x0:
                    fl_l = float(np.median(lab[f_y0:f_y1, l_x0:l_x1, 0]))
                    fl_r = float(np.median(lab[f_y0:f_y1, r_x0:r_x1, 0]))
                    tbl_l = float(np.median(lab[poly_mask > 0, 0])) if np.any(poly_mask > 0) else 70.0
                    if (fl_l - tbl_l) >= 12.0 and (fl_r - tbl_l) >= 12.0:
                        flank_bonus = 1.25

            # Center prior & temporal continuity prior
            center_bonus = max(0.35, 1.0 - abs(cx_n - 0.50) * 1.4 - abs(cy_n - 0.52) * 0.9)
            temp_bonus = 1.0
            if prev_cx is not None and prev_cy is not None and prev_w is not None and prev_h is not None:
                d_pos = math.hypot(cx_n - prev_cx, cy_n - prev_cy)
                d_sz = abs(w_n - prev_w) + abs(h_n - prev_h)
                if d_pos > 0.24 or d_sz > 0.22:
                    temp_bonus = 0.45
                else:
                    temp_bonus = 1.25 - d_pos * 1.8 - d_sz * 1.1

            taper_ratio = top_w / max(1.0, bot_w)
            trap_bonus = 1.15 if 0.65 <= taper_ratio <= 0.99 else 0.90

            sc = (
                weight
                * fill
                * uniformity
                * center_bonus
                * temp_bonus
                * base_bonus
                * flank_bonus
                * trap_bonus
                * math.sqrt(area / float(dw * dh))
            )
            if best_cand is None or sc > best_cand[0]:
                best_cand = (sc, quad_px, m_name)

    if best_cand is None or best_cand[0] < 0.16:
        return None

    best_sc, quad_px, palette_name = best_cand
    quad_norm = [
        [round(float(np.clip(pt[0] / dw, 0.0, 1.0)), 4), round(float(np.clip(pt[1] / dh, 0.0, 1.0)), 4)]
        for pt in quad_px
    ]
    net_line = _refine_net_line(gray, quad_px, orientation)
    conf = round(float(min(0.99, max(0.40, best_sc * 1.85))), 2)
    return {
        "quad": quad_norm,
        "netLine": net_line,
        "roi": quad_to_roi(quad_norm),
        "confidence": conf,
        "palette": palette_name,
    }


def smooth_table_timeline(
    entries: List[Dict[str, Any]],
    alpha: float = 0.42,
) -> List[Dict[str, Any]]:
    """Apply smooth per-rally EMA & jump-rejection filtering to dynamic table quads."""
    if len(entries) <= 1:
        return entries
    out: List[Dict[str, Any]] = []
    prev_q: Optional[np.ndarray] = None
    prev_n: Optional[np.ndarray] = None
    prev_rid: Optional[int] = None

    for item in entries:
        rid = item.get("rallyId")
        q = np.asarray(item["quad"], dtype=np.float32)
        nl = np.asarray(item["netLine"], dtype=np.float32)
        if prev_q is not None and rid == prev_rid:
            max_shift = float(np.max(np.abs(q - prev_q)))
            if max_shift > 0.12:
                # Reject sudden 1-frame occlusion jump
                q = prev_q.copy()
                nl = prev_n.copy() if prev_n is not None else nl
            else:
                q = alpha * q + (1.0 - alpha) * prev_q
                if prev_n is not None:
                    nl = alpha * nl + (1.0 - alpha) * prev_n
        prev_q = q.copy()
        prev_n = nl.copy()
        prev_rid = rid
        q_list = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in q]
        n_list = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in nl]
        out.append(
            {
                **item,
                "quad": q_list,
                "netLine": n_list,
                "roi": quad_to_roi(q_list),
            }
        )
    return out


def quad_to_table_uv(
    nx: float,
    ny: float,
    quad: List[List[float]],
) -> Tuple[float, float]:
    """Map normalized frame coordinate (nx, ny) through exact 4-corner perspective homography into table (u, v) in [0..1]^2."""
    src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    try:
        H = cv2.getPerspectiveTransform(src, dst)
        pt = np.array([[[float(nx), float(ny)]]], dtype=np.float32)
        uv = cv2.perspectiveTransform(pt, H)[0, 0]
        return float(uv[0]), float(uv[1])
    except Exception:
        r = quad_to_roi(quad)
        u = (nx - r["x"]) / max(0.05, r["w"])
        v = (ny - r["y"]) / max(0.04, r["h"])
        return float(u), float(v)


def point_in_table_air_corridor(
    nx: float,
    ny: float,
    quad: List[List[float]],
    orientation: str = "horizontal_wtt",
) -> bool:
    """Return True if (nx, ny) lies inside the active ball air corridor above the tracked table quad.

    Uses tight bottom gating right below the table's near edge so white court logos (e.g. 'ON') and
    players' white shoes below the table NEVER hijack the ball tracker!
    """
    u, v = quad_to_table_uv(nx, ny, quad)
    if orientation == "horizontal_wtt":
        # u in [-0.34, 1.34] covers both players' strike zones; v in [-1.45, 1.12] covers high lobs ABOVE table
        # while tightly rejecting floor logos & shoes below near edge (v > 1.12)!
        return (-0.34 <= u <= 1.34) and (-1.45 <= v <= 1.12)
    return (-0.28 <= u <= 1.28) and (-0.55 <= v <= 1.22)
