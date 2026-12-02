"""Multi-Signal AI Replay vs Live Play & Multi-Angle Camera Classifier for SpinLab Pro v2.

Fuses 6 independent computer-vision and broadcast-semantics signals:
  1. Scoreboard HUD presence & continuity (WTT live = HUD ON; WTT replay = HUD OFF)
  2. Explicit 'REPLAY / SLOW MO' OCR text detection
  3. Unsupervised Camera-Angle Prototype Clustering (Main Broadcast Cam vs Diagonal/Low-Angle vs Close-up)
  4. WTT Transition Wipe / Graphic Bumper Flash detection
  5. Farneback Optical Flow Slow-Motion Kinematics (velocity spectrum, temporal smoothness, frame duplication)
  6. Score-Delta Causal Anchoring (live rally precedes +1 point; post-point table footage without score change = replay)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def extract_frame_signature(frame: np.ndarray) -> Dict[str, Any]:
    """Compute camera-angle, court-geometry, and wipe-graphic descriptors for a frame."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # 1. 4x4 spatial HSV embedding (4*4*3 = 48 dims) for camera shot clustering
    grid_h, grid_w = 4, 4
    ch, cw = 90 // grid_h, 160 // grid_w
    emb_parts = []
    for gy in range(grid_h):
        for gx in range(grid_w):
            patch = hsv[gy * ch : (gy + 1) * ch, gx * cw : (gx + 1) * cw]
            # Normalize H(0..180), S(0..255), V(0..255) to 0..1
            emb_parts.extend(
                [
                    float(np.mean(patch[:, :, 0])) / 180.0,
                    float(np.mean(patch[:, :, 1])) / 255.0,
                    float(np.mean(patch[:, :, 2])) / 255.0,
                ]
            )
    embedding = np.array(emb_parts, dtype=np.float32)

    # 2. Color histogram (for shot cut & wipe detection)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    hist = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    hist /= max(1.0, float(np.sum(hist)))

    # 3. Court floor uniformity & left-right symmetry (signature of main broadcast WTT angle!)
    # In WTT main broadcast camera, lower-middle flanks (left & right of the table) show smooth matte court floor
    left_flank = gray[34:80, 6:48]
    right_flank = gray[34:80, 112:154]
    flank_std = float(np.std(left_flank) + np.std(right_flank)) / 2.0
    flank_diff = float(abs(np.mean(left_flank) - np.mean(right_flank)))
    flank_mean = float(np.mean(left_flank) + np.mean(right_flank)) / 2.0

    # Smooth matte floor typically has low std (<40) and strong L/R symmetry (<26);
    # support both classic grey/red arenas AND modern dark charcoal WTT arenas (flank_mean 20..205)
    flank_smooth_score = float(np.clip((42.0 - flank_std) / 28.0, 0.0, 1.0))
    flank_sym_score = float(np.clip((30.0 - flank_diff) / 24.0, 0.0, 1.0))
    flank_bright_ok = 1.0 if 20.0 <= flank_mean <= 205.0 else 0.45

    # Also check left-right flipped correlation of middle court band (y=26..80)
    mid_band = gray[26:80, 10:150].astype(np.float32)
    mid_flip = np.fliplr(mid_band)
    mb_diff = float(np.mean(np.abs(mid_band - mid_flip)))
    lr_symmetry = float(np.clip((52.0 - mb_diff) / 36.0, 0.0, 1.0))

    # 4. Horizontal vs diagonal edge orientation in table center region (x=35..125, y=28..76)
    center = gray[28:76, 35:125]
    gx = cv2.Sobel(center, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(center, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    strong = mag > 35.0
    if np.sum(strong) > 25:
        angles = (np.degrees(np.arctan2(np.abs(gy[strong]), np.abs(gx[strong]))) % 90.0)
        # Horizontal edges have gradient pointing vertically (angle ~ 75..90 deg)
        horiz_ratio = float(np.mean(angles >= 72.0))
        diag_ratio = float(np.mean((angles >= 20.0) & (angles <= 65.0)))
    else:
        horiz_ratio = 0.0
        diag_ratio = 0.0

    # 5. Court floor pixel coverage (smooth matte court floor across bottom 65%; supports dark WTT & saturated ITTF mats)
    lower_hsv = hsv[30:86, :]
    lower_gray = gray[30:86, :]
    local_tex = np.abs(lower_gray.astype(np.float32) - cv2.GaussianBlur(lower_gray, (5, 5), 0).astype(np.float32))
    court_floor_mask = (local_tex < 10.5) & (lower_hsv[:, :, 2] > 28) & (lower_hsv[:, :, 2] < 210) & (lower_hsv[:, :, 1] < 235)
    court_floor_ratio = float(np.mean(court_floor_mask))

    # 5B. Eye-level / table-level Serve Camera cues (選手發球平視鏡頭)
    # Table surface fills lower third as smooth dark slate/blue; crisp horizontal near-edge/net cuts across y=46..74;
    # standing server fills upper center (y=8..54) with high foreground contrast.
    lower_band = gray[46:74, 15:145]
    lgx = cv2.Sobel(lower_band, cv2.CV_32F, 1, 0, ksize=3)
    lgy = cv2.Sobel(lower_band, cv2.CV_32F, 0, 1, ksize=3)
    lmag = np.sqrt(lgx * lgx + lgy * lgy)
    lstrong = lmag > 30.0
    if np.sum(lstrong) > 18:
        langles = np.degrees(np.arctan2(np.abs(lgy[lstrong]), np.abs(lgx[lstrong]))) % 90.0
        lower_horiz_ratio = float(np.mean(langles >= 72.0))
    else:
        lower_horiz_ratio = 0.0

    lt_hsv = hsv[58:86, 18:142]
    lt_tex = local_tex[28:56, 18:142]
    lower_dark_table_mask = (
        (lt_tex < 11.5) & (lt_hsv[:, :, 2] >= 22) & (lt_hsv[:, :, 2] <= 98) & (lt_hsv[:, :, 1] <= 130)
    )
    lower_dark_table_ratio = float(np.mean(lower_dark_table_mask))
    upper_subject_std = float(np.std(gray[10:54, 36:124]))
    upper_subject_score = float(np.clip((upper_subject_std - 16.0) / 28.0, 0.0, 1.0))
    serve_cam_score = float(
        np.clip(
            0.42 * lower_horiz_ratio
            + 0.38 * float(np.clip(lower_dark_table_ratio / 0.50, 0.0, 1.0))
            + 0.20 * upper_subject_score,
            0.0,
            1.0,
        )
    )

    # Combined main-broadcast court geometry score (0..1)
    main_court_geom = float(
        np.clip(
            (0.32 * flank_smooth_score + 0.28 * flank_sym_score + 0.22 * lr_symmetry + 0.18 * horiz_ratio)
            * flank_bright_ok,
            0.0,
            1.0,
        )
    )

    # 6. Transition Wipe / WTT Bumper Flash signature
    # WTT wipes often saturate >45% of screen with bright crimson/magenta/cyan/white/black graphic
    high_sat_ratio = float(np.mean((hsv[:, :, 1] > 165) & (hsv[:, :, 2] > 120)))
    flash_white_ratio = float(np.mean(hsv[:, :, 2] > 235))
    solid_black_ratio = float(np.mean(hsv[:, :, 2] < 18))
    is_wipe_graphic = bool(high_sat_ratio > 0.42 or flash_white_ratio > 0.48 or solid_black_ratio > 0.78)

    return {
        "embedding": embedding,
        "hist": hist,
        "gray_small": gray,
        "main_court_geom": round(main_court_geom, 3),
        "court_floor_ratio": round(court_floor_ratio, 3),
        "lr_symmetry": round(lr_symmetry, 3),
        "horiz_ratio": round(horiz_ratio, 3),
        "diag_ratio": round(diag_ratio, 3),
        "flank_std": round(flank_std, 1),
        "lower_horiz_ratio": round(lower_horiz_ratio, 3),
        "lower_dark_table_ratio": round(lower_dark_table_ratio, 3),
        "serve_cam_score": round(serve_cam_score, 3),
        "is_wipe_graphic": is_wipe_graphic,
    }


def compute_optical_flow_kinematics(prev_gray: np.ndarray, curr_gray: np.ndarray) -> Dict[str, float]:
    """Compute Farneback optical flow statistics for camera pan and slow-motion detection."""
    g0 = cv2.resize(prev_gray, (160, 90), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(curr_gray, (160, 90), interpolation=cv2.INTER_AREA)

    mad = float(np.mean(np.abs(g1.astype(np.float32) - g0.astype(np.float32))))

    flow = cv2.calcOpticalFlowFarneback(
        g0, g1, None, pyr_scale=0.5, levels=2, winsize=9, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
    )
    fx, fy = flow[:, :, 0], flow[:, :, 1]

    # Global camera pan/zoom magnitude (median across frame is immune to foreground player motion!)
    global_pan = float(np.hypot(np.median(fx), np.median(fy)))
    # Local foreground motion (players/ball after subtracting global camera pan)
    local_mag = np.sqrt((fx - np.median(fx)) ** 2 + (fy - np.median(fy)) ** 2)
    flow_mean = float(np.mean(local_mag))
    flow_p95 = float(np.percentile(local_mag, 95))
    flow_max = float(np.percentile(local_mag, 99.5))

    # True slow-mo frame duplication: entire frame is near-frozen (avoid flagging active tripod live shots!)
    is_near_dup = 1.0 if (mad < 0.14 or (mad < 0.55 and flow_max < 0.55)) else 0.0

    return {
        "mad": round(mad, 3),
        "is_near_dup": is_near_dup,
        "global_pan": round(global_pan, 3),
        "flow_mean": round(flow_mean, 3),
        "flow_p95": round(flow_p95, 3),
        "flow_max": round(flow_max, 3),
    }


def analyze_camera_angles_and_shots(
    frame_sigs: List[Dict[str, Any]],
    hud_scores: List[float],
    timestamps: List[float],
    flow_stats: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Learn the video's Main Broadcast Camera prototype and label every frame's shot & angle."""
    n = len(frame_sigs)
    if n == 0:
        return {"frame_labels": [], "shots": [], "main_cam_coverage": 0.0}

    embeddings = np.stack([s["embedding"] for s in frame_sigs], axis=0)
    geoms = np.array([s["main_court_geom"] for s in frame_sigs], dtype=np.float32)
    floors = np.array([s["court_floor_ratio"] for s in frame_sigs], dtype=np.float32)
    huds = np.array(hud_scores, dtype=np.float32)

    # 1. Learn Main Broadcast Camera Prototype from frames with strong court geometry + scoreboard HUD
    anchor_score = 0.55 * geoms + 0.30 * huds + 0.15 * floors
    top_k = max(2, int(round(n * 0.35)))
    anchor_indices = np.argsort(anchor_score)[-top_k:]
    # Filter to reasonably good court frames if available
    strong_anchors = [i for i in anchor_indices if geoms[i] >= 0.45 and floors[i] >= 0.35]
    if len(strong_anchors) < 2:
        strong_anchors = anchor_indices.tolist()

    main_proto = np.median(embeddings[strong_anchors], axis=0)
    proto_norm = float(np.linalg.norm(main_proto)) + 1e-6

    frame_labels: List[Dict[str, Any]] = []
    cut_flags: List[bool] = [False] * n

    for i in range(n):
        sig = frame_sigs[i]
        emb = sig["embedding"]
        # Combine cosine similarity and L1 proximity to Main Broadcast Camera prototype
        cos_sim = float(np.dot(emb, main_proto) / ((float(np.linalg.norm(emb)) + 1e-6) * proto_norm))
        l1_dist = float(np.mean(np.abs(emb - main_proto)))
        l1_sim = float(np.clip(1.0 - l1_dist / 0.28, 0.0, 1.0))
        main_cam_sim = float(np.clip(0.45 * max(0.0, cos_sim) + 0.55 * l1_sim, 0.0, 1.0))

        # Histogram diff from previous frame for shot-cut boundary detection
        hist_diff = 0.0
        if i > 0:
            hist_diff = float(np.sum(np.abs(sig["hist"] - frame_sigs[i - 1]["hist"]))) / 2.0
            emb_jump = float(np.mean(np.abs(emb - frame_sigs[i - 1]["embedding"])))
            if hist_diff > 0.32 or emb_jump > 0.14:
                cut_flags[i] = True

        # Classify per-frame camera angle (calibrated against WTT broadcast geometry & optical flow)
        fl_flow = flow_stats[i] if (flow_stats and i < len(flow_stats)) else None
        is_active_pan = bool(
            fl_flow is not None
            and not cut_flags[i]
            and fl_flow.get("global_pan", 0.0) >= 2.2
            and fl_flow.get("is_near_dup", 0.0) < 0.5
        )
        if sig["is_wipe_graphic"]:
            angle = "transition_wipe"
            angle_zh = "WTT 轉場動畫"
        elif (
            (main_cam_sim >= 0.85 and sig["main_court_geom"] >= 0.50)
            or (main_cam_sim >= 0.90 and sig["court_floor_ratio"] >= 0.70)
            or (
                main_cam_sim >= 0.84
                and float(huds[i]) >= 0.50
                and not is_active_pan
                and sig["main_court_geom"] >= 0.34
                and sig.get("serve_cam_score", 0.0) < 0.48
            )
        ):
            angle = "main_broadcast"
            angle_zh = "固定球桌主視角"
        elif is_active_pan:
            angle = "camera_pan"
            angle_zh = "動態運鏡／跟拍"
        elif (
            sig.get("serve_cam_score", 0.0) >= 0.48
            and sig.get("lower_dark_table_ratio", 0.0) >= 0.25
            and sig.get("lower_horiz_ratio", 0.0) >= 0.30
            and sig["court_floor_ratio"] < 0.52
        ):
            angle = "serve_eye_level"
            angle_zh = "選手發球平視視角"
        elif (
            sig["court_floor_ratio"] >= 0.45
            or main_cam_sim >= 0.58
            or (sig["diag_ratio"] >= 0.22 and sig["court_floor_ratio"] >= 0.30)
        ):
            angle = "oblique_side"
            angle_zh = "斜面側拍視角"
        else:
            angle = "closeup_break"
            angle_zh = "選手特寫／場邊反應"

        frame_labels.append(
            {
                "t": round(float(timestamps[i]), 2),
                "angle": angle,
                "angle_zh": angle_zh,
                "main_cam_sim": round(main_cam_sim, 3),
                "main_court_geom": sig["main_court_geom"],
                "court_floor_ratio": sig["court_floor_ratio"],
                "diag_ratio": sig["diag_ratio"],
                "horiz_ratio": sig["horiz_ratio"],
                "serve_cam_score": sig.get("serve_cam_score", 0.0),
                "hud_score": round(float(huds[i]), 3),
                "hud_present": bool(huds[i] >= 0.46),
                "is_cut": bool(cut_flags[i]),
                "is_wipe": bool(sig["is_wipe_graphic"]),
                "flow": fl_flow,
            }
        )

    # 1A. Fixed-camera / gym / club fallback: if WTT broadcast geometry found <15% main_broadcast frames,
    # promote the dominant stationary camera cluster (matching main_proto) to main_broadcast so Pass 2A/2B always run!
    raw_main_cov = float(np.mean([1.0 if f["angle"] == "main_broadcast" else 0.0 for f in frame_labels]))
    if raw_main_cov < 0.15 and n > 0:
        for fl in frame_labels:
            if (
                fl["angle"] not in ("transition_wipe", "camera_pan")
                and fl["main_cam_sim"] >= 0.78
            ):
                fl["angle"] = "main_broadcast"
                fl["angle_zh"] = "固定球桌主視角"

    # 1B. Absorb leading cut-transition frame into adjacent camera_pan shot when next 2 frames are active pan
    for i in range(n - 2):
        if (
            frame_labels[i]["angle"] not in ("main_broadcast", "transition_wipe", "camera_pan")
            and frame_labels[i + 1]["angle"] == "camera_pan"
            and frame_labels[i + 2]["angle"] == "camera_pan"
            and frame_labels[i]["is_cut"]
        ):
            frame_labels[i]["angle"] = "camera_pan"
            frame_labels[i]["angle_zh"] = "動態運鏡／跟拍"

    # 2. Group consecutive frames of the same angle into continuous Shot Segments
    shots: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    dt_est = float(np.median(np.diff(timestamps))) if n > 1 else 1.0

    for i, fl in enumerate(frame_labels):
        if cur is None:
            cur = {"start_idx": i, "end_idx": i, "angle": fl["angle"], "angle_zh": fl["angle_zh"], "frames": [fl]}
        else:
            same_angle = fl["angle"] == cur["angle"]
            if same_angle and not (fl["is_cut"] and fl["angle"] not in ("main_broadcast", "camera_pan")):
                cur["end_idx"] = i
                cur["frames"].append(fl)
            else:
                shots.append(cur)
                cur = {"start_idx": i, "end_idx": i, "angle": fl["angle"], "angle_zh": fl["angle_zh"], "frames": [fl]}
    if cur is not None:
        shots.append(cur)

    # Finalize shot metrics
    enriched_shots: List[Dict[str, Any]] = []
    for s_idx, sh in enumerate(shots):
        frs = sh["frames"]
        t_start = frs[0]["t"]
        t_end = round(frs[-1]["t"] + dt_est, 2)
        hud_rate = float(np.mean([1.0 if f["hud_present"] else 0.0 for f in frs]))
        mean_hud = float(np.mean([f["hud_score"] for f in frs]))
        mean_main_sim = float(np.mean([f["main_cam_sim"] for f in frs]))
        mean_diag = float(np.mean([f["diag_ratio"] for f in frs]))
        mean_horiz = float(np.mean([f["horiz_ratio"] for f in frs]))
        mean_serve = float(np.mean([f.get("serve_cam_score", 0.0) for f in frs]))

        # Check if adjacent to a WTT wipe graphic
        near_wipe = False
        if s_idx > 0 and shots[s_idx - 1]["angle"] == "transition_wipe":
            near_wipe = True
        if s_idx + 1 < len(shots) and shots[s_idx + 1]["angle"] == "transition_wipe":
            near_wipe = True

        # Optical flow slow-motion signature (exclude cut-boundary frames so scene cuts never corrupt pan!)
        slowmo_score = 0.0
        mean_pan = 0.0
        dup_ratio = 0.0
        mean_flow_p95 = 0.0
        flow_list = [f["flow"] for f in frs if f.get("flow") is not None and not f.get("is_cut")]
        if not flow_list:
            flow_list = [f["flow"] for f in frs if f.get("flow") is not None]
        if flow_list:
            mean_pan = float(np.median([x["global_pan"] for x in flow_list]))
            dup_ratio = float(np.mean([x["is_near_dup"] for x in flow_list]))
            p95s = [x["flow_p95"] for x in flow_list]
            mean_flow_p95 = float(np.mean(p95s))
            flow_jerk = float(np.mean(np.abs(np.diff(p95s)))) if len(p95s) > 1 else 0.0
            # Slow-mo replays show either frame duplication, smooth camera pan, or low jerk with steady motion
            pan_cue = float(np.clip((mean_pan - 0.35) / 1.2, 0.0, 1.0))
            dup_cue = float(np.clip((dup_ratio - 0.12) / 0.38, 0.0, 1.0))
            smooth_cue = 1.0 if (0.5 <= mean_flow_p95 <= 3.6 and flow_jerk < 0.75) else 0.0
            slowmo_score = round(float(np.clip(0.45 * pan_cue + 0.35 * dup_cue + 0.20 * smooth_cue, 0.0, 1.0)), 3)

        shot_angle = sh["angle"]
        shot_angle_zh = sh["angle_zh"]
        # Promote sustained high-pan non-slowmo non-wipe shots to camera_pan cleanly
        if (
            shot_angle not in ("main_broadcast", "transition_wipe", "camera_pan")
            and mean_pan >= 2.2
            and dup_ratio < 0.25
            and not near_wipe
        ):
            shot_angle = "camera_pan"
            shot_angle_zh = "動態運鏡／跟拍"

        enriched_shots.append(
            {
                "shot_id": s_idx + 1,
                "start": t_start,
                "end": t_end,
                "duration": round(max(0.2, t_end - t_start), 2),
                "angle": shot_angle,
                "angle_zh": shot_angle_zh,
                "frame_count": len(frs),
                "hud_rate": round(hud_rate, 3),
                "mean_hud_score": round(mean_hud, 3),
                "main_cam_sim": round(mean_main_sim, 3),
                "diag_vs_horiz": round(mean_diag - mean_horiz, 3),
                "serve_cam_score": round(mean_serve, 3),
                "near_wipe": near_wipe,
                "slowmo_score": slowmo_score,
                "mean_pan": round(mean_pan, 3),
                "dup_ratio": round(dup_ratio, 3),
                "mean_flow_p95": round(mean_flow_p95, 3),
            }
        )

    main_cov = float(np.mean([1.0 if f["angle"] == "main_broadcast" else 0.0 for f in frame_labels]))
    return {
        "frame_labels": frame_labels,
        "shots": enriched_shots,
        "main_cam_coverage": round(main_cov, 3),
    }


def classify_segment_live_vs_replay(
    seg_start: float,
    seg_end: float,
    frame_labels: List[Dict[str, Any]],
    score_events: List[Dict[str, Any]],
    explicit_replay_frames: Optional[List[float]] = None,
    has_wipe_neighbor: bool = False,
) -> Dict[str, Any]:
    """Fuse all 6 AI signals to classify a candidate action segment as LIVE RALLY vs REPLAY vs OTHER ANGLE.

    Returns explainable probabilities, verdict, matched score event, and Chinese reason badges.
    """
    upper_pad = -0.05 if (seg_end - seg_start) > 0.5 else 0.15
    frs = [f for f in frame_labels if f["t"] >= seg_start - 0.05 and f["t"] <= seg_end + upper_pad]
    if not frs:
        frs = [f for f in frame_labels if f["t"] >= seg_start - 0.2 and f["t"] <= seg_end + 0.2]
    if not frs:
        return {
            "classification": "live_rally",
            "is_replay": False,
            "replay_probability": 0.15,
            "live_probability": 0.85,
            "confidence": 0.70,
            "camera_angle": "固定球桌主視角",
            "reasons": ["預設主機位判定"],
            "matched_score_event": None,
        }

    hud_rate = float(np.mean([1.0 if f["hud_present"] else 0.0 for f in frs]))
    main_cam_rate = float(np.mean([1.0 if f["angle"] == "main_broadcast" else 0.0 for f in frs]))
    diag_cam_rate = float(
        np.mean([1.0 if f["angle"] in ("oblique_side", "diagonal_replay_angle") else 0.0 for f in frs])
    )
    serve_cam_rate = float(np.mean([1.0 if f["angle"] == "serve_eye_level" else 0.0 for f in frs]))
    pan_cam_rate = float(np.mean([1.0 if f["angle"] == "camera_pan" else 0.0 for f in frs]))
    closeup_rate = float(np.mean([1.0 if f["angle"] == "closeup_break" else 0.0 for f in frs]))
    wipe_rate = float(np.mean([1.0 if f["is_wipe"] else 0.0 for f in frs]))

    # Dominant camera angle label
    angle_scores = [
        (main_cam_rate, "固定球桌主視角"),
        (serve_cam_rate, "選手發球平視視角"),
        (diag_cam_rate, "斜面側拍視角"),
        (pan_cam_rate, "動態運鏡／跟拍"),
        (closeup_rate, "選手特寫／場邊反應"),
        (wipe_rate, "WTT 轉場畫面"),
    ]
    cam_zh = max(angle_scores, key=lambda x: x[0])[1]

    # Optical flow kinematics across frames in segment (excluding shot-cut boundary frame!)
    flow_list = [f["flow"] for f in frs if f.get("flow") is not None and not f.get("is_cut")]
    if not flow_list:
        flow_list = [f["flow"] for f in frs if f.get("flow") is not None]
    slowmo_signal = 0.0
    if flow_list:
        mean_pan = float(np.median([x["global_pan"] for x in flow_list]))
        dup_ratio = float(np.mean([x["is_near_dup"] for x in flow_list]))
        p95s = [x["flow_p95"] for x in flow_list]
        flow_jerk = float(np.mean(np.abs(np.diff(p95s)))) if len(p95s) > 1 else 0.5
        pan_cue = float(np.clip((mean_pan - 0.38) / 1.1, 0.0, 1.0)) if dup_ratio >= 0.08 or diag_cam_rate >= 0.4 else 0.0
        dup_cue = float(np.clip((dup_ratio - 0.14) / 0.36, 0.0, 1.0))
        smooth_cue = 1.0 if (0.4 <= float(np.mean(p95s)) <= 3.5 and flow_jerk < 0.72) else 0.0
        slowmo_signal = float(np.clip(0.45 * pan_cue + 0.35 * dup_cue + 0.20 * smooth_cue, 0.0, 1.0))

    # Explicit OCR "REPLAY / SLOW MO" tag check
    has_explicit_replay_ocr = False
    if explicit_replay_frames:
        has_explicit_replay_ocr = any(seg_start - 0.5 <= t <= seg_end + 0.5 for t in explicit_replay_frames)

    # Score-Delta Causal Anchor check
    matched_event = None
    for ev in score_events:
        if seg_start + 0.3 <= ev["t"] <= seg_end + 4.5:
            matched_event = ev
            break

    post_point_after_event = False
    if matched_event is None and score_events:
        for ev in score_events:
            if 0.3 <= (seg_start - ev["t"]) <= 12.0:
                post_point_after_event = True
                break

    # Fuse signals into replay probability (0 = definite live, 1 = definite replay)
    replay_score = 0.14
    reasons: List[str] = []

    if has_explicit_replay_ocr:
        replay_score = 0.98
        reasons.append("OCR 偵測到 REPLAY / 慢動作字樣")

    # Signal 1: Camera angle vs Main Broadcast prototype
    if diag_cam_rate >= 0.50:
        # Oblique/diagonal angle is a strong replay clue WHEN paired with wipe/HUD-off/slow-mo/REPLAY OCR,
        # while a normal-speed live oblique shot with HUD ON stays classified as oblique_side!
        replay_score += 0.34
        reasons.append("斜面／斜角視角")
    elif main_cam_rate >= 0.60:
        replay_score -= 0.18
        reasons.append(f"固定球桌主機位 ({int(main_cam_rate * 100)}%)")
    elif serve_cam_rate >= 0.50:
        replay_score -= 0.12
        reasons.append("選手發球平視視角")
    elif pan_cam_rate >= 0.50:
        reasons.append("動態運鏡／跟拍鏡頭")

    # Signal 2: Scoreboard HUD presence
    if hud_rate < 0.30:
        replay_score += 0.32
        reasons.append("計分板隱藏 (重播特徵)")
    elif hud_rate >= 0.70:
        if diag_cam_rate >= 0.50 and matched_event is None and (has_wipe_neighbor or has_explicit_replay_ocr or slowmo_signal >= 0.42):
            reasons.append("計分板凍結於斜角重播")
        else:
            replay_score -= 0.16
            reasons.append("計分板穩定鎖定顯示")

    # Signal 3: WTT transition wipe boundary
    if has_wipe_neighbor:
        replay_score += 0.24
        reasons.append("WTT 轉場特效過場包夾")

    # Signal 4: Optical flow slow-motion kinematics
    if slowmo_signal >= 0.42:
        replay_score += 0.30 * slowmo_signal
        reasons.append(f"慢動作光流運動特徵 ({int(slowmo_signal * 100)}%)")
    elif flow_list and slowmo_signal < 0.22:
        replay_score -= 0.08
        reasons.append("1.0x 即時擊球光流節奏")

    # Signal 5: Score-Delta Causal Verification
    if matched_event is not None:
        replay_score -= 0.44
        p0 = matched_event["prev_points"]
        p1 = matched_event["new_points"]
        reasons.append(f"比數變動因果驗證 ({p0[0]}-{p0[1]} → {p1[0]}-{p1[1]})")
    elif post_point_after_event and (hud_rate < 0.45 or has_wipe_neighbor or slowmo_signal >= 0.40):
        replay_score += 0.22
        reasons.append("緊接得分後之非計分回放片段")

    replay_prob = round(float(np.clip(replay_score, 0.02, 0.99)), 3)
    live_prob = round(1.0 - replay_prob, 3)

    # Final classification
    if closeup_rate >= 0.60 and matched_event is None and not has_explicit_replay_ocr:
        classification = "closeup_break"
        is_replay = False
        confidence = round(max(0.68, closeup_rate), 3)
        if "選手特寫／場邊反應" not in reasons:
            reasons.insert(0, "選手特寫／場邊反應")
    elif replay_prob >= 0.52:
        classification = "replay"
        is_replay = True
        confidence = replay_prob
    elif serve_cam_rate >= 0.55 and matched_event is None:
        classification = "serve_eye_level"
        is_replay = False
        confidence = round(max(0.70, serve_cam_rate), 3)
    elif pan_cam_rate >= 0.55 and matched_event is None:
        classification = "camera_pan"
        is_replay = False
        confidence = round(max(0.70, pan_cam_rate), 3)
    elif diag_cam_rate >= 0.55 and matched_event is None:
        classification = "oblique_side"
        is_replay = False
        confidence = round(max(0.70, diag_cam_rate), 3)
    else:
        classification = "live_rally"
        is_replay = False
        confidence = live_prob

    return {
        "classification": classification,
        "is_replay": is_replay,
        "replay_probability": replay_prob,
        "live_probability": live_prob,
        "confidence": round(float(confidence), 3),
        "camera_angle": cam_zh,
        "hud_rate": round(hud_rate, 3),
        "main_cam_rate": round(main_cam_rate, 3),
        "slowmo_signal": round(slowmo_signal, 3),
        "reasons": reasons[:4],
        "matched_score_event": matched_event,
    }


def assign_shot_cut_categories(
    shots: List[Dict[str, Any]],
    replays: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Assign each broadcast shot to one of the 6 canonical categorized cut buckets."""
    cat_labels = {
        "fixed_table": "固定球桌主視角",
        "serve_eye_level": "選手發球平視視角",
        "oblique_side": "斜面側拍視角",
        "replay_slowmo": "REPLAY 慢動作重播",
        "camera_pan": "動態運鏡／跟拍鏡頭",
        "closeup_reaction": "選手特寫／場邊反應",
        "transition_wipe": "WTT 轉場過場（濾除）",
    }

    for sh in shots or []:
        s_t = float(sh.get("start", 0.0))
        e_t = float(sh.get("end", s_t))
        dur = max(0.1, e_t - s_t)
        ang = sh.get("angle") or "closeup_break"

        # Check overlap with AI-verified replays
        is_rep = False
        for rp in replays or []:
            rs = float(rp.get("start", 0.0))
            re = float(rp.get("end", rs))
            ov = max(0.0, min(e_t, re) - max(s_t, rs))
            if ov / dur >= 0.35 or ov >= 0.8:
                is_rep = True
                break

        if ang == "transition_wipe":
            cat = "transition_wipe"
        elif is_rep:
            cat = "replay_slowmo"
        elif ang == "main_broadcast":
            cat = "fixed_table"
        elif ang == "serve_eye_level":
            cat = "serve_eye_level"
        elif ang == "camera_pan":
            cat = "camera_pan"
        elif ang in ("oblique_side", "diagonal_replay_angle"):
            cat = "oblique_side"
        else:
            cat = "closeup_reaction"

        sh["cutCategory"] = cat
        sh["cutCategoryLabel"] = cat_labels[cat]
        sh["isReplay"] = is_rep
    return shots
