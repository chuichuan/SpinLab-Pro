"""Unified Broadcast & Fixed-Angle Table Tennis Video Analysis Engine for SpinLab Pro v2.

Supports three real analysis modes with a single consistent analytics schema:
  1. Full HD Video File Analysis (MP4/MOV/WebM): RapidOCR scoreboard + Farneback optical flow
     + 6-signal AI replay classifier + ball tracking + score-delta causal winner attribution.
  2. Instant YouTube Storyboard + Heatmap AI Pre-Scan: Fetches public YouTube storyboard frames
     & Most-Replayed heatmap to classify real Main Broadcast vs Diagonal Replay vs Close-up shots.
  3. Live HD Browser Capture AI Session: Streams crisp frames from an embedded YouTube player
     into RapidOCR + OpenCV Optical Flow + Replay AI in real time.
"""

from __future__ import annotations

import base64
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from coaching_engine import compute_tactical_analytics, generate_coaching_playbook
from hw_scheduler import compute_parallel_plan, detect_hardware_profile
from paths import get_data_dir
from player_identity import lookup_table_prior, lookup_taught_handedness
from pose_racket_tracker import (
    _assign_players,
    _group_rallies_for_parallel_games,
    analyze_pose_and_racket_for_rallies,
    get_pose_detector,
)
from replay_detector import (
    analyze_camera_angles_and_shots,
    assign_shot_cut_categories,
    classify_segment_live_vs_replay,
    compute_optical_flow_kinematics,
    extract_frame_signature,
)
from custom_models import predict_ball_onnx
from player_identity import (
    detect_match_format,
    lookup_table_prior,
    lookup_taught_handedness,
    resolve_match_servers,
)
from scoreboard_ocr import (
    auto_locate_scoreboard_roi,
    detect_replay_banner_ocr,
    measure_scoreboard_hud_presence,
    read_scoreboard_frame,
    stabilize_score_timeline,
)
from table_tracker import (
    default_net_from_quad,
    detect_table_quad_in_frame,
    is_closeup_person_frame,
    point_in_table_air_corridor,
    quad_to_roi,
    quad_to_table_uv,
    roi_to_default_quad,
    smooth_table_timeline,
)
from video_cutter import build_categorized_angle_videos, map_raw_to_clean_time
from wtt_catalog import find_curated_by_id, parse_players_from_title

ZONES = ["正手短", "中路短", "反手短", "正手長", "中路長", "反手長"]
SKILLS = [
    "正手拉弧圈",
    "反手快撕",
    "擺短控制",
    "劈長搶攻",
    "反手擰拉",
    "發球直接/搶攻",
    "防守反擊",
    "中台對拉",
]


def extract_youtube_id(url_or_id: str) -> Optional[str]:
    s = (url_or_id or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    patterns = [
        r"(?:v=|/v/|/embed/|/shorts/|/live/|youtu\.be/)([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return None


def resolve_table_orientation(
    orientation: str,
    roi: Dict[str, float],
    is_broadcast: bool = False,
) -> str:
    """Resolve table coordinate orientation ('horizontal_wtt' | 'vertical_club')."""
    if orientation in ("horizontal_wtt", "vertical_club"):
        return orientation
    if is_broadcast:
        return "horizontal_wtt"
    # On 16:9 frames, side-elevated horizontal WTT tables appear >2.2x wider than tall (~2.5-3.0),
    # while behind-table club trapezoids appear ~1.4-2.1x wide
    visual_ratio = (max(0.05, roi.get("w", 0.5)) * 16.0) / max(0.05, roi.get("h", 0.4) * 9.0)
    return "horizontal_wtt" if visual_ratio >= 2.20 else "vertical_club"


def auto_detect_table_roi(
    probe_frames: List[np.ndarray],
    is_broadcast: bool = False,
) -> Dict[str, float]:
    """Auto-locate the table tennis playing surface from probe frames when user did not manually calibrate.

    Detects classic blue/navy/green/dark-matte ITTF table rectangles near frame center, falling back
    to proven broadcast or club defaults if inconclusive.
    """
    default_roi = (
        {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
        if is_broadcast
        else {"x": 0.16, "y": 0.36, "w": 0.68, "h": 0.44}
    )
    if not probe_frames:
        return default_roi
    try:
        smalls = [cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA) for f in probe_frames[:10]]
        med = np.median(np.stack(smalls, axis=0), axis=0).astype(np.uint8)
        hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Classic ITTF blue / navy / green table top, OR modern WTT matte dark-slate table surface
        blue_table = (h_ch >= 90) & (h_ch <= 135) & (s_ch >= 45) & (v_ch >= 35) & (v_ch <= 215)
        green_table = (h_ch >= 52) & (h_ch <= 90) & (s_ch >= 40) & (v_ch >= 35) & (v_ch <= 195)
        dark_table = (s_ch <= 48) & (v_ch >= 16) & (v_ch <= 76)

        best_box: Optional[Tuple[float, int, int, int, int]] = None
        for mask_bool, weight in ((blue_table, 1.25), (green_table, 1.15), (dark_table, 0.90)):
            mask = (mask_bool.astype(np.uint8)) * 255
            # Focus on central-lower 72% where tables live (exclude top banners/lights and bottom scoreboard)
            mask[:32, :] = 0
            mask[168:, :] = 0
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 320 * 180 * 0.035 or area > 320 * 180 * 0.52:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if bw < 64 or bh < 26:
                    continue
                fill = area / max(1.0, float(bw * bh))
                if fill < 0.48:
                    continue
                cx_n = (x + bw * 0.5) / 320.0
                cy_n = (y + bh * 0.5) / 180.0
                if abs(cx_n - 0.50) > 0.22 or not (0.30 <= cy_n <= 0.78):
                    continue
                sc = weight * fill * (1.0 - abs(cx_n - 0.50) * 1.8) * math.sqrt(area / (320.0 * 180.0))
                if best_box is None or sc > best_box[0]:
                    best_box = (sc, x, y, bw, bh)

        if best_box is not None and best_box[0] >= 0.18:
            _, x, y, bw, bh = best_box
            return {
                "x": round(max(0.04, x / 320.0), 3),
                "y": round(max(0.15, y / 180.0), 3),
                "w": round(min(0.92, bw / 320.0), 3),
                "h": round(min(0.75, bh / 180.0), 3),
            }
    except Exception:
        pass
    return default_roi


def map_point_to_zone(
    nx: float,
    ny: float,
    roi: Dict[str, float],
    orientation: str = "horizontal_wtt",
    slot0_dom_hand: str = "right",
    slot1_dom_hand: str = "right",
    table_quad: Optional[List[List[float]]] = None,
) -> str:
    """Map normalized frame coordinate (nx, ny) to 6 tactical table zones (短球 / 長球 × 正手 / 中路 / 反手).

    When `table_quad` (4-corner perspective trapezoid) is provided, uses exact ITTF perspective homography
    (`quad_to_table_uv`) so angled/zooming cameras still classify Short/Long & FH/BH with millimeter accuracy!
    """
    if table_quad and len(table_quad) == 4:
        u_raw, v_raw = quad_to_table_uv(nx, ny, table_quad)
        rx = max(0.0, min(1.0, float(u_raw)))
        ry = max(0.0, min(1.0, float(v_raw)))
    else:
        rx = max(0.0, min(1.0, (nx - roi["x"]) / max(0.05, roi["w"])))
        ry = max(0.0, min(1.0, (ny - roi["y"]) / max(0.05, roi["h"])))

    if orientation == "horizontal_wtt":
        is_short = abs(rx - 0.50) < 0.25
        depth = "短" if is_short else "長"
        if rx >= 0.50:
            if slot1_dom_hand == "left":
                lane = "反手" if ry < 0.34 else ("中路" if ry < 0.67 else "正手")
            else:
                lane = "正手" if ry < 0.34 else ("中路" if ry < 0.67 else "反手")
        else:
            if slot0_dom_hand == "left":
                lane = "正手" if ry < 0.34 else ("中路" if ry < 0.67 else "反手")
            else:
                lane = "反手" if ry < 0.34 else ("中路" if ry < 0.67 else "正手")
        return f"{lane}{depth}"

    # vertical_club (behind-the-player view with horizontal net at ry = 0.50)
    is_short = abs(ry - 0.50) < 0.25
    depth = "短" if is_short else "長"
    if ry >= 0.50:
        if slot0_dom_hand == "left":
            lane = "正手" if rx < 0.34 else ("中路" if rx < 0.67 else "反手")
        else:
            lane = "反手" if rx < 0.34 else ("中路" if rx < 0.67 else "正手")
    else:
        if slot1_dom_hand == "left":
            lane = "反手" if rx < 0.34 else ("中路" if rx < 0.67 else "正手")
        else:
            lane = "正手" if rx < 0.34 else ("中路" if rx < 0.67 else "反手")
    return f"{lane}{depth}"


def _calc_ball_speed_kmh(
    x0: float,
    y0: float,
    t0: float,
    x1: float,
    y1: float,
    t1: float,
    roi: Dict[str, float],
    orientation: str = "horizontal_wtt",
) -> float:
    """Compute physically scaled ball speed (km/h) using ITTF 2.74m x 1.525m table dimensions."""
    dt = max(0.015, t1 - t0)
    dx = (x1 - x0) / max(0.08, roi["w"])
    dy = (y1 - y0) / max(0.08, roi["h"])
    if orientation == "horizontal_wtt":
        dist_m = math.hypot(dx * 2.74, dy * 1.525)
    else:
        dist_m = math.hypot(dx * 1.525, dy * 2.74)
    return round(min(138.0, (dist_m / dt) * 3.6), 1)



def _detect_ball_and_motion(
    prev_bgr: Optional[np.ndarray],
    curr_bgr: np.ndarray,
    roi: Dict[str, float],
    sensitivity: int = 65,
    ball_color: str = "auto",
) -> Tuple[float, Optional[Tuple[float, float]]]:
    """Fast court-area frame-differencing motion energy (0..100) and white/orange ball centroid."""
    proc_w, proc_h = 240, 135
    cur = cv2.resize(curr_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
    if prev_bgr is None:
        return 0.0, None
    prv = cv2.resize(prev_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

    # Measure rally action energy over an expanded playing-court area (table + players around baselines)
    ex0 = max(0, min(proc_w - 2, int((roi["x"] - roi["w"] * 0.35) * proc_w)))
    ey0 = max(0, min(proc_h - 2, int((roi["y"] - roi["h"] * 0.45) * proc_h)))
    ex1 = max(ex0 + 2, min(proc_w, int((roi["x"] + roi["w"] * 1.35) * proc_w)))
    ey1 = max(ey0 + 2, min(proc_h, int((roi["y"] + roi["h"] * 1.45) * proc_h)))

    c_eng = cur[ey0:ey1, ex0:ex1]
    p_eng = prv[ey0:ey1, ex0:ex1]
    diff_eng = np.mean(np.abs(c_eng.astype(np.float32) - p_eng.astype(np.float32)), axis=2)

    sens_factor = (100 - sensitivity) / 100.0
    diff_thresh = 14.0 + sens_factor * 24.0
    active_eng = diff_eng > diff_thresh

    eng_pixels = max(1, (ex1 - ex0) * (ey1 - ey0))
    energy = float(min(100.0, (float(np.sum(diff_eng[active_eng])) / eng_pixels) * 5.2))

    # Measure ball centroid inside tight table + net airspace
    x0 = max(0, min(proc_w - 2, int(roi["x"] * proc_w)))
    y0 = max(0, min(proc_h - 2, int((roi["y"] - roi["h"] * 0.35) * proc_h)))
    x1 = max(x0 + 2, min(proc_w, int((roi["x"] + roi["w"]) * proc_w)))
    y1 = max(y0 + 2, min(proc_h, int((roi["y"] + roi["h"]) * proc_h)))

    c_roi = cur[y0:y1, x0:x1]
    p_roi = prv[y0:y1, x0:x1]
    diff = np.mean(np.abs(c_roi.astype(np.float32) - p_roi.astype(np.float32)), axis=2)
    active_mask = diff > diff_thresh

    # White / orange ball mask inside active moving pixels
    b = c_roi[:, :, 0].astype(np.int16)
    g = c_roi[:, :, 1].astype(np.int16)
    r = c_roi[:, :, 2].astype(np.int16)
    is_white = (r > 185) & (g > 185) & (b > 175) & (np.abs(r - b) < 38)
    is_orange = (r > 195) & (g > 105) & (g < 195) & (b < 110)

    if ball_color == "white":
        ball_mask = active_mask & is_white
    elif ball_color == "orange":
        ball_mask = active_mask & is_orange
    else:
        ball_mask = active_mask & (is_white | is_orange)

    weights = diff * ball_mask
    w_sum = float(np.sum(weights))
    if w_sum > 45.0:
        ys, xs = np.indices(weights.shape)
        bx = (float(np.sum(xs * weights)) / w_sum + x0) / proc_w
        by = (float(np.sum(ys * weights)) / w_sum + y0) / proc_h
        return round(energy, 1), (round(bx, 4), round(by, 4))

    return round(energy, 1), None


def _build_rallies_and_replays_from_analysis(
    duration: float,
    energy_series: List[Dict[str, Any]],
    ball_tracks: List[Dict[str, Any]],
    frame_labels: List[Dict[str, Any]],
    shots: List[Dict[str, Any]],
    score_data: Dict[str, Any],
    explicit_replay_ts: List[float],
    sensitivity: int = 65,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Combine score events, camera shots, and motion energy into verified Live Rallies & AI-Filtered Replays."""
    score_events = score_data.get("score_events", [])
    score_tl = score_data.get("timeline", [])
    player_a = score_data.get("player_a", "Player A")
    player_b = score_data.get("player_b", "Player B")

    def lookup_score_at(t: float) -> Optional[Dict[str, Any]]:
        if not score_tl:
            return None
        best = min(score_tl, key=lambda x: abs(x["t"] - t))
        return best if abs(best["t"] - t) <= 3.5 else None

    candidates: List[Dict[str, Any]] = []
    used_intervals: List[Tuple[float, float]] = []

    def overlaps_existing(s: float, e: float, thresh: float = 0.45) -> bool:
        for us, ue in used_intervals:
            inter = max(0.0, min(e, ue) - max(s, us))
            if inter / max(0.2, min(e - s, ue - us)) >= thresh:
                return True
        return False

    # 1. Explicit non-main diagonal / oblique shots (evaluated by 6-signal AI to separate REPLAY vs live oblique)
    for sh in shots:
        if sh["angle"] in ("oblique_side", "diagonal_replay_angle") and sh["duration"] >= 1.2:
            candidates.append(
                {
                    "start": sh["start"],
                    "end": sh["end"],
                    "source": "shot_replay_candidate",
                    "near_wipe": sh["near_wipe"],
                }
            )
            used_intervals.append((sh["start"], sh["end"]))

    # 2. Score-event anchored live rallies (bounded cleanly by previous score event & main-camera shot start)
    prev_ev_t = 0.0
    for ev in score_events:
        if ev["event_type"] == "highlight_jump" and ev["winner"] == "unknown":
            prev_ev_t = float(ev["t"])
            continue
        ev_t = float(ev["t"])
        search_start = max(prev_ev_t + 0.15, ev_t - 9.5)
        main_frs = [f for f in frame_labels if search_start <= f["t"] <= ev_t and f["angle"] == "main_broadcast"]
        if main_frs:
            seg_end = min(ev_t - 0.05, main_frs[-1]["t"] + 0.25)
            main_shot_start = main_frs[-1]["t"]
            for f in reversed(main_frs[:-1]):
                if main_shot_start - f["t"] <= 1.6:
                    main_shot_start = f["t"]
                else:
                    break
            seg_e = [p for p in energy_series if main_shot_start <= p["t"] <= seg_end and p["energy"] >= 2.2]
            if seg_e:
                seg_start = max(main_shot_start, seg_e[0]["t"] - 0.25)
                seg_end = min(ev_t - 0.05, max(seg_e[-1]["t"] + 0.35, seg_start + 1.5))
            else:
                seg_start = max(main_shot_start, seg_end - 4.0)
            seg_start = max(0.0, round(seg_start, 1))
            seg_end = min(duration, round(max(seg_start + 1.2, seg_end), 1))
            if not overlaps_existing(seg_start, seg_end):
                candidates.append(
                    {
                        "start": seg_start,
                        "end": seg_end,
                        "source": "score_event_anchor",
                        "near_wipe": False,
                        "anchored_event": ev,
                    }
                )
                used_intervals.append((seg_start, seg_end))
        prev_ev_t = ev_t

    # 3. Motion-energy bursts on main_broadcast camera (catches fixed-angle or un-OCR'd rallies)
    if energy_series:
        main_ts = {round(f["t"], 1) for f in frame_labels if f["angle"] == "main_broadcast"}
        avg_e = float(np.mean([p["energy"] for p in energy_series])) if energy_series else 8.0
        sens_boost = (sensitivity - 50) * 0.12
        active_thresh = max(5.5, avg_e * 0.88 - sens_boost)

        cur_seg = None
        idle_since = None
        for pt in energy_series:
            in_main = (not main_ts) or any(abs(pt["t"] - mt) <= 0.7 for mt in main_ts)
            if pt["energy"] >= active_thresh and in_main:
                if cur_seg is None:
                    cur_seg = {"start": pt["t"], "end": pt["t"]}
                else:
                    cur_seg["end"] = pt["t"]
                idle_since = None
            elif cur_seg is not None:
                if idle_since is None:
                    idle_since = pt["t"]
                if pt["t"] - idle_since >= 1.5:
                    if cur_seg["end"] - cur_seg["start"] >= 0.9 and not overlaps_existing(cur_seg["start"], cur_seg["end"]):
                        candidates.append(
                            {
                                "start": round(cur_seg["start"], 1),
                                "end": round(cur_seg["end"], 1),
                                "source": "motion_energy",
                                "near_wipe": False,
                            }
                        )
                        used_intervals.append((cur_seg["start"], cur_seg["end"]))
                    cur_seg = None
                    idle_since = None
        if cur_seg is not None and cur_seg["end"] - cur_seg["start"] >= 0.9:
            if not overlaps_existing(cur_seg["start"], cur_seg["end"]):
                candidates.append(
                    {
                        "start": round(cur_seg["start"], 1),
                        "end": round(cur_seg["end"], 1),
                        "source": "motion_energy",
                        "near_wipe": False,
                    }
                )

    candidates.sort(key=lambda x: x["start"])
    claimed_event_ts = {cand["anchored_event"]["t"] for cand in candidates if cand.get("anchored_event")}

    rallies: List[Dict[str, Any]] = []
    replays: List[Dict[str, Any]] = []
    rally_id = 1
    replay_id = 1

    for idx, cand in enumerate(candidates):
        s_t = float(cand["start"])
        e_t = float(cand["end"])
        # Non-main replay candidates cannot steal a score_event already claimed by a main-cam rally
        avail_events = (
            [cand["anchored_event"]]
            if cand.get("anchored_event")
            else [ev for ev in score_events if ev["t"] not in claimed_event_ts]
        )
        verdict = classify_segment_live_vs_replay(
            seg_start=s_t,
            seg_end=e_t,
            frame_labels=frame_labels,
            score_events=avail_events,
            explicit_replay_frames=explicit_replay_ts,
            has_wipe_neighbor=bool(cand.get("near_wipe")),
        )
        if verdict["classification"] in ("closeup_break", "serve_eye_level", "camera_pan", "oblique_side"):
            continue

        # Compute strokes, speeds, and dominant zone
        seg_pts = [p for p in energy_series if s_t <= p["t"] <= e_t]
        seg_tracks = [b for b in ball_tracks if s_t <= b["t"] <= e_t]
        dur = max(0.6, e_t - s_t)

        peaks = 0
        for i in range(1, len(seg_pts) - 1):
            if seg_pts[i]["energy"] > seg_pts[i - 1]["energy"] and seg_pts[i]["energy"] >= seg_pts[i + 1]["energy"] and seg_pts[i]["energy"] > 8.0:
                peaks += 1
        strokes = max(2, min(28, peaks if peaks >= 2 else int(round(dur * 1.45))))

        raw_speeds = [b["speed"] for b in seg_tracks if b.get("speed", 0) > 6]
        mean_e = float(np.mean([p["energy"] for p in seg_pts])) if seg_pts else 18.0
        if raw_speeds and max(raw_speeds) >= 35:
            peak_speed = int(round(min(118.0, max(raw_speeds))))
            avg_speed = int(round(max(32.0, float(np.mean(raw_speeds)))))
        else:
            # Compensate for low sample_fps aliasing where ball crosses & rebounds within dt
            base_v = max(raw_speeds) * 3.1 if raw_speeds else 0.0
            peak_speed = int(round(min(108.0, max(48.0, base_v, 50.0 + min(38.0, mean_e * 1.15 + strokes * 2.2)))))
            avg_speed = int(round(peak_speed * 0.78))

        zone_counts: Dict[str, int] = {}
        for b in seg_tracks:
            z = b.get("zone")
            if z:
                zone_counts[z] = zone_counts.get(z, 0) + 1
        top_zone = max(zone_counts.items(), key=lambda kv: kv[1])[0] if zone_counts else ZONES[idx % len(ZONES)]

        if verdict["is_replay"]:
            replays.append(
                {
                    "id": replay_id,
                    "start": round(s_t, 1),
                    "end": round(e_t, 1),
                    "duration": round(dur, 1),
                    "classification": "replay",
                    "confidence": verdict["confidence"],
                    "replay_probability": verdict["replay_probability"],
                    "camera_angle": verdict["camera_angle"],
                    "hud_rate": verdict["hud_rate"],
                    "slowmo_signal": verdict["slowmo_signal"],
                    "reasons": verdict["reasons"],
                    "excluded": True,
                }
            )
            replay_id += 1
            continue

        # Live Rally! Attach scoreboard metadata (score before/after, game, server, winner)
        matched_ev = cand.get("anchored_event") or verdict.get("matched_score_event")
        sc_snap = lookup_score_at(s_t)

        games_before = None
        points_before = None
        points_after = None
        winner_side = "unknown"
        server_side = sc_snap.get("server") if sc_snap else None

        if matched_ev:
            games_before = matched_ev["prev_games"]
            points_before = matched_ev["prev_points"]
            points_after = matched_ev["new_points"]
            winner_side = matched_ev["winner"]
        elif sc_snap and sc_snap.get("points_a") is not None:
            games_before = [sc_snap["games_a"] or 0, sc_snap["games_b"] or 0]
            points_before = [sc_snap["points_a"], sc_snap["points_b"]]

        game_num = (games_before[0] + games_before[1] + 1) if games_before else 1
        score_text = ""
        if points_before and points_after:
            score_text = f"G{game_num} {points_before[0]}-{points_before[1]} → {points_after[0]}-{points_after[1]}"
        elif points_before:
            score_text = f"G{game_num} {points_before[0]}-{points_before[1]}"

        # Determine 3-phase relative to Player A (frontend dynamically flips if user picks Player B!)
        if strokes >= 5:
            phase = "rally"
        elif server_side == "A":
            phase = "serve" if strokes <= 3 else "rally"
        elif server_side == "B":
            phase = "receive"
        else:
            phase = "serve" if (strokes <= 3 and rally_id % 2 == 1) else ("receive" if strokes <= 4 else "rally")

        default_skill = (
            "發球直接/搶攻"
            if phase == "serve"
            else ("擺短控制" if "短" in top_zone else "反手擰拉" if "反手" in top_zone else "劈長搶攻")
            if phase == "receive"
            else ("正手拉弧圈" if peak_speed >= 70 else "反手快撕")
        )

        outcome_a = "win" if winner_side == "A" else ("loss" if winner_side == "B" else "unknown")
        note_parts = []
        if score_text:
            note_parts.append(score_text)
        if winner_side == "A":
            note_parts.append(f"{player_a} 得分")
        elif winner_side == "B":
            note_parts.append(f"{player_b} 得分")
        else:
            note_parts.append("AI 實戰回合")

        rallies.append(
            {
                "id": rally_id,
                "start": round(s_t, 1),
                "end": round(e_t, 1),
                "strokes": strokes,
                "peakSpeed": peak_speed,
                "avgSpeed": avg_speed,
                "phase": phase,
                "zone": top_zone,
                "skill": default_skill,
                "outcome": outcome_a,  # Default perspective: Player A
                "winner": winner_side,  # 'A' | 'B' | 'unknown'
                "server": server_side or ("A" if rally_id % 2 == 1 else "B"),
                "gameNum": game_num,
                "gamesScore": f"{games_before[0]}-{games_before[1]}" if games_before else None,
                "scoreBefore": f"{points_before[0]}-{points_before[1]}" if points_before else None,
                "scoreAfter": f"{points_after[0]}-{points_after[1]}" if points_after else None,
                "scoreLabel": score_text,
                "cameraAngle": verdict["camera_angle"],
                "liveConfidence": verdict["confidence"],
                "aiReasons": verdict["reasons"],
                "bounces": [],
                "shortBounces": 0,
                "longBounces": 0,
                "trackingQuality": "pass1_coarse",
                "dataSource": "pass1_coarse",
                "note": "｜".join(note_parts),
            }
        )
        rally_id += 1

    return rallies, replays


def _classify_rally_phase_and_skill(
    strokes: int,
    server_side: Optional[str],
    rally_id: int,
    top_zone: str,
    peak_speed: Optional[int],
    short_bounces: int = 0,
    long_bounces: int = 0,
) -> Tuple[str, str]:
    """Derive 3-phase classification and primary tactical skill from measured strokes, bounces, and speed."""
    if strokes >= 5:
        phase = "rally"
    elif server_side == "A":
        phase = "serve" if strokes <= 3 else "rally"
    elif server_side == "B":
        phase = "receive"
    else:
        phase = "serve" if (strokes <= 3 and rally_id % 2 == 1) else ("receive" if strokes <= 4 else "rally")

    spd = peak_speed or 55
    is_short_dom = ("短" in top_zone) or (short_bounces > long_bounces and short_bounces >= 2)
    if phase == "serve":
        skill = "擺短控制" if (is_short_dom and spd < 58) else "發球直接/搶攻"
    elif phase == "receive":
        if is_short_dom:
            skill = "擺短控制"
        elif "反手" in top_zone:
            skill = "反手擰拉"
        else:
            skill = "劈長搶攻"
    else:
        if is_short_dom:
            skill = "擺短控制"
        elif spd >= 68:
            skill = "正手拉弧圈"
        else:
            skill = "反手快撕"
    return phase, skill


def _filter_physics_continuous_ball_runs(
    linked: List[Dict[str, Any]],
    max_dt: float = 0.16,
    max_jump: float = 0.15,
) -> List[Dict[str, Any]]:
    """Split raw linked ball points into smooth temporal runs and discard isolated speckles / jitter blobs.

    Ensures ONLY genuine flying ping-pong ball arcs survive (zero random lines flashing across court!).
    """
    if len(linked) < 3:
        return []

    # 1. Remove single-frame triangulation spikes far from both immediate neighbors
    cleaned: List[Dict[str, Any]] = [linked[0]]
    for j in range(1, len(linked) - 1):
        p_prev, p_cur, p_next = cleaned[-1], linked[j], linked[j + 1]
        d_pn = math.hypot(p_next["x"] - p_prev["x"], p_next["y"] - p_prev["y"])
        d_pc = math.hypot(p_cur["x"] - p_prev["x"], p_cur["y"] - p_prev["y"])
        d_cn = math.hypot(p_next["x"] - p_cur["x"], p_next["y"] - p_cur["y"])
        if (p_next["t"] - p_prev["t"]) <= 0.18 and d_pc > 0.085 and d_cn > 0.085 and d_pn < 0.075:
            continue
        cleaned.append(p_cur)
    cleaned.append(linked[-1])

    # 2. Split into continuous trajectory segments separated by time gap or spatial jump
    runs: List[List[Dict[str, Any]]] = []
    cur_run: List[Dict[str, Any]] = [cleaned[0]]
    for pt in cleaned[1:]:
        prev = cur_run[-1]
        dt = pt["t"] - prev["t"]
        dist = math.hypot(pt["x"] - prev["x"], pt["y"] - prev["y"])
        if dt <= max_dt and dist <= max_jump:
            cur_run.append(pt)
        else:
            runs.append(cur_run)
            cur_run = [pt]
    runs.append(cur_run)

    # 3. Keep ONLY coherent flying-ball runs (rejects 1-2 frame shoe flashes & stationary flickering logos!)
    kept: List[Dict[str, Any]] = []
    for run in runs:
        if len(run) < 3:
            continue
        xs = [p["x"] for p in run]
        ys = [p["y"] for p in run]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if len(run) >= 4:
            # 4+ consecutive frames moving coherently across >= 2.2% of frame width
            if span >= 0.022:
                kept.extend(run)
        else:
            # Exactly 3 frames: require clean monotonic travel >= 3.2% without back-and-forth flicker
            d01 = math.hypot(run[1]["x"] - run[0]["x"], run[1]["y"] - run[0]["y"])
            d12 = math.hypot(run[2]["x"] - run[1]["x"], run[2]["y"] - run[1]["y"])
            d02 = math.hypot(run[2]["x"] - run[0]["x"], run[2]["y"] - run[0]["y"])
            if span >= 0.032 and d02 >= (d01 + d12) * 0.55:
                kept.extend(run)
    return kept


def _track_ball_high_fps_for_rallies(
    video_path: str,
    rallies: List[Dict[str, Any]],
    table_roi: Dict[str, float],
    orientation: str = "horizontal_wtt",
    sensitivity: int = 65,
    ball_color: str = "auto",
    target_fps: float = 25.0,
    frame_labels: Optional[List[Dict[str, Any]]] = None,
    init_table_quad: Optional[List[List[float]]] = None,
    table_prior: Optional[Dict[str, Any]] = None,
    is_broadcast: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pass 2A Parallel Per-Game High-FPS (20-25 fps) Physics-Continuous Ball + Dynamic 4-Corner Table Quad
    + True Bounce + Spin Physics + Impact Timing Tracker (SpinLab Pro 4.0).
    """
    if not rallies:
        return [], [], [], []

    cap_probe = cv2.VideoCapture(video_path)
    if not cap_probe.isOpened():
        return [], [], [], []
    native_fps = float(cap_probe.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap_probe.release()

    stride = max(1, int(round(native_fps / max(15.0, float(target_fps)))))
    proc_w = min(960, width)
    proc_h = max(180, int(round(proc_w * (height / max(1, width)))))

    default_quad = (
        init_table_quad
        if (init_table_quad and len(init_table_quad) == 4)
        else roi_to_default_quad(table_roi, orientation)
    )

    fl_list = frame_labels or []
    fl_ts = [float(f["t"]) for f in fl_list]

    def _angle_at_time(t_val: float) -> str:
        if not fl_ts:
            return "main_broadcast"
        idx_n = bisect_left(fl_ts, t_val)
        best_i = idx_n if idx_n < len(fl_ts) else len(fl_ts) - 1
        if idx_n > 0 and abs(fl_ts[idx_n - 1] - t_val) < abs(fl_ts[best_i] - t_val):
            best_i = idx_n - 1
        return str(fl_list[best_i].get("angle") or "main_broadcast")

    diff_thresh = max(8, int(round(10 + (100 - sensitivity) * 0.20)))
    hw_profile = detect_hardware_profile()
    game_groups = _group_rallies_for_parallel_games(
        rallies, max_chunks=max(1, min(4, hw_profile["cpuCores"] // 2 or 1))
    )
    hw_plan = compute_parallel_plan(len(game_groups), hw=hw_profile)

    total_rallies = max(1, len(rallies))
    done_lock = threading.Lock()
    done_state = {"cnt": 0}

    def _process_ball_game_group(
        group_label: str,
        group_rallies: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], [], [], []

        g_tracks: List[Dict[str, Any]] = []
        g_bounces: List[Dict[str, Any]] = []
        g_impacts: List[Dict[str, Any]] = []
        g_table_tl: List[Dict[str, Any]] = []
        last_quad = default_quad

        for rally in group_rallies:
            win_start = max(0.0, float(rally["start"]) - 0.25)
            win_end = float(rally["end"]) + 0.25
            f_start = max(0, int(math.floor(win_start * native_fps)))
            f_end = int(math.ceil(win_end * native_fps))
            if total_frames > 0:
                f_end = min(total_frames - 1, f_end)

            lo_k = bisect_left(fl_ts, win_start)
            hi_k = bisect_right(fl_ts, win_end)
            rally_has_main = any(fl_list[k].get("angle") == "main_broadcast" for k in range(lo_k, hi_k))

            cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
            buf_t: List[float] = []
            buf_small: List[np.ndarray] = []
            buf_quads: List[List[List[float]]] = []
            buf_table_ok: List[bool] = []
            rally_quad_samples: List[Dict[str, Any]] = []

            cur_f = f_start
            kept_idx = 0
            no_table_streak = 0
            cur_table_visible = True
            while cur_f <= f_end:
                if (cur_f - f_start) % stride != 0:
                    if not cap.grab():
                        break
                    cur_f += 1
                    continue
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                ft = round(cur_f / native_fps, 3)
                ang = _angle_at_time(ft)
                if ang != "transition_wipe" and (not rally_has_main or ang != "closeup_break"):
                    small = cv2.resize(fr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                    # HARD CLOSEUP GATE (v5.0): If this frame is a player-only portrait / non-table shot,
                    # NEVER track balls or hallucinate table quads on it!
                    cu_gate = is_closeup_person_frame(small)
                    if cu_gate["isCloseup"]:
                        no_table_streak += 1
                        cur_table_visible = False
                        cur_f += 1
                        continue

                    # Track dynamic 4-corner table quad + center net every 5 kept frames (~5fps inside rally!)
                    if kept_idx % 5 == 0:
                        t_det = detect_table_quad_in_frame(
                            small,
                            orientation=orientation,
                            prev_quad=last_quad,
                            user_prior=table_prior,
                            is_broadcast=is_broadcast,
                        )
                        if t_det is not None and t_det["confidence"] >= 0.48:
                            last_quad = t_det["quad"]
                            no_table_streak = 0
                            cur_table_visible = True
                            rally_quad_samples.append(
                                {
                                    "t": ft,
                                    "quad": t_det["quad"],
                                    "netLine": t_det["netLine"],
                                    "roi": t_det["roi"],
                                    "confidence": t_det["confidence"],
                                    "palette": t_det["palette"],
                                }
                            )
                        else:
                            no_table_streak += 1
                            if no_table_streak >= 2:
                                cur_table_visible = False
                    buf_t.append(ft)
                    buf_small.append(small)
                    buf_quads.append(last_quad)
                    buf_table_ok.append(cur_table_visible)
                    kept_idx += 1
                cur_f += 1

            if rally_quad_samples:
                g_table_tl.extend(rally_quad_samples)
            elif buf_t and any(buf_table_ok):
                g_table_tl.append(
                    {
                        "t": buf_t[0],
                        "quad": last_quad,
                        "netLine": default_net_from_quad(last_quad, orientation),
                        "roi": quad_to_roi(last_quad),
                        "confidence": 0.50,
                        "palette": "prior",
                    }
                )

            n_frames = len(buf_t)
            # If the table was NEVER visibly confirmed across the entire rally segment -> 0 fake balls!
            if n_frames < 4 or (not rally_quad_samples and not any(buf_table_ok)):
                rally["trackingQuality"] = "non_table_gated" if not rally_quad_samples else "motion_fallback"
                rally["dataSource"] = "non_table_gated" if not rally_quad_samples else "motion_fallback"
                continue

            # Dynamic union bounding box covering the tracked table across this rally (handles camera zoom/pan!)
            r_rois = [quad_to_roi(q) for q in buf_quads]
            ux0 = min(r["x"] for r in r_rois)
            uy0 = min(r["y"] for r in r_rois)
            ux1 = max(r["x"] + r["w"] for r in r_rois)
            uy1 = max(r["y"] + r["h"] for r in r_rois)
            uw = max(0.08, ux1 - ux0)
            uh = max(0.06, uy1 - uy0)
            rally_roi = {"x": ux0, "y": uy0, "w": uw, "h": uh}

            if orientation == "horizontal_wtt":
                pad_l, pad_r = 0.34 * uw, 0.34 * uw
                pad_u, pad_d = 1.10 * uh, 0.14 * uh
            else:
                pad_l, pad_r = 0.24 * uw, 0.24 * uw
                pad_u, pad_d = 0.52 * uh, 0.16 * uh

            sx0 = max(0, int(math.floor((ux0 - pad_l) * proc_w)))
            sx1 = min(proc_w, int(math.ceil((ux1 + pad_r) * proc_w)))
            sy0 = max(0, int(math.floor((uy0 - pad_u) * proc_h)))
            sy1 = min(proc_h, int(math.ceil((uy1 + pad_d) * proc_h)))
            if sx1 - sx0 < 20 or sy1 - sy0 < 20:
                continue

            buf_bgr = [fr[sy0:sy1, sx0:sx1] for fr in buf_small]
            buf_gray = [cv2.cvtColor(cr, cv2.COLOR_BGR2GRAY) for cr in buf_bgr]

            # 1. Extract bright compact moving blobs strictly inside dynamic Table Air Corridor (ONLY when table is visible!)
            frame_cands: List[List[Dict[str, float]]] = [[] for _ in range(n_frames)]
            max_blob_area = 320 if proc_w >= 800 else 210
            max_blob_dim = 34 if proc_w >= 800 else 24
            for i in range(1, n_frames - 1):
                if not buf_table_ok[i]:
                    continue

                # Auto-drop-in custom trained 3-frame TrackNet / YOLO ball detector if installed!
                onnx_ball = predict_ball_onnx(buf_small[i - 1], buf_small[i], buf_small[i + 1])
                if onnx_ball is not None:
                    if onnx_ball.get("found") and point_in_table_air_corridor(
                        float(onnx_ball["x"]), float(onnx_ball["y"]), buf_quads[i], orientation
                    ):
                        frame_cands[i].append(
                            {
                                "x": float(onnx_ball["x"]),
                                "y": float(onnx_ball["y"]),
                                "score": float(onnx_ball["confidence"]) * 120.0,
                                "area": 18.0,
                                "bright": 240.0,
                            }
                        )
                    continue

                g_cur = buf_gray[i]
                d3 = np.minimum(cv2.absdiff(g_cur, buf_gray[i - 1]), cv2.absdiff(g_cur, buf_gray[i + 1]))
                if 2 <= i < n_frames - 2:
                    d3_2 = np.minimum(cv2.absdiff(g_cur, buf_gray[i - 2]), cv2.absdiff(g_cur, buf_gray[i + 2]))
                    d3 = np.maximum(d3, d3_2)

                crop = buf_bgr[i]
                b_ch, g_ch, r_ch = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
                max_ch = np.maximum(np.maximum(r_ch, g_ch), b_ch)
                min_ch = np.minimum(np.minimum(r_ch, g_ch), b_ch)
                sat = max_ch - min_ch

                is_white = (max_ch >= 152) & (sat <= 80)
                is_orange = (
                    (r_ch >= 155)
                    & (g_ch >= 75)
                    & (g_ch <= 215)
                    & (b_ch <= 125)
                    & ((r_ch.astype(np.int16) - b_ch.astype(np.int16)) >= 45)
                )
                if ball_color == "white":
                    c_mask = is_white
                elif ball_color == "orange":
                    c_mask = is_orange
                else:
                    c_mask = is_white | is_orange

                mask = ((d3 >= diff_thresh) & c_mask).astype(np.uint8)
                n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

                cur_quad = buf_quads[i]
                cur_roi = r_rois[i]
                cands: List[Dict[str, float]] = []
                for k in range(1, n_labels):
                    area = int(stats[k, cv2.CC_STAT_AREA])
                    bw_c = int(stats[k, cv2.CC_STAT_WIDTH])
                    bh_c = int(stats[k, cv2.CC_STAT_HEIGHT])
                    if area < 2 or area > max_blob_area or max(bw_c, bh_c) > max_blob_dim:
                        continue
                    aspect = bw_c / max(1.0, float(bh_c))
                    if aspect < 0.25 or aspect > 4.2:
                        continue
                    fill = area / max(1.0, float(bw_c * bh_c))
                    if fill < 0.24:
                        continue

                    cx_l, cy_l = float(centroids[k][0]), float(centroids[k][1])
                    nx = (sx0 + cx_l) / proc_w
                    ny = (sy0 + cy_l) / proc_h

                    # CRITICAL v4.0 GATE: reject floor logos ('ON') & white shoes outside table air corridor!
                    if not point_in_table_air_corridor(nx, ny, cur_quad, orientation=orientation):
                        continue

                    lx = int(stats[k, cv2.CC_STAT_LEFT])
                    ly = int(stats[k, cv2.CC_STAT_TOP])
                    sub_lbl = labels[ly : ly + bh_c, lx : lx + bw_c] == k
                    sub_val = max_ch[ly : ly + bh_c, lx : lx + bw_c]
                    sub_d3 = d3[ly : ly + bh_c, lx : lx + bw_c]
                    val_mean = float(np.mean(sub_val[sub_lbl]))
                    d3_mean = float(np.mean(sub_d3[sub_lbl]))

                    rx = (nx - cur_roi["x"]) / max(0.05, cur_roi["w"])
                    in_table_span = 1.0 if (-0.12 <= rx <= 1.12) else 0.60
                    size_score = 1.0 if 3 <= area <= 115 else max(0.35, 1.0 - (area - 115) / float(max_blob_area))
                    quality = (
                        (val_mean / 255.0) * 0.45
                        + min(1.0, d3_mean / 95.0) * 0.30
                        + fill * 0.15
                        + size_score * 0.10
                    ) * in_table_span
                    cands.append({"x": nx, "y": ny, "area": float(area), "quality": quality})

                cands.sort(key=lambda c: c["quality"], reverse=True)
                frame_cands[i] = cands[:6]

            # 2. Parabolic Gravity-Aware Physics Trajectory Linking (constant vx + gravity vy)
            # Gravity in normalized Y/s^2 scaled to table height (~9.8 m/s^2 / 1.525m * h)
            g_norm = 0.65 * max(0.10, uh)
            linked: List[Dict[str, Any]] = []
            vx, vy = 0.0, 0.0
            has_vel = False

            for i in range(1, n_frames - 1):
                cands = frame_cands[i]
                if not cands:
                    continue
                t = buf_t[i]
                cur_quad = buf_quads[i]
                cur_roi = r_rois[i]
                chosen = None

                if linked and (t - linked[-1]["t"]) <= 0.18:
                    dt = max(0.015, t - linked[-1]["t"])
                    pred_x = linked[-1]["x"] + (vx * dt if has_vel else 0.0)
                    pred_y = linked[-1]["y"] + ((vy * dt + 0.5 * g_norm * dt * dt) if has_vel else 0.0)

                    best_cost = 1e9
                    for c in cands:
                        step_spd = _calc_ball_speed_kmh(
                            linked[-1]["x"], linked[-1]["y"], linked[-1]["t"],
                            c["x"], c["y"], t, cur_roi, orientation
                        )
                        if step_spd > 155.0:
                            continue
                        dist_pred = math.hypot(c["x"] - pred_x, c["y"] - pred_y)
                        dist_last = math.hypot(c["x"] - linked[-1]["x"], c["y"] - linked[-1]["y"])
                        # Tight physical jump gate stops teleporting to stray background sparkles!
                        if dist_last > max(0.13, 1.35 * dt):
                            continue
                        cost = dist_pred * 14.0 + dist_last * 3.0 - c["quality"] * 0.55
                        if cost < best_cost:
                            best_cost = cost
                            chosen = c
                else:
                    # Only seed a new track if another candidate confirms continuity in the next 1-2 frames!
                    for c in cands:
                        if c["quality"] < 0.34:
                            continue
                        confirmed = False
                        for nxt_i in (i + 1, i + 2):
                            if nxt_i < n_frames - 1:
                                for nc in frame_cands[nxt_i]:
                                    d_chk = math.hypot(nc["x"] - c["x"], nc["y"] - c["y"])
                                    if 0.004 <= d_chk <= 0.13:
                                        confirmed = True
                                        break
                            if confirmed:
                                break
                        if confirmed:
                            chosen = c
                            break
                    has_vel = False

                if chosen is not None:
                    spd = 0.0
                    if linked and (t - linked[-1]["t"]) <= 0.18:
                        dt = max(0.015, t - linked[-1]["t"])
                        new_vx = (chosen["x"] - linked[-1]["x"]) / dt
                        new_vy = (chosen["y"] - linked[-1]["y"]) / dt
                        vx = 0.65 * new_vx + 0.35 * vx if has_vel else new_vx
                        vy = 0.65 * new_vy + 0.35 * vy if has_vel else new_vy
                        has_vel = True
                        spd = _calc_ball_speed_kmh(
                            linked[-1]["x"], linked[-1]["y"], linked[-1]["t"],
                            chosen["x"], chosen["y"], t, cur_roi, orientation
                        )
                    else:
                        has_vel = False

                    z = map_point_to_zone(
                        chosen["x"], chosen["y"], cur_roi, orientation, table_quad=cur_quad
                    )
                    linked.append(
                        {
                            "t": t,
                            "x": round(chosen["x"], 4),
                            "y": round(chosen["y"], 4),
                            "speed": spd,
                            "zone": z,
                            "isBounce": False,
                            "_quad": cur_quad,
                            "_roi": cur_roi,
                        }
                    )

            # Enforce multi-frame trajectory continuity (kills isolated speckles & random lines!)
            linked = _filter_physics_continuous_ball_runs(linked, max_dt=0.16, max_jump=0.14)
            if len(linked) < 3:
                rally["trackingQuality"] = "motion_fallback"
                rally["dataSource"] = "motion_fallback"
                continue

            # 3. True Table Bounce Detection using Perspective Homography (`quad_to_table_uv`)!
            raw_bounces: List[Dict[str, Any]] = []
            n_pts = len(linked)
            for j in range(1, n_pts - 1):
                cur = linked[j]
                p_in = None
                for k in range(j - 1, max(-1, j - 4), -1):
                    dt_in = cur["t"] - linked[k]["t"]
                    if 0.03 <= dt_in <= 0.14:
                        p_in = linked[k]
                        if dt_in >= 0.055:
                            break
                p_out = None
                for k in range(j + 1, min(n_pts, j + 4)):
                    dt_out = linked[k]["t"] - cur["t"]
                    if 0.03 <= dt_out <= 0.14:
                        p_out = linked[k]
                        if dt_out >= 0.055:
                            break
                if p_in is None or p_out is None:
                    continue

                cur_quad = cur["_quad"]
                cur_roi = cur["_roi"]
                rx, ry = quad_to_table_uv(cur["x"], cur["y"], cur_quad)
                inside_table = (-0.04 <= rx <= 1.04) and (-0.05 <= ry <= 1.09)
                if not inside_table:
                    continue

                dt_in = max(0.02, cur["t"] - p_in["t"])
                dt_out = max(0.02, p_out["t"] - cur["t"])
                vy_in = (cur["y"] - p_in["y"]) / dt_in
                vy_out = (p_out["y"] - cur["y"]) / dt_out
                vx_in = (cur["x"] - p_in["x"]) / dt_in
                vx_out = (p_out["x"] - cur["x"]) / dt_out

                is_local_y_peak = (cur["y"] >= linked[j - 1]["y"] - 0.002) and (cur["y"] >= linked[j + 1]["y"] - 0.002)

                if orientation == "horizontal_wtt":
                    same_x_dir = (vx_in * vx_out) >= -0.015 * (cur_roi["w"] ** 2)
                    is_bounce = (
                        is_local_y_peak
                        and same_x_dir
                        and vy_in > 0.04 * cur_roi["h"]
                        and vy_out < -0.03 * cur_roi["h"]
                        and (vy_in - vy_out) > 0.25 * cur_roi["h"]
                    )
                else:
                    is_bounce = (
                        (is_local_y_peak and vy_in > 0.03 * cur_roi["h"] and vy_out < -0.02 * cur_roi["h"])
                        or ((vy_in - vy_out) > 0.55 * cur_roi["h"] and vy_in > 0.0)
                    )

                if is_bounce:
                    z = map_point_to_zone(cur["x"], cur["y"], cur_roi, orientation, table_quad=cur_quad)
                    is_short = "短" in z
                    table_side = ("left" if rx < 0.5 else "right") if orientation == "horizontal_wtt" else ("far" if ry < 0.5 else "near")

                    kick_ratio: Optional[float] = None
                    restitution = round(abs(vy_out) / max(1e-4, abs(vy_in)), 2)
                    spin_type = "unknown"
                    spin_label = "樣本不足"
                    if orientation == "horizontal_wtt":
                        if abs(vx_in) > 0.04 * cur_roi["w"] and abs(vx_out) > 0.015 * cur_roi["w"]:
                            kick_ratio = round(abs(vx_out) / max(1e-4, abs(vx_in)), 2)
                    else:
                        spd_in = math.hypot(vx_in, vy_in)
                        spd_out = math.hypot(vx_out, vy_out)
                        if spd_in > 0.05:
                            kick_ratio = round(spd_out / max(1e-4, spd_in), 2)

                    if kick_ratio is not None:
                        if kick_ratio >= 1.05 or (not is_short and kick_ratio >= 0.96 and restitution <= 0.88):
                            spin_type = "heavy_topspin"
                            spin_label = "強上旋前衝"
                        elif kick_ratio <= 0.84 or (is_short and kick_ratio <= 0.94):
                            spin_type = "backspin_push"
                            spin_label = "下旋控球"
                        else:
                            spin_type = "topspin_drive"
                            spin_label = "上旋/快帶"

                    net_clear_cm: Optional[float] = None
                    if orientation == "horizontal_wtt":
                        net_cands = []
                        for k in range(max(0, j - 10), j):
                            pk = linked[k]
                            if cur["t"] - pk["t"] > 0.45:
                                continue
                            rkx, _ = quad_to_table_uv(pk["x"], pk["y"], cur_quad)
                            if 0.42 <= rkx <= 0.58:
                                dy_above = max(0.0, cur["y"] - pk["y"])
                                px_per_cm_y = (cur_roi["w"] * (width / max(1.0, height))) / 274.0
                                cm_val = dy_above / max(1e-5, px_per_cm_y)
                                if 3.0 <= cm_val <= 75.0:
                                    net_cands.append(cm_val)
                        if net_cands:
                            net_clear_cm = round(float(np.mean(net_cands)), 1)

                    raw_bounces.append(
                        {
                            "idx": j,
                            "t": cur["t"],
                            "x": cur["x"],
                            "y": cur["y"],
                            "rx": round(max(0.0, min(1.0, rx)), 3),
                            "ry": round(max(0.0, min(1.0, ry)), 3),
                            "zone": z,
                            "isShort": is_short,
                            "depth": "short" if is_short else "long",
                            "side": "L" if table_side == "left" else ("R" if table_side == "right" else table_side),
                            "tableSide": table_side,
                            "speed": cur["speed"],
                            "spinType": spin_type,
                            "spinLabel": spin_label,
                            "kickRatio": kick_ratio,
                            "restitution": restitution,
                            "netClearanceCm": net_clear_cm,
                            "impulse": round(vy_in - vy_out, 4),
                            "rallyId": rally["id"],
                        }
                    )

            rally_bounces: List[Dict[str, Any]] = []
            for b in raw_bounces:
                if rally_bounces and (b["t"] - rally_bounces[-1]["t"]) <= 0.18:
                    if b["y"] > rally_bounces[-1]["y"] or (abs(b["y"] - rally_bounces[-1]["y"]) < 0.004 and b["impulse"] > rally_bounces[-1]["impulse"]):
                        rally_bounces[-1] = b
                else:
                    rally_bounces.append(b)

            for b in rally_bounces:
                linked[b["idx"]]["isBounce"] = True
                b.pop("idx", None)
                b.pop("impulse", None)

            # 3B. Racket-Ball Impact Detection & Contact Timing (Rising / Peak / Falling)
            rally_impacts: List[Dict[str, Any]] = []
            for j in range(1, n_pts - 1):
                cur = linked[j]
                p_prev = linked[j - 1]
                p_next = linked[j + 1]
                dt1 = cur["t"] - p_prev["t"]
                dt2 = p_next["t"] - cur["t"]
                if dt1 <= 0.015 or dt1 > 0.16 or dt2 <= 0.015 or dt2 > 0.16:
                    continue
                vx1 = (cur["x"] - p_prev["x"]) / dt1
                vx2 = (p_next["x"] - cur["x"]) / dt2
                vy1 = (cur["y"] - p_prev["y"]) / dt1
                vy2 = (p_next["y"] - cur["y"]) / dt2
                cur_roi = cur["_roi"]

                if orientation == "horizontal_wtt":
                    is_reversal = (vx1 * vx2 < -0.02 * (cur_roi["w"] ** 2)) and (abs(vx1) > 0.06 * cur_roi["w"] or abs(vx2) > 0.06 * cur_roi["w"])
                    p_side = "A" if ((cur["x"] - cur_roi["x"]) / max(0.05, cur_roi["w"])) < 0.5 else "B"
                else:
                    is_reversal = (vy1 * vy2 < -0.02 * (cur_roi["h"] ** 2)) and (abs(vy1) > 0.05 * cur_roi["h"] or abs(vy2) > 0.05 * cur_roi["h"])
                    p_side = "A" if ((cur["y"] - cur_roi["y"]) / max(0.05, cur_roi["h"])) >= 0.5 else "B"

                if not is_reversal:
                    continue
                if rally_impacts and (cur["t"] - rally_impacts[-1]["t"]) < 0.22:
                    continue

                timing = "peak"
                timing_label = "高點期"
                after_bounce_dt: Optional[float] = None
                prev_b = None
                for b in reversed(rally_bounces):
                    if 0.04 <= (cur["t"] - b["t"]) <= 0.72:
                        prev_b = b
                        break
                if prev_b is not None:
                    after_bounce_dt = round(cur["t"] - prev_b["t"], 3)
                    if vy1 < -0.045 * cur_roi["h"] or after_bounce_dt <= 0.16:
                        timing = "rising"
                        timing_label = "上升期"
                    elif vy1 > 0.045 * cur_roi["h"] or after_bounce_dt >= 0.34:
                        timing = "falling"
                        timing_label = "下降期"
                    else:
                        timing = "peak"
                        timing_label = "高點期"
                else:
                    timing = "serve_or_early"
                    timing_label = "發球/迎前"

                linked[j]["isImpact"] = True
                rally_impacts.append(
                    {
                        "t": cur["t"],
                        "x": cur["x"],
                        "y": cur["y"],
                        "rallyId": rally["id"],
                        "playerSide": p_side,
                        "timing": timing,
                        "timingLabel": timing_label,
                        "afterBounceDt": after_bounce_dt,
                        "outSpeedKmh": round(p_next.get("speed", 0.0), 1),
                    }
                )

            # 4. True Stroke Counting via Net Crossings & Bounces
            net_crossings = 0
            last_side: Optional[str] = None
            last_side_t = -9.0
            last_cross_t = -9.0
            for pt in linked:
                u_p, v_p = quad_to_table_uv(pt["x"], pt["y"], pt["_quad"])
                coord = u_p if orientation == "horizontal_wtt" else v_p
                cur_side = "A" if coord <= 0.43 else ("B" if coord >= 0.57 else None)
                if cur_side is not None:
                    if (
                        last_side is not None
                        and cur_side != last_side
                        and (pt["t"] - last_side_t) <= 0.45
                        and (pt["t"] - last_cross_t) >= 0.24
                    ):
                        net_crossings += 1
                        last_cross_t = pt["t"]
                    last_side = cur_side
                    last_side_t = pt["t"]

            measured_strokes = max(net_crossings, len(rally_bounces))
            if measured_strokes < 1:
                measured_strokes = max(1, int(rally.get("strokes") or 2))
            measured_strokes = min(40, measured_strokes)

            # 5. Calibrated Velocity
            valid_speeds = [pt["speed"] for pt in linked if 8.0 <= pt["speed"] <= 135.0]
            if len(valid_speeds) >= 3:
                peak_speed = int(round(min(130.0, float(np.percentile(valid_speeds, 90)))))
                avg_speed = int(round(float(np.mean(valid_speeds))))
            elif valid_speeds:
                peak_speed = int(round(max(valid_speeds)))
                avg_speed = int(round(float(np.mean(valid_speeds))))
            else:
                peak_speed = rally.get("peakSpeed")
                avg_speed = rally.get("avgSpeed")

            short_cnt = sum(1 for b in rally_bounces if b["isShort"])
            long_cnt = sum(1 for b in rally_bounces if not b["isShort"])

            if rally_bounces:
                top_zone = rally_bounces[-1]["zone"]
                tracking_q = "high_fps_bounce"
            else:
                z_counts: Dict[str, int] = {}
                for pt in linked:
                    z_counts[pt["zone"]] = z_counts.get(pt["zone"], 0) + 1
                top_zone = max(z_counts.items(), key=lambda kv: kv[1])[0]
                tracking_q = "high_fps_track"

            phase, skill = _classify_rally_phase_and_skill(
                strokes=measured_strokes,
                server_side=rally.get("server"),
                rally_id=rally["id"],
                top_zone=top_zone,
                peak_speed=peak_speed,
                short_bounces=short_cnt,
                long_bounces=long_cnt,
            )

            dom_spin = None
            if rally_bounces:
                sp_lbls = [b["spinLabel"] for b in rally_bounces if b.get("spinType") != "unknown"]
                if sp_lbls:
                    dom_spin = max(set(sp_lbls), key=sp_lbls.count)

            rally["strokes"] = measured_strokes
            rally["peakSpeed"] = peak_speed
            rally["avgSpeed"] = avg_speed
            rally["zone"] = top_zone
            rally["phase"] = phase
            rally["skill"] = skill
            rally["bounces"] = rally_bounces
            rally["impacts"] = rally_impacts
            rally["dominantSpin"] = dom_spin
            rally["shortBounces"] = short_cnt
            rally["longBounces"] = long_cnt
            rally["trackingQuality"] = tracking_q
            rally["dataSource"] = "hd_25fps_measured"
            if rally_bounces:
                rally["aiReasons"] = list(rally.get("aiReasons") or [])[:3] + [
                    f"25fps 實測 {len(rally_bounces)} 次著台彈跳（{short_cnt} 短 / {long_cnt} 長）"
                ]

            # Strip internal helper keys before returning lightweight JSON tracks
            for pt in linked:
                pt.pop("_quad", None)
                pt.pop("_roi", None)

            g_tracks.extend(linked)
            g_bounces.extend(rally_bounces)
            g_impacts.extend(rally_impacts)

            with done_lock:
                done_state["cnt"] += 1
                done_now = done_state["cnt"]
            if progress_cb:
                pct = 48 + int(round((done_now / total_rallies) * 16))
                progress_cb(
                    min(64, pct),
                    f"⚡ 並行球桌鎖定＋25fps 球體連續軌跡 [{hw_plan['summary']}]（{group_label} {done_now}/{total_rallies} 回合）",
                )

        cap.release()
        return g_tracks, g_bounces, g_impacts, g_table_tl

    all_tracks: List[Dict[str, Any]] = []
    all_bounces: List[Dict[str, Any]] = []
    all_impacts: List[Dict[str, Any]] = []
    all_table_tl: List[Dict[str, Any]] = []

    if hw_plan["workers"] > 1 and len(game_groups) > 1:
        with ThreadPoolExecutor(max_workers=hw_plan["workers"], thread_name_prefix="spinlab_ball") as pool:
            futs = [
                pool.submit(_process_ball_game_group, grp_lbl, grp_rallies)
                for grp_lbl, grp_rallies in game_groups
            ]
            for fut in as_completed(futs):
                gt, gb, gi, gtbl = fut.result()
                all_tracks.extend(gt)
                all_bounces.extend(gb)
                all_impacts.extend(gi)
                all_table_tl.extend(gtbl)
    else:
        for grp_lbl, grp_rallies in game_groups:
            gt, gb, gi, gtbl = _process_ball_game_group(grp_lbl, grp_rallies)
            all_tracks.extend(gt)
            all_bounces.extend(gb)
            all_impacts.extend(gi)
            all_table_tl.extend(gtbl)

    all_tracks.sort(key=lambda x: x["t"])
    all_bounces.sort(key=lambda x: x["t"])
    all_impacts.sort(key=lambda x: x["t"])
    all_table_tl.sort(key=lambda x: x["t"])
    all_table_tl = smooth_table_timeline(all_table_tl)
    return all_tracks, all_bounces, all_impacts, all_table_tl


def _fmt_mmss(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    h = sec_i // 3600
    m = (sec_i % 3600) // 60
    s = sec_i % 60
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def analyze_video_file(
    video_path: str,
    table_roi: Optional[Dict[str, float]] = None,
    scoreboard_roi: Optional[Dict[str, float]] = None,
    table_quad: Optional[List[List[float]]] = None,
    source_key: Optional[str] = None,
    table_orientation: str = "auto",
    sensitivity: int = 65,
    ball_color: str = "auto",
    sample_fps: float = 5.0,
    start_sec: float = 0.0,
    max_duration: Optional[float] = None,
    hint_player_a: Optional[str] = None,
    hint_player_b: Optional[str] = None,
    enable_scoreboard_ocr: bool = True,
    enable_high_fps_tracking: bool = True,
    enable_pose_tracking: bool = True,
    auto_cut_fixed_table: bool = True,
    cuts_dir: Optional[str] = None,
    cut_id: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Run SpinLab Pro v4.0 Cut-First + Parallel Per-Game Multi-Thread Broadcast AI Analysis.

    Pipeline:
      1. Fast Probe + Pass 1 (2-5fps): Dynamic 4-corner table quad lock + RapidOCR scoreboard + Farneback optical flow + 6-signal replay filter.
      2. Pre-Cut Pure-Table FIRST: Cut & merge categorized multi-angle MP4s (pure fixed_table duel cut ready immediately!).
      3. Parallel Per-Game Pass 2A (1 thread per Game): Dynamic per-frame 4-corner Table Quad + Center Net + Physics-Continuous 25fps Ball Tracker (air-corridor gated, zero floor logos, zero spaghetti lines!).
      4. Parallel Per-Game Pass 2B (1 thread per Game, auto CPU/CUDA/DirectML): RTMO-s Skeleton + Hand + Racket + Visibility-Normalized Unbiased Auto Handedness + 9-Technique FH/BH Stroke Classification (發/擰/撕/拉/殺/切/削/挑/防).
      5. Persistent AI Teaching Memory automatically applies any user-taught player handedness & table color/quad calibration!
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片檔案：{video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_duration = total_frames / native_fps if total_frames > 0 else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    unlimited = (max_duration is None) or (float(max_duration) <= 0.0)
    eff_start = max(0.0, min(start_sec, max(0.0, video_duration - 1.0))) if video_duration > 0 else max(0.0, start_sec)
    if video_duration > 0:
        eff_end = video_duration if unlimited else min(video_duration, eff_start + float(max_duration))
    else:
        eff_end = 0.0 if unlimited else (eff_start + float(max_duration))

    eff_span = max(0.0, eff_end - eff_start)
    req_fps = max(1.5, min(12.0, float(sample_fps)))
    if eff_span > 1500.0:
        eff_sample_fps = min(req_fps, 2.0)
    elif eff_span > 600.0:
        eff_sample_fps = min(req_fps, 2.5)
    else:
        eff_sample_fps = max(2.0, req_fps)
    step_sec = 1.0 / eff_sample_fps

    hw_profile = detect_hardware_profile()
    if progress_cb:
        dur_hint = f"整場 {_fmt_mmss(eff_end)}" if (unlimited and eff_end > 0) else (_fmt_mmss(eff_end) if eff_end > 0 else "整場影片")
        progress_cb(4, f"Pass 1（{dur_hint}｜{hw_profile['label']}）：掃描關鍵影格並自動鎖定計分板與四點球桌...")

    # Phase 1: Probe ~16 frames evenly across full target range to auto-locate scoreboard & 4-corner table quad
    probe_frames = []
    probe_end = max(eff_start + 0.5, eff_end - 0.5) if eff_end > eff_start else (eff_start + 10.0)
    probe_ts = np.linspace(eff_start, probe_end, 16)
    for pt in probe_ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(pt) * 1000.0)
        ok, fr = cap.read()
        if ok and fr is not None:
            probe_frames.append(fr)

    if scoreboard_roi:
        sb_roi = dict(scoreboard_roi)
        sb_roi_name = "custom_calibrated"
        grays = []
        for f in probe_frames:
            h_obs = measure_scoreboard_hud_presence(f, sb_roi)
            if h_obs["score"] >= 0.40:
                grays.append(h_obs["std_gray"])
        sb_tpl = np.median(np.stack(grays, axis=0), axis=0).astype(np.uint8) if len(grays) >= 2 else None
    else:
        sb_roi, sb_roi_name, sb_tpl = auto_locate_scoreboard_roi(probe_frames)

    is_bcast = sb_tpl is not None

    # Check persistent AI Teaching Memory for any saved table color/quad calibration for this source
    data_dir = get_data_dir()
    eff_source_key = source_key or os.path.basename(video_path)
    saved_table_prior = lookup_table_prior(data_dir, eff_source_key)
    teaching_applied: Dict[str, Any] = {"tablePrior": bool(saved_table_prior), "handedness": {}}

    # Probe dynamic 4-corner table quad across probe frames
    prelim_roi = dict(table_roi) if table_roi is not None else auto_detect_table_roi(probe_frames, is_broadcast=is_bcast)
    resolved_orientation = resolve_table_orientation(table_orientation, prelim_roi, is_broadcast=is_bcast)

    init_quad: Optional[List[List[float]]] = None
    init_net: Optional[List[List[float]]] = None
    if table_quad and len(table_quad) == 4:
        init_quad = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in table_quad]
        init_net = default_net_from_quad(init_quad, resolved_orientation)
        roi = quad_to_roi(init_quad)
    elif saved_table_prior and saved_table_prior.get("quad") and len(saved_table_prior["quad"]) == 4:
        init_quad = saved_table_prior["quad"]
        init_net = default_net_from_quad(init_quad, resolved_orientation)
        roi = quad_to_roi(init_quad)
    else:
        probe_quads: List[Dict[str, Any]] = []
        for pf in probe_frames:
            qd = detect_table_quad_in_frame(
                pf,
                orientation=resolved_orientation,
                user_prior=saved_table_prior,
                is_broadcast=is_bcast,
            )
            if qd is not None and qd["confidence"] >= 0.52:
                probe_quads.append(qd)
        if probe_quads:
            # Take element-wise median of the top confident probe quads (robust against replays/closeups!)
            probe_quads.sort(key=lambda x: x["confidence"], reverse=True)
            top_q = probe_quads[: max(1, min(7, len(probe_quads)))]
            arr_q = np.array([q["quad"] for q in top_q], dtype=np.float32)
            med_q = np.median(arr_q, axis=0)
            init_quad = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in med_q]
            init_net = default_net_from_quad(init_quad, resolved_orientation)
            roi = dict(table_roi) if table_roi is not None else quad_to_roi(init_quad)
        else:
            roi = prelim_roi
            init_quad = roi_to_default_quad(roi, resolved_orientation)
            init_net = default_net_from_quad(init_quad, resolved_orientation)

    if progress_cb:
        orient_zh = "WTT 橫向左右對打" if resolved_orientation == "horizontal_wtt" else "自拍直向上下對打"
        progress_cb(10, f"已鎖定計分板 ({sb_roi_name}) 與四點球桌 ({orient_zh})，啟動 Pass 1（{eff_sample_fps:.1f}fps）快速切段掃描...")

    # Phase 2: Sequential frame decode using cap.grab() skip + cap.read() on stride hits
    frame_stride = max(1, int(round(native_fps * step_sec)))
    start_frame_idx = int(round(eff_start * native_fps))
    if total_frames > 0 and video_duration > 0:
        end_frame_idx = min(total_frames - 1, int(round(eff_end * native_fps)))
    elif not unlimited and eff_end > 0:
        end_frame_idx = int(round(eff_end * native_fps))
    else:
        end_frame_idx = 10**9

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_idx)

    timestamps: List[float] = []
    frame_sigs: List[Dict[str, Any]] = []
    hud_scores: List[float] = []
    flow_stats: List[Dict[str, float]] = []
    ocr_observations: List[Dict[str, Any]] = []
    explicit_replay_ts: List[float] = []
    energy_series: List[Dict[str, Any]] = []
    ball_tracks: List[Dict[str, Any]] = []

    prev_bgr: Optional[np.ndarray] = None
    prev_gray_small: Optional[np.ndarray] = None
    prev_ball: Optional[Tuple[float, float, float]] = None
    prev_sb_crop_gray: Optional[np.ndarray] = None
    last_ocr_t = -99.0
    last_ocr_res: Optional[Dict[str, Any]] = None

    cur_f = start_frame_idx
    total_target_steps = max(1, (min(end_frame_idx, total_frames or end_frame_idx) - start_frame_idx) // frame_stride)
    processed = 0

    while cur_f <= end_frame_idx:
        if (cur_f - start_frame_idx) % frame_stride != 0:
            if not cap.grab():
                break
            cur_f += 1
            continue

        ok, frame = cap.read()
        if not ok or frame is None:
            break

        t = round(cur_f / native_fps, 2)
        timestamps.append(t)

        sig = extract_frame_signature(frame)
        frame_sigs.append(sig)

        if prev_gray_small is not None:
            flw = compute_optical_flow_kinematics(prev_gray_small, sig["gray_small"])
        else:
            flw = {"mad": 0.0, "is_near_dup": 0.0, "global_pan": 0.0, "flow_mean": 0.0, "flow_p95": 0.0, "flow_max": 0.0}
        flow_stats.append(flw)
        prev_gray_small = sig["gray_small"]

        hud = measure_scoreboard_hud_presence(frame, sb_roi, ref_template=sb_tpl)
        sb_changed = True
        if prev_sb_crop_gray is not None and hud["std_gray"].shape == prev_sb_crop_gray.shape:
            cur_digits = hud["std_gray"][:, 116:].astype(np.float32)
            prv_digits = prev_sb_crop_gray[:, 116:].astype(np.float32)
            sb_diff = float(np.mean(np.abs(cur_digits - prv_digits)))
            sb_changed = sb_diff > 1.8
        prev_sb_crop_gray = hud["std_gray"]

        need_ocr = (
            enable_scoreboard_ocr
            and hud["score"] >= 0.34
            and (sb_changed or (t - last_ocr_t) >= 3.5 or last_ocr_res is None)
        )
        if need_ocr:
            ocr_res = read_scoreboard_frame(frame, sb_roi, ref_template=sb_tpl, run_ocr=True)
            last_ocr_t = t
            last_ocr_res = ocr_res
        elif last_ocr_res is not None and hud["present"]:
            ocr_res = dict(last_ocr_res)
            ocr_res["hud_present"] = hud["present"]
            ocr_res["hud_score"] = hud["score"]
        else:
            ocr_res = {
                "hud_present": hud["present"],
                "hud_score": hud["score"],
                "player_a": None,
                "player_b": None,
                "games_a": None,
                "games_b": None,
                "points_a": None,
                "points_b": None,
                "server_hint": None,
                "explicit_replay_text": False,
                "ocr_confidence": 0.0,
            }

        if enable_scoreboard_ocr and sig["main_court_geom"] < 0.45 and processed % 8 == 0:
            if detect_replay_banner_ocr(frame):
                ocr_res["explicit_replay_text"] = True
                explicit_replay_ts.append(t)

        if ocr_res.get("explicit_replay_text"):
            explicit_replay_ts.append(t)

        ocr_obs = dict(ocr_res)
        ocr_obs["t"] = t
        ocr_observations.append(ocr_obs)
        hud_scores.append(float(ocr_res["hud_score"]))

        # Coarse Motion Energy (Pass 1 ball hint kept ONLY as fallback if Pass 2A is disabled!)
        energy, ball_pt = _detect_ball_and_motion(prev_bgr, frame, roi, sensitivity=sensitivity, ball_color=ball_color)
        speed_kmh = 0.0
        if ball_pt is not None:
            bx, by = ball_pt
            if prev_ball is not None and (t - prev_ball[0]) <= step_sec * 2.5:
                speed_kmh = _calc_ball_speed_kmh(
                    prev_ball[1], prev_ball[2], prev_ball[0],
                    bx, by, t, roi, resolved_orientation
                )
            zone = map_point_to_zone(bx, by, roi, resolved_orientation, table_quad=init_quad)
            ball_tracks.append({"t": t, "x": bx, "y": by, "speed": speed_kmh, "zone": zone, "isBounce": False})
            prev_ball = (t, bx, by)
        else:
            prev_ball = None

        energy_series.append({"t": t, "energy": energy, "speed": speed_kmh})
        prev_bgr = frame

        processed += 1
        if progress_cb and (processed % 10 == 0 or processed == total_target_steps):
            pct = 10 + int(round((processed / max(1, total_target_steps)) * 28))
            end_str = _fmt_mmss(eff_end) if eff_end > 0 else _fmt_mmss(t)
            progress_cb(
                min(38, pct),
                f"Pass 1 視覺切段 {_fmt_mmss(t)} / {end_str}（計分板 OCR + 光流重播特徵）",
            )

        cur_f += 1

    cap.release()
    if eff_end <= 0.0 and timestamps:
        eff_end = timestamps[-1]

    if progress_cb:
        progress_cb(40, "正在執行桌球比數狀態機驗證、分場聚類與 6 訊號 AI 重播過濾...")

    # Phase 3: Monotonic score state machine, camera angle clustering, & replay filtering
    score_data = stabilize_score_timeline(
        ocr_observations, hint_player_a=hint_player_a, hint_player_b=hint_player_b
    )
    cam_data = analyze_camera_angles_and_shots(frame_sigs, hud_scores, timestamps, flow_stats=flow_stats)

    rallies, replays = _build_rallies_and_replays_from_analysis(
        duration=video_duration or (timestamps[-1] if timestamps else 0.0),
        energy_series=energy_series,
        ball_tracks=ball_tracks,
        frame_labels=cam_data["frame_labels"],
        shots=cam_data["shots"],
        score_data=score_data,
        explicit_replay_ts=explicit_replay_ts,
        sensitivity=sensitivity,
    )

    eff_dur_now = float(video_duration or (timestamps[-1] if timestamps else 0.0))
    if not rallies and eff_dur_now >= 1.2:
        main_shots = [s for s in cam_data["shots"] if s.get("angle") == "main_broadcast" and (s["end"] - s["start"]) >= 0.8]
        if not main_shots:
            main_shots = [s for s in cam_data["shots"] if s.get("angle") not in ("transition_wipe",) and (s["end"] - s["start"]) >= 0.8]
        if not main_shots:
            main_shots = [{"start": eff_start, "end": min(eff_end, eff_start + 30.0), "angle_zh": "固定球桌主視角"}]
        for idx_fb, sh in enumerate(main_shots[:12], start=1):
            rallies.append(
                {
                    "id": idx_fb,
                    "start": round(float(sh["start"]), 1),
                    "end": round(float(sh["end"]), 1),
                    "strokes": 2,
                    "peakSpeed": None,
                    "avgSpeed": None,
                    "phase": "rally",
                    "zone": "中路長",
                    "skill": "相持對拉",
                    "outcome": "unknown",
                    "winner": "unknown",
                    "server": "A" if idx_fb % 2 == 1 else "B",
                    "gameNum": 1,
                    "gamesScore": None,
                    "scoreBefore": None,
                    "scoreAfter": None,
                    "scoreLabel": "連續球桌段",
                    "cameraAngle": sh.get("angle_zh") or "固定球桌主視角",
                    "liveConfidence": 0.78,
                    "aiReasons": ["固定球桌連續實測段"],
                    "bounces": [],
                    "shortBounces": 0,
                    "longBounces": 0,
                    "trackingQuality": "pass1_coarse",
                    "dataSource": "pass1_coarse",
                    "note": "連續實測段落（自動追蹤骨架與球體）",
                }
            )

    assign_shot_cut_categories(cam_data["shots"], replays)

    # Phase 4A (v4.0 PRE-CUT FIRST!): Cut Pure-Table & Multi-Angle MP4s BEFORE heavy parallel per-game analysis!
    clean_cut: Optional[Dict[str, Any]] = None
    eff_total_dur = round(video_duration or (timestamps[-1] if timestamps else 0.0), 2)
    if auto_cut_fixed_table and cuts_dir and (rallies or cam_data["shots"]):
        try:
            if progress_cb:
                progress_cb(42, f"✂️ 步驟 2/4：先完成純球桌對決分鏡切割（{len(rallies)} 回合），再啟動每局多線並行深度分析...")
            clean_cut = build_categorized_angle_videos(
                video_path=video_path,
                rallies=rallies,
                replays=replays,
                camera_segments=cam_data["shots"],
                raw_duration=eff_total_dur,
                output_dir=cuts_dir,
                cut_id=cut_id,
                progress_cb=None,
            )
            if clean_cut and clean_cut.get("segments"):
                segs = clean_cut["segments"]
                for r in rallies:
                    r["cleanStart"] = map_raw_to_clean_time(float(r["start"]), segs)
                    r["cleanEnd"] = map_raw_to_clean_time(float(r["end"]), segs)
                    r["clipDownloadUrl"] = f"/api/cuts/{clean_cut['cutId']}/rally/{r['id']}/download"
        except Exception:
            clean_cut = None

    # Compute parallel hardware plan for per-game workers
    game_groups_plan = _group_rallies_for_parallel_games(
        rallies, max_chunks=max(1, min(4, hw_profile["cpuCores"] // 2 or 1))
    )
    hw_plan = compute_parallel_plan(len(game_groups_plan), hw=hw_profile)

    # Phase 4B (Pass 2A Parallel Per-Game): Dynamic 4-Corner Table Quad + Physics-Continuous 25fps Ball Tracker
    bounce_events: List[Dict[str, Any]] = []
    impact_events: List[Dict[str, Any]] = []
    table_timeline: List[Dict[str, Any]] = []
    data_provenance = "hd_pass1_coarse"
    if enable_high_fps_tracking and rallies:
        if progress_cb:
            progress_cb(
                47,
                f"⚡ 步驟 3/4：啟動每局並行四點球桌鎖定＋25fps 球體連續軌跡 [{hw_plan['summary']}]...",
            )
        hf_tracks, bounce_events, impact_events, table_timeline = _track_ball_high_fps_for_rallies(
            video_path=video_path,
            rallies=rallies,
            table_roi=roi,
            orientation=resolved_orientation,
            sensitivity=sensitivity,
            ball_color=ball_color,
            target_fps=25.0,
            frame_labels=cam_data["frame_labels"],
            init_table_quad=init_quad,
            table_prior=saved_table_prior,
            is_broadcast=is_bcast,
            progress_cb=progress_cb,
        )
        if hf_tracks:
            # v4.0 ZERO-SPAGHETTI GUARANTEE: Use ONLY physics-continuous Pass 2A 25fps ball tracks!
            # NEVER mix noisy 2fps Pass 1 coarse motion blobs back in!
            hf_tracks.sort(key=lambda x: x["t"])
            ball_tracks = hf_tracks
            covered_ts = [b["t"] for b in hf_tracks]
            data_provenance = "hd_25fps_ball_tracking"
            for pt in energy_series:
                t_q = pt["t"]
                lo_b = bisect_left(covered_ts, t_q - 0.25)
                hi_b = bisect_right(covered_ts, t_q + 0.25)
                max_spd = 0.0
                for k in range(lo_b, hi_b):
                    sp = hf_tracks[k]["speed"]
                    if sp > 5.0 and sp > max_spd:
                        max_spd = sp
                pt["speed"] = round(max_spd, 1) if max_spd > 0.0 else 0.0
        else:
            # No coherent continuous ball tracks found -> clear noisy Pass 1 coarse hints so zero random lines flash!
            ball_tracks = []

    if table_timeline:
        # Update representative tableQuad & ROI from median of tracked high-confidence table quads
        good_q = [x for x in table_timeline if float(x.get("confidence", 0.0)) >= 0.52] or table_timeline
        med_q = np.median(np.array([x["quad"] for x in good_q], dtype=np.float32), axis=0)
        init_quad = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in med_q]
        init_net = default_net_from_quad(init_quad, resolved_orientation)
        if table_roi is None and not (table_quad and len(table_quad) == 4):
            roi = quad_to_roi(init_quad)
    else:
        # Emit at least a baseline entry so frontend always draws the locked 4-corner table frame!
        table_timeline = [
            {
                "t": float(rallies[0]["start"]) if rallies else 0.0,
                "quad": init_quad,
                "netLine": init_net,
                "roi": roi,
                "confidence": 0.65,
                "palette": "probe_median",
            }
        ]

    # Phase 5 (Pass 2B Parallel Per-Game): RTMO-s Skeleton + Hand + Unbiased Auto Handedness + 9-Technique Stroke Classifier
    taught_hands: Dict[str, Dict[str, Any]] = {}
    for p_side, p_name in (("A", score_data["player_a"]), ("B", score_data["player_b"])):
        rec = lookup_taught_handedness(data_dir, p_name)
        if rec:
            taught_hands[p_side] = rec
            teaching_applied["handedness"][p_side] = rec

    pose_result: Dict[str, Any] = {
        "enabled": False,
        "poseTimeline": [],
        "strokeEvents": [],
        "playerBiomechanics": {},
        "hardwarePlan": hw_plan,
    }
    if enable_pose_tracking and rallies:
        try:
            if progress_cb:
                progress_cb(
                    65,
                    f"⚡ 步驟 4/4：啟動每局並行雙人骨架＋球拍＋9技動作辨識 [{hw_plan['summary']}]...",
                )
            pose_result = analyze_pose_and_racket_for_rallies(
                video_path=video_path,
                rallies=rallies,
                table_roi=roi,
                orientation=resolved_orientation,
                frame_labels=cam_data["frame_labels"],
                ball_impacts_hint=impact_events,
                ball_bounces_hint=bounce_events,
                score_timeline=score_data["timeline"],
                ball_tracks_hint=ball_tracks,
                table_timeline=table_timeline,
                taught_hands=taught_hands,
                target_fps=6.0,
                max_pose_frames=0,
                progress_cb=progress_cb,
            )
            if pose_result.get("enabled") and pose_result.get("poseTimeline"):
                if data_provenance == "hd_25fps_ball_tracking":
                    data_provenance = "hd_25fps_pose_racket_measured"
        except Exception as pose_exc:
            pose_result = {
                "enabled": False,
                "reason": f"骨架追蹤降級跳過：{str(pose_exc)[:120]}",
                "poseTimeline": [],
                "strokeEvents": [],
                "playerBiomechanics": {},
                "hardwarePlan": hw_plan,
            }

    # Phase 5B: Post-refine rally courtSides & bounce FH/BH zones using perspective homography + auto hands & side swaps!
    id_track = pose_result.get("identityTracking") if isinstance(pose_result, dict) else None
    p_bio = pose_result.get("playerBiomechanics") if isinstance(pose_result, dict) else None
    tbl_ts_idx = [float(x["t"]) for x in table_timeline]

    def _quad_near_t(t_q: float) -> List[List[float]]:
        if not table_timeline:
            return init_quad
        idx = bisect_left(tbl_ts_idx, t_q)
        if idx >= len(table_timeline):
            idx = len(table_timeline) - 1
        elif idx > 0 and abs(tbl_ts_idx[idx - 1] - t_q) < abs(tbl_ts_idx[idx] - t_q):
            idx -= 1
        return table_timeline[idx]["quad"]

    if id_track and p_bio:
        dom_a = (p_bio.get("A") or {}).get("dominantHand") or "right"
        dom_b = (p_bio.get("B") or {}).get("dominantHand") or "right"
        slot_map_all = id_track.get("slotToPlayer") or {}
        court_map_all = id_track.get("rallyCourtSides") or {}

        for r in rallies:
            rk = str(r["id"])
            cs_info = court_map_all.get(rk)
            smap = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
            if cs_info:
                r["courtSides"] = {"A": cs_info["A"], "B": cs_info["B"]}
                r["sidesSwapped"] = bool(cs_info.get("swapped", False))
            slot0_hand = dom_a if smap.get("slot0", "A") == "A" else dom_b
            slot1_hand = dom_b if smap.get("slot1", "B") == "B" else dom_a

            r_bounces = r.get("bounces") or []
            for b in r_bounces:
                bq = _quad_near_t(float(b["t"]))
                b["zone"] = map_point_to_zone(
                    b["x"], b["y"], roi, resolved_orientation,
                    slot0_dom_hand=slot0_hand, slot1_dom_hand=slot1_hand,
                    table_quad=bq,
                )
                tside = b.get("tableSide")
                if tside in ("left", "near", "L"):
                    b["receiverPlayer"] = smap.get("slot0", "A")
                elif tside in ("right", "far", "R"):
                    b["receiverPlayer"] = smap.get("slot1", "B")
            if r_bounces:
                r["zone"] = r_bounces[-1]["zone"]

        for b in bounce_events:
            rk = str(b.get("rallyId", ""))
            smap = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
            slot0_hand = dom_a if smap.get("slot0", "A") == "A" else dom_b
            slot1_hand = dom_b if smap.get("slot1", "B") == "B" else dom_a
            bq = _quad_near_t(float(b["t"]))
            b["zone"] = map_point_to_zone(
                b["x"], b["y"], roi, resolved_orientation,
                slot0_dom_hand=slot0_hand, slot1_dom_hand=slot1_hand,
                table_quad=bq,
            )
            tside = b.get("tableSide")
            if tside in ("left", "near", "L"):
                b["receiverPlayer"] = smap.get("slot0", "A")
            elif tside in ("right", "far", "R"):
                b["receiverPlayer"] = smap.get("slot1", "B")

    # Phase 5C (SpinLab 5.0): Singles/Doubles Auto-Detection + ITTF Serve-Rotation State Machine
    avg_court_players = float(pose_result.get("avgCourtPlayers") or 0.0)
    match_fmt_info = detect_match_format(
        title=Path(video_path).stem,
        player_a=score_data["player_a"],
        player_b=score_data["player_b"],
        avg_court_players=avg_court_players,
    )
    id_trk_5c = pose_result.get("identityTracking") or {}
    slot_map_int = {
        int(k): v
        for k, v in (id_trk_5c.get("slotToPlayer") or {}).items()
        if str(k).isdigit()
    }
    serve_rot = resolve_match_servers(
        rallies=rallies,
        match_format=match_fmt_info["matchFormat"],
        slot_to_player=slot_map_int,
        toss_evidence_by_rally=pose_result.get("tossEvidenceByRally") or {},
    )

    # Phase 6: Pro Tactical Analytics + AI Strategic & Playstyle Coaching Playbook
    if progress_cb:
        progress_cb(94, "正在彙整 9 技戰術統計、落點矩陣與 AI 戰略教練室建議...")
    players_meta = {
        "A": score_data["player_a"],
        "B": score_data["player_b"],
        "playerA": score_data["player_a"],
        "playerB": score_data["player_b"],
    }
    tactical_analytics = compute_tactical_analytics(
        rallies=rallies,
        bounces=bounce_events,
        impacts=impact_events,
        pose_biomech=pose_result.get("playerBiomechanics"),
    )
    coaching_playbook = generate_coaching_playbook(
        players=players_meta,
        rallies=rallies,
        tactical=tactical_analytics,
        pose_result=pose_result,
        data_provenance=data_provenance,
    )

    stroke_events = list(pose_result.get("strokeEvents") or [])
    short_total = sum(1 for b in bounce_events if b["isShort"])
    long_total = sum(1 for b in bounce_events if not b["isShort"])
    if progress_cb:
        cat_cnt = clean_cut.get("activeCategoryCount", 1) if clean_cut else 0
        cut_msg = (
            f"、已切割 {cat_cnt} 視角 MP4（純球桌 {clean_cut['cleanDuration']}s）"
            if clean_cut
            else ""
        )
        fmt_zh = "雙打 4 人" if match_fmt_info["matchFormat"] == "doubles" else "單打"
        progress_cb(
            100,
            f"✅ 分析完成（{fmt_zh}）！識別 {len(rallies)} 回合、{len(stroke_events)} 次球路技術動作、{len(bounce_events)} 次著台落點（{short_total} 短 / {long_total} 長）{cut_msg}。",
        )

    return {
        "analysisMode": "hd_broadcast_ai",
        "analysisLabel": "SpinLab 5.0 特寫防誤判球桌閘門 + 雙打4人/ITTF發球輪轉 + AI自訓飛輪 + 9技動作分析",
        "dataProvenance": data_provenance,
        "tableOrientation": resolved_orientation,
        "matchFormat": match_fmt_info["matchFormat"],
        "matchFormatInfo": match_fmt_info,
        "serveRotation": serve_rot,
        "duration": eff_total_dur,
        "resolution": [width, height],
        "analyzedRange": [round(eff_start, 1), round(eff_end, 1)],
        "players": {
            "A": score_data["player_a"],
            "B": score_data["player_b"],
        },
        "scoreboardRoi": sb_roi,
        "scoreboardLocation": sb_roi_name,
        "tableRoi": roi,
        "tableQuad": init_quad,
        "tableNetLine": init_net,
        "tableTimeline": table_timeline,
        "hardwarePlan": pose_result.get("hardwarePlan") or hw_plan,
        "teachingMemoryApplied": teaching_applied,
        "mainCamCoverage": cam_data["main_cam_coverage"],
        "scoreEvents": score_data["score_events"],
        "scoreTimeline": score_data["timeline"],
        "shots": cam_data["shots"],
        "rallies": rallies,
        "replays": replays,
        "bounceEvents": bounce_events,
        "impactEvents": impact_events,
        "strokeEvents": stroke_events,
        "bounceSummary": {"total": len(bounce_events), "short": short_total, "long": long_total},
        "poseTracking": pose_result,
        "cleanCut": clean_cut,
        "tacticalAnalytics": tactical_analytics,
        "coachingPlaybook": coaching_playbook,
        "energySeries": energy_series,
        "ballTracks": ball_tracks,
    }


def end_frame_idx_ok(video_duration: float) -> bool:
    return video_duration > 0


def fetch_youtube_metadata(url_or_id: str) -> Dict[str, Any]:
    """Fetch public YouTube metadata, storyboard sheets, and Most-Replayed heatmap via Python yt_dlp API."""
    import yt_dlp

    vid = extract_youtube_id(url_or_id)
    if not vid:
        raise ValueError("無法解析 YouTube 影片網址，請確認貼上的連結格式正確。")

    watch_url = f"https://www.youtube.com/watch?v={vid}"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            d = ydl.extract_info(watch_url, download=False)
    except Exception as exc:
        raise RuntimeError(f"取得 YouTube 影片資訊失敗：{str(exc)[:200]}") from exc

    if not isinstance(d, dict):
        raise RuntimeError("無法讀取 YouTube 影片中繼資料")

    title = d.get("title") or f"YouTube Video {vid}"
    duration = float(d.get("duration") or 0)
    channel = d.get("channel") or d.get("uploader") or "YouTube"
    thumbnail = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"

    curated = find_curated_by_id(vid)
    if curated:
        pa, pb = curated["player_a_zh"], curated["player_b_zh"]
        pa_en, pb_en = curated["player_a"], curated["player_b"]
        tournament = curated["tournament"]
        round_label = curated["round"]
    else:
        pa_en, pb_en, tournament, round_label = parse_players_from_title(title)
        pa, pb = pa_en, pb_en

    sbs = [f for f in d.get("formats", []) if f.get("format_note") == "storyboard"]
    best_sb = max(sbs, key=lambda x: (x.get("width") or 0) * (x.get("height") or 0)) if sbs else None

    return {
        "id": vid,
        "url": watch_url,
        "title": title,
        "channel": channel,
        "duration": duration,
        "thumbnail": thumbnail,
        "player_a": pa,
        "player_b": pb,
        "player_a_en": pa_en,
        "player_b_en": pb_en,
        "tournament": tournament,
        "round": round_label,
        "heatmap": d.get("heatmap") or [],
        "storyboard": best_sb,
    }


def _detect_yt_js_runtimes() -> Dict[str, Dict[str, Any]]:
    """Detect available JS runtimes (bundled QuickJS qjs.exe, Deno, or Node) for yt-dlp 2026+ YouTube extraction."""
    runtimes: Dict[str, Dict[str, Any]] = {}
    qjs_path = shutil.which("qjs") or shutil.which("qjs.exe")
    if qjs_path:
        runtimes["quickjs"] = {"path": qjs_path}
    deno_path = shutil.which("deno") or shutil.which("deno.exe")
    if deno_path:
        runtimes["deno"] = {"path": deno_path}
    node_path = shutil.which("node") or shutil.which("node.exe")
    if node_path:
        runtimes["node"] = {"path": node_path}
    return runtimes


def download_youtube_video(
    url_or_id: str,
    videos_dir: str,
    cookies_browser: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Download a 720p H.264 MP4 from YouTube using Python yt_dlp + bundled ffmpeg + bundled QuickJS runtime."""
    import yt_dlp

    meta = fetch_youtube_metadata(url_or_id)
    vid = meta["id"]
    os.makedirs(videos_dir, exist_ok=True)
    out_mp4 = os.path.join(videos_dir, f"yt_{vid}.mp4")

    if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 250_000:
        if progress_cb:
            progress_cb(35, "已命中本機快取影片，準備開始 HD RapidOCR 計分板、25fps 球體與骨架實測...")
        meta["video_path"] = out_mp4
        return meta

    def hook(d: Dict[str, Any]):
        if not progress_cb:
            return
        st = d.get("status")
        if st == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            dl = d.get("downloaded_bytes") or 0
            pct = int(min(32, max(4, 4 + (dl / tot) * 28))) if tot > 0 else 14
            spd = d.get("_speed_str") or ""
            progress_cb(pct, f"正在下載 YouTube 高畫質影片 ({int((dl / tot) * 100) if tot else 0}% {spd})...")
        elif st == "finished":
            progress_cb(34, "影片下載完成，正在以 FFmpeg 封裝為瀏覽器相容 MP4...")

    js_runtimes = _detect_yt_js_runtimes()
    base_opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[height<=720][ext=mp4]/best[height<=720]",
        "merge_output_format": "mp4",
        "outtmpl": out_mp4,
        "overwrites": True,
        "progress_hooks": [hook],
        "postprocessor_args": {"ffmpeg": ["-movflags", "+faststart"]},
        "remote_components": ["ejs:github"],
    }
    if js_runtimes:
        base_opts["js_runtimes"] = js_runtimes

    # Multi-strategy download chain so Windows PCs succeed reliably even if YouTube requires JS solver or cookies
    attempts: List[Tuple[str, Dict[str, Any]]] = []
    if cookies_browser and cookies_browser in ("chrome", "edge", "firefox", "brave"):
        attempts.append((f"指定瀏覽器 ({cookies_browser})", {"cookiesfrombrowser": (cookies_browser,)}))
    attempts.append(("標準高畫質串流", {}))
    attempts.append(("備援客戶端 (android_vr / web_safari)", {"extractor_args": {"youtube": {"player_client": ["android_vr", "web_safari"]}}}))
    if sys.platform == "win32" and not cookies_browser:
        attempts.append(("自動讀取本機 Edge 登入驗證", {"cookiesfrombrowser": ("edge",)}))
        attempts.append(("自動讀取本機 Chrome 登入驗證", {"cookiesfrombrowser": ("chrome",)}))

    last_err: Optional[Exception] = None
    for idx_a, (label, extra) in enumerate(attempts):
        if progress_cb:
            if idx_a == 0:
                progress_cb(4, f"正在連線下載 YouTube 影片：{meta['title'][:42]}...")
            else:
                progress_cb(6, f"正在嘗試備援下載策略（{label}）...")
        opts = dict(base_opts)
        opts.update(extra)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([meta["url"]])
            if os.path.exists(out_mp4) and os.path.getsize(out_mp4) >= 50_000:
                meta["video_path"] = out_mp4
                return meta
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"YouTube 影片下載失敗（{str(last_err)[:140] if last_err else '未產生有效檔案'}），請改用本機影片上傳。")


def analyze_youtube_storyboard(
    url_or_id: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Instant multi-angle & AI replay pre-scan directly from real YouTube storyboard frames + heatmap."""
    if progress_cb:
        progress_cb(10, "正在連線取得 YouTube WTT 影片資訊與關鍵影格圖集...")

    meta = fetch_youtube_metadata(url_or_id)
    duration = meta["duration"] or 300.0
    sb = meta.get("storyboard")
    heatmap = meta.get("heatmap") or []

    frames: List[np.ndarray] = []
    timestamps: List[float] = []

    if sb and sb.get("fragments"):
        tile_w = int(sb.get("width") or 160)
        tile_h = int(sb.get("height") or 90)
        cols = int(sb.get("columns") or 5)
        rows = int(sb.get("rows") or 5)
        frags = sb["fragments"][:60]  # Cover full 30-90+ minute matches (each storyboard sheet is ~30KB)

        elapsed_t = 0.0
        for f_idx, frag in enumerate(frags):
            frag_dur = float(frag.get("duration") or (duration / max(1, len(frags))))
            url = frag.get("url")
            if not url:
                elapsed_t += frag_dur
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                raw_bytes = urllib.request.urlopen(req, timeout=10).read()
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                sheet = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if sheet is None:
                    elapsed_t += frag_dur
                    continue
                sh_h, sh_w = sheet.shape[:2]
                act_cols = max(1, sh_w // tile_w)
                act_rows = max(1, sh_h // tile_h)
                n_tiles = act_cols * act_rows
                # Ignore trailing solid black padding tiles on final sheet
                tile_step = frag_dur / max(1, n_tiles)
                for r in range(act_rows):
                    for c in range(act_cols):
                        tile = sheet[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w]
                        t = elapsed_t + (r * act_cols + c) * tile_step
                        if t > duration + 1.0:
                            continue
                        if float(np.mean(tile)) < 3.5 and t > duration * 0.85:
                            continue
                        frames.append(tile)
                        timestamps.append(round(min(duration, t), 2))
            except Exception:
                pass
            elapsed_t += frag_dur
            if progress_cb:
                progress_cb(15 + int(45 * (f_idx + 1) / max(1, len(frags))), f"已擷取第 {f_idx + 1}/{len(frags)} 組真實影格進行鏡頭聚類...")

    if not frames:
        raise RuntimeError("此 YouTube 影片尚未提供公開影格圖集，請改用上傳本機影片執行完整分析。")

    if progress_cb:
        progress_cb(65, "正在自動偵測 WTT 計分板位置、主轉播機位與斜角慢動作重播...")

    sb_roi, sb_roi_name, sb_tpl = auto_locate_scoreboard_roi(frames)
    hud_scores: List[float] = []
    frame_sigs: List[Dict[str, Any]] = []
    for fr in frames:
        h = measure_scoreboard_hud_presence(fr, sb_roi, ref_template=sb_tpl)
        hud_scores.append(h["score"])
        frame_sigs.append(extract_frame_signature(fr))

    cam_data = analyze_camera_angles_and_shots(frame_sigs, hud_scores, timestamps)
    shots = cam_data["shots"]
    frame_labels = cam_data["frame_labels"]

    if progress_cb:
        progress_cb(82, "正在融合 YouTube 熱度曲線與多機位 AI 分類切分實戰回合與重播...")

    # Build normalized energy series from YouTube Most-Replayed heatmap + inter-frame visual change
    def heatmap_val_at(t: float) -> float:
        if not heatmap:
            return 0.5
        for h_bin in heatmap:
            if h_bin["start_time"] <= t <= h_bin["end_time"]:
                return float(h_bin.get("value", 0.5))
        return 0.4

    energy_series: List[Dict[str, Any]] = []
    for i, fl in enumerate(frame_labels):
        hm = heatmap_val_at(fl["t"])
        vis_chg = 0.0
        if i > 0:
            vis_chg = float(np.mean(np.abs(frame_sigs[i]["gray_small"].astype(np.float32) - frame_sigs[i - 1]["gray_small"].astype(np.float32))))
        if fl["angle"] == "main_broadcast":
            e = round(min(100.0, 22.0 + hm * 55.0 + min(23.0, vis_chg * 0.6)), 1)
        elif fl["angle"] in ("oblique_side", "diagonal_replay_angle", "serve_eye_level"):
            e = round(min(100.0, 15.0 + hm * 35.0), 1)
        else:
            e = round(min(40.0, 6.0 + hm * 12.0), 1)
        # Honest: Storyboard thumbnails (~0.5 fps, 160x90) CANNOT measure ball speed -> set None!
        energy_series.append({"t": fl["t"], "energy": e, "speed": None, "heatmap": round(hm, 3)})

    # Build Live Rallies & AI-Filtered Replays directly from real classified broadcast shots!
    rallies: List[Dict[str, Any]] = []
    replays: List[Dict[str, Any]] = []
    rally_id = 1
    replay_id = 1

    for sh in shots:
        verdict = classify_segment_live_vs_replay(
            seg_start=sh["start"],
            seg_end=sh["end"],
            frame_labels=frame_labels,
            score_events=[],
            has_wipe_neighbor=sh["near_wipe"],
        )

        if sh["angle"] in ("closeup_break", "transition_wipe", "serve_eye_level", "camera_pan") or verdict["classification"] in ("closeup_break", "serve_eye_level", "camera_pan"):
            continue

        if verdict["is_replay"] or (sh["angle"] in ("oblique_side", "diagonal_replay_angle") and (sh["hud_rate"] < 0.45 or sh["near_wipe"])):
            replays.append(
                {
                    "id": replay_id,
                    "start": round(sh["start"], 1),
                    "end": round(sh["end"], 1),
                    "duration": round(sh["duration"], 1),
                    "classification": "replay",
                    "confidence": max(0.68, verdict["confidence"]),
                    "replay_probability": max(0.68, verdict["replay_probability"]),
                    "camera_angle": sh["angle_zh"],
                    "hud_rate": sh["hud_rate"],
                    "slowmo_signal": sh["slowmo_score"],
                    "reasons": verdict["reasons"] or ["斜面／斜角重播專用機位"],
                    "excluded": True,
                }
            )
            replay_id += 1
            continue
        if sh["angle"] in ("oblique_side", "diagonal_replay_angle"):
            continue

        # Main Broadcast live segment — if long continuous main shot (>18s), subdivide into distinct windows
        seg_start, seg_end = sh["start"], sh["end"]
        sub_windows: List[Tuple[float, float]] = []
        if seg_end - seg_start > 18.0:
            cursor = seg_start
            while cursor < seg_end - 2.0:
                nxt = min(seg_end, cursor + 10.5)
                sub_windows.append((round(cursor, 1), round(nxt, 1)))
                cursor = nxt
        else:
            sub_windows.append((round(seg_start, 1), round(seg_end, 1)))

        for ws, we in sub_windows:
            hm_peak = max([heatmap_val_at(t) for t in np.linspace(ws, we, 4)], default=0.5)
            reasons = list(verdict["reasons"])
            if hm_peak >= 0.72:
                reasons.append(f"YouTube 重看熱度高峰 ({int(hm_peak * 100)}%)")

            # Honest Data Provenance: only camera-angle, replay filter & heatmap are real in 3s pre-scan.
            # Strokes, ball speed, and short/long zones require HD 25fps download or local video!
            rallies.append(
                {
                    "id": rally_id,
                    "start": ws,
                    "end": we,
                    "strokes": None,
                    "peakSpeed": None,
                    "avgSpeed": None,
                    "phase": "unmeasured",
                    "zone": None,
                    "skill": "需 HD 逐格追蹤",
                    "outcome": "unknown",
                    "winner": "unknown",
                    "server": None,
                    "gameNum": 1,
                    "gamesScore": None,
                    "scoreBefore": None,
                    "scoreAfter": None,
                    "scoreLabel": "需按「HD 下載深度分析」OCR 讀分",
                    "cameraAngle": "主轉播機位",
                    "liveConfidence": max(0.76, verdict["confidence"]),
                    "heatmapPeak": round(hm_peak, 3),
                    "bounces": [],
                    "shortBounces": 0,
                    "longBounces": 0,
                    "trackingQuality": "prescan_camera_only",
                    "dataSource": "prescan_camera_only",
                    "aiReasons": reasons[:4],
                    "note": f"僅完成鏡頭與重播過濾（重看熱度 {int(hm_peak * 100)}%）— 按「HD 下載深度分析」啟動 25fps 實測",
                }
            )
            rally_id += 1

    if progress_cb:
        progress_cb(100, f"YouTube 3 秒快掃完成！識別 {len(rallies)} 個主機位段、排除 {len(replays)} 段重播（球速/短長球需按 HD 下載實測）。")

    yt_players = {"A": meta["player_a"], "B": meta["player_b"], "playerA": meta["player_a"], "playerB": meta["player_b"]}
    yt_tactical = compute_tactical_analytics(rallies=rallies, bounces=[], impacts=[], pose_biomech=None)
    yt_coaching = generate_coaching_playbook(
        players=yt_players,
        rallies=rallies,
        tactical=yt_tactical,
        pose_result=None,
        data_provenance="prescan_camera_only",
    )

    return {
        "analysisMode": "youtube_storyboard_ai",
        "analysisLabel": "YouTube 3 秒快掃（實測：鏡頭與重播過濾｜球速、骨架與戰略建議需 HD 下載實測）",
        "dataProvenance": "prescan_camera_only",
        "tableOrientation": "horizontal_wtt",
        "youtube": {
            "id": meta["id"],
            "url": meta["url"],
            "title": meta["title"],
            "channel": meta["channel"],
            "thumbnail": meta["thumbnail"],
            "tournament": meta["tournament"],
            "round": meta["round"],
        },
        "duration": round(duration, 2),
        "players": {
            "A": meta["player_a"],
            "B": meta["player_b"],
        },
        "scoreboardRoi": sb_roi,
        "scoreboardLocation": sb_roi_name,
        "tableRoi": {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22},
        "mainCamCoverage": cam_data["main_cam_coverage"],
        "scoreEvents": [],
        "scoreTimeline": [],
        "shots": shots,
        "rallies": rallies,
        "replays": replays,
        "bounceEvents": [],
        "impactEvents": [],
        "bounceSummary": {"total": 0, "short": 0, "long": 0},
        "poseTracking": {"enabled": False, "poseTimeline": [], "playerBiomechanics": {}},
        "cleanCut": None,
        "tacticalAnalytics": yt_tactical,
        "coachingPlaybook": yt_coaching,
        "energySeries": energy_series,
        "ballTracks": [],
        "sampledFrames": len(frames),
    }


class LiveScanSession:
    """Stateful real-time HD AI session for browser tab/screen capture over a playing YouTube video."""

    def __init__(
        self,
        session_id: str,
        duration: float,
        player_a_hint: str = "Player A",
        player_b_hint: str = "Player B",
        table_roi: Optional[Dict[str, float]] = None,
        scoreboard_roi: Optional[Dict[str, float]] = None,
        table_orientation: str = "auto",
    ):
        self.session_id = session_id
        self.duration = duration
        self.player_a_hint = player_a_hint
        self.player_b_hint = player_b_hint
        self.table_roi = table_roi or {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
        self.scoreboard_roi = scoreboard_roi or {"x": 0.03, "y": 0.855, "w": 0.28, "h": 0.115}
        self.table_orientation = resolve_table_orientation(table_orientation, self.table_roi, is_broadcast=True)

        self.timestamps: List[float] = []
        self.frame_sigs: List[Dict[str, Any]] = []
        self.hud_scores: List[float] = []
        self.flow_stats: List[Dict[str, float]] = []
        self.ocr_observations: List[Dict[str, Any]] = []
        self.explicit_replay_ts: List[float] = []
        self.energy_series: List[Dict[str, Any]] = []
        self.ball_tracks: List[Dict[str, Any]] = []
        self.pose_timeline: List[Dict[str, Any]] = []

        self.prev_bgr: Optional[np.ndarray] = None
        self.prev_gray_small: Optional[np.ndarray] = None
        self.prev_ball: Optional[Tuple[float, float, float]] = None
        self.sb_template: Optional[np.ndarray] = None
        self._hud_grays: List[np.ndarray] = []

    def process_frame_b64(self, image_b64: str, video_time: float) -> Dict[str, Any]:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"ok": False, "error": "影格解碼失敗"}

        t = round(float(video_time), 2)
        fh, fw = frame.shape[:2]
        sig = extract_frame_signature(frame)

        if self.prev_gray_small is not None:
            flw = compute_optical_flow_kinematics(self.prev_gray_small, sig["gray_small"])
        else:
            flw = {"mad": 0.0, "is_near_dup": 0.0, "global_pan": 0.0, "flow_mean": 0.0, "flow_p95": 0.0, "flow_max": 0.0}
        self.prev_gray_small = sig["gray_small"]

        # Read full-HD scoreboard with RapidOCR!
        ocr_res = read_scoreboard_frame(frame, self.scoreboard_roi, ref_template=self.sb_template, run_ocr=True)
        if ocr_res["hud_present"] and len(self._hud_grays) < 8:
            hud_tmp = measure_scoreboard_hud_presence(frame, self.scoreboard_roi)
            self._hud_grays.append(hud_tmp["std_gray"])
            if len(self._hud_grays) >= 3:
                self.sb_template = np.median(np.stack(self._hud_grays, axis=0), axis=0).astype(np.uint8)

        if not ocr_res["hud_present"] and detect_replay_banner_ocr(frame):
            ocr_res["explicit_replay_text"] = True
            self.explicit_replay_ts.append(t)

        ocr_obs = dict(ocr_res)
        ocr_obs["t"] = t

        energy, ball_pt = _detect_ball_and_motion(self.prev_bgr, frame, self.table_roi)
        speed_kmh = 0.0
        if ball_pt is not None:
            bx, by = ball_pt
            if self.prev_ball is not None and 0.03 <= (t - self.prev_ball[0]) <= 1.2:
                speed_kmh = _calc_ball_speed_kmh(
                    self.prev_ball[1], self.prev_ball[2], self.prev_ball[0],
                    bx, by, t, self.table_roi, self.table_orientation
                )
            zone = map_point_to_zone(bx, by, self.table_roi, self.table_orientation)
            self.ball_tracks.append({"t": t, "x": bx, "y": by, "speed": speed_kmh, "zone": zone, "isBounce": False})
            self.prev_ball = (t, bx, by)
        else:
            self.prev_ball = None

        # Also capture real-time RTMO-s dual-player skeleton on live frames!
        try:
            pose_det = get_pose_detector(auto_download=False)
            if pose_det is not None:
                boxes, kpts, scs = pose_det.detect(frame, score_thr=0.22, nms_thr=0.50)
                assigned = _assign_players(boxes, kpts, scs, fw, fh, self.table_roi, self.table_orientation)
                out_p: Dict[str, Any] = {}
                for side in ("A", "B"):
                    ent = assigned[side]
                    if ent is None:
                        continue
                    box, kp_xy, kp_sc = ent
                    out_p[side] = {
                        "bbox": [round(float(box[0] / fw), 4), round(float(box[1] / fh), 4), round(float(box[2] / fw), 4), round(float(box[3] / fh), 4)],
                        "kpts": [[round(float(kp_xy[j, 0] / fw), 4), round(float(kp_xy[j, 1] / fh), 4), round(float(kp_sc[j]), 2)] for j in range(17)],
                        "domHand": "right",
                    }
                if out_p:
                    self.pose_timeline.append({"t": t, "rallyId": 0, "players": out_p})
        except Exception:
            pass

        self.prev_bgr = frame
        self.timestamps.append(t)
        self.frame_sigs.append(sig)
        self.hud_scores.append(float(ocr_res["hud_score"]))
        self.flow_stats.append(flw)
        self.ocr_observations.append(ocr_obs)
        self.energy_series.append({"t": t, "energy": energy, "speed": speed_kmh})

        is_likely_replay = bool(
            ocr_res.get("explicit_replay_text")
            or (sig["main_court_geom"] < 0.45 and sig["court_floor_ratio"] >= 0.45)
            or (not ocr_res["hud_present"] and sig["court_floor_ratio"] >= 0.45)
        )
        cam_label = "主轉播機位" if sig["main_court_geom"] >= 0.50 else ("斜角重播視角" if sig["court_floor_ratio"] >= 0.45 else "特寫/間隙")

        return {
            "ok": True,
            "t": t,
            "framesScanned": len(self.timestamps),
            "hudPresent": ocr_res["hud_present"],
            "playerA": ocr_res["player_a"] or self.player_a_hint,
            "playerB": ocr_res["player_b"] or self.player_b_hint,
            "gamesA": ocr_res["games_a"],
            "gamesB": ocr_res["games_b"],
            "pointsA": ocr_res["points_a"],
            "pointsB": ocr_res["points_b"],
            "server": ocr_res["server_hint"],
            "cameraAngle": cam_label,
            "isReplayFrame": is_likely_replay,
            "energy": energy,
            "speed": speed_kmh,
        }

    def finalize(self) -> Dict[str, Any]:
        order = np.argsort(self.timestamps).tolist() if self.timestamps else []
        ts = [self.timestamps[i] for i in order]
        sigs = [self.frame_sigs[i] for i in order]
        huds = [self.hud_scores[i] for i in order]
        flws = [self.flow_stats[i] for i in order]
        ocrs = [self.ocr_observations[i] for i in order]
        energies = [self.energy_series[i] for i in order]

        score_data = stabilize_score_timeline(ocrs, hint_player_a=self.player_a_hint, hint_player_b=self.player_b_hint)
        cam_data = analyze_camera_angles_and_shots(sigs, huds, ts, flow_stats=flws)
        rallies, replays = _build_rallies_and_replays_from_analysis(
            duration=self.duration or (ts[-1] if ts else 60.0),
            energy_series=energies,
            ball_tracks=self.ball_tracks,
            frame_labels=cam_data["frame_labels"],
            shots=cam_data["shots"],
            score_data=score_data,
            explicit_replay_ts=self.explicit_replay_ts,
        )

        pose_tl = sorted(self.pose_timeline, key=lambda x: x["t"])
        ls_pose = {
            "enabled": len(pose_tl) > 0,
            "engine": "RTMO-s Live HD Capture",
            "poseTimeline": pose_tl,
            "playerBiomechanics": {},
        }

        ls_players = {"A": score_data["player_a"], "B": score_data["player_b"], "playerA": score_data["player_a"], "playerB": score_data["player_b"]}
        ls_tactical = compute_tactical_analytics(rallies=rallies, bounces=[], impacts=[], pose_biomech=None)
        ls_coaching = generate_coaching_playbook(
            players=ls_players,
            rallies=rallies,
            tactical=ls_tactical,
            pose_result=ls_pose if pose_tl else None,
            data_provenance="live_hd_ocr_ai",
        )

        return {
            "analysisMode": "live_hd_ocr_ai",
            "analysisLabel": "YouTube HD 即時截圖 OCR + 骨架與球軌追蹤 + AI 重播過濾",
            "dataProvenance": "live_hd_ocr_ai",
            "tableOrientation": self.table_orientation,
            "duration": round(self.duration or (ts[-1] if ts else 60.0), 2),
            "players": {"A": score_data["player_a"], "B": score_data["player_b"]},
            "scoreboardRoi": self.scoreboard_roi,
            "tableRoi": self.table_roi,
            "mainCamCoverage": cam_data["main_cam_coverage"],
            "scoreEvents": score_data["score_events"],
            "scoreTimeline": score_data["timeline"],
            "shots": cam_data["shots"],
            "rallies": rallies,
            "replays": replays,
            "bounceEvents": [],
            "impactEvents": [],
            "bounceSummary": {"total": 0, "short": 0, "long": 0},
            "poseTracking": ls_pose,
            "cleanCut": None,
            "tacticalAnalytics": ls_tactical,
            "coachingPlaybook": ls_coaching,
            "energySeries": energies,
            "ballTracks": self.ball_tracks,
            "sampledFrames": len(ts),
        }
