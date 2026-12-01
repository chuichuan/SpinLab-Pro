"""Generates a realistic 720p WTT Multi-Angle Broadcast MP4 for end-to-end AI verification & interactive demo.

Includes:
  - Main broadcast symmetrical court camera with realistic WTT bottom-left scoreboard
    ('WANG CHUQIN' vs 'LIN YUN-JU', Games 2-1, Points 6-5 -> 11-8 -> Games 3-1)
  - Moving players & high-speed white 40+ ball trajectories
  - Two realistic slow-motion replays (diagonal low camera angle, WTT crimson wipe transitions,
    0.3x frame-duplicated slow-motion flow, hidden scoreboard & 'WTT REPLAY' graphic)
  - Player reaction close-up shots between points
"""

from __future__ import annotations

import math
import os
import subprocess
from typing import Dict, List, Tuple

import cv2
import numpy as np


# Scripted broadcast timeline (48 seconds total, 24 fps)
# Types: 'live_rally', 'pause_after_point', 'wipe', 'replay_hidden_hud', 'replay_badge', 'closeup'
TIMELINE_SCRIPT: List[Dict] = [
    # Rally 1: 6-5 -> 7-5 (Wang Chuqin serves & wins 3rd-ball attack)
    {"start": 0.0, "end": 3.2, "type": "live_rally", "games": (2, 1), "pts": (6, 5), "server": "A", "strokes": 3, "target_x": 0.68, "target_y": 0.42},
    {"start": 3.2, "end": 5.2, "type": "pause_after_point", "games": (2, 1), "pts": (7, 5), "server": "A"},

    # Rally 2: 7-5 -> 7-6 (Lin Yun-Ju receives & wins 6-stroke backhand rally)
    {"start": 5.2, "end": 9.4, "type": "live_rally", "games": (2, 1), "pts": (7, 5), "server": "A", "strokes": 6, "target_x": 0.34, "target_y": 0.40},
    {"start": 9.4, "end": 11.2, "type": "pause_after_point", "games": (2, 1), "pts": (7, 6), "server": "B"},

    # WTT Wipe + SLOW-MO REPLAY #1 (Diagonal low angle, Scoreboard HIDDEN!) -> AI MUST FILTER!
    {"start": 11.2, "end": 11.7, "type": "wipe", "games": (2, 1), "pts": (7, 6), "server": "B"},
    {"start": 11.7, "end": 15.7, "type": "replay_hidden_hud", "games": (2, 1), "pts": (7, 6), "server": "B"},
    {"start": 15.7, "end": 16.2, "type": "wipe", "games": (2, 1), "pts": (7, 6), "server": "B"},

    # Player close-up reaction
    {"start": 16.2, "end": 18.2, "type": "closeup", "games": (2, 1), "pts": (7, 6), "server": "B", "player": "B"},

    # Rally 3: 7-6 -> 8-6 (Lin serves, Wang wins 4th-ball receive counter)
    {"start": 18.2, "end": 21.4, "type": "live_rally", "games": (2, 1), "pts": (7, 6), "server": "B", "strokes": 4, "target_x": 0.50, "target_y": 0.48},
    {"start": 21.4, "end": 23.2, "type": "pause_after_point", "games": (2, 1), "pts": (8, 6), "server": "B"},

    # Rally 4: 8-6 -> 8-7 (Lin serves & wins 3rd-ball Chikita flick)
    {"start": 23.2, "end": 26.2, "type": "live_rally", "games": (2, 1), "pts": (8, 6), "server": "B", "strokes": 3, "target_x": 0.32, "target_y": 0.50},
    {"start": 26.2, "end": 28.0, "type": "pause_after_point", "games": (2, 1), "pts": (8, 7), "server": "A"},

    # Rally 5: 8-7 -> 9-7 (Epic 8-stroke forehand topspin rally, Wang wins)
    {"start": 28.0, "end": 33.0, "type": "live_rally", "games": (2, 1), "pts": (8, 7), "server": "A", "strokes": 8, "target_x": 0.70, "target_y": 0.38},
    {"start": 33.0, "end": 34.8, "type": "pause_after_point", "games": (2, 1), "pts": (9, 7), "server": "A"},

    # WTT Wipe + SLOW-MO REPLAY #2 (Diagonal angle, frozen scoreboard + REPLAY badge!) -> AI MUST FILTER!
    {"start": 34.8, "end": 35.3, "type": "wipe", "games": (2, 1), "pts": (9, 7), "server": "A"},
    {"start": 35.3, "end": 39.5, "type": "replay_badge", "games": (2, 1), "pts": (9, 7), "server": "A"},
    {"start": 39.5, "end": 40.0, "type": "wipe", "games": (2, 1), "pts": (9, 7), "server": "A"},

    # Rally 6: 9-7 -> 10-7 (Game point rally! Wang wins)
    {"start": 40.0, "end": 43.2, "type": "live_rally", "games": (2, 1), "pts": (9, 7), "server": "A", "strokes": 5, "target_x": 0.52, "target_y": 0.41},
    {"start": 43.2, "end": 45.2, "type": "pause_after_point", "games": (2, 1), "pts": (10, 7), "server": "B"},

    # Close-up ending
    {"start": 45.2, "end": 47.5, "type": "closeup", "games": (2, 1), "pts": (10, 7), "server": "B", "player": "A"},
]


def _draw_wtt_scoreboard(img: np.ndarray, games: Tuple[int, int], pts: Tuple[int, int], server: str) -> None:
    """Draw a sharp, realistic WTT 2026 bottom-left broadcast scoreboard."""
    h, w = img.shape[:2]
    x0, y0 = int(w * 0.035), int(h * 0.862)
    bw, bh = int(w * 0.27), int(h * 0.102)
    mid_y = y0 + bh // 2

    # Main dark charcoal box
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (20, 22, 28), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (70, 76, 92), 1)
    cv2.line(img, (x0, mid_y), (x0 + bw, mid_y), (55, 60, 72), 1)

    # Crimson/Red WTT Games column
    gx0 = x0 + int(bw * 0.69)
    gx1 = x0 + int(bw * 0.84)
    cv2.rectangle(img, (gx0, y0), (gx1, y0 + bh), (42, 22, 198), -1)

    # Crisp White Points column
    px0 = gx1 + 1
    px1 = x0 + bw
    cv2.rectangle(img, (px0, y0), (px1, y0 + bh), (242, 244, 248), -1)
    cv2.line(img, (px0, mid_y), (px1, mid_y), (185, 190, 200), 1)

    # Player names (Row A & Row B)
    cv2.putText(img, "WANG CHUQIN", (x0 + 12, y0 + int(bh * 0.37)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 247, 250), 2, cv2.LINE_AA)
    cv2.putText(img, "LIN YUN-JU", (x0 + 12, y0 + int(bh * 0.86)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 247, 250), 2, cv2.LINE_AA)

    # Active Server Indicator (bright gold dot beside active server)
    dot_x = gx0 - 14
    dot_y = y0 + int(bh * (0.26 if server == "A" else 0.76))
    cv2.circle(img, (dot_x, dot_y), 5, (0, 215, 255), -1)

    # Games numbers (white on crimson)
    cv2.putText(img, str(games[0]), (gx0 + 16, y0 + int(bh * 0.39)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, str(games[1]), (gx0 + 16, y0 + int(bh * 0.88)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    # Points numbers (dark on white)
    p0_off = 10 if pts[0] >= 10 else 17
    p1_off = 10 if pts[1] >= 10 else 17
    cv2.putText(img, str(pts[0]), (px0 + p0_off, y0 + int(bh * 0.39)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (18, 20, 26), 2, cv2.LINE_AA)
    cv2.putText(img, str(pts[1]), (px0 + p1_off, y0 + int(bh * 0.88)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (18, 20, 26), 2, cv2.LINE_AA)


def _draw_main_broadcast_scene(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render realistic WTT Singapore Smash symmetrical main broadcast camera."""
    h, w = img.shape[:2]

    # Top stadium crowd dark red bokeh (0..22% height)
    img[: int(h * 0.22), :] = (28, 18, 52)
    rng = np.random.default_rng(42)
    for _ in range(45):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(5, int(h * 0.17)))
        rad = int(rng.integers(6, 18))
        cv2.circle(img, (cx, cy), rad, (42, 24, 95), -1)

    # Horizontal LED sponsor barrier (18%..26% height)
    cv2.rectangle(img, (0, int(h * 0.18)), (w, int(h * 0.26)), (46, 48, 56), -1)
    cv2.line(img, (0, int(h * 0.26)), (w, int(h * 0.26)), (220, 224, 232), 2)
    cv2.putText(img, "WTT SINGAPORE SMASH 2026   |   INFINITY ARENA", (int(w * 0.24), int(h * 0.235)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (220, 225, 235), 2, cv2.LINE_AA)

    # Matte slate-grey WTT court floor (26%..100% height)
    img[int(h * 0.26) :, :] = (118, 114, 112)
    # Subtle court boundary white lines
    cv2.line(img, (int(w * 0.08), int(h * 0.26)), (int(w * 0.02), h), (210, 212, 215), 2)
    cv2.line(img, (int(w * 0.92), int(h * 0.26)), (int(w * 0.98), h), (210, 212, 215), 2)

    # Symmetrical WTT Black/Red Table in Center
    tx0, tx1 = int(w * 0.34), int(w * 0.66)
    ty0, ty1 = int(h * 0.41), int(h * 0.63)
    top_inset = 22
    table_poly = np.array(
        [[tx0 + top_inset, ty0], [tx1 - top_inset, ty0], [tx1, ty1], [tx0, ty1]], dtype=np.int32
    )
    # Red WTT under-frame legs
    cv2.rectangle(img, (tx0 + 28, ty1), (tx1 - 28, ty1 + 52), (45, 28, 175), -1)
    cv2.fillPoly(img, [table_poly], (44, 48, 54))
    cv2.polylines(img, [table_poly], True, (240, 242, 246), 3, cv2.LINE_AA)
    # Center net line (vertical in side-broadcast view or horizontal net)
    cv2.line(img, (w // 2, ty0 - 12), (w // 2, ty1 + 4), (228, 232, 238), 3)

    # Animated Players & Ball
    is_live = seg["type"] == "live_rally"
    if is_live:
        prog = (t - seg["start"]) / max(0.2, seg["end"] - seg["start"])
        strokes = seg.get("strokes", 4)
        phase_ang = prog * strokes * math.pi
        # Left player (Wang Chuqin - dark jersey, yellow headband)
        lx = int(w * (0.24 + 0.04 * math.sin(phase_ang * 0.7)))
        ly = int(h * (0.52 + 0.06 * math.cos(phase_ang * 0.9)))
        # Right player (Lin Yun-Ju - magenta jersey)
        rx = int(w * (0.76 - 0.04 * math.cos(phase_ang * 0.8)))
        ry = int(h * (0.52 - 0.05 * math.sin(phase_ang * 0.7)))
    else:
        lx, ly = int(w * 0.22), int(h * 0.56)
        rx, ry = int(w * 0.78), int(h * 0.56)

    # Draw Player A (left)
    cv2.rectangle(img, (lx - 18, ly - 15), (lx + 18, ly + 42), (35, 32, 42), -1)
    cv2.circle(img, (lx, ly - 32), 14, (175, 198, 224), -1)
    cv2.rectangle(img, (lx - 14, ly - 40), (lx + 14, ly - 34), (40, 225, 240), -1)  # yellow headband!

    # Draw Player B (right)
    cv2.rectangle(img, (rx - 18, ry - 15), (rx + 18, ry + 42), (145, 36, 178), -1)
    cv2.circle(img, (rx, ry - 32), 14, (175, 198, 224), -1)

    # High-speed white 40+ ball bouncing cleanly inside table ROI during live rallies
    if is_live:
        prog = (t - seg["start"]) / max(0.2, seg["end"] - seg["start"])
        strokes = seg.get("strokes", 4)
        cycle = (prog * strokes) % 2.0
        p = cycle if cycle < 1.0 else (2.0 - cycle)
        bx = int(w * (0.29 + 0.42 * p))
        arc = abs(math.sin(p * math.pi))
        by = int(h * (0.52 - 0.14 * arc + 0.04 * math.sin(prog * 11.0)))
        cv2.circle(img, (bx, by), 7, (255, 255, 255), -1)
        cv2.circle(img, (bx, by), 9, (220, 245, 255), 1)

    _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])


def _draw_diagonal_replay_scene(img: np.ndarray, t: float, seg: Dict, show_badge: bool) -> None:
    """Render diagonal low-angle slow-motion replay camera (with camera pan + frame duplication feel)."""
    h, w = img.shape[:2]
    # Simulate 0.33x slow-motion stepped time (duplicates frames every 3rd frame like real broadcast slo-mo!)
    stepped_t = math.floor((t - seg["start"]) * 4.5) / 4.5
    pan_x = int(42 * math.sin(stepped_t * 0.65))

    # Diagonal stadium background (dark red/black top-left to mid-right)
    img[:] = (22, 16, 36)
    floor_poly = np.array(
        [[0, int(h * 0.46)], [w, int(h * 0.24)], [w, h], [0, h]], dtype=np.int32
    )
    cv2.fillPoly(img, [floor_poly], (108, 106, 108))

    # Strongly angled DIAGONAL table (completely different geometry from main broadcast cam!)
    diag_table = np.array(
        [
            [int(w * 0.26) + pan_x, int(h * 0.56)],
            [int(w * 0.64) + pan_x, int(h * 0.42)],
            [int(w * 0.82) + pan_x, int(h * 0.58)],
            [int(w * 0.44) + pan_x, int(h * 0.76)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [diag_table + np.array([[0, 48]])], (38, 22, 170))
    cv2.fillPoly(img, [diag_table], (38, 42, 48))
    cv2.polylines(img, [diag_table], True, (242, 244, 248), 3, cv2.LINE_AA)

    # Slow-motion foreground player sweeping diagonally
    px = int(w * 0.30 + pan_x + 35 * math.sin(stepped_t * 0.9))
    py = int(h * 0.62)
    cv2.rectangle(img, (px - 32, py - 35), (px + 32, py + 85), (30, 28, 38), -1)
    cv2.circle(img, (px, py - 62), 24, (175, 198, 224), -1)

    # Slow-moving ball arc
    bx = int(w * (0.42 + 0.25 * (stepped_t % 1.8) / 1.8) + pan_x)
    by = int(h * (0.48 - 0.08 * math.sin(stepped_t * 2.2)))
    cv2.circle(img, (bx, by), 8, (255, 255, 255), -1)

    if show_badge:
        # Keep frozen scoreboard + top-right 'WTT REPLAY' badge (tests both frozen-HUD & OCR badge!)
        _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])
        cv2.rectangle(img, (int(w * 0.76), int(h * 0.05)), (int(w * 0.95), int(h * 0.12)), (180, 25, 95), -1)
        cv2.putText(img, "WTT REPLAY", (int(w * 0.78), int(h * 0.10)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_wipe_frame(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render bright WTT crimson/magenta full-frame graphic transition wipe."""
    h, w = img.shape[:2]
    prog = (t - seg["start"]) / max(0.05, seg["end"] - seg["start"])
    img[:] = (110, 20, 230)  # vibrant WTT crimson-magenta flash
    stripe_x = int(w * prog)
    cv2.rectangle(img, (max(0, stripe_x - 160), 0), (min(w, stripe_x + 160), h), (245, 245, 255), -1)
    cv2.putText(img, "WTT", (w // 2 - 90, h // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (20, 18, 35), 5, cv2.LINE_AA)


def _draw_closeup_frame(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render player reaction close-up with dark red arena bokeh."""
    h, w = img.shape[:2]
    img[:] = (22, 14, 58)
    rng = np.random.default_rng(77)
    for _ in range(35):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rad = int(rng.integers(25, 65))
        cv2.circle(img, (cx, cy), rad, (36, 18, 108), -1)
    # Player upper torso & face close-up
    sway = int(14 * math.sin(t * 2.1))
    jersey = (35, 32, 46) if seg.get("player") == "A" else (155, 38, 182)
    cv2.ellipse(img, (w // 2 + sway, int(h * 0.85)), (210, 190), 0, 180, 360, jersey, -1)
    cv2.circle(img, (w // 2 + sway, int(h * 0.44)), 92, (172, 195, 222), -1)
    if seg.get("player") == "A":
        cv2.rectangle(img, (w // 2 - 86 + sway, int(h * 0.35)), (w // 2 + 86 + sway, int(h * 0.39)), (35, 225, 245), -1)
    _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])


def ensure_wtt_demo_video(output_path: str) -> str:
    """Create the 720p H.264 WTT broadcast demo video if not already generated."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 100_000:
        return output_path

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    raw_avi = output_path + ".raw.mp4"
    w, h, fps = 1280, 720, 24
    total_sec = TIMELINE_SCRIPT[-1]["end"]
    total_frames = int(round(total_sec * fps))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_avi, fourcc, fps, (w, h))

    for f_idx in range(total_frames):
        t = f_idx / fps
        seg = TIMELINE_SCRIPT[-1]
        for s in TIMELINE_SCRIPT:
            if s["start"] <= t < s["end"]:
                seg = s
                break

        frame = np.zeros((h, w, 3), dtype=np.uint8)
        st = seg["type"]
        if st in ("live_rally", "pause_after_point"):
            _draw_main_broadcast_scene(frame, t, seg)
        elif st == "replay_hidden_hud":
            _draw_diagonal_replay_scene(frame, t, seg, show_badge=False)
        elif st == "replay_badge":
            _draw_diagonal_replay_scene(frame, t, seg, show_badge=True)
        elif st == "wipe":
            _draw_wipe_frame(frame, t, seg)
        else:
            _draw_closeup_frame(frame, t, seg)
        writer.write(frame)

    writer.release()

    # Re-encode to browser-native H.264 (avc1) + faststart for smooth HTML5 <video> streaming & scrubbing
    import sys

    extra_kwargs = {}
    if sys.platform == "win32":
        extra_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            raw_avi,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path,
        ],
        check=True,
        **extra_kwargs,
    )
    if os.path.exists(raw_avi):
        os.remove(raw_avi)
    return output_path


if __name__ == "__main__":
    out = ensure_wtt_demo_video("/home/antigravity/spinlab-pro/cache/videos/wtt_demo_broadcast.mp4")
    print("Generated:", out, os.path.getsize(out), "bytes")
