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
# Each live_rally specifies per-stroke target bounces in normalized table coords (rx in 0..1, ry in 0..1):
#   - Horizontal WTT table spans x: 0.34..0.66, y: 0.41..0.63, center net at rx = 0.50
#   - Short balls bounce near the net (|rx - 0.50| < 0.25, e.g., rx in 0.36..0.44 or 0.56..0.64)
#   - Long balls bounce near baselines (|rx - 0.50| >= 0.25, e.g., rx in 0.08..0.20 or 0.80..0.92)
TIMELINE_SCRIPT: List[Dict] = [
    # Rally 1: 6-5 -> 7-5 (Wang serves short to middle, Lin pushes short, Wang attacks deep BH corner -> 3 strokes)
    {
        "start": 0.0, "end": 3.2, "type": "live_rally", "games": (2, 1), "pts": (6, 5), "server": "A", "strokes": 3,
        "shot_plan": [
            {"from_side": "L", "bounce_rx": 0.61, "bounce_ry": 0.50, "arc": 0.11},  # 中路短 (serve short)
            {"from_side": "R", "bounce_rx": 0.39, "bounce_ry": 0.78, "arc": 0.10},  # 正手短 (push short)
            {"from_side": "L", "bounce_rx": 0.87, "bounce_ry": 0.82, "arc": 0.09},  # 反手長 (3rd-ball attack)
        ],
    },
    {"start": 3.2, "end": 5.2, "type": "pause_after_point", "games": (2, 1), "pts": (7, 5), "server": "A"},

    # Rally 2: 7-5 -> 7-6 (Lin receives short backhand & wins 6-stroke rally mixing short & long)
    {
        "start": 5.2, "end": 9.4, "type": "live_rally", "games": (2, 1), "pts": (7, 5), "server": "A", "strokes": 6,
        "shot_plan": [
            {"from_side": "L", "bounce_rx": 0.62, "bounce_ry": 0.78, "arc": 0.11},  # 反手短
            {"from_side": "R", "bounce_rx": 0.15, "bounce_ry": 0.22, "arc": 0.12},  # 反手長 (Chiquita deep)
            {"from_side": "L", "bounce_rx": 0.86, "bounce_ry": 0.50, "arc": 0.10},  # 中路長
            {"from_side": "R", "bounce_rx": 0.14, "bounce_ry": 0.78, "arc": 0.11},  # 正手長
            {"from_side": "L", "bounce_rx": 0.84, "bounce_ry": 0.22, "arc": 0.10},  # 正手長
            {"from_side": "R", "bounce_rx": 0.16, "bounce_ry": 0.20, "arc": 0.09},  # 反手長 (winner)
        ],
    },
    {"start": 9.4, "end": 11.2, "type": "pause_after_point", "games": (2, 1), "pts": (7, 6), "server": "B"},

    # WTT Wipe + SLOW-MO REPLAY #1 (Diagonal low angle, Scoreboard HIDDEN!) -> Categorized as 04_REPLAY慢動作重播
    {"start": 11.2, "end": 11.7, "type": "wipe", "games": (2, 1), "pts": (7, 6), "server": "B"},
    {"start": 11.7, "end": 15.7, "type": "replay_hidden_hud", "games": (2, 1), "pts": (7, 6), "server": "B"},
    {"start": 15.7, "end": 16.2, "type": "wipe", "games": (2, 1), "pts": (7, 6), "server": "B"},

    # Player close-up reaction -> Categorized as 06_選手特寫反應
    {"start": 16.2, "end": 18.2, "type": "closeup", "games": (2, 1), "pts": (7, 6), "server": "B", "player": "B"},

    # Eye-Level Table-Height Serve Cam #1 (Lin Yun-Ju preparing serve) -> Categorized as 02_選手發球平視視角
    {"start": 18.2, "end": 20.6, "type": "serve_eye_level", "games": (2, 1), "pts": (7, 6), "server": "B", "player": "B"},

    # Rally 3: 7-6 -> 8-6 (Short-game battle! Lin serves short, Wang drops short x2 & wins short middle -> 4 strokes)
    {
        "start": 20.6, "end": 23.8, "type": "live_rally", "games": (2, 1), "pts": (7, 6), "server": "B", "strokes": 4,
        "shot_plan": [
            {"from_side": "R", "bounce_rx": 0.38, "bounce_ry": 0.76, "arc": 0.11},  # 正手短 (serve short)
            {"from_side": "L", "bounce_rx": 0.60, "bounce_ry": 0.22, "arc": 0.10},  # 正手短 (drop short)
            {"from_side": "R", "bounce_rx": 0.40, "bounce_ry": 0.50, "arc": 0.10},  # 中路短 (push short)
            {"from_side": "L", "bounce_rx": 0.62, "bounce_ry": 0.50, "arc": 0.09},  # 中路短 (flick winner)
        ],
    },
    {"start": 23.8, "end": 25.6, "type": "pause_after_point", "games": (2, 1), "pts": (8, 6), "server": "B"},

    # Live Oblique / Side-Court Angle (1.0x real-time, HUD ON) -> Categorized as 03_斜面側拍視角
    {"start": 25.6, "end": 28.0, "type": "oblique_side", "games": (2, 1), "pts": (8, 6), "server": "B"},

    # Rally 4: 8-6 -> 8-7 (Short serve + short drop + sharp short flick -> 3 strokes)
    {
        "start": 28.0, "end": 31.0, "type": "live_rally", "games": (2, 1), "pts": (8, 6), "server": "B", "strokes": 3,
        "shot_plan": [
            {"from_side": "R", "bounce_rx": 0.38, "bounce_ry": 0.22, "arc": 0.11},  # 反手短
            {"from_side": "L", "bounce_rx": 0.62, "bounce_ry": 0.78, "arc": 0.10},  # 反手短
            {"from_side": "R", "bounce_rx": 0.36, "bounce_ry": 0.78, "arc": 0.09},  # 正手短 (winner)
        ],
    },
    {"start": 31.0, "end": 32.8, "type": "pause_after_point", "games": (2, 1), "pts": (8, 7), "server": "A"},

    # Eye-Level Serve Cam #2 (Wang Chuqin preparing serve) -> Categorized as 02_選手發球平視視角
    {"start": 32.8, "end": 35.0, "type": "serve_eye_level", "games": (2, 1), "pts": (8, 7), "server": "A", "player": "A"},

    # Rally 5: 8-7 -> 9-7 (Epic 8-stroke deep topspin rally, Wang wins)
    {
        "start": 35.0, "end": 40.0, "type": "live_rally", "games": (2, 1), "pts": (8, 7), "server": "A", "strokes": 8,
        "shot_plan": [
            {"from_side": "L", "bounce_rx": 0.60, "bounce_ry": 0.50, "arc": 0.11},  # 中路短 (serve)
            {"from_side": "R", "bounce_rx": 0.14, "bounce_ry": 0.80, "arc": 0.11},  # 正手長 (deep push)
            {"from_side": "L", "bounce_rx": 0.88, "bounce_ry": 0.20, "arc": 0.12},  # 正手長 (loop)
            {"from_side": "R", "bounce_rx": 0.12, "bounce_ry": 0.20, "arc": 0.11},  # 反手長 (counter)
            {"from_side": "L", "bounce_rx": 0.88, "bounce_ry": 0.80, "arc": 0.12},  # 反手長
            {"from_side": "R", "bounce_rx": 0.14, "bounce_ry": 0.50, "arc": 0.11},  # 中路長
            {"from_side": "L", "bounce_rx": 0.86, "bounce_ry": 0.22, "arc": 0.12},  # 正手長
            {"from_side": "R", "bounce_rx": 0.15, "bounce_ry": 0.78, "arc": 0.11},  # 正手長
        ],
    },
    {"start": 40.0, "end": 41.8, "type": "pause_after_point", "games": (2, 1), "pts": (9, 7), "server": "A"},

    # WTT Wipe + SLOW-MO REPLAY #2 (Diagonal angle, frozen scoreboard + REPLAY badge!) -> Categorized as 04_REPLAY慢動作重播
    {"start": 41.8, "end": 42.3, "type": "wipe", "games": (2, 1), "pts": (9, 7), "server": "A"},
    {"start": 42.3, "end": 46.5, "type": "replay_badge", "games": (2, 1), "pts": (9, 7), "server": "A"},
    {"start": 46.5, "end": 47.0, "type": "wipe", "games": (2, 1), "pts": (9, 7), "server": "A"},

    # Dynamic Crane/Jib Arena Panning Shot (smooth global camera sweep) -> Categorized as 05_動態運鏡跟拍
    {"start": 47.0, "end": 49.4, "type": "camera_pan", "games": (2, 1), "pts": (9, 7), "server": "A"},

    # Rally 6: 9-7 -> 10-7 (Game point rally! Fast long serve + 5-stroke exchange, Wang wins)
    {
        "start": 49.4, "end": 52.6, "type": "live_rally", "games": (2, 1), "pts": (9, 7), "server": "A", "strokes": 5,
        "shot_plan": [
            {"from_side": "L", "bounce_rx": 0.86, "bounce_ry": 0.50, "arc": 0.10},  # 中路長 (fast long serve)
            {"from_side": "R", "bounce_rx": 0.16, "bounce_ry": 0.22, "arc": 0.11},  # 反手長
            {"from_side": "L", "bounce_rx": 0.85, "bounce_ry": 0.78, "arc": 0.11},  # 反手長
            {"from_side": "R", "bounce_rx": 0.38, "bounce_ry": 0.76, "arc": 0.10},  # 正手短 (touch block)
            {"from_side": "L", "bounce_rx": 0.88, "bounce_ry": 0.22, "arc": 0.11},  # 正手長 (kill)
        ],
    },
    {"start": 52.6, "end": 54.6, "type": "pause_after_point", "games": (2, 1), "pts": (10, 7), "server": "B"},

    # Close-up ending -> Categorized as 06_選手特寫反應
    {"start": 54.6, "end": 56.8, "type": "closeup", "games": (2, 1), "pts": (10, 7), "server": "B", "player": "A"},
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

    # Helper to draw an anatomically proportioned athlete so real ONNX pose models (RTMO-s)
    # detect full 17-keypoint skeletons, hands, and red-rubber table tennis paddles!
    def _draw_athlete(
        canvas: np.ndarray,
        hip_x: int,
        hip_y: int,
        facing: int,  # +1 facing right (Player A), -1 facing left (Player B)
        jersey_bgr: Tuple[int, int, int],
        shorts_bgr: Tuple[int, int, int],
        headband: bool,
        swing_prog: float,  # -1 (backswing) .. 0 (neutral) .. +1 (contact/follow-through)
        target_y_off: float,
        scale: float = 1.0,
    ) -> None:
        skin = (168, 194, 224)
        shoe = (52, 58, 72)
        hair = (28, 24, 24)
        s = scale

        # Athletic knee-bent stance (ankles -> knees -> hips)
        l_hip = (int(hip_x - 14 * s), int(hip_y))
        r_hip = (int(hip_x + 14 * s), int(hip_y))
        l_knee = (int(l_hip[0] - 12 * s + facing * 8 * s), int(hip_y + 42 * s))
        r_knee = (int(r_hip[0] + 12 * s + facing * 10 * s), int(hip_y + 40 * s))
        l_ank = (int(l_knee[0] - 8 * s), int(hip_y + 84 * s))
        r_ank = (int(r_knee[0] + 8 * s), int(hip_y + 82 * s))

        # Calves + sneakers
        cv2.line(canvas, l_knee, l_ank, skin, int(11 * s), cv2.LINE_AA)
        cv2.line(canvas, r_knee, r_ank, skin, int(11 * s), cv2.LINE_AA)
        cv2.ellipse(canvas, (l_ank[0] + int(facing * 6 * s), l_ank[1] + 2), (int(13 * s), int(6 * s)), 0, 0, 360, shoe, -1)
        cv2.ellipse(canvas, (r_ank[0] + int(facing * 6 * s), r_ank[1] + 2), (int(13 * s), int(6 * s)), 0, 0, 360, shoe, -1)

        # Thighs / shorts
        cv2.line(canvas, l_hip, l_knee, shorts_bgr, int(17 * s), cv2.LINE_AA)
        cv2.line(canvas, r_hip, r_knee, shorts_bgr, int(17 * s), cv2.LINE_AA)
        cv2.ellipse(canvas, (hip_x, hip_y + int(4 * s)), (int(22 * s), int(14 * s)), 0, 0, 360, shorts_bgr, -1)

        # Torso leaning slightly forward toward table
        lean_x = int(facing * (12 + 8 * max(0.0, swing_prog)) * s)
        sh_cx = hip_x + lean_x
        sh_cy = int(hip_y - 54 * s)
        l_sh = (int(sh_cx - 19 * s), sh_cy)
        r_sh = (int(sh_cx + 19 * s), sh_cy)
        torso_poly = np.array(
            [
                [l_sh[0] - int(4 * s), l_sh[1] - int(4 * s)],
                [r_sh[0] + int(4 * s), r_sh[1] - int(4 * s)],
                [r_hip[0] + int(5 * s), r_hip[1] + int(4 * s)],
                [l_hip[0] - int(5 * s), l_hip[1] + int(4 * s)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [torso_poly], jersey_bgr)

        # Neck + Head + Hair
        head_c = (sh_cx + int(facing * 4 * s), int(sh_cy - 24 * s))
        cv2.line(canvas, (sh_cx, sh_cy), (head_c[0], head_c[1] + int(10 * s)), skin, int(11 * s), cv2.LINE_AA)
        cv2.circle(canvas, head_c, int(17 * s), skin, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (head_c[0], head_c[1] - int(6 * s)), (int(17 * s), int(11 * s)), 0, 180, 360, hair, -1)
        if headband:
            cv2.rectangle(
                canvas,
                (head_c[0] - int(16 * s), head_c[1] - int(9 * s)),
                (head_c[0] + int(16 * s), head_c[1] - int(3 * s)),
                (35, 225, 245),
                -1,
            )

        # Non-playing (balance) arm
        off_sh = l_sh if facing > 0 else r_sh
        off_el = (int(off_sh[0] - facing * 14 * s), int(off_sh[1] + 24 * s))
        off_wr = (int(off_el[0] + facing * 12 * s), int(off_el[1] + 10 * s))
        cv2.line(canvas, off_sh, off_el, jersey_bgr, int(11 * s), cv2.LINE_AA)
        cv2.line(canvas, off_el, off_wr, skin, int(9 * s), cv2.LINE_AA)
        cv2.circle(canvas, off_wr, int(6 * s), skin, -1)

        # Playing arm (dynamic swing toward ball contact!)
        play_sh = r_sh if facing > 0 else l_sh
        el_x = int(play_sh[0] + facing * (14 + 22 * swing_prog) * s)
        el_y = int(play_sh[1] + (24 - 8 * swing_prog) * s + target_y_off * 0.25)
        wr_x = int(el_x + facing * (16 + 24 * swing_prog) * s)
        wr_y = int(el_y + (6 - 24 * swing_prog) * s + target_y_off * 0.35)
        cv2.line(canvas, play_sh, (el_x, el_y), jersey_bgr, int(11 * s), cv2.LINE_AA)
        cv2.line(canvas, (el_x, el_y), (wr_x, wr_y), skin, int(9 * s), cv2.LINE_AA)
        cv2.circle(canvas, (wr_x, wr_y), int(6 * s), skin, -1)

        # Vivid Red ITTF Table Tennis Paddle attached to playing hand
        ang = math.atan2(wr_y - el_y, wr_x - el_x)
        rk_x = int(wr_x + math.cos(ang) * 16 * s)
        rk_y = int(wr_y + math.sin(ang) * 16 * s)
        cv2.line(canvas, (wr_x, wr_y), (rk_x, rk_y), (75, 115, 165), int(5 * s), cv2.LINE_AA)  # wood handle
        blade_deg = math.degrees(ang) + (28 if facing > 0 else -28)
        cv2.ellipse(canvas, (rk_x, rk_y), (int(12 * s), int(9 * s)), blade_deg, 0, 360, (28, 32, 230), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (rk_x, rk_y), (int(12 * s), int(9 * s)), blade_deg, 0, 360, (18, 18, 22), 2, cv2.LINE_AA)

    # High-speed white 40+ ball with genuine 2-phase parabolic flight, table bounces & realistic spin kick!
    is_live = seg["type"] == "live_rally"
    swing_a, swing_b = 0.0, 0.0
    off_ya, off_yb = 0.0, 0.0
    lx, ly = int(w * 0.22), int(h * 0.56)
    rx, ry = int(w * 0.78), int(h * 0.56)
    bx, by, ground_y, draw_ball = 0, 0, 0, False
    cur_rx, cur_ry = 0.5, 0.5

    if is_live:
        prog = max(0.0, min(0.9999, (t - seg["start"]) / max(0.2, seg["end"] - seg["start"])))
        plan = seg.get("shot_plan") or []
        n_strokes = len(plan) if plan else max(1, seg.get("strokes", 4))
        s_float = prog * n_strokes
        s_idx = min(n_strokes - 1, int(s_float))
        u = s_float - s_idx  # 0.0 .. 1.0 within current stroke

        tw_px = float(tx1 - tx0)
        th_px = float(ty1 - ty0)

        def _shot_end_rx(shot: Dict) -> float:
            brx = float(shot["bounce_rx"])
            is_short = abs(brx - 0.5) < 0.25
            # Deep topspin loops kick past the baseline (large post-bounce dx -> kick_ratio > 1.05);
            # Short backspin pushes stay tight near the net (small post-bounce dx -> kick_ratio < 0.75).
            kick_dx = 0.14 if is_short else 0.34
            if shot["from_side"] == "L":
                return min(1.16, brx + kick_dx)
            return max(-0.16, brx - kick_dx)

        if plan:
            cur_shot = plan[s_idx]
            if s_idx == 0:
                start_rx = -0.05 if cur_shot["from_side"] == "L" else 1.05
                start_ry = 0.50
                h_start = 0.055 * h
            else:
                prev_shot = plan[s_idx - 1]
                start_rx = _shot_end_rx(prev_shot)
                start_ry = float(prev_shot["bounce_ry"])
                h_start = 0.068 * h

            bounce_rx = float(cur_shot["bounce_rx"])
            bounce_ry = float(cur_shot["bounce_ry"])
            is_short = abs(bounce_rx - 0.5) < 0.25
            end_rx = _shot_end_rx(cur_shot)
            end_ry = bounce_ry
            arc_h = float(cur_shot.get("arc", 0.10)) * h
            h_end = (0.072 if is_short else 0.058) * h

            # Topspin: arrives steadily over u=0..0.72, then kicks sharply over u=0.72..1.0 (vx_out > vx_in!)
            # Backspin short: arrives over u=0..0.58, then slows gently over u=0.58..1.0 (vx_out < vx_in!)
            u_bounce = 0.58 if is_short else 0.72
            if u <= u_bounce:
                q = u / u_bounce
                cur_rx = start_rx + (bounce_rx - start_rx) * q
                cur_ry = start_ry + (bounce_ry - start_ry) * q
                ball_height = h_start * (1.0 - q) + 4.0 * arc_h * q * (1.0 - q)
            else:
                r = (u - u_bounce) / (1.0 - u_bounce)
                cur_rx = bounce_rx + (end_rx - bounce_rx) * r
                cur_ry = bounce_ry + (end_ry - bounce_ry) * r
                ball_height = h_end * math.sin(r * math.pi * 0.58) + (0.034 if is_short else 0.018) * h * r * (1.0 - r)

            bx = int(round(tx0 + cur_rx * tw_px))
            ground_y = int(round(ty0 + cur_ry * th_px))
            by = int(round(ground_y - ball_height))
            draw_ball = True

            # Keep players slightly outside table endlines so their hands stay clear of table-edge bounces
            shooter = cur_shot["from_side"]
            if shooter == "L":
                swing_a = max(-0.8, 1.0 - u * 2.2)
                swing_b = -0.75 + 1.65 * max(0.0, (u - 0.45) / 0.55)
                lx = int(w * (0.21 + (0.03 if is_short else -0.02) * (1.0 - u)))
                ly = int(h * (0.48 + 0.10 * start_ry))
                rx = int(w * (0.79 - (0.04 if is_short else -0.02) * u))
                ry = int(h * (0.48 + 0.10 * bounce_ry))
                off_ya = (start_ry - 0.5) * 40.0
                off_yb = (bounce_ry - 0.5) * 40.0
            else:
                swing_b = max(-0.8, 1.0 - u * 2.2)
                swing_a = -0.75 + 1.65 * max(0.0, (u - 0.45) / 0.55)
                rx = int(w * (0.79 - (0.03 if is_short else -0.02) * (1.0 - u)))
                ry = int(h * (0.48 + 0.10 * start_ry))
                lx = int(w * (0.21 + (0.04 if is_short else -0.02) * u))
                ly = int(h * (0.48 + 0.10 * bounce_ry))
                off_yb = (start_ry - 0.5) * 40.0
                off_ya = (bounce_ry - 0.5) * 40.0
        else:
            cycle = (prog * n_strokes) % 2.0
            p = cycle if cycle < 1.0 else (2.0 - cycle)
            bx = int(w * (0.29 + 0.42 * p))
            by = int(h * (0.52 - 0.14 * abs(math.sin(p * math.pi))))
            ground_y = int(h * 0.52)
            draw_ball = True

    # Draw Players behind/beside table, then ball on top
    _draw_athlete(img, lx, ly, +1, (38, 36, 48), (24, 24, 30), True, swing_a, off_ya, scale=1.08)
    _draw_athlete(img, rx, ry, -1, (148, 38, 182), (28, 24, 36), False, swing_b, off_yb, scale=1.08)

    if draw_ball:
        if 0.0 <= cur_rx <= 1.0 and 0.0 <= cur_ry <= 1.0:
            cv2.ellipse(img, (bx, ground_y), (6, 3), 0, 0, 360, (24, 26, 30), -1)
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


def _draw_serve_eye_level_scene(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render WTT eye-level / table-height serve preparation camera (選手發球平視視角)."""
    h, w = img.shape[:2]
    prog = max(0.0, min(1.0, (t - seg["start"]) / max(0.2, seg["end"] - seg["start"])))

    # Deep stadium backdrop in upper half (dark navy/crimson bokeh)
    img[:] = (26, 20, 44)
    cv2.rectangle(img, (0, int(h * 0.44)), (w, int(h * 0.61)), (42, 46, 56), -1)
    cv2.putText(img, "WTT SERVE CAM  |  EYE-LEVEL", (int(w * 0.34), int(h * 0.54)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 190, 210), 2, cv2.LINE_AA)

    # Standing server centered above table preparing toss + wrist deception
    cx = w // 2 + int(12 * math.sin(prog * math.pi * 2.0))
    jersey = (38, 36, 50) if seg.get("player") == "A" else (148, 38, 182)
    skin = (172, 198, 226)
    cv2.ellipse(img, (cx, int(h * 0.64)), (135, 145), 0, 180, 360, jersey, -1)
    cv2.circle(img, (cx, int(h * 0.31)), 54, skin, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(h * 0.28)), (54, 34), 0, 180, 360, (24, 20, 20), -1)
    if seg.get("player") == "A":
        cv2.rectangle(img, (cx - 50, int(h * 0.26)), (cx + 50, int(h * 0.29)), (35, 225, 245), -1)

    # Playing hand with vivid red rubber paddle poised at table level
    rx = cx + int(95 - 32 * math.sin(prog * math.pi))
    ry = int(h * 0.55 - 18 * math.sin(prog * math.pi))
    cv2.line(img, (cx + 68, int(h * 0.50)), (rx, ry), skin, 18, cv2.LINE_AA)
    cv2.ellipse(img, (rx + 20, ry - 8), (32, 24), -22, 0, 360, (28, 32, 232), -1, cv2.LINE_AA)
    cv2.ellipse(img, (rx + 20, ry - 8), (32, 24), -22, 0, 360, (18, 18, 22), 2, cv2.LINE_AA)

    # Toss arm + high vertical ball toss (parabola)
    tx = cx - 82
    ty = int(h * 0.54)
    cv2.line(img, (cx - 64, int(h * 0.50)), (tx, ty), skin, 16, cv2.LINE_AA)
    toss_h = int(165 * math.sin(min(1.0, prog * 1.25) * math.pi))
    cv2.circle(img, (tx, ty - 18 - toss_h), 11, (255, 255, 255), -1)

    # Broad horizontal matte dark-slate ITTF table surface filling lower 38% (y=62%..100%)
    ty_edge = int(h * 0.62)
    img[ty_edge:, :] = (46, 50, 58)
    # Crisp bright white horizontal table near-edge & net top cord across full frame
    cv2.line(img, (0, ty_edge), (w, ty_edge), (242, 246, 250), 6)
    cv2.line(img, (0, ty_edge + 26), (w, ty_edge + 26), (226, 232, 240), 4)
    # Subtle net mesh grid between ty_edge and ty_edge + 26
    for gx in range(0, w, 24):
        cv2.line(img, (gx, ty_edge), (gx, ty_edge + 26), (110, 118, 128), 1)

    _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])


def _draw_live_oblique_side_scene(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render real-time 1.0x oblique / diagonal side-court camera (斜面側拍實戰視角, HUD ON, no wipe)."""
    h, w = img.shape[:2]
    local_t = t - seg["start"]

    # Arena wall + matte court floor (distinct diagonal perspective, stationary tripod camera)
    img[:] = (26, 20, 42)
    floor_poly = np.array([[0, int(h * 0.36)], [w, int(h * 0.26)], [w, h], [0, h]], dtype=np.int32)
    cv2.fillPoly(img, [floor_poly], (112, 110, 112))

    # Crisp diagonal oblique table (stationary — zero pan, 1.0x real-time athlete motion!)
    diag_table = np.array(
        [
            [int(w * 0.22), int(h * 0.52)],
            [int(w * 0.62), int(h * 0.38)],
            [int(w * 0.84), int(h * 0.54)],
            [int(w * 0.44), int(h * 0.72)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [diag_table + np.array([[0, 44]])], (44, 26, 174))
    cv2.fillPoly(img, [diag_table], (42, 46, 52))
    cv2.polylines(img, [diag_table], True, (242, 244, 248), 3, cv2.LINE_AA)
    # Angled center net
    cv2.line(img, (int(w * 0.42), int(h * 0.45)), (int(w * 0.64), int(h * 0.63)), (232, 236, 242), 3)

    # Real-time 1.0x swinging athlete on oblique side + fast live ball crossing net
    phase = local_t * 3.8
    px = int(w * 0.28 + 26 * math.sin(phase))
    py = int(h * 0.56)
    cv2.rectangle(img, (px - 28, py - 32), (px + 28, py + 76), (38, 36, 50), -1)
    cv2.circle(img, (px, py - 54), 22, (172, 198, 224), -1)
    # Vivid red paddle swinging smoothly
    rk_x = int(px + 42 + 28 * math.cos(phase * 1.4))
    rk_y = int(py - 8 - 22 * math.sin(phase * 1.4))
    cv2.line(img, (px + 18, py - 12), (rk_x, rk_y), (172, 198, 224), 10, cv2.LINE_AA)
    cv2.ellipse(img, (rk_x + 12, rk_y), (15, 11), -25, 0, 360, (28, 32, 230), -1)

    bx = int(w * (0.34 + 0.36 * abs(math.sin(local_t * 2.4))))
    by = int(h * (0.46 - 0.10 * abs(math.sin(local_t * 4.8))))
    cv2.circle(img, (bx, by), 7, (255, 255, 255), -1)

    _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])


def _draw_camera_pan_scene(img: np.ndarray, t: float, seg: Dict) -> None:
    """Render dynamic jib/crane sweeping camera pan across arena (動態運鏡／跟拍鏡頭)."""
    h, w = img.shape[:2]
    local_t = t - seg["start"]
    # Smooth non-periodic horizontal pan across wide arena panorama (~145 px/s -> ~4.5 px/step on 160x90)
    pan = int(local_t * 145.0)

    img[:] = (28, 22, 46)
    img[int(h * 0.58) :, :] = (92, 90, 96)

    banners = [
        ("SINGAPORE", (148, 32, 92)),
        ("SMASH 2026", (42, 96, 152)),
        ("INFINITY", (128, 54, 42)),
        ("WTT ARENA", (58, 118, 92)),
        ("TABLE ONE", (138, 38, 128)),
        ("FINALS", (44, 78, 148)),
        ("CHAMPIONS", (152, 62, 46)),
        ("SPINLAB", (42, 112, 134)),
    ]
    for idx, (label, col) in enumerate(banners):
        px = 120 + idx * 240 - pan
        if px + 220 < 0 or px > w + 40:
            continue
        cv2.rectangle(img, (px, 0), (px + 44, int(h * 0.58)), (58 + (idx * 9) % 30, 44, 96), -1)
        cv2.rectangle(img, (px + 52, int(h * 0.18)), (px + 224, int(h * 0.56)), (44, 52, 74), -1)
        cv2.rectangle(img, (px + 52, int(h * 0.36)), (px + 224, int(h * 0.52)), col, -1)
        cv2.putText(img, label, (px + 62, int(h * 0.46)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 245, 250), 2, cv2.LINE_AA)
        cv2.line(img, (px + 20, int(h * 0.58)), (px - 60, h), (195, 198, 205), 3)
        cv2.circle(img, (px + 130, int(h * 0.74)), 26, (72, 70, 84), -1)

    _draw_wtt_scoreboard(img, seg["games"], seg["pts"], seg["server"])


import threading

_DEMO_GEN_LOCK = threading.Lock()


def ensure_wtt_demo_video(output_path: str) -> str:
    """Create the 720p H.264 WTT 6-angle broadcast demo video safely (thread-locked, atomic)."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 100_000:
        return output_path

    with _DEMO_GEN_LOCK:
        if os.path.exists(output_path) and os.path.getsize(output_path) > 100_000:
            return output_path

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        uid = f"{os.getpid()}_{threading.get_ident()}"
        raw_avi = f"{output_path}.{uid}.raw.mp4"
        tmp_out = f"{output_path}.{uid}.tmp.mp4"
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
            elif st == "serve_eye_level":
                _draw_serve_eye_level_scene(frame, t, seg)
            elif st == "oblique_side":
                _draw_live_oblique_side_scene(frame, t, seg)
            elif st == "camera_pan":
                _draw_camera_pan_scene(frame, t, seg)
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
                tmp_out,
            ],
            check=True,
            **extra_kwargs,
        )
        os.replace(tmp_out, output_path)
        if os.path.exists(raw_avi):
            try:
                os.remove(raw_avi)
            except OSError:
                pass
        return output_path


if __name__ == "__main__":
    out = ensure_wtt_demo_video("/home/antigravity/spinlab-pro/cache/videos/wtt_demo_broadcast.mp4")
    print("Generated:", out, os.path.getsize(out), "bytes")
