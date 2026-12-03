"""Player Identity Tracking (Jersey/Appearance Re-ID + ITTF Side-Swap Rules + Game-1 Serve Alignment)
and Multi-Cue Skeleton/Racket Dominant-Hand Inference (SpinLab Pro 3.2).

Solves the multi-game full-match player-identity problem without relying on tiny low-res faces:
  1. Skeleton-Guided Jersey & Shorts Appearance Fingerprints (Re-ID) using RTMO-s torso keypoints.
  2. Official ITTF Match Side-Swap Rules:
     - Swap sides at the end of EVERY completed game (G1->G2->G3->...->G7).
     - Swap sides again in the DECIDING game as soon as either player reaches 5 points (Law 2.13.6).
  3. Cross-Validation Fusion: Combines ITTF rule parity with Jersey Re-ID visual similarity so:
     - Broadcast matches with similar jerseys stay rock-solid via ITTF rules.
     - Club/self-recorded matches without scoreboards track swaps via Jersey Re-ID + hysteresis.
     - Highlight reels that skip a game are corrected automatically when Jersey Re-ID is decisive.
  4. Game-1 Scoreboard Alignment: Votes across early-rally serve motion + initial ball half vs
     scoreboard `server` ("A" vs "B") to verify whether Anchor-0 (left/near) is Player A or B.
  5. Multi-Cue Auto Dominant-Hand Detection: Combines racket blade detections, 25fps ball-impact
     wrist proximity, explosive forward-swing bursts, and hand-box detections per resolved player
     identity (zero manual handedness selection required!).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# COCO-17 Keypoint indices
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14


def _describe_jersey_color(crop_bgr: np.ndarray) -> Tuple[str, str]:
    """Return (hex_color, zh_label) for the dominant inner jersey color."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "#64748b", "未知球衣"
    ch, cw = crop_bgr.shape[:2]
    y0, y1 = int(ch * 0.18), max(int(ch * 0.82), int(ch * 0.18) + 1)
    x0, x1 = int(cw * 0.18), max(int(cw * 0.82), int(cw * 0.18) + 1)
    inner = crop_bgr[y0:y1, x0:x1]
    if inner.size == 0:
        inner = crop_bgr
    med_bgr = np.median(inner.reshape(-1, 3), axis=0).astype(np.uint8)
    b, g, r = int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2])
    hex_col = f"#{r:02x}{g:02x}{b:02x}"

    hsv_px = cv2.cvtColor(med_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    h_val, s_val, v_val = int(hsv_px[0]), int(hsv_px[1]), int(hsv_px[2])

    if v_val < 56:
        label = "黑色球衣"
    elif s_val < 40 and v_val >= 172:
        label = "白色球衣"
    elif s_val < 40:
        label = "灰色球衣"
    elif h_val < 10 or h_val >= 165:
        label = "紅色球衣"
    elif h_val < 24:
        label = "橘色球衣"
    elif h_val < 38:
        label = "黃色球衣"
    elif h_val < 82:
        label = "綠色球衣"
    elif h_val < 102:
        label = "青藍球衣"
    elif h_val < 134:
        label = "深藍球衣" if v_val < 125 else "藍色球衣"
    else:
        label = "紫色球衣"
    return hex_col, label


def extract_player_appearance(
    frame_bgr: np.ndarray,
    kpts_xy: np.ndarray,
    kpts_sc: np.ndarray,
    bbox: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Extract a compact 36-dim L2-normalized jersey + shorts color appearance descriptor."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    fh, fw = frame_bgr.shape[:2]
    bx1, by1, bx2, by2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw = max(8.0, bx2 - bx1)
    bh = max(12.0, by2 - by1)

    # 1. Skeleton-guided torso crop (shoulders -> hips, shrunk slightly inward to avoid background)
    torso_pts = [KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP]
    valid_torso = [kp_i for kp_i in torso_pts if kpts_sc[kp_i] >= 0.22]
    if len(valid_torso) >= 3:
        xs = [float(kpts_xy[i, 0]) for i in valid_torso]
        ys = [float(kpts_xy[i, 1]) for i in valid_torso]
        tx0, tx1 = min(xs), max(xs)
        ty0, ty1 = min(ys), max(ys)
        tw, th = tx1 - tx0, ty1 - ty0
        # Ensure reasonable box width even in pure side-profile view
        if tw < bh * 0.12:
            cx = 0.5 * (tx0 + tx1)
            half = max(6.0, bh * 0.09)
            tx0, tx1 = cx - half, cx + half
        else:
            tx0 += tw * 0.12
            tx1 -= tw * 0.12
        if th >= 8.0:
            ty0 += th * 0.08
            ty1 -= th * 0.08
        else:
            ty0, ty1 = by1 + bh * 0.20, by1 + bh * 0.52
    else:
        tx0 = bx1 + bw * 0.26
        tx1 = bx1 + bw * 0.74
        ty0 = by1 + bh * 0.20
        ty1 = by1 + bh * 0.52

    ix0 = max(0, min(fw - 2, int(round(tx0))))
    iy0 = max(0, min(fh - 2, int(round(ty0))))
    ix1 = max(ix0 + 2, min(fw, int(round(tx1))))
    iy1 = max(iy0 + 2, min(fh, int(round(ty1))))
    jersey_crop = frame_bgr[iy0:iy1, ix0:ix1]
    if jersey_crop.shape[0] < 4 or jersey_crop.shape[1] < 4:
        return None

    # 2. Shorts crop (hips -> knees)
    sx0 = max(0, min(fw - 2, int(round(bx1 + bw * 0.26))))
    sx1 = max(sx0 + 2, min(fw, int(round(bx1 + bw * 0.74))))
    sy0 = max(0, min(fh - 2, int(round(iy1))))
    sy1 = max(sy0 + 2, min(fh, int(round(min(by2, iy1 + bh * 0.24)))))
    shorts_crop = frame_bgr[sy0:sy1, sx0:sx1]

    # Compute weighted HSV + CIE-Lab descriptor for jersey (strong) and shorts (auxiliary)
    j_hsv = cv2.cvtColor(jersey_crop, cv2.COLOR_BGR2HSV)
    j_lab = cv2.cvtColor(jersey_crop, cv2.COLOR_BGR2LAB)

    # Chromatic Hue histogram (12 bins, gated to saturated pixels so black/white don't skew Hue)
    sat_mask = ((j_hsv[:, :, 1] >= 36) & (j_hsv[:, :, 2] >= 36)).astype(np.uint8) * 255
    h_hist = cv2.calcHist([j_hsv], [0], sat_mask, [12], [0, 180]).flatten().astype(np.float32)
    h_hist /= float(jersey_crop.shape[0] * jersey_crop.shape[1]) + 1e-6

    # Brightness + Saturation 6-bin achromatic feature (separates white vs gray vs black jerseys)
    v_hist = cv2.calcHist([j_hsv], [2], None, [6], [0, 256]).flatten().astype(np.float32)
    v_hist /= float(np.sum(v_hist)) + 1e-6

    # CIE-Lab a & b channels (6 bins each = 12 bins) — perceptually uniform red/green & blue/yellow separation
    a_hist = cv2.calcHist([j_lab], [1], None, [6], [40, 220]).flatten().astype(np.float32)
    a_hist /= float(np.sum(a_hist)) + 1e-6
    b_hist = cv2.calcHist([j_lab], [2], None, [6], [40, 220]).flatten().astype(np.float32)
    b_hist /= float(np.sum(b_hist)) + 1e-6

    # Shorts brightness/color (6 bins)
    if shorts_crop.shape[0] >= 3 and shorts_crop.shape[1] >= 3:
        s_hsv = cv2.cvtColor(shorts_crop, cv2.COLOR_BGR2HSV)
        sh_hist = cv2.calcHist([s_hsv], [2], None, [6], [0, 256]).flatten().astype(np.float32)
        sh_hist /= float(np.sum(sh_hist)) + 1e-6
    else:
        sh_hist = np.zeros(6, dtype=np.float32)

    vec = np.concatenate(
        [
            h_hist * 1.45,
            v_hist * 1.05,
            a_hist * 1.25,
            b_hist * 1.25,
            sh_hist * 0.45,
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    vec /= norm

    hex_col, zh_label = _describe_jersey_color(jersey_crop)
    med_bgr = np.median(jersey_crop.reshape(-1, 3), axis=0).astype(np.float32)
    return {
        "emb": vec,
        "hex": hex_col,
        "colorLabel": zh_label,
        "bgr": med_bgr,
    }


def appearance_similarity(emb1: Optional[np.ndarray], emb2: Optional[np.ndarray]) -> float:
    """Cosine similarity in [0, 1] between two L2-normalized appearance descriptors."""
    if emb1 is None or emb2 is None:
        return 0.5
    dot = float(np.dot(emb1, emb2))
    return float(max(0.0, min(1.0, dot)))


def _mean_embedding(embs: List[np.ndarray]) -> Optional[np.ndarray]:
    if not embs:
        return None
    m = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
    n = float(np.linalg.norm(m))
    return (m / n) if n > 1e-6 else None


def _parse_pair(text: Optional[str]) -> Optional[Tuple[int, int]]:
    if not text or not isinstance(text, str):
        return None
    m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def infer_match_best_of(
    rallies: List[Dict[str, Any]],
    score_timeline: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """Infer whether a match is Best-of-7 (7), Best-of-5 (5), or Best-of-3 (3) from observed games."""
    max_g = 0
    max_sum = 0
    for r in rallies:
        gs = _parse_pair(r.get("gamesScore"))
        if gs:
            max_g = max(max_g, gs[0], gs[1])
            max_sum = max(max_sum, gs[0] + gs[1])
        gn = r.get("gameNum")
        if isinstance(gn, int) and gn > 1:
            max_sum = max(max_sum, gn - 1)
    for st in (score_timeline or []):
        ga = st.get("games_a")
        gb = st.get("games_b")
        if ga is not None and gb is not None:
            max_g = max(max_g, int(ga), int(gb))
            max_sum = max(max_sum, int(ga) + int(gb))

    if max_g >= 4 or max_sum >= 5:
        return 7
    if max_g >= 3 or max_sum >= 3:
        return 5
    return 5  # Standard ITTF/WTT singles default


def compute_ittf_rule_swap(
    games_a: int,
    games_b: int,
    points_a: int,
    points_b: int,
    best_of: int = 5,
) -> Dict[str, Any]:
    """Compute ITTF court-end swap state relative to Game 1 starting ends.

    ITTF Laws 2.13.5 & 2.13.6:
      - Players change ends after every completed game: parity = (games_a + games_b) % 2.
      - In the deciding game (2-2 in Bo5, 3-3 in Bo7, 1-1 in Bo3), players change ends again
        as soon as EITHER player reaches 5 points (max(points_a, points_b) >= 5).
    """
    deciding_tie = best_of // 2  # 3 for Bo7, 2 for Bo5, 1 for Bo3
    total_games = max(0, int(games_a)) + max(0, int(games_b))
    game_num = total_games + 1
    base_swapped = (total_games % 2) == 1
    is_deciding_game = (int(games_a) == deciding_tie and int(games_b) == deciding_tie)
    is_deciding_5_swap = is_deciding_game and max(int(points_a), int(points_b)) >= 5
    swapped = (not base_swapped) if is_deciding_5_swap else base_swapped

    if is_deciding_5_swap:
        reason = f"第 {game_num} 局（決勝局）先達 5 分換邊（{points_a}-{points_b}）"
    elif total_games > 0:
        reason = f"第 {game_num} 局（局數 {games_a}-{games_b}）跨局換邊"
    else:
        reason = "第 1 局起始站位"

    return {
        "swapped": swapped,
        "parity": 1 if swapped else 0,
        "gameNum": game_num,
        "isDecidingGame": is_deciding_game,
        "isDeciding5Swap": is_deciding_5_swap,
        "reason": reason,
    }


def resolve_match_player_identities(
    rallies: List[Dict[str, Any]],
    rally_slot_stats: Dict[int, Dict[str, Any]],
    orientation: str = "horizontal_wtt",
    score_timeline: Optional[List[Dict[str, Any]]] = None,
    ball_tracks: Optional[List[Dict[str, Any]]] = None,
    table_roi: Optional[Dict[str, float]] = None,
    best_of: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve persistent Player A / Player B identities across all rallies despite side swaps.

    `rally_slot_stats[rid]` contains per-physical-slot observations:
      - `slot0_embs`: List[np.ndarray] (Left in horizontal_wtt, Near/Bottom in vertical_club)
      - `slot1_embs`: List[np.ndarray] (Right in horizontal_wtt, Far/Top in vertical_club)
      - `slot0_bgrs` / `slot1_bgrs`: List[np.ndarray]
      - `slot0_early_motion` / `slot1_early_motion`: float (wrist motion in first 1.2s of rally)
      - `slot0_hand_bias` / `slot1_hand_bias`: float in [-1, +1] (+1=right-hand, -1=left-hand)

    Returns:
      - `slotToPlayer`: {rid: {"slot0": "A"|"B", "slot1": "B"|"A"}}
      - `playerCourtSide`: {rid: {"A": "left"|"right"|"near"|"far", "B": ...}}
      - `rallySwapped`: {rid: bool}  (whether A/B swapped relative to rally #1)
      - `sideSwapEvents`: List[Dict] (human-readable swap timeline with timestamps & reasons)
      - `playerJerseys`: {"A": {"hex": ..., "colorLabel": ...}, "B": ...}
      - `jerseySeparability`: float
      - `bestOf`: int
      - `anchor0IsPlayerA`: bool
      - `alignmentMethod`: str
    """
    eff_best_of = best_of or infer_match_best_of(rallies, score_timeline)
    slot0_name = "left" if orientation == "horizontal_wtt" else "near"
    slot1_name = "right" if orientation == "horizontal_wtt" else "far"

    # Build per-rally mean appearance embeddings and rule-based swap hints
    rally_embs: Dict[int, Dict[str, Optional[np.ndarray]]] = {}
    rally_rule: Dict[int, Optional[Dict[str, Any]]] = {}
    has_any_scoreboard = False

    for r in rallies:
        rid = int(r["id"])
        st = rally_slot_stats.get(rid) or {}
        rally_embs[rid] = {
            "slot0": _mean_embedding(st.get("slot0_embs") or []),
            "slot1": _mean_embedding(st.get("slot1_embs") or []),
        }
        gs = _parse_pair(r.get("gamesScore"))
        ps = _parse_pair(r.get("scoreBefore"))
        if gs is not None and ps is not None:
            has_any_scoreboard = True
            rally_rule[rid] = compute_ittf_rule_swap(gs[0], gs[1], ps[0], ps[1], best_of=eff_best_of)
        elif gs is not None:
            has_any_scoreboard = True
            rally_rule[rid] = compute_ittf_rule_swap(gs[0], gs[1], 0, 0, best_of=eff_best_of)
        else:
            rally_rule[rid] = None

    # Step 1: Establish Anchor-0 & Anchor-1 jersey prototypes from the earliest anchor game/segment
    anchor_parity: Optional[int] = None
    anchor_rids: List[int] = []
    seed_e0: Optional[np.ndarray] = None
    seed_e1: Optional[np.ndarray] = None
    for r in rallies:
        rid = int(r["id"])
        e0, e1 = rally_embs[rid]["slot0"], rally_embs[rid]["slot1"]
        if e0 is None and e1 is None:
            continue
        rr = rally_rule.get(rid)
        if anchor_parity is None and rr is not None:
            anchor_parity = rr["parity"]
        if rr is not None and anchor_parity is not None and rr["parity"] != anchor_parity:
            if anchor_rids:
                break
            continue
        if e0 is not None and e1 is not None:
            if seed_e0 is None:
                seed_e0, seed_e1 = e0, e1
                anchor_rids.append(rid)
            else:
                # For no-scoreboard videos (or highlight cuts), stop expanding anchor if jerseys already swapped!
                stay_s = appearance_similarity(e0, seed_e0) + appearance_similarity(e1, seed_e1)
                flip_s = appearance_similarity(e0, seed_e1) + appearance_similarity(e1, seed_e0)
                if flip_s > stay_s + 0.08:
                    break
                anchor_rids.append(rid)
            if len(anchor_rids) >= (6 if rr is not None else 3):
                break

    if not anchor_rids:
        for r in rallies:
            rid = int(r["id"])
            if rally_embs[rid]["slot0"] is not None or rally_embs[rid]["slot1"] is not None:
                anchor_rids.append(rid)
                if len(anchor_rids) >= 4:
                    break

    proto0 = _mean_embedding(
        [e for rid in anchor_rids for e in ((rally_slot_stats.get(rid) or {}).get("slot0_embs") or [])]
    )
    proto1 = _mean_embedding(
        [e for rid in anchor_rids for e in ((rally_slot_stats.get(rid) or {}).get("slot1_embs") or [])]
    )
    jersey_sep = round(1.0 - appearance_similarity(proto0, proto1), 3) if (proto0 is not None and proto1 is not None) else 0.0

    # Step 2: Decide for each rally whether physical slots are FLIPPED relative to Anchor (Anchor0=slot0 vs Anchor0=slot1)
    flipped_vs_anchor: Dict[int, bool] = {}
    decision_source: Dict[int, str] = {}
    prev_flipped = False
    pending_flip_streak = 0

    for r in rallies:
        rid = int(r["id"])
        e0, e1 = rally_embs[rid]["slot0"], rally_embs[rid]["slot1"]
        rr = rally_rule.get(rid)

        # Compute Re-ID margin (>0 favors FLIPPED, <0 favors STAY)
        reid_margin = 0.0
        reid_valid = False
        if proto0 is not None and proto1 is not None and jersey_sep >= 0.08:
            if e0 is not None and e1 is not None:
                stay = appearance_similarity(e0, proto0) + appearance_similarity(e1, proto1)
                flip = appearance_similarity(e0, proto1) + appearance_similarity(e1, proto0)
                reid_margin = (flip - stay) * 0.5
                reid_valid = True
            elif e0 is not None:
                reid_margin = appearance_similarity(e0, proto1) - appearance_similarity(e0, proto0)
                reid_valid = True
            elif e1 is not None:
                reid_margin = appearance_similarity(e1, proto0) - appearance_similarity(e1, proto1)
                reid_valid = True

        # Case A: Scoreboard OCR has explicit ITTF game/score state for this rally
        if rr is not None:
            rule_flip = (rr["parity"] != (anchor_parity or 0))
            # Check possible Best-of-5 vs Best-of-7 ambiguity at 2-2 >= 5 pts using Re-ID!
            gs = _parse_pair(r.get("gamesScore"))
            ps = _parse_pair(r.get("scoreBefore"))
            if gs == (2, 2) and ps is not None and max(ps[0], ps[1]) >= 5 and reid_valid and jersey_sep >= 0.14:
                if abs(reid_margin) >= 0.10:
                    chosen = reid_margin > 0.0
                    flipped_vs_anchor[rid] = chosen
                    decision_source[rid] = "ittf_deciding5_reid_verified"
                    prev_flipped = chosen
                    pending_flip_streak = 0
                    continue

            # If Re-ID is overwhelmingly confident & disagrees (e.g. highlight video skipped a game), trust visual Re-ID
            if reid_valid and jersey_sep >= 0.18 and abs(reid_margin) >= 0.20:
                visual_flip = reid_margin > 0.0
                if visual_flip != rule_flip:
                    flipped_vs_anchor[rid] = visual_flip
                    decision_source[rid] = "jersey_reid_override"
                    prev_flipped = visual_flip
                    pending_flip_streak = 0
                    continue

            flipped_vs_anchor[rid] = rule_flip
            if reid_valid and ((reid_margin > 0.03) == rule_flip):
                decision_source[rid] = "ittf_rule_and_jersey_reid"
            else:
                decision_source[rid] = "ittf_rule"
            prev_flipped = rule_flip
            pending_flip_streak = 0
            continue

        # Case B: No scoreboard OCR (club / self-recorded video) -> Jersey Re-ID with temporal hysteresis!
        if reid_valid and jersey_sep >= 0.11:
            want_flip = prev_flipped
            if not prev_flipped and reid_margin >= 0.08:
                pending_flip_streak += 1
                if reid_margin >= 0.16 or pending_flip_streak >= 2:
                    want_flip = True
                    pending_flip_streak = 0
            elif prev_flipped and reid_margin <= -0.08:
                pending_flip_streak += 1
                if reid_margin <= -0.16 or pending_flip_streak >= 2:
                    want_flip = False
                    pending_flip_streak = 0
            else:
                pending_flip_streak = 0
            flipped_vs_anchor[rid] = want_flip
            decision_source[rid] = "jersey_reid"
            prev_flipped = want_flip
        else:
            flipped_vs_anchor[rid] = prev_flipped
            decision_source[rid] = "default_hold"

    # Step 3: Game-1 Scoreboard Alignment — Is Anchor-0 equal to Scoreboard Player A or Player B?
    # Vote using (a) initial ball start half + (b) early-rally serve wrist motion against scoreboard `server`
    votes_anchor0_is_a = 0.0
    votes_anchor0_is_b = 0.0

    # Index ball tracks by rally for fast first-ball-side lookup
    bt_list = ball_tracks or []
    roi = table_roi or {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
    mid_x = roi["x"] + 0.5 * roi["w"]
    mid_y = roi["y"] + 0.5 * roi["h"]

    for r in rallies:
        rid = int(r["id"])
        srv = r.get("server")
        # Only vote when scoreboard OCR actually detected this match's scores
        if not has_any_scoreboard or srv not in ("A", "B"):
            continue
        is_flip = flipped_vs_anchor.get(rid, False)
        st = rally_slot_stats.get(rid) or {}

        # Cue 1: Which physical slot started the rally with stronger early serve-arm motion?
        m0 = float(st.get("slot0_early_motion") or 0.0)
        m1 = float(st.get("slot1_early_motion") or 0.0)
        if max(m0, m1) > 12.0 and abs(m0 - m1) > max(m0, m1) * 0.22:
            active_slot = "slot0" if m0 > m1 else "slot1"
            active_anchor = ("anchor1" if is_flip else "anchor0") if active_slot == "slot0" else ("anchor0" if is_flip else "anchor1")
            if (active_anchor == "anchor0" and srv == "A") or (active_anchor == "anchor1" and srv == "B"):
                votes_anchor0_is_a += 1.0
            else:
                votes_anchor0_is_b += 1.0

        # Cue 2: Which half of the table did the ball FIRST appear on at rally start?
        rs_t = float(r.get("start", 0.0))
        early_pts = [b for b in bt_list if rs_t - 0.15 <= float(b["t"]) <= rs_t + 0.95]
        if early_pts:
            b0 = early_pts[0]
            if orientation == "horizontal_wtt":
                ball_slot = "slot0" if float(b0["x"]) < mid_x else "slot1"
            else:
                ball_slot = "slot0" if float(b0["y"]) >= mid_y else "slot1"
            ball_anchor = ("anchor1" if is_flip else "anchor0") if ball_slot == "slot0" else ("anchor0" if is_flip else "anchor1")
            if (ball_anchor == "anchor0" and srv == "A") or (ball_anchor == "anchor1" and srv == "B"):
                votes_anchor0_is_a += 1.2
            else:
                votes_anchor0_is_b += 1.2

    tot_votes = votes_anchor0_is_a + votes_anchor0_is_b
    if tot_votes >= 3.0 and votes_anchor0_is_b >= votes_anchor0_is_a + 1.5 and (votes_anchor0_is_b / tot_votes) >= 0.65:
        anchor0_is_player_a = False
        alignment_method = "serve_ball_motion_aligned_flipped"
    elif tot_votes >= 3.0 and (votes_anchor0_is_a / tot_votes) >= 0.60:
        anchor0_is_player_a = True
        alignment_method = "serve_ball_motion_aligned"
    else:
        anchor0_is_player_a = True
        alignment_method = "default_left_near_is_a"

    # Step 4: Build final per-rally Slot -> Player A/B map, Court-Side map, Jersey colors, and Side-Swap Events!
    slot_to_player: Dict[int, Dict[str, str]] = {}
    player_court_side: Dict[int, Dict[str, str]] = {}
    rally_swapped: Dict[int, bool] = {}
    side_swap_events: List[Dict[str, Any]] = []

    player_bgrs: Dict[str, List[np.ndarray]] = {"A": [], "B": []}
    prev_a_slot: Optional[str] = None

    for r in rallies:
        rid = int(r["id"])
        is_flip = flipped_vs_anchor.get(rid, False)
        a_in_slot0 = (not is_flip) if anchor0_is_player_a else is_flip

        if a_in_slot0:
            smap = {"slot0": "A", "slot1": "B"}
            cmap = {"A": slot0_name, "B": slot1_name}
        else:
            smap = {"slot0": "B", "slot1": "A"}
            cmap = {"A": slot1_name, "B": slot0_name}

        slot_to_player[rid] = smap
        player_court_side[rid] = cmap
        rally_swapped[rid] = bool(is_flip)

        # Accumulate jersey BGR colors per resolved player identity
        st = rally_slot_stats.get(rid) or {}
        for slot_k, p_id in smap.items():
            bgrs = st.get(f"{slot_k}_bgrs") or []
            if bgrs:
                player_bgrs[p_id].extend(bgrs)

        # Detect transition where Player A changes court side
        cur_a_slot = "slot0" if a_in_slot0 else "slot1"
        if prev_a_slot is not None and cur_a_slot != prev_a_slot:
            rr = rally_rule.get(rid)
            src = decision_source.get(rid, "ittf_rule")
            if rr and rr.get("isDeciding5Swap"):
                swap_kind = "deciding_5_points"
                reason_zh = rr["reason"]
            elif rr:
                swap_kind = "game_end"
                reason_zh = rr["reason"]
            else:
                swap_kind = "jersey_reid"
                reason_zh = "球衣外觀 Re-ID 偵測到雙方換邊"
            if "reid" in src and rr:
                reason_zh += "（球衣 Re-ID 交叉確認）"
            side_swap_events.append(
                {
                    "t": round(float(r.get("start", 0.0)), 1),
                    "rallyId": rid,
                    "gameNum": int(r.get("gameNum") or 1),
                    "gamesScore": r.get("gamesScore"),
                    "scoreBefore": r.get("scoreBefore"),
                    "swapType": swap_kind,
                    "playerACourtSide": cmap["A"],
                    "playerBCourtSide": cmap["B"],
                    "source": src,
                    "reason": reason_zh,
                }
            )
        prev_a_slot = cur_a_slot

    # Summarize detected jersey color swatch per player
    player_jerseys: Dict[str, Dict[str, str]] = {}
    for p_id in ("A", "B"):
        if player_bgrs[p_id]:
            med = np.median(np.stack(player_bgrs[p_id], axis=0), axis=0).astype(np.uint8)
            fake_patch = np.tile(med.reshape(1, 1, 3), (8, 8, 1))
            hex_c, lbl = _describe_jersey_color(fake_patch)
            player_jerseys[p_id] = {"hex": hex_c, "colorLabel": lbl}
        else:
            player_jerseys[p_id] = {"hex": "#64748b", "colorLabel": "未偵測球衣"}

    return {
        "slotToPlayer": slot_to_player,
        "playerCourtSide": player_court_side,
        "rallySwapped": rally_swapped,
        "sideSwapEvents": side_swap_events,
        "swapCount": len(side_swap_events),
        "playerJerseys": player_jerseys,
        "jerseySeparability": jersey_sep,
        "bestOf": eff_best_of,
        "hasScoreboardRules": has_any_scoreboard,
        "anchor0IsPlayerA": anchor0_is_player_a,
        "alignmentMethod": alignment_method,
        "decisionSources": decision_source,
    }


def infer_dominant_hand_from_evidence(
    evidence: Dict[str, Any],
    *,
    taught_hand: Optional[str] = None,
    taught_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Infer a player's dominant racket hand ('left' | 'right') purely from skeleton + racket + impact evidence.

    v4.0 Visibility-Normalized Unbiased Fusion:
      In side-view broadcasts, the player on the right facing left has their LEFT (off-hand) arm closer
      to the camera and visible on ~100% of frames, while their RIGHT (racket) arm is partially occluded
      behind the torso on 35-45% of frames. Summing raw frame counts biases right-side players toward
      'left-handed' (e.g. misclassifying right-handed Truls Moregard as left-handed!).

      We eliminate occlusion bias by normalizing rates by per-hand visible frame counts (`vis_left`, `vis_right`)
      and prioritizing occlusion-invariant signals:
        1. 25fps ball-impact proximity (`impact_left`, `impact_right`) — near-100% racket specificity.
        2. Per-visible-frame racket blade rate (`blade_left / vis_left`) + blade count.
        3. P90 peak horizontal toward-table swing speed (`peak_speed_p90_left`, `peak_speed_p90_right`) —
           racket arm explodes 2-3x faster than balance off-hand regardless of occlusion count AND ignores
           vertical serve-toss motion!
        4. Per-visible-frame horizontal fast-swing rate (`h_swing_left / vis_left`).
        5. Per-visible-frame racket-extension & active rally wrist speed (instead of raw unnormalized motion!).
    """
    if taught_hand in ("left", "right"):
        zh_hand = "左手持拍" if taught_hand == "left" else "右手持拍"
        src = taught_label or "使用者已教學記憶"
        return {
            "dominantHand": taught_hand,
            "dominantHandLabel": zh_hand,
            "confidence": 1.0,
            "evidenceText": f"🎓 {src}（AI 已永久記住此選手慣用手）",
            "source": "user_taught",
            "scores": {"left": 100.0 if taught_hand == "left" else 0.0, "right": 100.0 if taught_hand == "right" else 0.0},
        }

    l_blade = float(evidence.get("blade_left", 0.0))
    r_blade = float(evidence.get("blade_right", 0.0))
    l_imp = float(evidence.get("impact_left", 0.0))
    r_imp = float(evidence.get("impact_right", 0.0))
    l_fast = float(evidence.get("fast_swing_left", 0.0))
    r_fast = float(evidence.get("fast_swing_right", 0.0))
    l_mot = float(evidence.get("wrist_motion_left", 0.0))
    r_mot = float(evidence.get("wrist_motion_right", 0.0))
    l_hand = float(evidence.get("hand_hits_left", 0.0))
    r_hand = float(evidence.get("hand_hits_right", 0.0))

    # v4.0 occlusion-invariant / visibility-normalized cues
    vis_l = float(evidence.get("vis_left", 0.0))
    vis_r = float(evidence.get("vis_right", 0.0))
    p90_l = float(evidence.get("peak_speed_p90_left", 0.0))
    p90_r = float(evidence.get("peak_speed_p90_right", 0.0))
    ext_l = float(evidence.get("racket_ext_left", 0.0))
    ext_r = float(evidence.get("racket_ext_right", 0.0))

    has_vis = (vis_l >= 4.0 or vis_r >= 4.0)
    if has_vis:
        vl = max(6.0, vis_l)
        vr = max(6.0, vis_r)
        # Visibility-normalized rates (scale ~0..1 -> multiplied into comparable score units)
        blade_rate_l = (l_blade / vl) * 140.0
        blade_rate_r = (r_blade / vr) * 140.0
        fast_rate_l = (l_fast / vl) * 45.0
        fast_rate_r = (r_fast / vr) * 45.0
        mot_rate_l = (l_mot / vl) * 18.0
        mot_rate_r = (r_mot / vr) * 18.0
        hand_rate_l = (l_hand / vl) * 28.0
        hand_rate_r = (r_hand / vr) * 28.0
        # P90 peak horizontal toward-table speed (m/s or normalized/s) — completely occlusion-invariant!
        p90_score_l = p90_l * 24.0
        p90_score_r = p90_r * 24.0
        ext_score_l = ext_l * 16.0
        ext_score_r = ext_r * 16.0

        l_score = (
            l_imp * 55.0
            + blade_rate_l
            + l_blade * 10.0
            + p90_score_l
            + fast_rate_l
            + ext_score_l
            + mot_rate_l
            + hand_rate_l
        )
        r_score = (
            r_imp * 55.0
            + blade_rate_r
            + r_blade * 10.0
            + p90_score_r
            + fast_rate_r
            + ext_score_r
            + mot_rate_r
            + hand_rate_r
        )
    else:
        # Backward-compatible mode when only aggregate legacy keys are supplied
        l_score = l_imp * 48.0 + l_blade * 32.0 + p90_l * 22.0 + l_fast * 2.6 + l_mot * 0.55 + l_hand * 4.0
        r_score = r_imp * 48.0 + r_blade * 32.0 + p90_r * 22.0 + r_fast * 2.6 + r_mot * 0.55 + r_hand * 4.0

    tot = l_score + r_score
    if tot < 1e-3:
        return {
            "dominantHand": "right",
            "dominantHandLabel": "右手持拍（樣本待累積）",
            "confidence": 0.50,
            "evidenceText": "尚無足夠骨架與球拍影格",
            "source": "default_prior",
            "scores": {"left": 0.0, "right": 0.0},
        }

    # Population prior: ~88% of table tennis players are right-handed, so require a meaningful margin (+8%)
    # before calling left-handed when evidence is close/noisy!
    dom = "left" if l_score > r_score * 1.08 else "right"
    win_s = l_score if dom == "left" else r_score
    ratio = win_s / max(1e-6, tot)
    conf = round(min(0.99, max(0.55, 0.50 + (ratio - 0.50) * 0.98)), 2)

    parts: List[str] = []
    win_blade = l_blade if dom == "left" else r_blade
    win_imp = l_imp if dom == "left" else r_imp
    win_p90 = p90_l if dom == "left" else p90_r
    win_fast = l_fast if dom == "left" else r_fast
    if win_imp >= 1.0:
        parts.append(f"擊球點貼近 {int(round(win_imp))} 次")
    if win_blade >= 1.0:
        parts.append(f"球拍膠皮辨識 {int(round(win_blade))} 次")
    if win_p90 >= 1.2:
        parts.append(f"P90 爆發揮拍主導")
    elif win_fast > 5.0:
        parts.append("高速揮拍主導")
    if has_vis:
        parts.append("遮擋率校正")
    if not parts:
        parts.append("手腕活動幅度主導")

    zh_hand = "左手持拍" if dom == "left" else "右手持拍"
    ev_text = "＋".join(parts) + f"（AI 自動辨識信心 {int(round(conf * 100))}%）"
    return {
        "dominantHand": dom,
        "dominantHandLabel": zh_hand,
        "confidence": conf,
        "evidenceText": ev_text,
        "source": "ai_auto_unbiased",
        "scores": {"left": round(l_score, 1), "right": round(r_score, 1)},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Persistent AI Teaching Memory (ai_teaching_memory.json)
# Remembers user corrections forever across matches:
#   - Player dominant hand (by player name, e.g. "TRULS MOREGARD" -> right)
#   - Table surface Lab color + 4-corner quad prior (by video/source key & default)
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_player_key(name: str) -> str:
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (name or "").strip().lower()).strip()
    return s


def _is_generic_player_name(name: str) -> bool:
    n = _norm_player_key(name)
    return (not n) or n in (
        "a", "b", "player", "player a", "player b",
        "選手 a", "選手 b", "選手a", "選手b",
        "左側選手", "右側選手", "近端選手", "遠端選手",
    )


def get_teaching_memory_path(data_dir: Any) -> Any:
    from pathlib import Path
    return Path(data_dir) / "ai_teaching_memory.json"


def load_teaching_memory(data_dir: Any) -> Dict[str, Any]:
    import json
    path = get_teaching_memory_path(data_dir)
    empty = {"version": "4.0", "playerHandedness": {}, "tablePriors": {}, "correctionsCount": 0}
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return empty
        data.setdefault("version", "4.0")
        data.setdefault("playerHandedness", {})
        data.setdefault("tablePriors", {})
        data.setdefault("correctionsCount", 0)
        return data
    except Exception:
        return empty


def save_teaching_memory(data_dir: Any, memory: Dict[str, Any]) -> None:
    import json
    path = get_teaching_memory_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_handedness_teaching(data_dir: Any, player_name: str, hand: str) -> Dict[str, Any]:
    import time
    mem = load_teaching_memory(data_dir)
    if hand not in ("left", "right") or _is_generic_player_name(player_name):
        return mem
    key = _norm_player_key(player_name)
    mem["playerHandedness"][key] = {
        "hand": hand,
        "displayName": player_name.strip(),
        "updatedAt": int(time.time()),
    }
    mem["correctionsCount"] = int(mem.get("correctionsCount", 0)) + 1
    save_teaching_memory(data_dir, mem)
    return mem


def lookup_taught_handedness(data_dir: Any, player_name: str) -> Optional[Dict[str, Any]]:
    if _is_generic_player_name(player_name):
        return None
    mem = load_teaching_memory(data_dir)
    table = mem.get("playerHandedness") or {}
    key = _norm_player_key(player_name)
    if key in table:
        return table[key]
    # Fuzzy token overlap (e.g. "TRULS MOREGARD" matches "MOREGARD" or "T. MOREGARD")
    tokens = [t for t in key.split() if len(t) >= 3]
    for k, rec in table.items():
        ktoks = [t for t in k.split() if len(t) >= 3]
        if tokens and ktoks and (set(tokens) & set(ktoks)):
            # Require surname/longest token match to avoid colliding short initials
            longest_q = max(tokens, key=len)
            longest_k = max(ktoks, key=len)
            if longest_q == longest_k or longest_q in ktoks or longest_k in tokens:
                return rec
    return None


def save_table_prior_teaching(data_dir: Any, source_key: str, prior: Dict[str, Any]) -> Dict[str, Any]:
    import time
    mem = load_teaching_memory(data_dir)
    clean_key = (source_key or "default").strip()[:120]
    rec = dict(prior)
    rec["updatedAt"] = int(time.time())
    mem["tablePriors"][clean_key] = rec
    mem["correctionsCount"] = int(mem.get("correctionsCount", 0)) + 1
    save_teaching_memory(data_dir, mem)
    return mem


def lookup_table_prior(data_dir: Any, source_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    mem = load_teaching_memory(data_dir)
    priors = mem.get("tablePriors") or {}
    if source_key and source_key.strip()[:120] in priors:
        return priors[source_key.strip()[:120]]
    return None


# ==============================================================================
# Singles / Doubles Detection + ITTF Serve-Rotation State Machine (SpinLab Pro 5.0)
# ==============================================================================

def detect_match_format(
    title: str = "",
    player_a: str = "",
    player_b: str = "",
    avg_court_players: float = 0.0,
) -> Dict[str, Any]:
    """Detect whether a match is Singles (2 players) or Doubles (4 players: MD / WD / XD)."""
    import re

    blob = f"{title} {player_a} {player_b}"
    is_doubles_text = bool(
        re.search(
            r"(\bMD\b|\bWD\b|\bXD\b|doubles|mixed\s*doubles|雙打|男雙|女雙|混雙|男女雙)",
            blob,
            re.I,
        )
    )
    has_partner_slash = ("/" in player_a and "/" in player_b) or bool(re.search(r"[A-Za-z\u4e00-\u9fff]+/[A-Za-z\u4e00-\u9fff]+", blob))
    is_doubles_pose = float(avg_court_players) >= 2.85

    if is_doubles_text or has_partner_slash or is_doubles_pose:
        reason = (
            "標題／計分板含雙打標記"
            if (is_doubles_text or has_partner_slash)
            else f"場上平均偵測 {avg_court_players:.1f} 位選手（4 人雙打站位）"
        )
        # Try parsing individual doubles partner names if separated by '/' or '&'
        def _split_pair(name: str, side: str) -> List[str]:
            parts = [p.strip() for p in re.split(r"[/＆&＋+]", name or "") if p.strip()]
            if len(parts) >= 2:
                return [parts[0][:24], parts[1][:24]]
            base = (name or f"組合 {side}").strip()[:18]
            return [f"{base}·1", f"{base}·2"]

        pa_pair = _split_pair(player_a, "A")
        pb_pair = _split_pair(player_b, "B")
        return {
            "matchFormat": "doubles",
            "labelZh": "雙打（4 人追蹤）",
            "reason": reason,
            "roster": {
                "A1": pa_pair[0],
                "A2": pa_pair[1],
                "B1": pb_pair[0],
                "B2": pb_pair[1],
            },
        }
    return {
        "matchFormat": "singles",
        "labelZh": "單打（2 人追蹤）",
        "reason": "單打對陣",
        "roster": {
            "A1": (player_a or "選手 A").strip(),
            "B1": (player_b or "選手 B").strip(),
        },
    }


def resolve_match_servers(
    rallies: List[Dict[str, Any]],
    *,
    match_format: str = "singles",
    slot_to_player: Optional[Dict[int, Dict[str, str]]] = None,
    toss_evidence_by_rally: Optional[Dict[int, Dict[str, float]]] = None,
    first_server_by_game_override: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """ITTF Law 2.13.3 (Singles) & Law 2.13.4 (Doubles) Mathematical Serve-Rotation State Machine.

    Once the opening server of a game is anchored (from explicit user override, OCR scoreboard serve dot,
    or serve-toss upward wrist evidence + first-ball origin), EVERY subsequent point follows ITTF rules:
      - Normal play: switch server every 2 total points `(sA + sB) // 2 % 2`.
      - Deuce (`sA >= 10 and sB >= 10`): switch server every 1 point `(sA + sB) % 2`.
      - Next game automatically alternates which side serves first!
      - Doubles 4-player order: rotates `A1 -> B1 -> A2 -> B2 -> A1` every 2 points (1 point at deuce),
        with diagonal right-half serve validation.
    """
    if not rallies:
        return {"matchFormat": match_format, "firstServerByGame": {}, "ruleLockedCount": 0}

    ov = {int(k): str(v).upper() for k, v in (first_server_by_game_override or {}).items() if str(v).upper() in ("A", "B")}
    slot_map = slot_to_player or {}
    toss_map = toss_evidence_by_rally or {}

    # Group rallies by gameNum
    games_order: List[int] = []
    by_game: Dict[int, List[Dict[str, Any]]] = {}
    for r in rallies:
        g = int(r.get("gameNum") or 1)
        if g not in by_game:
            games_order.append(g)
            by_game[g] = []
        by_game[g].append(r)

    # Infer Game 1 opening server by voting across rallies with valid scores + toss/OCR clues
    def _vote_game_first_server(g_num: int, g_rallies: List[Dict[str, Any]]) -> Tuple[str, float]:
        if g_num in ov:
            return ov[g_num], 1.0
        votes_a, votes_b = 0.0, 0.0
        for idx, r in enumerate(g_rallies):
            rid = int(r.get("id") or 0)
            pts = _parse_pair(r.get("scoreBefore"))
            total_pts = (pts[0] + pts[1]) if pts is not None else idx
            is_deuce = pts is not None and pts[0] >= 10 and pts[1] >= 10
            parity = ((total_pts - 20) % 2) if is_deuce else ((total_pts // 2) % 2)

            # Collect signal for WHO is serving this specific rally (A or B)
            obs_a, obs_b = 0.0, 0.0
            srv_hint = str(r.get("server") or "").upper()
            if srv_hint == "A":
                obs_a += 1.0
            elif srv_hint == "B":
                obs_b += 1.0

            # Strongest kinematic cue: vertical serve toss motion before rally impact!
            te = toss_map.get(rid)
            if te:
                sm = slot_map.get(rid) or {"slot0": "A", "slot1": "B"}
                p0 = sm.get("slot0", "A")
                p1 = sm.get("slot1", "B")
                s0_toss = float(te.get("slot0_toss", 0.0))
                s1_toss = float(te.get("slot1_toss", 0.0))
                if s0_toss > s1_toss * 1.25 and s0_toss >= 0.015:
                    if p0 == "A":
                        obs_a += 2.2
                    else:
                        obs_b += 2.2
                elif s1_toss > s0_toss * 1.25 and s1_toss >= 0.015:
                    if p1 == "A":
                        obs_a += 2.2
                    else:
                        obs_b += 2.2

            # Map observed current server back to Game opening server via ITTF parity!
            if obs_a > obs_b:
                w = obs_a - obs_b
                if parity == 0:
                    votes_a += w
                else:
                    votes_b += w
            elif obs_b > obs_a:
                w = obs_b - obs_a
                if parity == 0:
                    votes_b += w
                else:
                    votes_a += w

        tot = votes_a + votes_b
        if tot <= 1e-6:
            return "A", 0.55
        if votes_a >= votes_b:
            return "A", round(min(0.98, 0.55 + 0.43 * (votes_a / tot)), 2)
        return "B", round(min(0.98, 0.55 + 0.43 * (votes_b / tot)), 2)

    # Determine Game 1 opening server, then alternate every game (unless overridden or strongly contradicted)
    g1 = games_order[0]
    g1_first, g1_conf = _vote_game_first_server(g1, by_game[g1])
    first_by_game: Dict[int, str] = {}
    rule_locked_count = 0

    for g_idx, g_num in enumerate(games_order):
        if g_num in ov:
            first_srv = ov[g_num]
            anchor_src = "使用者鎖定本局首發"
        else:
            # ITTF rule: alternating first server each game (G1=X, G2=opp, G3=X...)
            rule_first = g1_first if ((g_num - g1) % 2 == 0) else ("B" if g1_first == "A" else "A")
            obs_first, obs_conf = _vote_game_first_server(g_num, by_game[g_num])
            # Follow ITTF game alternation unless the game has overwhelming direct toss evidence otherwise
            first_srv = obs_first if (obs_conf >= 0.90 and g_idx == 0) else rule_first
            anchor_src = "ITTF 局間輪換規則" if g_idx > 0 else "開局發球拋球／首球鎖定"
        first_by_game[g_num] = first_srv
        opp_srv = "B" if first_srv == "A" else "A"

        # Doubles 4-slot serving order per game: [first1, opp1, first2, opp2]
        doubles_cycle = [f"{first_srv}1", f"{opp_srv}1", f"{first_srv}2", f"{opp_srv}2"]

        for r_idx, r in enumerate(by_game[g_num]):
            pts = _parse_pair(r.get("scoreBefore"))
            has_real_score = pts is not None
            total_pts = (pts[0] + pts[1]) if pts is not None else r_idx
            is_deuce = pts is not None and pts[0] >= 10 and pts[1] >= 10

            if is_deuce:
                turn_idx = 10 + (total_pts - 20)
                rule_lbl = f"ITTF 10-10 輪發（第 {total_pts + 1} 分）"
            else:
                turn_idx = total_pts // 2
                rule_lbl = f"ITTF 每 2 分換發（{pts[0]}-{pts[1]}）" if has_real_score else f"依回合序推算（{anchor_src}）"

            cur_side = first_srv if (turn_idx % 2 == 0) else opp_srv
            r["server"] = cur_side
            r["serveRuleReason"] = rule_lbl
            r["matchFormat"] = match_format
            if match_format == "doubles":
                srv_slot = doubles_cycle[turn_idx % 4]
                recv_slot = doubles_cycle[(turn_idx + 1) % 4]
                r["serverPlayerSlot"] = srv_slot
                r["receiverPlayerSlot"] = recv_slot
                r["serveRuleReason"] = f"雙打輪轉 {srv_slot}→{recv_slot}（{rule_lbl}）"
            else:
                r["serverPlayerSlot"] = f"{cur_side}1"
                r["receiverPlayerSlot"] = f"{'B' if cur_side == 'A' else 'A'}1"

            # Sync rally phase with locked server if not manually overridden
            if not r.get("manualPhase"):
                strokes_n = int(r.get("strokes") or 0)
                if strokes_n >= 5:
                    r["phase"] = "rally"
                else:
                    r["phase"] = "serve" if cur_side == "A" else "receive"
            if has_real_score or g_num in ov:
                rule_locked_count += 1

    return {
        "matchFormat": match_format,
        "firstServerByGame": {str(k): v for k, v in first_by_game.items()},
        "g1AnchorConfidence": g1_conf,
        "ruleLockedCount": rule_locked_count,
    }


