"""Broadcast Scoreboard OCR & Table Tennis Score State Machine for SpinLab Pro v2.

Handles multi-angle WTT/ITTF broadcast videos by extracting opponent names, game counts,
point scores, serving indicator, and scoreboard visibility (a critical live-vs-replay cue).
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_OCR_LOCK = threading.Lock()
_OCR_ENGINE = None

COUNTRY_CODES = {
    "CHN", "TPE", "JPN", "KOR", "FRA", "GER", "SWE", "BRA", "HKG", "SGP",
    "IND", "EGY", "USA", "GBR", "ROU", "AUT", "CRO", "SLO", "POR", "ESP",
    "DEN", "POL", "NGR", "AUS", "CAN", "THA", "MAS", "PRK", "MAC", "ITA",
    "NED", "BEL", "CZE", "SVK", "HUN", "UKR", "BEL", "KAZ", "IRI", "PUR",
}

REPLAY_KEYWORDS = (
    "REPLAY",
    "SLOW MO",
    "SLOWMO",
    "SLOMO",
    "SUPER SLOW",
    "INSTANT REPLAY",
    "HIGHLIGHT",
    "重播",
    "慢動作",
)

# Candidate normalized ROIs (x, y, w, h) where table tennis broadcast scoreboards appear
CANDIDATE_SCOREBOARD_ROIS: List[Tuple[str, Dict[str, float]]] = [
    ("wtt_bottom_left", {"x": 0.03, "y": 0.855, "w": 0.28, "h": 0.115}),
    ("wtt_top_left", {"x": 0.025, "y": 0.035, "w": 0.30, "h": 0.125}),
    ("broadcast_bottom_center", {"x": 0.26, "y": 0.84, "w": 0.48, "h": 0.13}),
    ("broadcast_top_center", {"x": 0.26, "y": 0.03, "w": 0.48, "h": 0.13}),
]


def get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def crop_normalized(frame: np.ndarray, roi: Dict[str, float]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, min(w - 2, int(round(roi["x"] * w))))
    y0 = max(0, min(h - 2, int(round(roi["y"] * h))))
    x1 = max(x0 + 2, min(w, int(round((roi["x"] + roi["w"]) * w))))
    y1 = max(y0 + 2, min(h, int(round((roi["y"] + roi["h"]) * h))))
    return frame[y0:y1, x0:x1]


def measure_scoreboard_hud_presence(
    frame: np.ndarray,
    roi: Optional[Dict[str, float]] = None,
    ref_template: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fast visual detector for whether a broadcast scoreboard overlay is currently on-screen.

    Works on BOTH full HD frames (720p/1080p) and compact YouTube storyboard frames (160x90).
    WTT live scoreboards have:
      1. A crisp dark horizontal bar (low luminance core) in bottom-left or top-left
      2. High-contrast text + colored game-score accent box (crimson/red/magenta/cyan/white)
      3. Strong horizontal edge boundary separating HUD from court floor
      4. High structural similarity to the match's learned scoreboard template (if available)
    """
    use_roi = roi or CANDIDATE_SCOREBOARD_ROIS[0][1]
    crop = crop_normalized(frame, use_roi)
    if crop.size == 0:
        return {"present": False, "score": 0.0, "accent_ratio": 0.0, "dark_ratio": 0.0, "edge_density": 0.0}

    # Standardize crop size so thresholds behave identically for 160x90 and 1280x720
    std = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(std, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(std, cv2.COLOR_BGR2GRAY)

    # 1. Dark scoreboard bar body (V < 75, low-to-medium saturation)
    dark_mask = (hsv[:, :, 2] < 78) & (hsv[:, :, 1] < 130)
    dark_ratio = float(np.mean(dark_mask))

    # 2. High-contrast bright text / white points box (V > 175)
    bright_mask = hsv[:, :, 2] > 175
    bright_ratio = float(np.mean(bright_mask))

    # 3. WTT / broadcast accent block (saturated red/magenta/crimson/cyan/gold/blue on right half)
    right_hsv = hsv[:, 76:]
    accent_mask = (right_hsv[:, :, 1] > 110) & (right_hsv[:, :, 2] > 80)
    accent_ratio = float(np.mean(accent_mask))

    # 4. Crisp horizontal/vertical box structure via Sobel gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_density = float(np.mean(mag > 55.0))

    # 5. Spatial contrast: scoreboard is a structured graphic (dark + bright digits/text)
    p10, p90 = np.percentile(gray, [10, 90])
    dynamic_range = float(p90 - p10)

    # Combine structural cues
    dark_score = np.clip((dark_ratio - 0.16) / 0.34, 0.0, 1.0)
    contrast_score = np.clip((dynamic_range - 75.0) / 115.0, 0.0, 1.0)
    edge_score = np.clip((edge_density - 0.10) / 0.22, 0.0, 1.0)
    accent_score = np.clip((accent_ratio - 0.03) / 0.14, 0.0, 1.0)
    bright_ok = 1.0 if 0.025 <= bright_ratio <= 0.60 else 0.35

    visual_score = (
        0.34 * dark_score
        + 0.24 * contrast_score
        + 0.22 * edge_score
        + 0.20 * accent_score
    ) * bright_ok

    # 6. Template match against the video's learned scoreboard mask (left name area + overall structure)
    tpl_sim = None
    if ref_template is not None and ref_template.shape == gray.shape:
        a = gray[:, :104].astype(np.float32)
        b = ref_template[:, :104].astype(np.float32)
        a_norm = a - a.mean()
        b_norm = b - b.mean()
        denom = float(np.linalg.norm(a_norm) * np.linalg.norm(b_norm))
        if denom > 1e-5:
            tpl_sim = float(np.clip(np.sum(a_norm * b_norm) / denom, -1.0, 1.0))
            # Strong template gate: if template clearly doesn't match, heavily penalize false positives
            if tpl_sim < 0.40:
                visual_score = 0.25 * visual_score + 0.75 * max(0.0, tpl_sim)
            else:
                visual_score = 0.40 * visual_score + 0.60 * tpl_sim

    present = bool(visual_score >= 0.50)
    return {
        "present": present,
        "score": round(float(np.clip(visual_score, 0.0, 1.0)), 3),
        "dark_ratio": round(dark_ratio, 3),
        "accent_ratio": round(accent_ratio, 3),
        "edge_density": round(edge_density, 3),
        "dynamic_range": round(dynamic_range, 1),
        "template_sim": round(tpl_sim, 3) if tpl_sim is not None else None,
        "std_gray": gray,
    }


def auto_locate_scoreboard_roi(frames: List[np.ndarray]) -> Tuple[Dict[str, float], str, Optional[np.ndarray]]:
    """Scan sampled frames to pick the best broadcast scoreboard ROI & build a reference template."""
    if not frames:
        return CANDIDATE_SCOREBOARD_ROIS[0][1], CANDIDATE_SCOREBOARD_ROIS[0][0], None

    sample = frames[:: max(1, len(frames) // 16)][:16]
    best_name = CANDIDATE_SCOREBOARD_ROIS[0][0]
    best_roi = CANDIDATE_SCOREBOARD_ROIS[0][1]
    best_metric = -1.0
    best_tpl = None

    for name, roi in CANDIDATE_SCOREBOARD_ROIS:
        scores = []
        grays = []
        for f in sample:
            res = measure_scoreboard_hud_presence(f, roi)
            scores.append(res["score"])
            if res["score"] >= 0.42:
                grays.append(res["std_gray"])
        if not scores:
            continue
        # Prefer regions with high top-quartile visual score AND low temporal variance on player names
        top_scores = sorted(scores, reverse=True)[: max(2, len(scores) // 2)]
        mean_top = float(np.mean(top_scores))
        stability_bonus = 0.0
        tpl = None
        if len(grays) >= 2:
            stack = np.stack(grays, axis=0).astype(np.float32)
            tpl = np.median(stack, axis=0).astype(np.uint8)
            # Name area stability across frames
            mad = float(np.mean(np.abs(stack[:, :, :96] - tpl[:, :96])))
            stability_bonus = float(np.clip((38.0 - mad) / 38.0, 0.0, 1.0)) * 0.25
        # Slight prior preference for WTT bottom-left
        prior = 0.05 if name == "wtt_bottom_left" else 0.0
        metric = mean_top + stability_bonus + prior
        if metric > best_metric:
            best_metric = metric
            best_name = name
            best_roi = roi
            best_tpl = tpl

    return dict(best_roi), best_name, best_tpl


def _clean_ocr_int(text: str) -> Optional[int]:
    t = text.strip().upper()
    t = t.replace("O", "0").replace("Q", "0").replace("I", "1").replace("L", "1").replace("S", "5").replace("Z", "2")
    m = re.fullmatch(r"\d{1,2}", t)
    if not m:
        return None
    val = int(t)
    if 0 <= val <= 35:
        return val
    return None


def _clean_player_name(tokens: List[str]) -> str:
    filtered = []
    for tok in tokens:
        t = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff\.\-\s]", "", tok).strip()
        if not t:
            continue
        if t.upper() in COUNTRY_CODES and len(tokens) > 1:
            continue
        if re.fullmatch(r"\d+", t):
            continue
        filtered.append(t)
    name = " ".join(filtered).strip()
    return name[:28]


def _detect_server_indicator(crop_bgr: np.ndarray) -> Optional[str]:
    """Detect whether top row ('A') or bottom row ('B') has an active WTT serving dot/arrow."""
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 40:
        return None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Check both left margin (beside flag/name) and middle gap (between name and games)
    top_band = hsv[int(h * 0.12) : int(h * 0.48), :]
    bot_band = hsv[int(h * 0.52) : int(h * 0.88), :]

    # Serving dot in WTT is typically bright yellow/orange/cyan/white small marker in mid-right or far-right
    # Check bright yellow/cyan/green active marker pixels
    def marker_energy(band: np.ndarray) -> float:
        # Look in middle strip (0.50..0.72) and far-left/far-right margin
        mid = band[:, int(w * 0.48) : int(w * 0.72)]
        # Saturated bright dot (yellow/cyan/gold/orange)
        dot_mask = (mid[:, :, 1] > 120) & (mid[:, :, 2] > 160)
        return float(np.mean(dot_mask))

    e_top = marker_energy(top_band)
    e_bot = marker_energy(bot_band)
    if max(e_top, e_bot) > 0.018 and abs(e_top - e_bot) > 0.012:
        return "A" if e_top > e_bot else "B"
    return None


def detect_replay_banner_ocr(frame: np.ndarray) -> bool:
    """Check top corners of a full-resolution frame for explicit 'REPLAY' / 'WTT REPLAY' graphic."""
    h, w = frame.shape[:2]
    if w < 360:
        return False
    # Check top-left and top-right strips where replay bugs appear
    ocr = get_ocr_engine()
    for roi in (
        {"x": 0.02, "y": 0.02, "w": 0.30, "h": 0.12},
        {"x": 0.68, "y": 0.02, "w": 0.30, "h": 0.12},
    ):
        crop = crop_normalized(frame, roi)
        if crop.size == 0:
            continue
        res, _ = ocr(crop)
        for item in res or []:
            txt = str(item[1]).upper()
            if any(k in txt for k in REPLAY_KEYWORDS):
                return True
    return False


def read_scoreboard_frame(
    frame: np.ndarray,
    roi: Optional[Dict[str, float]] = None,
    ref_template: Optional[np.ndarray] = None,
    run_ocr: bool = True,
) -> Dict[str, Any]:
    """Read player names, games won, point scores, and serving indicator from a single frame."""
    use_roi = roi or CANDIDATE_SCOREBOARD_ROIS[0][1]
    hud = measure_scoreboard_hud_presence(frame, use_roi, ref_template=ref_template)

    result: Dict[str, Any] = {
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
        "raw_tokens": [],
    }

    h, w = frame.shape[:2]
    if not run_ocr or w < 320:
        return result

    crop = crop_normalized(frame, use_roi)
    if crop.size == 0:
        return result

    # Skip expensive OCR if HUD visual detector says clearly absent (unless borderline >= 0.30)
    if hud["score"] < 0.28:
        return result

    # Upscale only small crops so RapidOCR runs fast (~0.12s/frame on CPU) while staying razor-sharp
    scale = 1.9 if crop.shape[0] < 56 else (1.35 if crop.shape[0] < 95 else 1.0)
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else crop
    # Mild unsharp mask to crisp white-on-black broadcast fonts
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    sharp = cv2.addWeighted(up, 1.32, blur, -0.32, 0)

    ocr = get_ocr_engine()
    ocr_res, _ = ocr(sharp)
    if not ocr_res:
        return result

    crop_h = sharp.shape[0]
    crop_w = sharp.shape[1]
    items = []
    for box, txt, conf in ocr_res:
        txt_s = str(txt).strip()
        if not txt_s or float(conf) < 0.45:
            continue
        if any(k in txt_s.upper() for k in REPLAY_KEYWORDS):
            result["explicit_replay_text"] = True
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append(
            {
                "text": txt_s,
                "conf": float(conf),
                "xc": float(np.mean(xs)) / max(1.0, crop_w),
                "yc": float(np.mean(ys)) / max(1.0, crop_h),
            }
        )

    result["raw_tokens"] = [it["text"] for it in items]
    if not items:
        return result

    # Split into two horizontal player rows around median y (or mid-height)
    ys = sorted(it["yc"] for it in items)
    y_split = 0.5
    if len(ys) >= 2 and (ys[-1] - ys[0]) > 0.18:
        # Find largest vertical gap between sorted y centers
        gaps = [(ys[i + 1] - ys[i], (ys[i] + ys[i + 1]) / 2.0) for i in range(len(ys) - 1)]
        best_gap, best_mid = max(gaps, key=lambda g: g[0])
        if best_gap > 0.08:
            y_split = best_mid

    row_a = sorted([it for it in items if it["yc"] <= y_split], key=lambda x: x["xc"])
    row_b = sorted([it for it in items if it["yc"] > y_split], key=lambda x: x["xc"])

    def parse_row(row_items: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[int], Optional[int], float]:
        if not row_items:
            return None, None, None, 0.0
        name_toks: List[str] = []
        nums: List[Tuple[float, int]] = []
        confs: List[float] = []
        for it in row_items:
            confs.append(it["conf"])
            # Handle merged tokens like "LIN YUN-JU 2 8" or "2 8"
            parts = it["text"].split()
            if len(parts) == 1:
                num = _clean_ocr_int(parts[0])
                if num is not None and it["xc"] > 0.35:
                    nums.append((it["xc"], num))
                else:
                    name_toks.append(it["text"])
            else:
                for p_idx, part in enumerate(parts):
                    num = _clean_ocr_int(part)
                    if num is not None and (it["xc"] > 0.35 or p_idx >= len(parts) - 2):
                        nums.append((it["xc"] + p_idx * 0.01, num))
                    else:
                        name_toks.append(part)

        name = _clean_player_name(name_toks) or None
        nums.sort(key=lambda x: x[0])
        games_val: Optional[int] = None
        points_val: Optional[int] = None
        if len(nums) >= 2:
            # Rightmost is current points; second from right is games won (0..7)
            cand_g = nums[-2][1]
            cand_p = nums[-1][1]
            if 0 <= cand_g <= 7:
                games_val = cand_g
            points_val = cand_p
        elif len(nums) == 1:
            points_val = nums[0][1]

        return name, games_val, points_val, float(np.mean(confs)) if confs else 0.0

    pa, ga, pts_a, ca = parse_row(row_a)
    pb, gb, pts_b, cb = parse_row(row_b)

    result["player_a"] = pa
    result["player_b"] = pb
    result["games_a"] = ga
    result["games_b"] = gb
    result["points_a"] = pts_a
    result["points_b"] = pts_b
    result["ocr_confidence"] = round((ca + cb) / 2.0 if (ca and cb) else max(ca, cb), 3)
    result["server_hint"] = _detect_server_indicator(crop)

    # If OCR clearly extracted valid scoreboard numbers for both rows, boost hud_present!
    if pts_a is not None and pts_b is not None and result["ocr_confidence"] >= 0.60:
        result["hud_present"] = True
        result["hud_score"] = round(max(result["hud_score"], 0.88), 3)

    return result


def _fuzzy_canonical_name(raw_names: List[str], hint: Optional[str], default: str = "選手 A") -> str:
    cleaned = [n.strip() for n in raw_names if n and len(n.strip()) >= 2]
    if not cleaned:
        return hint or default
    counts = Counter(cleaned)
    top_name, top_cnt = counts.most_common(1)[0]
    if hint and len(hint) >= 2:
        # Prefer clean title hint if it overlaps with OCR surname
        h_tokens = {w.lower() for w in re.split(r"[\s\-]+", hint) if len(w) >= 2}
        o_tokens = {w.lower() for w in re.split(r"[\s\-]+", top_name) if len(w) >= 2}
        if h_tokens & o_tokens or any(ht in top_name.lower() for ht in h_tokens):
            return hint
    return top_name


def stabilize_score_timeline(
    observations: List[Dict[str, Any]],
    hint_player_a: Optional[str] = None,
    hint_player_b: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a table-tennis monotonic score state machine over raw frame OCR observations.

    Eliminates OCR flicker (e.g. 7 -> 17 -> 7) and extracts verified score-change events
    with exact winner attribution and ITTF 2-serve rotation inference.
    """
    if not observations:
        return {
            "player_a": hint_player_a or "選手 A",
            "player_b": hint_player_b or "選手 B",
            "timeline": [],
            "score_events": [],
            "games_summary": [],
        }

    player_a = _fuzzy_canonical_name([o.get("player_a") or "" for o in observations], hint_player_a, default="選手 A")
    player_b = _fuzzy_canonical_name([o.get("player_b") or "" for o in observations], hint_player_b, default="選手 B")

    # Extract valid numeric score readings
    valid_obs: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for idx, o in enumerate(observations):
        pa_pts = o.get("points_a")
        pb_pts = o.get("points_b")
        if pa_pts is None or pb_pts is None:
            continue
        ga = o.get("games_a") if o.get("games_a") is not None else 0
        gb = o.get("games_b") if o.get("games_b") is not None else 0
        if 0 <= ga <= 7 and 0 <= gb <= 7 and 0 <= pa_pts <= 30 and 0 <= pb_pts <= 30:
            valid_obs.append((idx, (int(ga), int(gb), int(pa_pts), int(pb_pts))))

    # Apply 3-sample temporal mode filter over valid observations to kill 1-frame OCR glitches
    smoothed_map: Dict[int, Tuple[int, int, int, int]] = {}
    for k, (idx, state_tuple) in enumerate(valid_obs):
        window = [valid_obs[j][1] for j in range(max(0, k - 1), min(len(valid_obs), k + 2))]
        most_common_val, cnt = Counter(window).most_common(1)[0]
        if cnt >= 2 or len(window) == 1:
            smoothed_map[idx] = most_common_val
        else:
            smoothed_map[idx] = state_tuple

    # Monotonic state machine & score-event extraction
    timeline: List[Dict[str, Any]] = []
    score_events: List[Dict[str, Any]] = []
    cur_state: Optional[Tuple[int, int, int, int]] = None
    pending_state: Optional[Tuple[int, int, int, int]] = None
    pending_count = 0

    for idx, obs in enumerate(observations):
        t = float(obs["t"])
        cand = smoothed_map.get(idx)

        if cand is not None:
            if cur_state is None:
                cur_state = cand
            elif cand == cur_state:
                pending_state = None
                pending_count = 0
            else:
                gA, gB, pA, pB = cur_state
                ngA, ngB, npA, npB = cand

                # Check valid single-point progression
                a_scored = (ngA == gA and ngB == gB and npA == pA + 1 and npB == pB)
                b_scored = (ngA == gA and ngB == gB and npA == pA and npB == pB + 1)
                a_won_game = (ngA == gA + 1 and ngB == gB and npA <= 2 and npB <= 2)
                b_won_game = (ngB == gB + 1 and ngA == gA and npA <= 2 and npB <= 2)

                if a_scored or b_scored or a_won_game or b_won_game:
                    winner = "A" if (a_scored or a_won_game) else "B"
                    ev_type = "game_end" if (a_won_game or b_won_game) else "point"
                    score_events.append(
                        {
                            "t": round(t, 2),
                            "prev_games": [gA, gB],
                            "prev_points": [pA, pB],
                            "new_games": [ngA, ngB],
                            "new_points": [npA, npB],
                            "winner": winner,
                            "winner_name": player_a if winner == "A" else player_b,
                            "event_type": ev_type,
                            "score_label": f"G{ngA + ngB + 1} {npA}-{npB}",
                        }
                    )
                    cur_state = cand
                    pending_state = None
                    pending_count = 0
                else:
                    # Highlight jump or multi-point skip: accept only if confirmed across >=2 frames
                    if pending_state == cand:
                        pending_count += 1
                    else:
                        pending_state = cand
                        pending_count = 1
                    if pending_count >= 2:
                        # Infer winner if points increased cleanly on one side
                        winner = "unknown"
                        if ngA == gA and ngB == gB:
                            if npA > pA and npB == pB:
                                winner = "A"
                            elif npB > pB and npA == pA:
                                winner = "B"
                        elif ngA > gA and ngB == gB:
                            winner = "A"
                        elif ngB > gB and ngA == gA:
                            winner = "B"
                        score_events.append(
                            {
                                "t": round(t, 2),
                                "prev_games": [gA, gB],
                                "prev_points": [pA, pB],
                                "new_games": [ngA, ngB],
                                "new_points": [npA, npB],
                                "winner": winner,
                                "winner_name": player_a if winner == "A" else (player_b if winner == "B" else "未判定"),
                                "event_type": "highlight_jump",
                                "score_label": f"G{ngA + ngB + 1} {npA}-{npB}",
                            }
                        )
                        cur_state = cand
                        pending_state = None
                        pending_count = 0

        # Infer server via visual hint or ITTF 2-serve rotation
        server = obs.get("server_hint")
        if server is None and cur_state is not None:
            gA, gB, pA, pB = cur_state
            total_pts = pA + pB
            game_idx = gA + gB
            if pA >= 10 and pB >= 10:
                turn = (total_pts + game_idx) % 2
            else:
                turn = ((total_pts // 2) + game_idx) % 2
            server = "A" if turn == 0 else "B"

        timeline.append(
            {
                "t": round(t, 2),
                "hud_present": bool(obs.get("hud_present")),
                "hud_score": float(obs.get("hud_score", 0.0)),
                "games_a": cur_state[0] if cur_state else None,
                "games_b": cur_state[1] if cur_state else None,
                "points_a": cur_state[2] if cur_state else None,
                "points_b": cur_state[3] if cur_state else None,
                "server": server,
                "explicit_replay_text": bool(obs.get("explicit_replay_text", False)),
            }
        )

    return {
        "player_a": player_a,
        "player_b": player_b,
        "timeline": timeline,
        "score_events": score_events,
    }
