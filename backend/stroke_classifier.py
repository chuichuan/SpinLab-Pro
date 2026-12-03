"""Skeleton + Racket + Ball Physics 9-Technique Table Tennis Stroke Classifier (SpinLab Pro 4.0).

Classifies every detected player stroke from RTMO-s skeleton kinematics, racket velocity vector,
stance distance from the tracked table endline, and synchronized 25fps ball bounce/spin/timing into:
  - 發 (serve)            : 發球（短球 / 長球）
  - 擰 (bh_flick)         : 反手擰拉（台內擰）
  - 撕 (bh_rip)           : 反手快撕／快帶
  - 拉 (fh_loop)          : 正手拉弧圈（前衝／加轉）
  - 殺 (fh_smash)         : 正手爆沖／扣殺
  - 切 (push_cut)         : 正／反手擺短・搓球（切）
  - 削 (chop)             : 中遠台削球（削）
  - 挑 (flick_pop)        : 台內挑打（挑）
  - 防 (defense_counter)  : 中遠台防守／反拉（防）
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def stance_zone_from_dist(dist_m: float) -> str:
    if dist_m < 0.90:
        return "近台"
    if dist_m <= 1.65:
        return "中台"
    return "遠台"


def classify_stroke_technique(
    *,
    is_forehand: bool,
    racket_speed_ms: float,
    wrist_speed_ms: float,
    dy_norm: float,
    dx_toward_table: float,
    dist_table_m: float,
    elbow_deg: Optional[float],
    knee_deg: Optional[float],
    torso_twist_deg: Optional[float],
    is_rally_start_serve: bool = False,
    prev_bounce_short: Optional[bool] = None,
    ball_speed_kmh: Optional[float] = None,
    ball_spin_type: Optional[str] = None,
    contact_timing: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify a single table tennis stroke from skeleton kinematics & ball physics.

    Note on coordinate sign:
      - `dy_norm` is in screen Y (downward positive):
          `dy_norm < -0.008` means UPWARD brushing swing (topspin loop / flick / rip)!
          `dy_norm > +0.006` means DOWNWARD cutting/chopping stroke (push / cut / chop)!
      - `dx_toward_table > 0` means moving forward toward the table/net.
    """
    side_zh = "正手" if is_forehand else "反手"
    stance = stance_zone_from_dist(dist_table_m)
    v_rk = float(max(0.0, racket_speed_ms))
    v_wr = float(max(0.0, wrist_speed_ms))
    b_spd = float(ball_speed_kmh or 0.0)
    upward = dy_norm < -0.007
    strong_upward = dy_norm < -0.016
    downward = dy_norm > 0.004
    strong_downward = dy_norm > 0.012
    is_backspin = ball_spin_type == "backspin_push"
    is_topspin = ball_spin_type in ("heavy_topspin", "topspin_drive")

    # 1. Serve (opening stroke of rally by the server)
    if is_rally_start_serve:
        if prev_bounce_short is True:
            tech_key, tech_lbl, cat = "serve_short", f"{side_zh}短發球", "發"
        elif prev_bounce_short is False:
            tech_key, tech_lbl, cat = "serve_long", f"{side_zh}急長發球", "發"
        else:
            tech_key, tech_lbl, cat = "serve", f"{side_zh}發球", "發"
        return {
            "side": side_zh,
            "techniqueKey": tech_key,
            "techniqueLabel": tech_lbl,
            "categoryZh": cat,
            "stanceZone": stance,
        }

    # 2. Far/Mid-Table Chop (削球 — far/mid table + downward slicing motion)
    if dist_table_m >= 1.35 and (strong_downward or (downward and is_backspin)):
        return {
            "side": side_zh,
            "techniqueKey": "chop",
            "techniqueLabel": f"{side_zh}遠台削球",
            "categoryZh": "削",
            "stanceZone": stance,
        }

    # 3. Near-Table Short Push / Cut (切・擺短・搓球 — near table + gentle/moderate downward or backspin)
    if dist_table_m < 1.20 and (
        (downward and v_rk < 4.5)
        or (is_backspin and v_rk < 4.2)
        or (prev_bounce_short is True and v_rk < 3.4 and not strong_upward)
    ):
        lbl = f"{side_zh}擺短/切球" if prev_bounce_short else f"{side_zh}搓球/切球"
        return {
            "side": side_zh,
            "techniqueKey": "push_cut",
            "techniqueLabel": lbl,
            "categoryZh": "切",
            "stanceZone": stance,
        }

    # 4. Backhand Side Techniques: 擰 (Banana Flick) vs 撕 (Fast Rip/Drive) vs 挑 (Flick Pop) vs 防 (Block/Counter)
    if not is_forehand:
        # Backhand Banana Flick (反手擰拉): near table on short ball OR strong upward-whip wrist burst
        if dist_table_m < 1.12 and (
            (prev_bounce_short is True and v_rk >= 3.2)
            or (strong_upward and v_wr >= 2.8 and (elbow_deg is None or elbow_deg <= 132.0))
        ):
            return {
                "side": "反手",
                "techniqueKey": "bh_flick",
                "techniqueLabel": "反手擰拉",
                "categoryZh": "擰",
                "stanceZone": stance,
            }
        # Backhand Fast Rip / Drive (反手快撕): fast forward swing near/mid table
        if v_rk >= 4.2 or b_spd >= 62.0 or (upward and v_rk >= 3.2):
            return {
                "side": "反手",
                "techniqueKey": "bh_rip",
                "techniqueLabel": "反手快撕" if dist_table_m < 1.40 else "反手中台反拉",
                "categoryZh": "撕" if dist_table_m < 1.40 else "拉",
                "stanceZone": stance,
            }
        # Mid/far defensive block
        if dist_table_m >= 1.55:
            return {
                "side": "反手",
                "techniqueKey": "defense_counter",
                "techniqueLabel": "反手防守/放球",
                "categoryZh": "防",
                "stanceZone": stance,
            }
        return {
            "side": "反手",
            "techniqueKey": "bh_block_drive",
            "techniqueLabel": "反手快帶/擋球",
            "categoryZh": "撕",
            "stanceZone": stance,
        }

    # 5. Forehand Side Techniques: 挑 (Flick) vs 殺 (Smash) vs 拉 (Loop) vs 防 (Lob/Counter)
    if prev_bounce_short is True and dist_table_m < 1.05 and v_rk >= 3.4:
        return {
            "side": "正手",
            "techniqueKey": "flick_pop",
            "techniqueLabel": "正手台內挑打",
            "categoryZh": "挑",
            "stanceZone": stance,
        }

    # Forehand Smash / Flat Kill (正手爆沖/扣殺): ultra-high speed & relatively flat trajectory
    if (v_rk >= 7.6 or b_spd >= 86.0) and not strong_upward:
        return {
            "side": "正手",
            "techniqueKey": "fh_smash",
            "techniqueLabel": "正手爆沖/扣殺",
            "categoryZh": "殺",
            "stanceZone": stance,
        }

    # Forehand Topspin Loop (正手拉弧圈): upward brushing arc or topspin / mid-high speed
    if upward or is_topspin or v_rk >= 3.6 or b_spd >= 55.0:
        if dist_table_m >= 1.70:
            return {
                "side": "正手",
                "techniqueKey": "defense_counter",
                "techniqueLabel": "正手遠台反拉",
                "categoryZh": "防",
                "stanceZone": stance,
            }
        lbl = "正手前衝弧圈" if (b_spd >= 68.0 or v_rk >= 5.6) else "正手拉弧圈"
        return {
            "side": "正手",
            "techniqueKey": "fh_loop",
            "techniqueLabel": lbl,
            "categoryZh": "拉",
            "stanceZone": stance,
        }

    return {
        "side": "正手",
        "techniqueKey": "fh_drive",
        "techniqueLabel": "正手快帶/攻球",
        "categoryZh": "拉",
        "stanceZone": stance,
    }
