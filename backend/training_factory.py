"""AI-Trains-AI Active Learning Dataset Collector, Human Gatekeeper Queue & One-Click Colab Exporter (SpinLab Pro 5.0).

Simplifies training specialized table tennis vision models into a 3-step loop:
  1. AI Automatically Harvests & Pre-Classifies Diverse Frames from any analyzed match
     (main_table_play with 4-corner quad + net + ball point, closeup_player negative samples,
      replay_slowmo, crowd_other). Optionally asks the user's VLM (Gemini / Ollama) to batch-verify!
  2. Human Gatekeeper Reviews/Fixes in 1 Second per Card (approve with Enter, 1-click fix category,
     drag 4 table corners, or click real ball position — zero complex annotation software needed!).
  3. One-Click Export ZIP containing standard YOLO11-cls + YOLO11-pose (6 keypoints) + Ball Detection
     datasets PLUS a ready-to-run Google Colab Free GPU Notebook (`SpinLab_Pro_Train_ONNX_Colab.ipynb`)
     that trains and exports `camera_cls.onnx`, `table_pose.onnx`, and `ball_det.onnx` ready to upload
     straight back into SpinLab Pro!
"""

from __future__ import annotations

import base64
import io
import json
import random
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from custom_models import CAMERA_CLASSES, CAMERA_CLASS_LABELS_ZH
from table_tracker import default_net_from_quad, detect_table_quad_in_frame, is_closeup_person_frame, order_quad_points


_DS_LOCK = threading.Lock()


def get_training_dir(data_dir: Any) -> Path:
    d = Path(data_dir) / "training_dataset"
    (d / "frames").mkdir(parents=True, exist_ok=True)
    return d


def _manifest_path(data_dir: Any) -> Path:
    return get_training_dir(data_dir) / "manifest.json"


def _load_manifest_unlocked(data_dir: Any) -> Dict[str, Any]:
    p = _manifest_path(data_dir)
    empty = {"version": "5.0", "samples": []}
    if not p.exists():
        return empty
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            return data
    except Exception:
        pass
    return empty


def _save_manifest_unlocked(data_dir: Any, manifest: Dict[str, Any]) -> None:
    p = _manifest_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def get_dataset_summary(data_dir: Any) -> Dict[str, Any]:
    with _DS_LOCK:
        samples = _load_manifest_unlocked(data_dir).get("samples") or []
    counts = {c: 0 for c in CAMERA_CLASSES}
    approved_counts = {c: 0 for c in CAMERA_CLASSES}
    n_pending = 0
    n_approved = 0
    n_rejected = 0
    n_table_quads = 0
    n_ball_points = 0
    n_neg_tables = 0

    for s in samples:
        cat = str(s.get("category") or "main_table_play")
        if cat in counts:
            counts[cat] += 1
        st = str(s.get("status") or "pending")
        if st == "approved":
            n_approved += 1
            if cat in approved_counts:
                approved_counts[cat] += 1
            if cat == "main_table_play" and s.get("tableQuad") and len(s["tableQuad"]) == 4:
                n_table_quads += 1
            elif cat != "main_table_play":
                n_neg_tables += 1
            if s.get("ballPoint") and len(s["ballPoint"]) == 2:
                n_ball_points += 1
        elif st == "rejected":
            n_rejected += 1
        else:
            n_pending += 1

    return {
        "total": len(samples),
        "pending": n_pending,
        "approved": n_approved,
        "rejected": n_rejected,
        "byCategory": counts,
        "approvedByCategory": approved_counts,
        "approvedTableQuads": n_table_quads,
        "approvedNegativeFrames": n_neg_tables,
        "approvedBallPoints": n_ball_points,
        "targets": {
            "cameraCls": 200,
            "tablePose": 120,
            "ballDet": 150,
        },
        "readinessPct": {
            "cameraCls": min(100, int(round(n_approved / 200.0 * 100))),
            "tablePose": min(100, int(round((n_table_quads + min(n_neg_tables, 40)) / 120.0 * 100))),
            "ballDet": min(100, int(round(n_ball_points / 150.0 * 100))),
        },
    }


def list_training_samples(
    data_dir: Any,
    *,
    status: str = "all",
    category: str = "all",
    limit: int = 80,
) -> Dict[str, Any]:
    with _DS_LOCK:
        samples = list(_load_manifest_unlocked(data_dir).get("samples") or [])
    # Pending first, then newest first
    samples.sort(key=lambda x: (0 if x.get("status") == "pending" else 1, -int(x.get("createdAt") or 0)))
    filtered = []
    for s in samples:
        if status != "all" and s.get("status") != status:
            continue
        if category != "all" and s.get("category") != category:
            continue
        filtered.append(
            {
                **s,
                "categoryLabelZh": CAMERA_CLASS_LABELS_ZH.get(str(s.get("category") or ""), str(s.get("category") or "")),
                "imageUrl": f"/api/training/frames/{s['imageFile']}",
            }
        )
    return {
        "summary": get_dataset_summary(data_dir),
        "count": len(filtered),
        "samples": filtered[: max(1, int(limit))],
    }


def add_training_sample_from_frame(
    data_dir: Any,
    frame_bgr: np.ndarray,
    *,
    category: str,
    status: str = "pending",
    source_project_id: str = "",
    source_title: str = "",
    timestamp_sec: float = 0.0,
    table_quad: Optional[List[List[float]]] = None,
    net_line: Optional[List[List[float]]] = None,
    ball_point: Optional[List[float]] = None,
    ai_confidence: float = 0.75,
    ai_note: str = "",
    dedupe_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Save a crisp 960px JPEG frame + pre-labels into `training_dataset/`."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("無效的影像影格")
    cat = category if category in CAMERA_CLASSES else "main_table_play"
    h, w = frame_bgr.shape[:2]
    max_w = 960
    if w > max_w:
        nh = max(64, int(round(h * (max_w / float(w)))))
        frame_bgr = cv2.resize(frame_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)

    sid = f"smp_{uuid.uuid4().hex[:10]}"
    img_name = f"{sid}.jpg"
    tdir = get_training_dir(data_dir)
    img_path = tdir / "frames" / img_name

    norm_quad = None
    norm_net = None
    if cat == "main_table_play" and table_quad and len(table_quad) == 4:
        ordered = order_quad_points(np.asarray(table_quad, dtype=np.float32))
        norm_quad = [[round(float(np.clip(p[0], 0.0, 1.0)), 4), round(float(np.clip(p[1], 0.0, 1.0)), 4)] for p in ordered]
        norm_net = net_line if (net_line and len(net_line) == 2) else default_net_from_quad(norm_quad)

    norm_ball = None
    if cat == "main_table_play" and ball_point and len(ball_point) == 2:
        norm_ball = [round(float(np.clip(ball_point[0], 0.0, 1.0)), 4), round(float(np.clip(ball_point[1], 0.0, 1.0)), 4)]

    with _DS_LOCK:
        manifest = _load_manifest_unlocked(data_dir)
        if dedupe_key:
            for existing in manifest["samples"]:
                if existing.get("dedupeKey") == dedupe_key:
                    return existing
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("訓練樣本 JPEG 編碼失敗")
        img_path.write_bytes(bytes(buf))

        rec = {
            "id": sid,
            "imageFile": img_name,
            "width": int(frame_bgr.shape[1]),
            "height": int(frame_bgr.shape[0]),
            "category": cat,
            "status": status,  # "pending" | "approved" | "rejected"
            "sourceProjectId": source_project_id,
            "sourceTitle": source_title[:80],
            "timestampSec": round(float(timestamp_sec), 2),
            "tableQuad": norm_quad,
            "netLine": norm_net,
            "ballPoint": norm_ball,
            "aiConfidence": round(float(ai_confidence), 2),
            "aiNote": ai_note,
            "dedupeKey": dedupe_key,
            "createdAt": int(time.time()),
            "updatedAt": int(time.time()),
        }
        manifest["samples"].append(rec)
        _save_manifest_unlocked(data_dir, manifest)
        return rec


def update_training_sample(data_dir: Any, sample_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
    with _DS_LOCK:
        manifest = _load_manifest_unlocked(data_dir)
        target = None
        for s in manifest["samples"]:
            if s.get("id") == sample_id:
                target = s
                break
        if target is None:
            raise KeyError(f"找不到訓練樣本：{sample_id}")

        if "category" in patch and patch["category"] in CAMERA_CLASSES:
            target["category"] = patch["category"]
            if target["category"] != "main_table_play":
                target["tableQuad"] = None
                target["netLine"] = None
                target["ballPoint"] = None
        if "status" in patch and patch["status"] in ("pending", "approved", "rejected"):
            target["status"] = patch["status"]
        if "tableQuad" in patch:
            q = patch["tableQuad"]
            if q and len(q) == 4:
                ordered = order_quad_points(np.asarray(q, dtype=np.float32))
                target["tableQuad"] = [[round(float(np.clip(p[0], 0.0, 1.0)), 4), round(float(np.clip(p[1], 0.0, 1.0)), 4)] for p in ordered]
                target["netLine"] = default_net_from_quad(target["tableQuad"])
            elif q is None:
                target["tableQuad"] = None
                target["netLine"] = None
        if "clearBall" in patch and patch["clearBall"]:
            target["ballPoint"] = None
        elif "ballPoint" in patch:
            bp = patch["ballPoint"]
            if bp and len(bp) == 2:
                target["ballPoint"] = [round(float(np.clip(bp[0], 0.0, 1.0)), 4), round(float(np.clip(bp[1], 0.0, 1.0)), 4)]
            elif bp is None:
                target["ballPoint"] = None
        if "aiNote" in patch and patch["aiNote"] is not None:
            target["aiNote"] = str(patch["aiNote"])[:160]
        target["updatedAt"] = int(time.time())
        _save_manifest_unlocked(data_dir, manifest)
        return {
            **target,
            "categoryLabelZh": CAMERA_CLASS_LABELS_ZH.get(str(target.get("category") or ""), ""),
            "imageUrl": f"/api/training/frames/{target['imageFile']}",
        }


def delete_training_sample(data_dir: Any, sample_id: str) -> bool:
    tdir = get_training_dir(data_dir)
    with _DS_LOCK:
        manifest = _load_manifest_unlocked(data_dir)
        kept = []
        removed = None
        for s in manifest["samples"]:
            if s.get("id") == sample_id:
                removed = s
            else:
                kept.append(s)
        if removed is None:
            return False
        manifest["samples"] = kept
        _save_manifest_unlocked(data_dir, manifest)
    img = tdir / "frames" / str(removed.get("imageFile") or "")
    if img.exists():
        try:
            img.unlink()
        except OSError:
            pass
    return True


def batch_approve_high_confidence(data_dir: Any, min_confidence: float = 0.80) -> int:
    changed = 0
    with _DS_LOCK:
        manifest = _load_manifest_unlocked(data_dir)
        for s in manifest["samples"]:
            if s.get("status") == "pending" and float(s.get("aiConfidence") or 0.0) >= min_confidence:
                s["status"] = "approved"
                s["updatedAt"] = int(time.time())
                changed += 1
        if changed:
            _save_manifest_unlocked(data_dir, manifest)
    return changed


def harvest_training_samples_from_project(
    data_dir: Any,
    video_path: str,
    project_id: str,
    res: Dict[str, Any],
    max_samples: int = 24,
) -> Dict[str, Any]:
    """Automatically extract balanced, pre-classified frames (main table + closeup + replay + crowd) from a match!"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟本機影片來收割訓練樣本：{video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total_frames / max(1.0, fps) if total_frames > 0 else float(res.get("duration") or 10.0)
    orient = str(res.get("tableOrientation") or "horizontal_wtt")
    title = str(res.get("videoName") or project_id)

    # Plan balanced timestamp picks across 4 categories
    rallies = res.get("rallies") or []
    replays = res.get("replays") or []
    shots = res.get("shots") or []
    ball_tracks = res.get("ballTracks") or []
    table_tl = res.get("tableTimeline") or []

    def _nearest_ball(ts: float) -> Optional[List[float]]:
        best = None
        best_dt = 0.09
        for bt in ball_tracks:
            dt = abs(float(bt.get("t", -99.0)) - ts)
            if dt < best_dt:
                best_dt = dt
                best = [float(bt["x"]), float(bt["y"])]
        return best

    def _nearest_table(ts: float) -> Optional[Dict[str, Any]]:
        best = None
        best_dt = 0.6
        for tb in table_tl:
            dt = abs(float(tb.get("t", -99.0)) - ts)
            if dt < best_dt:
                best_dt = dt
                best = tb
        return best

    # Candidate picks: (timestamp, hint_cat)
    picks: List[tuple[float, str]] = []

    # 1) Main table frames (up to 50% of budget) — spread across the entire match!
    n_main_target = max(6, max_samples // 2)
    if rallies:
        step = max(1, len(rallies) // n_main_target)
        for r in rallies[::step][:n_main_target]:
            ts = float(r.get("start", 0.0)) + min(1.5, max(0.3, (float(r.get("end", 2.0)) - float(r.get("start", 0.0))) * 0.45))
            picks.append((ts, "main_table_play"))
    else:
        for ts in np.linspace(dur * 0.1, dur * 0.85, n_main_target):
            picks.append((float(ts), "main_table_play"))

    # 2) Closeup / Reaction / Replay / Crowd negative frames (50% of budget so AI stops imagining balls on faces!)
    neg_shots = [s for s in shots if s.get("cutCategory") in ("closeup_reaction", "replay_slowmo", "oblique_side", "camera_pan", "serve_eye_level")]
    n_neg_target = max_samples - len(picks)
    if neg_shots:
        step = max(1, len(neg_shots) // max(1, n_neg_target))
        for sh in neg_shots[::step][:n_neg_target]:
            ts = (float(sh.get("start", 0.0)) + float(sh.get("end", 1.0))) * 0.5
            cc = str(sh.get("cutCategory") or "")
            if cc in ("closeup_reaction", "serve_eye_level"):
                cat = "closeup_player"
            elif cc in ("replay_slowmo", "oblique_side"):
                cat = "replay_slowmo"
            else:
                cat = "crowd_other"
            picks.append((ts, cat))
    elif replays:
        for rp in replays[:n_neg_target]:
            ts = (float(rp.get("start", 0.0)) + float(rp.get("end", 1.0))) * 0.5
            picks.append((ts, "replay_slowmo"))
    else:
        # Sample inter-rally dead time (usually player closeups / crowd / towel breaks!)
        gaps = []
        for idx in range(len(rallies) - 1):
            g0 = float(rallies[idx].get("end", 0.0)) + 1.0
            g1 = float(rallies[idx + 1].get("start", 0.0)) - 1.0
            if g1 - g0 >= 1.5:
                gaps.append((g0 + g1) * 0.5)
        for ts in gaps[:n_neg_target]:
            picks.append((ts, "closeup_player"))

    added: List[Dict[str, Any]] = []
    try:
        for ts, hint_cat in picks[:max_samples]:
            t_clamped = max(0.05, min(max(0.1, dur - 0.1), ts))
            cap.set(cv2.CAP_PROP_POS_MSEC, t_clamped * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            # Run AI pre-classification + closeup check + dynamic table detection on the actual frame
            cu_info = is_closeup_person_frame(frame)
            tbl_det = None if cu_info["isCloseup"] else detect_table_quad_in_frame(frame, orientation=orient)
            near_tbl = _nearest_table(t_clamped)

            if cu_info["isCloseup"]:
                pred_cat = "closeup_player"
                pred_conf = max(0.80, float(cu_info["score"]))
                pred_quad = None
                pred_net = None
                pred_ball = None
                note = f"AI 預判純人物特寫（{cu_info['reason']}），作為無球桌／無球負樣本"
            elif hint_cat in ("replay_slowmo", "crowd_other") and (tbl_det is None or tbl_det["confidence"] < 0.62):
                pred_cat = hint_cat
                pred_conf = 0.76
                pred_quad = None
                pred_net = None
                pred_ball = None
                note = "AI 預判重播／過場鏡頭，請把關確認"
            elif tbl_det is not None and tbl_det["confidence"] >= 0.50:
                pred_cat = "main_table_play"
                pred_conf = float(tbl_det["confidence"])
                pred_quad = tbl_det["quad"]
                pred_net = tbl_det["netLine"]
                pred_ball = _nearest_ball(t_clamped)
                note = f"AI 預鎖 {tbl_det.get('palette', 'table')} 球桌（信心 {int(pred_conf * 100)}%），可拖四點微調或點出球點"
            elif hint_cat == "main_table_play" and near_tbl and near_tbl.get("quad"):
                pred_cat = "main_table_play"
                pred_conf = float(near_tbl.get("confidence") or 0.60)
                pred_quad = near_tbl["quad"]
                pred_net = near_tbl.get("netLine")
                pred_ball = _nearest_ball(t_clamped)
                note = "AI 依時序球桌預標，建議把關確認四點"
            else:
                pred_cat = "closeup_player" if hint_cat == "closeup_player" else "crowd_other"
                pred_conf = 0.65
                pred_quad = None
                pred_net = None
                pred_ball = None
                note = "未偵測到清晰球桌，AI 預判非主球桌（請把關）"

            dkey = f"{project_id}_{int(round(t_clamped * 2))}"
            rec = add_training_sample_from_frame(
                data_dir,
                frame,
                category=pred_cat,
                status="pending",
                source_project_id=project_id,
                source_title=title,
                timestamp_sec=t_clamped,
                table_quad=pred_quad,
                net_line=pred_net,
                ball_point=pred_ball,
                ai_confidence=pred_conf,
                ai_note=note,
                dedupe_key=dkey,
            )
            added.append(rec)
    finally:
        cap.release()

    return {
        "harvested": len(added),
        "summary": get_dataset_summary(data_dir),
    }


def vlm_batch_preverify_pending_samples(data_dir: Any, llm_cfg: Dict[str, Any], max_items: int = 6) -> Dict[str, Any]:
    """'AI Trains AI': Stitch up to 6 pending samples into ONE 3x2 collage and ask VLM to verify categories (~2K tokens!)."""
    from llm_copilot import call_multimodal_llm, record_token_usage

    tdir = get_training_dir(data_dir)
    with _DS_LOCK:
        manifest = _load_manifest_unlocked(data_dir)
        pending = [s for s in manifest["samples"] if s.get("status") == "pending"][:max_items]

    if not pending:
        return {"verified": 0, "message": "目前沒有待把關樣本", "summary": get_dataset_summary(data_dir)}

    tile_w, tile_h = 360, 202
    tiles: List[np.ndarray] = []
    for idx, s in enumerate(pending):
        p = tdir / "frames" / s["imageFile"]
        fr = cv2.imread(str(p)) if p.exists() else None
        if fr is None:
            fr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            fr = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(fr, (4, 4), (72, 28), (15, 20, 32), -1)
        cv2.putText(fr, f"#{idx + 1}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 245, 255), 2, cv2.LINE_AA)
        tiles.append(fr)
    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError("拼圖編碼失敗")

    system_prompt = (
        "You are a table tennis training-data quality verifier. "
        "Classify each numbered frame (#1..#N) into ONE of 4 strict categories: "
        "`main_table_play` (full table clearly visible from broadcast/fixed match view), "
        "`closeup_player` (close-up on player face/body, NO full table), "
        "`replay_slowmo` (angled/oblique slow-motion replay), or "
        "`crowd_other` (audience, scoreboard, transition, court floor). Return ONLY strict JSON."
    )
    user_prompt = f"""請判別這 {len(pending)} 張編號畫面（#1 到 #{len(pending)}）的鏡頭類別，回傳嚴格 JSON：
{{
  "items": [
    {{"index": 1, "category": "main_table_play"|"closeup_player"|"replay_slowmo"|"crowd_other", "hasVisibleBall": true|false, "reason": "簡短繁中依據"}}
  ]
}}"""

    parsed, p_toks, o_toks = call_multimodal_llm(
        llm_cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images_jpeg_bytes=[bytes(buf)],
        max_output_tokens=650,
        temperature=0.1,
    )
    usage = record_token_usage(
        data_dir,
        str(llm_cfg.get("provider") or "gemini"),
        str(llm_cfg.get("model") or ""),
        p_toks,
        o_toks,
        base_url=str(llm_cfg.get("baseUrl") or ""),
    )

    items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
    updated_count = 0
    for it in items:
        idx = int(it.get("index") or 0) - 1
        if 0 <= idx < len(pending):
            cat = str(it.get("category") or "")
            if cat in CAMERA_CLASSES:
                s_id = pending[idx]["id"]
                reason = str(it.get("reason") or "").strip()
                patch: Dict[str, Any] = {
                    "category": cat,
                    "aiNote": f"🤖 大模型預審：{CAMERA_CLASS_LABELS_ZH.get(cat, cat)}（{reason}）",
                }
                if cat != "main_table_play":
                    patch["tableQuad"] = None
                    patch["clearBall"] = True
                elif it.get("hasVisibleBall") is False:
                    patch["clearBall"] = True
                update_training_sample(data_dir, s_id, patch)
                updated_count += 1

    return {
        "verified": updated_count,
        "usage": usage,
        "summary": get_dataset_summary(data_dir),
    }


def _build_colab_notebook_json() -> str:
    """Generate a ready-to-run 1-Click Free Google Colab GPU Training Notebook (.ipynb)."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": "SpinLab_Pro_Train_ONNX_Colab.ipynb", "provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# SpinLab Pro 5.0 — 一鍵免費 Google Colab GPU 訓練專屬桌球 AI 模型\n",
                    "把 SpinLab Pro 匯出的 `SpinLabPro_Training_Dataset.zip` 上傳進來，點上方 **「執行階段 → 全部執行」**，約 10–20 分鐘就能練出專屬的：\n",
                    "1. `camera_cls.onnx`（鏡頭 4 分類守門員：徹底擋掉拍人特寫假球！）\n",
                    "2. `table_pose.onnx`（球桌 4 角點 ＋ 中網 2 端點 關鍵點模型：任何燈光色系球桌秒鎖！）\n",
                    "3. `ball_det.onnx`（專用桌球偵測模型）\n\n",
                    "訓練完畢後下載這 3 個 `.onnx` 檔，回到 SpinLab Pro 5.0「🎓 AI 訓練工廠 → 📤 匯入自訓 ONNX」即可立刻生效！"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q ultralytics onnx onnxslim\n",
                    "from google.colab import files\n",
                    "import zipfile, os\n",
                    "print('請選擇從 SpinLab Pro 5.0 匯出的 SpinLabPro_Training_Dataset.zip：')\n",
                    "uploaded = files.upload()\n",
                    "zip_name = next(iter(uploaded.keys()))\n",
                    "with zipfile.ZipFile(zip_name, 'r') as zf:\n",
                    "    zf.extractall('/content/spinlab_ds')\n",
                    "print('✅ 解壓完成！資料夾結構：', os.listdir('/content/spinlab_ds'))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from ultralytics import YOLO\n",
                    "import shutil, os\n",
                    "os.makedirs('/content/exported_onnx', exist_ok=True)\n\n",
                    "# 1. 訓練鏡頭 4 分類守門員 (camera_cls.onnx)\n",
                    "if os.path.isdir('/content/spinlab_ds/camera_cls/train'):\n",
                    "    m_cls = YOLO('yolo11n-cls.pt')\n",
                    "    m_cls.train(data='/content/spinlab_ds/camera_cls', epochs=25, imgsz=224, batch=32)\n",
                    "    out_cls = m_cls.export(format='onnx', imgsz=224, simplify=True)\n",
                    "    shutil.copy(out_cls, '/content/exported_onnx/camera_cls.onnx')\n",
                    "    print('✅ camera_cls.onnx 訓練與匯出完成！')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. 訓練球桌 4 角點 + 中網 2 點關鍵點模型 (table_pose.onnx)\n",
                    "if os.path.exists('/content/spinlab_ds/table_pose/data.yaml'):\n",
                    "    m_pose = YOLO('yolo11n-pose.pt')\n",
                    "    m_pose.train(data='/content/spinlab_ds/table_pose/data.yaml', epochs=50, imgsz=640, batch=16)\n",
                    "    out_pose = m_pose.export(format='onnx', imgsz=640, simplify=True)\n",
                    "    shutil.copy(out_pose, '/content/exported_onnx/table_pose.onnx')\n",
                    "    print('✅ table_pose.onnx 訓練與匯出完成！')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. 訓練專用桌球偵測模型 (ball_det.onnx)\n",
                    "if os.path.exists('/content/spinlab_ds/ball_det/data.yaml'):\n",
                    "    m_ball = YOLO('yolo11n.pt')\n",
                    "    m_ball.train(data='/content/spinlab_ds/ball_det/data.yaml', epochs=60, imgsz=640, batch=16)\n",
                    "    out_ball = m_ball.export(format='onnx', imgsz=640, simplify=True)\n",
                    "    shutil.copy(out_ball, '/content/exported_onnx/ball_det.onnx')\n",
                    "    print('✅ ball_det.onnx 訓練與匯出完成！')\n\n",
                    "# 打包下載全部 ONNX 模型\n",
                    "shutil.make_archive('/content/SpinLabPro_Trained_ONNX', 'zip', '/content/exported_onnx')\n",
                    "files.download('/content/SpinLabPro_Trained_ONNX.zip')\n",
                ],
            },
        ],
    }
    return json.dumps(nb, ensure_ascii=False, indent=2)


def build_training_dataset_zip(data_dir: Any, include_pending: bool = False) -> bytes:
    """Export all approved (or approved+pending) samples into standard YOLO-cls + YOLO-pose + Ball-det ZIP + Colab Notebook!"""
    tdir = get_training_dir(data_dir)
    with _DS_LOCK:
        all_samples = list(_load_manifest_unlocked(data_dir).get("samples") or [])

    chosen = [
        s for s in all_samples
        if s.get("status") == "approved" or (include_pending and s.get("status") == "pending")
    ]
    rng = random.Random(42)
    rng.shuffle(chosen)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Colab Notebook & README
        zf.writestr("SpinLab_Pro_Train_ONNX_Colab.ipynb", _build_colab_notebook_json().encode("utf-8"))
        zf.writestr(
            "README_如何訓練專屬模型.txt",
            (
                "=== SpinLab Pro 5.0 — AI 訓練 AI 專屬模型訓練包 ===\n\n"
                f"總樣本數：{len(chosen)} 張\n\n"
                "【3 步驟練出您的專屬國家隊模型】\n"
                "1. 開啟 https://colab.research.google.com/ 並上傳本壓縮檔內的 SpinLab_Pro_Train_ONNX_Colab.ipynb\n"
                "2. 上方選單點「執行階段 → 變更執行階段類型 → T4 GPU (免費)」，再點「全部執行」\n"
                "3. 依指示上傳本 ZIP 檔，約 10–20 分鐘後會自動下載 SpinLabPro_Trained_ONNX.zip；\n"
                "   解壓出 camera_cls.onnx / table_pose.onnx / ball_det.onnx 後，回到 SpinLab Pro 5.0\n"
                "   「🎓 AI 訓練工廠 → 📤 匯入自訓 ONNX 模型」，立即自動接管取代舊規則！\n"
            ).encode("utf-8"),
        )

        # Data YAMLs
        zf.writestr(
            "table_pose/data.yaml",
            (
                "path: /content/spinlab_ds/table_pose\n"
                "train: images/train\n"
                "val: images/val\n"
                "kpt_shape: [6, 3]\n"
                "names:\n"
                "  0: table\n"
            ).encode("utf-8"),
        )
        zf.writestr(
            "ball_det/data.yaml",
            (
                "path: /content/spinlab_ds/ball_det\n"
                "train: images/train\n"
                "val: images/val\n"
                "names:\n"
                "  0: ball\n"
            ).encode("utf-8"),
        )

        ball_csv_lines = ["image,category,visible,x_norm,y_norm,timestamp_sec,source"]

        for idx, s in enumerate(chosen):
            img_path = tdir / "frames" / str(s.get("imageFile") or "")
            if not img_path.exists():
                continue
            img_bytes = img_path.read_bytes()
            split = "val" if (idx % 5 == 0 and len(chosen) >= 5) else "train"
            cat = str(s.get("category") or "main_table_play")
            stem = Path(img_path.name).stem

            # (A) YOLO11-cls folder structure
            zf.writestr(f"camera_cls/{split}/{cat}/{img_path.name}", img_bytes)

            # (B) YOLO11-pose (6 keypoints: TL, TR, BR, BL, NetTop, NetBot) + Negative frames (empty label!)
            zf.writestr(f"table_pose/images/{split}/{img_path.name}", img_bytes)
            if cat == "main_table_play" and s.get("tableQuad") and len(s["tableQuad"]) == 4:
                q = s["tableQuad"]
                nl = s.get("netLine") if (s.get("netLine") and len(s["netLine"]) == 2) else default_net_from_quad(q)
                xs = [float(p[0]) for p in q]
                ys = [float(p[1]) for p in q]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                bw, bh = max(0.02, x1 - x0), max(0.02, y1 - y0)
                kpts6 = [q[0], q[1], q[2], q[3], nl[0], nl[1]]
                kp_str = " ".join(f"{float(p[0]):.5f} {float(p[1]):.5f} 2" for p in kpts6)
                lbl = f"0 {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f} {kp_str}\n"
            else:
                # Negative sample (closeup player / replay / crowd -> empty file teaches model ZERO false tables!)
                lbl = ""
            zf.writestr(f"table_pose/labels/{split}/{stem}.txt", lbl.encode("utf-8"))

            # (C) Ball detection dataset (YOLO + TrackNet CSV!)
            zf.writestr(f"ball_det/images/{split}/{img_path.name}", img_bytes)
            bp = s.get("ballPoint")
            if cat == "main_table_play" and bp and len(bp) == 2:
                bx, by = float(bp[0]), float(bp[1])
                ball_lbl = f"0 {bx:.5f} {by:.5f} 0.02200 0.03600\n"
                ball_csv_lines.append(f"{img_path.name},{cat},1,{bx:.5f},{by:.5f},{s.get('timestampSec', 0)},{s.get('sourceProjectId', '')}")
            else:
                ball_lbl = ""
                ball_csv_lines.append(f"{img_path.name},{cat},0,0,0,{s.get('timestampSec', 0)},{s.get('sourceProjectId', '')}")
            zf.writestr(f"ball_det/labels/{split}/{stem}.txt", ball_lbl.encode("utf-8"))

        zf.writestr("ball_det/ball_coords.csv", "\n".join(ball_csv_lines).encode("utf-8"))
        zf.writestr("manifest_snapshot.json", json.dumps({"samples": chosen}, ensure_ascii=False, indent=2).encode("utf-8"))

    return buf.getvalue()
