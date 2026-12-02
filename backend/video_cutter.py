"""Multi-Angle Categorized Video Cutter & Per-Rally Clip Exporter (SpinLab Pro 3.0).

Automatically classifies broadcast footage into 6 dedicated camera-angle tracks and
cuts + concatenates each category with FFmpeg into its own seamless H.264 MP4 alongside
frame-accurate bidirectional timestamp maps (`clean_t <-> raw_t`) and a 1-click ZIP bundle:
  01. fixed_table      — 固定球桌主視角（落點短長球／三段／步法基準）
  02. serve_eye_level  — 選手發球平視視角（拋球高度／手腕假動作／拍面角度）
  03. oblique_side     — 斜面側拍視角（重心起伏／側身揮拍弧線／過網高度）
  04. replay_slowmo    — REPLAY 慢動作重播（高速微動作與旋轉吃球細節）
  05. camera_pan       — 動態運鏡／跟拍鏡頭（分離非固定掃鏡，避免干擾座標）
  06. closeup_reaction — 選手特寫／場邊反應（濾除擦汗間隙／心理反應回顧）
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SHOT_CATEGORY_ORDER: List[str] = [
    "fixed_table",
    "serve_eye_level",
    "oblique_side",
    "replay_slowmo",
    "camera_pan",
    "closeup_reaction",
]

SHOT_CATEGORY_META: Dict[str, Dict[str, str]] = {
    "fixed_table": {
        "key": "fixed_table",
        "code": "01",
        "label": "固定球桌主視角",
        "shortLabel": "固定球桌",
        "color": "#10b981",
        "analysisUse": "落點短/長球實測、三段得分率、步法距離與球速物理基準",
        "filenameSlug": "01_固定球桌主視角",
    },
    "serve_eye_level": {
        "key": "serve_eye_level",
        "code": "02",
        "label": "選手發球平視視角",
        "shortLabel": "發球平視",
        "color": "#38bdf8",
        "analysisUse": "發球拋球高度、手腕假動作、拍面摩擦角度與觸球隱蔽性分析",
        "filenameSlug": "02_選手發球平視視角",
    },
    "oblique_side": {
        "key": "oblique_side",
        "code": "03",
        "label": "斜面側拍視角",
        "shortLabel": "斜面側拍",
        "color": "#f59e0b",
        "analysisUse": "身體重心起伏、側身拉球揮拍弧線、過網高度與前後站位深淺",
        "filenameSlug": "03_斜面側拍視角",
    },
    "replay_slowmo": {
        "key": "replay_slowmo",
        "code": "04",
        "label": "REPLAY 慢動作重播",
        "shortLabel": "REPLAY重播",
        "color": "#ef4444",
        "analysisUse": "高速慢動作逐格檢視：膠皮吃球瞬間、旋轉方向與細部手腕力學",
        "filenameSlug": "04_REPLAY慢動作重播",
    },
    "camera_pan": {
        "key": "camera_pan",
        "code": "05",
        "label": "動態運鏡／跟拍鏡頭",
        "shortLabel": "動態運鏡",
        "color": "#a855f7",
        "analysisUse": "分離非固定機位掃鏡與跟拍運鏡，避免污染固定球桌座標系",
        "filenameSlug": "05_動態運鏡跟拍",
    },
    "closeup_reaction": {
        "key": "closeup_reaction",
        "code": "06",
        "label": "選手特寫／場邊反應",
        "shortLabel": "選手特寫",
        "color": "#94a3b8",
        "analysisUse": "分離擦汗、撿球與慶祝特寫，可回顧關鍵分抗壓心理與暫停調整",
        "filenameSlug": "06_選手特寫反應",
    },
}


def _win_popen_kwargs() -> Dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _probe_has_audio(video_path: str) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                video_path,
            ],
            stderr=subprocess.DEVNULL,
            timeout=8,
            **_win_popen_kwargs(),
        )
        return b"audio" in out.lower()
    except Exception:
        return False


def compute_fixed_table_segments(
    rallies: List[Dict[str, Any]],
    camera_segments: List[Dict[str, Any]],
    raw_duration: float,
    pre_pad: float = 0.50,
    post_pad: float = 0.35,
    merge_gap: float = 0.40,
) -> List[Dict[str, Any]]:
    """Compute clean fixed-table segments clamped strictly to main_broadcast non-replay intervals."""
    if not rallies or raw_duration <= 0:
        return []

    main_windows: List[Tuple[float, float]] = []
    for seg in camera_segments or []:
        cam_t = seg.get("type") or seg.get("angle")
        if cam_t == "main_broadcast" and not seg.get("isReplay"):
            s = max(0.0, float(seg.get("start", 0.0)))
            e = min(raw_duration, float(seg.get("end", raw_duration)))
            if e > s + 0.2:
                main_windows.append((s, e))

    if not main_windows:
        main_windows = [(0.0, raw_duration)]

    def _clamp_to_main_window(r_start: float, r_end: float) -> Tuple[float, float]:
        best_win: Optional[Tuple[float, float]] = None
        best_overlap = -1.0
        for ws, we in main_windows:
            ov = min(r_end, we) - max(r_start, ws)
            if ov > best_overlap:
                best_overlap = ov
                best_win = (ws, we)
        if best_win is None or best_overlap <= 0:
            return max(0.0, r_start - pre_pad), min(raw_duration, r_end + post_pad)
        ws, we = best_win
        s = max(ws, r_start - pre_pad)
        e = min(we, r_end + post_pad)
        if e <= s + 0.15:
            s = max(0.0, r_start)
            e = min(raw_duration, r_end)
        return s, e

    def _gap_is_clean_main(t1: float, t2: float) -> bool:
        if t2 <= t1:
            return True
        for ws, we in main_windows:
            if ws <= t1 + 0.05 and we >= t2 - 0.05:
                return True
        return False

    raw_intervals: List[Dict[str, Any]] = []
    for r in sorted(rallies, key=lambda x: float(x.get("start", 0.0))):
        rs = float(r.get("start", 0.0))
        re = float(r.get("end", rs + 1.0))
        cs, ce = _clamp_to_main_window(rs, re)
        if ce <= cs + 0.20:
            continue
        rid = int(r.get("id", len(raw_intervals) + 1))
        if (
            raw_intervals
            and cs <= raw_intervals[-1]["rawEnd"] + merge_gap
            and _gap_is_clean_main(raw_intervals[-1]["rawEnd"], cs)
        ):
            raw_intervals[-1]["rawEnd"] = max(raw_intervals[-1]["rawEnd"], ce)
            raw_intervals[-1]["rallyIds"].append(rid)
        else:
            raw_intervals.append(
                {
                    "rawStart": round(cs, 3),
                    "rawEnd": round(ce, 3),
                    "rallyIds": [rid],
                }
            )

    clean_cursor = 0.0
    segments: List[Dict[str, Any]] = []
    for idx, iv in enumerate(raw_intervals, start=1):
        dur = max(0.1, round(iv["rawEnd"] - iv["rawStart"], 3))
        segments.append(
            {
                "index": idx,
                "category": "fixed_table",
                "rallyIds": iv["rallyIds"],
                "rawStart": round(iv["rawStart"], 3),
                "rawEnd": round(iv["rawEnd"], 3),
                "cleanStart": round(clean_cursor, 3),
                "cleanEnd": round(clean_cursor + dur, 3),
                "duration": round(dur, 3),
            }
        )
        clean_cursor += dur

    return segments


def _merge_raw_intervals(
    raw_list: List[Tuple[float, float, str]],
    raw_duration: float,
    cat_key: str,
    merge_gap: float = 0.45,
    min_dur: float = 0.40,
) -> List[Dict[str, Any]]:
    """Merge sorted (start, end, note) intervals into clean bidirectional segment maps."""
    if not raw_list or raw_duration <= 0:
        return []
    ordered = sorted(raw_list, key=lambda x: x[0])
    merged: List[List[Any]] = []
    for s, e, lbl in ordered:
        cs = max(0.0, min(raw_duration, float(s)))
        ce = max(0.0, min(raw_duration, float(e)))
        if ce - cs < 0.18:
            continue
        if merged and cs <= merged[-1][1] + merge_gap:
            merged[-1][1] = max(merged[-1][1], ce)
        else:
            merged.append([cs, ce, lbl])

    cursor = 0.0
    out: List[Dict[str, Any]] = []
    for cs, ce, lbl in merged:
        dur = round(ce - cs, 3)
        if dur < min_dur:
            continue
        out.append(
            {
                "index": len(out) + 1,
                "category": cat_key,
                "rallyIds": [],
                "label": lbl,
                "rawStart": round(cs, 3),
                "rawEnd": round(ce, 3),
                "cleanStart": round(cursor, 3),
                "cleanEnd": round(cursor + dur, 3),
                "duration": dur,
            }
        )
        cursor += dur
    return out


def compute_categorized_segments(
    rallies: List[Dict[str, Any]],
    replays: List[Dict[str, Any]],
    camera_segments: List[Dict[str, Any]],
    raw_duration: float,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build exact bidirectional segment maps for all 6 broadcast camera categories."""
    result: Dict[str, List[Dict[str, Any]]] = {k: [] for k in SHOT_CATEGORY_ORDER}
    if raw_duration <= 0:
        return result

    # 1. Fixed Table (tight live rallies on fixed main broadcast camera)
    result["fixed_table"] = compute_fixed_table_segments(rallies, camera_segments, raw_duration)

    # 2. Slow-Motion Replays (prefer verified AI replay spans, supplemented by shots tagged replay_slowmo)
    replay_raw: List[Tuple[float, float, str]] = []
    for rp in replays or []:
        rs = float(rp.get("start", 0.0))
        re = float(rp.get("end", rs))
        if re > rs + 0.35:
            replay_raw.append((rs, re, f"REPLAY #{rp.get('id', '')} ({rp.get('camera_angle', '慢動作重播')})"))
    for sh in camera_segments or []:
        if sh.get("cutCategory") == "replay_slowmo" or sh.get("isReplay"):
            ss = float(sh.get("start", 0.0))
            se = float(sh.get("end", ss))
            if se > ss + 0.35 and not any(min(se, e) - max(ss, s) > 0.4 for s, e, _ in replay_raw):
                replay_raw.append((ss, se, sh.get("cutCategoryLabel") or "REPLAY 慢動作重播"))
    result["replay_slowmo"] = _merge_raw_intervals(replay_raw, raw_duration, "replay_slowmo")

    # Helper to ensure non-replay categories never overlap verified replay intervals
    rep_spans = [(seg["rawStart"], seg["rawEnd"]) for seg in result["replay_slowmo"]]

    def _overlaps_replay(s: float, e: float) -> bool:
        dur = max(0.1, e - s)
        for rs, re in rep_spans:
            ov = max(0.0, min(e, re) - max(s, rs))
            if ov / dur >= 0.35:
                return True
        return False

    # 3..6. Serve Eye-Level, Oblique Side, Dynamic Camera Pan, Close-Up Reaction
    buckets: Dict[str, List[Tuple[float, float, str]]] = {
        "serve_eye_level": [],
        "oblique_side": [],
        "camera_pan": [],
        "closeup_reaction": [],
    }
    for sh in camera_segments or []:
        ss = float(sh.get("start", 0.0))
        se = float(sh.get("end", ss))
        if se <= ss + 0.25 or _overlaps_replay(ss, se):
            continue
        cat = sh.get("cutCategory")
        if not cat:
            ang = sh.get("angle") or sh.get("type") or ""
            if ang == "serve_eye_level":
                cat = "serve_eye_level"
            elif ang == "camera_pan":
                cat = "camera_pan"
            elif ang in ("oblique_side", "diagonal_replay_angle"):
                cat = "oblique_side"
            elif ang == "closeup_break":
                cat = "closeup_reaction"
        if cat in buckets:
            buckets[cat].append((ss, se, sh.get("cutCategoryLabel") or SHOT_CATEGORY_META[cat]["label"]))

    for cat_key, raw_ivs in buckets.items():
        result[cat_key] = _merge_raw_intervals(raw_ivs, raw_duration, cat_key)

    return result


def map_raw_to_clean_time(raw_t: float, segments: List[Dict[str, Any]]) -> Optional[float]:
    for seg in segments:
        if seg["rawStart"] - 0.05 <= raw_t <= seg["rawEnd"] + 0.05:
            clamped = max(seg["rawStart"], min(seg["rawEnd"], raw_t))
            return round(seg["cleanStart"] + (clamped - seg["rawStart"]), 3)
    return None


def map_clean_to_raw_time(clean_t: float, segments: List[Dict[str, Any]]) -> float:
    for seg in segments:
        if seg["cleanStart"] - 0.05 <= clean_t <= seg["cleanEnd"] + 0.05:
            clamped = max(seg["cleanStart"], min(seg["cleanEnd"], clean_t))
            return round(seg["rawStart"] + (clamped - seg["cleanStart"]), 3)
    if segments:
        if clean_t < segments[0]["cleanStart"]:
            return segments[0]["rawStart"]
        return segments[-1]["rawEnd"]
    return clean_t


def _ffmpeg_concat_segments_chunked(
    ffmpeg: str,
    video_path: str,
    segments: List[Dict[str, Any]],
    out_mp4: Path,
    has_audio: bool,
) -> None:
    """Fast keyframe-seek per-segment cut + lossless concat demuxer for long 30-90+ min matches.

    Placing -ss BEFORE -i jumps directly to each rally keyframe in milliseconds instead of linearly
    decoding the entire 45-minute file 6 times, keeps RAM constant, and avoids Windows' 32K CLI limit.
    """
    use_audio = bool(has_audio)
    any_audio_dropped = False
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".seg_", dir=str(out_mp4.parent)) as tmp_str:
        tmp_dir = Path(tmp_str)
        written_files: List[Path] = []

        for i, seg in enumerate(segments):
            s = max(0.0, float(seg["rawStart"]))
            e = float(seg["rawEnd"])
            dur = max(0.15, e - s)
            seg_mp4 = tmp_dir / f"seg_{i:04d}.mp4"

            def _build_seg_cmd(with_audio: bool) -> List[str]:
                c = [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{s:.3f}",
                    "-i",
                    video_path,
                    "-t",
                    f"{dur:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-video_track_timescale",
                    "90000",
                ]
                if with_audio:
                    c += ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
                else:
                    c += ["-an"]
                c += ["-avoid_negative_ts", "make_zero", str(seg_mp4)]
                return c

            try:
                subprocess.run(_build_seg_cmd(use_audio), check=True, timeout=120, **_win_popen_kwargs())
            except Exception:
                if use_audio:
                    subprocess.run(_build_seg_cmd(False), check=True, timeout=120, **_win_popen_kwargs())
                    any_audio_dropped = True
                    if i == 0:
                        use_audio = False
                else:
                    raise

            if seg_mp4.exists() and seg_mp4.stat().st_size > 200:
                written_files.append(seg_mp4)

        if not written_files:
            raise RuntimeError("FFmpeg 分段切割未產生有效片段")

        if len(written_files) == 1:
            shutil.copy2(written_files[0], out_mp4)
            return

        concat_list = tmp_dir / "concat.txt"
        concat_lines = [f"file '{p.name}'\n" for p in written_files]
        concat_list.write_text("".join(concat_lines), encoding="utf-8")

        copy_flags = ["-c:v", "copy", "-an"] if (not use_audio or any_audio_dropped) else ["-c", "copy"]
        concat_cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            *copy_flags,
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        try:
            subprocess.run(concat_cmd, check=True, timeout=300, **_win_popen_kwargs())
        except Exception:
            if copy_flags == ["-c", "copy"]:
                fallback_cmd = [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c:v",
                    "copy",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ]
                subprocess.run(fallback_cmd, check=True, timeout=300, **_win_popen_kwargs())
            else:
                raise


def _ffmpeg_concat_segments(
    ffmpeg: str,
    video_path: str,
    segments: List[Dict[str, Any]],
    out_mp4: Path,
    has_audio: bool,
    raw_duration: float = 0.0,
    force_chunked: bool = False,
) -> None:
    """Cut and concatenate arbitrary segments frame-accurately into a browser-ready H.264 MP4.

    Uses fast single-pass filter_complex for short clips (<=18 segments & <=3 min), and automatically
    switches to fast keyframe-seek per-segment + lossless concat demuxer for 30-90+ minute matches.
    """
    if force_chunked or len(segments) > 18 or raw_duration > 180.0:
        _ffmpeg_concat_segments_chunked(ffmpeg, video_path, segments, out_mp4, has_audio)
        return

    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for i, seg in enumerate(segments):
        s = seg["rawStart"]
        e = seg["rawEnd"]
        filter_parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]")
        if has_audio:
            filter_parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]")
            concat_inputs.append(f"[v{i}][a{i}]")
        else:
            concat_inputs.append(f"[v{i}]")

    n = len(segments)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[outv][outa]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[outv]")

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[outv]",
    ]
    if has_audio:
        cmd += ["-map", "[outa]", "-c:a", "aac", "-b:a", "128k"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    try:
        subprocess.run(cmd, check=True, timeout=420, **_win_popen_kwargs())
    except Exception:
        if has_audio:
            v_parts = [
                f"[0:v]trim=start={seg['rawStart']:.3f}:end={seg['rawEnd']:.3f},setpts=PTS-STARTPTS[v{i}]"
                for i, seg in enumerate(segments)
            ]
            v_inputs = "".join(f"[v{i}]" for i in range(n))
            v_parts.append(f"{v_inputs}concat=n={n}:v=1:a=0[outv]")
            cmd_vo = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                video_path,
                "-filter_complex",
                ";".join(v_parts),
                "-map",
                "[outv]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            subprocess.run(cmd_vo, check=True, timeout=420, **_win_popen_kwargs())
        else:
            raise


def build_categorized_angle_videos(
    video_path: str,
    rallies: List[Dict[str, Any]],
    replays: List[Dict[str, Any]],
    camera_segments: List[Dict[str, Any]],
    raw_duration: float,
    output_dir: str,
    cut_id: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Cut & merge all detected broadcast camera angles into separate continuous MP4 files."""
    cat_segments = compute_categorized_segments(rallies, replays, camera_segments, raw_duration)
    fixed_segs = cat_segments.get("fixed_table") or []
    if not any(cat_segments.values()):
        return None

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cut_id:
        anchor_seg = fixed_segs[0] if fixed_segs else next(s[0] for s in cat_segments.values() if s)
        sig = f"{os.path.abspath(video_path)}|{len(fixed_segs)}|{anchor_seg['rawStart']}|{raw_duration:.2f}"
        cut_id = "cut_" + hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]

    has_audio = _probe_has_audio(video_path)
    non_empty_cats = [k for k in SHOT_CATEGORY_ORDER if cat_segments.get(k)]

    category_tracks: List[Dict[str, Any]] = []
    primary_mp4 = out_dir / f"{cut_id}.mp4"

    for idx_c, cat_key in enumerate(SHOT_CATEGORY_ORDER):
        meta = SHOT_CATEGORY_META[cat_key]
        segs = cat_segments.get(cat_key) or []
        if not segs:
            category_tracks.append(
                {
                    **meta,
                    "available": False,
                    "segmentCount": 0,
                    "totalDuration": 0.0,
                    "sharePct": 0.0,
                    "fileSizeBytes": 0,
                    "outputPath": None,
                    "streamUrl": None,
                    "downloadUrl": None,
                    "segments": [],
                }
            )
            continue

        if progress_cb:
            done_idx = non_empty_cats.index(cat_key) + 1
            pct = 86 + int(round((done_idx / max(1, len(non_empty_cats))) * 7))
            progress_cb(
                min(93, pct),
                f"FFmpeg 分類切割合併 ({done_idx}/{len(non_empty_cats)})：{meta['label']}（{len(segs)} 段）...",
            )

        out_mp4 = primary_mp4 if cat_key == "fixed_table" else (out_dir / f"{cut_id}_{cat_key}.mp4")
        try:
            _ffmpeg_concat_segments(
                ffmpeg,
                video_path,
                segs,
                out_mp4,
                has_audio,
                raw_duration=raw_duration,
            )
        except Exception:
            if out_mp4.exists():
                try:
                    out_mp4.unlink()
                except OSError:
                    pass

        tot_dur = round(sum(s["duration"] for s in segs), 2)
        fsize = out_mp4.stat().st_size if out_mp4.exists() else 0
        category_tracks.append(
            {
                **meta,
                "available": out_mp4.exists() and fsize > 1000,
                "segmentCount": len(segs),
                "totalDuration": tot_dur,
                "sharePct": round(min(100.0, (tot_dur / max(raw_duration, 0.1)) * 100.0), 1),
                "fileSizeBytes": fsize,
                "outputPath": str(out_mp4),
                "streamUrl": f"/api/cuts/{cut_id}/category/{cat_key}/stream",
                "downloadUrl": f"/api/cuts/{cut_id}/category/{cat_key}/download",
                "segments": segs,
            }
        )

    fixed_track = next((t for t in category_tracks if t["key"] == "fixed_table"), None)
    clean_dur = fixed_track["totalDuration"] if fixed_track else 0.0
    removed_sec = round(max(0.0, raw_duration - clean_dur), 2)
    compression = round(clean_dur / max(raw_duration, 0.1), 3)
    active_cnt = sum(1 for t in category_tracks if t["available"])

    return {
        "cutId": cut_id,
        "outputPath": str(primary_mp4) if primary_mp4.exists() else "",
        "sourcePath": str(video_path),
        "streamUrl": f"/api/cuts/{cut_id}/stream",
        "downloadUrl": f"/api/cuts/{cut_id}/download",
        "bundleZipUrl": f"/api/cuts/{cut_id}/bundle.zip",
        "fileSizeBytes": primary_mp4.stat().st_size if primary_mp4.exists() else 0,
        "rawDuration": round(raw_duration, 2),
        "cleanDuration": clean_dur,
        "removedSec": removed_sec,
        "compressionRatio": compression,
        "segmentCount": len(fixed_segs),
        "segments": fixed_segs,
        "activeCategoryCount": active_cnt,
        "categoryTracks": category_tracks,
    }


def build_fixed_table_continuous_video(
    video_path: str,
    rallies: List[Dict[str, Any]],
    camera_segments: List[Dict[str, Any]],
    raw_duration: float,
    output_dir: str,
    cut_id: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    replays: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Backward-compatible entry point that generates fixed-table + all categorized angle videos."""
    return build_categorized_angle_videos(
        video_path=video_path,
        rallies=rallies,
        replays=replays or [],
        camera_segments=camera_segments,
        raw_duration=raw_duration,
        output_dir=output_dir,
        cut_id=cut_id,
        progress_cb=progress_cb,
    )


def get_category_mp4_path(output_dir: str | Path, cut_id: str, cat_key: str) -> Optional[Path]:
    """Resolve the on-disk MP4 path for a specific camera category."""
    if cat_key not in SHOT_CATEGORY_META:
        return None
    out_dir = Path(output_dir)
    if cat_key == "fixed_table":
        return out_dir / f"{cut_id}.mp4"
    return out_dir / f"{cut_id}_{cat_key}.mp4"


def build_categorized_zip_bundle(
    output_dir: str | Path,
    cut_id: str,
    clean_cut_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Package all generated categorized MP4 tracks + timeline mapping JSON into a single ZIP file."""
    out_dir = Path(output_dir)
    zip_path = out_dir / f"{cut_id}_categorized_bundle.zip"
    tracks = (clean_cut_meta or {}).get("categoryTracks") or []

    included: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for cat_key in SHOT_CATEGORY_ORDER:
            mp4 = get_category_mp4_path(out_dir, cut_id, cat_key)
            if mp4 and mp4.exists() and mp4.stat().st_size > 1000:
                meta = SHOT_CATEGORY_META[cat_key]
                arc_name = f"SpinLabPro3_{cut_id}/{meta['filenameSlug']}.mp4"
                zf.write(mp4, arcname=arc_name)
                tr = next((t for t in tracks if t.get("key") == cat_key), {})
                included.append(
                    {
                        "file": f"{meta['filenameSlug']}.mp4",
                        "category": cat_key,
                        "label": meta["label"],
                        "analysisUse": meta["analysisUse"],
                        "segmentCount": tr.get("segmentCount", 0),
                        "totalDurationSec": tr.get("totalDuration", 0.0),
                        "segments": tr.get("segments", []),
                    }
                )

        readme_lines = [
            "SpinLab Pro 3.0 — 運鏡與拍攝視角分門別類自動切割合併包",
            "=" * 56,
            "",
            "本壓縮包將原始桌球轉播影片依照鏡頭視角與運鏡特性自動分類、切割並合併：",
            "",
        ]
        for item in included:
            readme_lines.append(
                f"• {item['file']} ({item['segmentCount']} 段，共 {item['totalDurationSec']}s)\n"
                f"  分析用途：{item['analysisUse']}"
            )
        readme_lines.append("")
        readme_lines.append("時間軸對照表請見 segments_timeline_map.json（含 rawStart/rawEnd 與 cleanStart/cleanEnd）。")
        zf.writestr(f"SpinLabPro3_{cut_id}/README_分類切割說明.txt", "\n".join(readme_lines).encode("utf-8"))
        zf.writestr(
            f"SpinLabPro3_{cut_id}/segments_timeline_map.json",
            json.dumps({"cutId": cut_id, "tracks": included}, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    return zip_path


def export_single_rally_clip(
    source_video_path: str,
    start_sec: float,
    end_sec: float,
    output_path: str,
) -> Path:
    """Export an individual frame-accurate rally MP4 clip using FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("系統未偵測到 FFmpeg，無法匯出單回合影片")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.3, end_sec - start_sec)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        source_video_path,
        "-t",
        f"{dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if _probe_has_audio(source_video_path):
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True, timeout=60, **_win_popen_kwargs())
    return out
