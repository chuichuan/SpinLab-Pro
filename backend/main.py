"""SpinLab Pro v2 — FastAPI Backend Server.

Provides:
  - Curated & live-searchable WTT YouTube match catalog
  - Instant YouTube Storyboard + Heatmap Multi-Angle AI Pre-Scan
  - Real-time Browser HD Capture (getDisplayMedia) RapidOCR + Replay AI Sessions
  - Full HD Video Upload & Broadcast AI Analysis (Scoreboard OCR + Optical Flow + 6-Signal Replay Filter)
  - Built-in 720p WTT Multi-Angle Broadcast Demo MP4 with HTTP 206 Range Streaming
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyzer import (
    LiveScanSession,
    analyze_video_file,
    analyze_youtube_storyboard,
    download_youtube_video,
    extract_youtube_id,
)
from demo_generator import ensure_wtt_demo_video
from paths import get_bundle_dir, get_data_dir, is_frozen, setup_bundled_binaries
from pose_racket_tracker import get_model_status
from video_cutter import (
    SHOT_CATEGORY_META,
    build_categorized_zip_bundle,
    export_single_rally_clip,
    get_category_mp4_path,
)
from wtt_catalog import get_curated_matches, search_wtt_youtube

setup_bundled_binaries()

BASE_DIR = get_bundle_dir()
FRONTEND_DIR = BASE_DIR / "frontend"
CACHE_DIR = get_data_dir()
VIDEOS_DIR = CACHE_DIR / "videos"
UPLOADS_DIR = CACHE_DIR / "uploads"
ANALYSES_DIR = CACHE_DIR / "analyses"
CUTS_DIR = CACHE_DIR / "cuts"
CLIPS_DIR = CACHE_DIR / "clips"

for d in (VIDEOS_DIR, UPLOADS_DIR, ANALYSES_DIR, CUTS_DIR, CLIPS_DIR):
    d.mkdir(parents=True, exist_ok=True)

WTT_DEMO_MP4 = VIDEOS_DIR / "wtt_demo_broadcast_v31.mp4"
PROJECTS_INDEX_FILE = ANALYSES_DIR / "projects_index.json"
PROJECTS_LOCK = threading.Lock()

app = FastAPI(title="SpinLab Pro 3.2 — AI 桌球整場實測・ITTF 換邊＋球衣 Re-ID・骨架自動慣用手與戰略教練系統", version="3.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Registry mapping cut_id -> {"sourcePath": ..., "rallies": ..., "cleanCut": ...}
CUT_REGISTRY: Dict[str, Dict[str, Any]] = {}
CUT_LOCK = threading.Lock()


def _register_cut_metadata(result: Dict[str, Any], source_path: str) -> None:
    cc = result.get("cleanCut")
    if not cc or not cc.get("cutId"):
        return
    with CUT_LOCK:
        CUT_REGISTRY[cc["cutId"]] = {
            "sourcePath": str(source_path),
            "rallies": {int(r["id"]): {"start": float(r["start"]), "end": float(r["end"])} for r in (result.get("rallies") or [])},
            "cleanCut": cc,
        }


def _safe_project_id(pid: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", (pid or "").strip())[:64]
    return clean or f"proj_{uuid.uuid4().hex[:10]}"


def _read_projects_index_unlocked() -> List[Dict[str, Any]]:
    if not PROJECTS_INDEX_FILE.exists():
        return []
    try:
        data = json.loads(PROJECTS_INDEX_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_projects_index_unlocked(entries: List[Dict[str, Any]]) -> None:
    tmp = PROJECTS_INDEX_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, PROJECTS_INDEX_FILE)


def _find_local_video_for_project(entry: Dict[str, Any]) -> Tuple[Optional[Path], Optional[str]]:
    yt_id = entry.get("youtubeId")
    if yt_id:
        p = VIDEOS_DIR / f"yt_{yt_id}.mp4"
        if p.exists() and p.stat().st_size > 50_000:
            return p, f"/api/videos/yt/{yt_id}/stream"
    vid = entry.get("videoId")
    if vid:
        for p in UPLOADS_DIR.glob(f"{vid}.*"):
            if p.exists() and p.stat().st_size > 10_000:
                return p, f"/api/videos/upload/{vid}/stream"
    return None, None


def _save_project_record(
    result: Dict[str, Any],
    *,
    project_id: Optional[str] = None,
    source_type: str = "upload",
    title: Optional[str] = None,
    youtube_id: Optional[str] = None,
    youtube_url: Optional[str] = None,
    video_id: Optional[str] = None,
    source_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist full analysis JSON and upsert summary entry into projects_index.json (YouTube-URL & video memory)."""
    yt_meta = result.get("youtube") if isinstance(result.get("youtube"), dict) else {}
    yt_id = youtube_id or yt_meta.get("id") or extract_youtube_id(youtube_url or yt_meta.get("url") or "")
    yt_url = youtube_url or yt_meta.get("url") or (f"https://www.youtube.com/watch?v={yt_id}" if yt_id else None)
    vid = video_id or result.get("videoId")

    if not project_id:
        if yt_id:
            project_id = f"yt_{yt_id}"
        elif vid:
            project_id = f"up_{vid}"
        else:
            project_id = f"imp_{uuid.uuid4().hex[:10]}"
    pid = _safe_project_id(project_id)

    res_title = (
        title
        or result.get("videoName")
        or yt_meta.get("title")
        or (f"YouTube ({yt_id})" if yt_id else f"分析專案 {pid}")
    )
    cc = result.get("cleanCut") if isinstance(result.get("cleanCut"), dict) else None
    cut_id = cc.get("cutId") if cc else None
    pose_tl = (result.get("poseTracking") or {}).get("poseTimeline") or []
    ball_tr = result.get("ballTracks") or []

    result["projectId"] = pid
    result["videoName"] = res_title
    if vid:
        result["videoId"] = vid
    if yt_id and not isinstance(result.get("youtube"), dict):
        result["youtube"] = {"id": yt_id, "url": yt_url, "title": res_title}
    if source_path:
        _register_cut_metadata(result, source_path)

    result_file = ANALYSES_DIR / f"proj_{pid}.json"
    tmp_res = result_file.with_suffix(".tmp")
    tmp_res.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_res, result_file)

    ar = result.get("analyzedRange")
    analyzed_end = round(float(ar[1]), 1) if isinstance(ar, (list, tuple)) and len(ar) == 2 else round(float(result.get("duration") or 0.0), 1)

    entry = {
        "projectId": pid,
        "sourceType": source_type if source_type in ("youtube", "upload", "imported") else ("youtube" if yt_id else "upload"),
        "youtubeId": yt_id,
        "youtubeUrl": yt_url,
        "videoId": vid,
        "title": res_title,
        "players": result.get("players") or {"A": "Player A", "B": "Player B"},
        "duration": round(float(result.get("duration") or 0.0), 2),
        "analyzedEnd": analyzed_end,
        "rallyCount": len(result.get("rallies") or []),
        "replayCount": len(result.get("replays") or []),
        "poseFrames": len(pose_tl),
        "ballPoints": len(ball_tr),
        "bounceCount": len(result.get("bounceEvents") or []),
        "cutId": cut_id,
        "dataProvenance": result.get("dataProvenance") or "hd_pass1_coarse",
        "analyzedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "resultFile": result_file.name,
    }

    with PROJECTS_LOCK:
        entries = [e for e in _read_projects_index_unlocked() if e.get("projectId") != pid]
        entries.insert(0, entry)
        _write_projects_index_unlocked(entries[:80])

    return entry


def _enrich_project_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(entry)
    vpath, stream_url = _find_local_video_for_project(out)
    out["hasLocalMp4"] = vpath is not None
    out["streamUrl"] = stream_url
    cut_id = out.get("cutId")
    out["hasCleanCut"] = bool(cut_id and (CUTS_DIR / f"{cut_id}.mp4").exists())
    return out


def _load_project_by_id(project_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pid = _safe_project_id(project_id)
    with PROJECTS_LOCK:
        entries = _read_projects_index_unlocked()
        entry = next((e for e in entries if e.get("projectId") == pid), None)
    rfile = ANALYSES_DIR / (entry["resultFile"] if entry and entry.get("resultFile") else f"proj_{pid}.json")
    if not rfile.exists():
        raise HTTPException(status_code=404, detail="找不到此已儲存的分析紀錄檔案")
    res = json.loads(rfile.read_text(encoding="utf-8"))
    if entry is None:
        entry = {
            "projectId": pid,
            "sourceType": "youtube" if (res.get("youtube") or {}).get("id") else "upload",
            "youtubeId": (res.get("youtube") or {}).get("id"),
            "youtubeUrl": (res.get("youtube") or {}).get("url"),
            "videoId": res.get("videoId"),
            "title": res.get("videoName") or pid,
            "cutId": (res.get("cleanCut") or {}).get("cutId"),
            "resultFile": rfile.name,
        }
    enriched = _enrich_project_entry(entry)
    vpath, stream_url = _find_local_video_for_project(enriched)
    res["projectId"] = pid
    if vpath and stream_url:
        res["streamUrl"] = stream_url
        res["downloadedMp4"] = True
        _register_cut_metadata(res, str(vpath))
    else:
        res["downloadedMp4"] = False
        # Still keep cleanCut available if its cut MP4 exists on disk
        if res.get("cleanCut") and not enriched["hasCleanCut"]:
            res["cleanCut"] = None
    return enriched, res


# In-memory job tracker & live-scan sessions
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
LIVE_SESSIONS: Dict[str, LiveScanSession] = {}
SESSIONS_LOCK = threading.Lock()


def _create_job(label: str) -> str:
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {
            "id": jid,
            "status": "running",
            "progress": 2,
            "message": label,
            "result": None,
            "error": None,
        }
    return jid


def _update_job(jid: str, progress: int, message: str) -> None:
    with JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid]["progress"] = max(0, min(100, int(progress)))
            JOBS[jid]["message"] = message


def _finish_job(jid: str, result: Dict[str, Any]) -> None:
    with JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid]["status"] = "completed"
            JOBS[jid]["progress"] = 100
            JOBS[jid]["result"] = result


def _fail_job(jid: str, error: str) -> None:
    with JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid]["status"] = "failed"
            JOBS[jid]["error"] = error
            JOBS[jid]["message"] = error


def _stream_file_range(file_path: Path, request: Request):
    """Serve MP4/WebM with full HTTP 206 Byte-Range support for frame-accurate video seeking."""
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="找不到影片檔案")

    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    ext = file_path.suffix.lower()
    content_type = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
    }.get(ext, "video/mp4")

    if not range_header:
        return FileResponse(str(file_path), media_type=content_type)

    range_val = range_header.strip().lower().replace("bytes=", "")
    parts = range_val.split("-")
    start = int(parts[0]) if parts[0] else 0
    end = int(parts[1]) if len(parts) > 1 and parts[1] else min(start + 1024 * 1024 * 2 - 1, file_size - 1)
    end = min(end, file_size - 1)
    if start > end or start >= file_size:
        raise HTTPException(status_code=416, detail="Range Not Satisfiable")

    chunk_len = end - start + 1

    def iter_bytes():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(iter_bytes(), status_code=206, headers=headers, media_type=content_type)


# ==========================================
# Pydantic Request Models
# ==========================================
class YouTubeRequest(BaseModel):
    url: str
    force: bool = False


class YouTubeDownloadAnalyzeRequest(BaseModel):
    url: str
    force: bool = False
    maxDuration: float = 0.0  # 0 = unlimited full match (30-90+ minutes!)
    sampleFps: float = 4.0
    sensitivity: int = 65
    cookiesBrowser: Optional[str] = None
    scoreboardRoi: Optional[Dict[str, float]] = None
    tableRoi: Optional[Dict[str, float]] = None
    tableOrientation: str = "auto"
    enableHighFpsTracking: bool = True
    enablePoseTracking: bool = True
    autoCutFixedTable: bool = True


class AnalyzeVideoRequest(BaseModel):
    videoId: str
    videoName: Optional[str] = None
    tableRoi: Optional[Dict[str, float]] = None
    scoreboardRoi: Optional[Dict[str, float]] = None
    tableOrientation: str = "auto"
    sensitivity: int = 65
    ballColor: str = "auto"
    sampleFps: float = 4.0
    startSec: float = 0.0
    maxDuration: float = 0.0  # 0 = unlimited full match (30-90+ minutes!)
    enableOcr: bool = True
    enableHighFpsTracking: bool = True
    enablePoseTracking: bool = True
    autoCutFixedTable: bool = True
    playerAHint: Optional[str] = None
    playerBHint: Optional[str] = None


class LiveScanStartRequest(BaseModel):
    duration: float = 300.0
    playerAHint: str = "Player A"
    playerBHint: str = "Player B"
    tableRoi: Optional[Dict[str, float]] = None
    scoreboardRoi: Optional[Dict[str, float]] = None
    tableOrientation: str = "auto"


class LiveScanFrameRequest(BaseModel):
    image: str
    videoTime: float


# ==========================================
# Routes
# ==========================================
UI_READY_EVENT = threading.Event()
UI_READY_INFO: Dict[str, Any] = {}


@app.post("/api/ui-ready")
async def notify_ui_ready(request: Request):
    """Receives live render confirmation from frontend DOM so desktop launcher detects WebView2 black screens."""
    try:
        payload = await request.json()
        if isinstance(payload, dict):
            UI_READY_INFO.update(payload)
    except Exception:
        pass
    UI_READY_EVENT.set()
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>SpinLab Pro 3.2 Frontend Not Found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    ms = get_model_status()
    return {
        "status": "ok",
        "version": "3.2.0",
        "desktopFrozen": is_frozen(),
        "uiReady": UI_READY_EVENT.is_set(),
        "ffmpegAvailable": shutil.which("ffmpeg") is not None,
        "jsRuntimeAvailable": any(shutil.which(x) is not None for x in ("qjs", "qjs.exe", "deno", "deno.exe", "node", "node.exe")),
        "poseModelReady": ms["poseModelReady"],
        "handModelReady": ms["handModelReady"],
        "dataDir": str(CACHE_DIR),
        "engines": [
            "Unlimited Full-Match 30-90+ Min Broadcast & Club Analyzer",
            "ITTF Side-Swap Rules (End-of-Game & Deciding-Game 5-Pt) + Jersey Re-ID Player Identity Tracker",
            "100% Auto Multi-Cue Skeleton/Racket/Impact Handedness Detector",
            "RapidOCR Broadcast Scoreboard Reader",
            "6-Signal Multi-Angle AI Replay Detector",
            "FFmpeg Fast-Seek 6-Angle Categorized Video Cutter & Pure-Duel Fast Review",
            "Pass 2A 25fps Ball + Short/Long Bounce + CVPRW-2025 Spin Physics",
            "Pass 2B RTMO-s ONNX 17-Keypoint Skeleton + RTMDet-Nano-Hand + Racket Blade",
            "AI Strategic & Playstyle Coaching Playbook Engine",
            "YouTube-URL Auto-Memory & Portable .spinlab.json Project Export/Import",
        ],
    }


@app.get("/api/wtt/catalog")
def api_wtt_catalog(
    category: str = "all",
    format: str = "all",
    taiwan_only: bool = False,
    q: str = "",
):
    items = get_curated_matches(category=category, format_filter=format, taiwan_only=taiwan_only, query=q)
    return {"count": len(items), "matches": items}


@app.get("/api/wtt/search")
def api_wtt_search(q: str = "", limit: int = 10):
    try:
        items = search_wtt_youtube(q, limit=limit)
        return {"count": len(items), "matches": items}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"YouTube 搜尋失敗：{exc}") from exc


@app.post("/api/youtube/prescan")
def api_youtube_prescan(req: YouTubeRequest):
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址（例如 https://www.youtube.com/watch?v=...）")

    cache_file = ANALYSES_DIR / f"yt_prescan_v32_{vid}.json"
    if cache_file.exists() and not req.force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return {"cached": True, "result": cached}

    jid = _create_job("正在載入 YouTube WTT 比賽與執行多機位 AI 預掃描...")

    def worker():
        try:
            res = analyze_youtube_storyboard(
                req.url,
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            cache_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            _finish_job(jid, res)
        except Exception as exc:
            _fail_job(jid, str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"cached": False, "jobId": jid}


def _cached_result_needs_longer_range(cached: Dict[str, Any], req_max_duration: float) -> bool:
    """Detect older v3.1.0 6-min truncated caches so v3.1.1 full-match requests automatically upgrade them."""
    dur = float(cached.get("duration") or 0.0)
    ar = cached.get("analyzedRange")
    if dur <= 0.0 or not isinstance(ar, (list, tuple)) or len(ar) != 2:
        return False
    analyzed_end = float(ar[1])
    if analyzed_end >= dur - 15.0:
        return False
    if req_max_duration <= 0.0:
        return True
    return req_max_duration > analyzed_end + 10.0


@app.post("/api/youtube/download-analyze")
def api_youtube_download_analyze(req: YouTubeDownloadAnalyzeRequest):
    """Full Windows Desktop workflow: Download YouTube HD MP4 + OCR/Replay + 25fps Ball/Spin + RTMO-s Skeleton/Racket + 6-Angle Cut + AI Coach + Auto-Memory."""
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址")

    pid = f"yt_{vid}"
    video_file = VIDEOS_DIR / f"yt_{vid}.mp4"
    proj_file = ANALYSES_DIR / f"proj_{pid}.json"
    legacy_cache = ANALYSES_DIR / f"yt_hd_v32_{vid}.json"

    # Instant YouTube-URL Auto-Memory: if already analyzed for the requested full range, load instantly!
    if not req.force and proj_file.exists():
        entry, cached = _load_project_by_id(pid)
        needs_upgrade = video_file.exists() and _cached_result_needs_longer_range(cached, req.maxDuration)
        if not needs_upgrade and (
            video_file.exists()
            or (cached.get("dataProvenance") != "prescan_camera_only" and len(cached.get("rallies") or []) > 0)
        ):
            return {"cached": True, "autoRemembered": True, "project": entry, "result": cached}
    if not req.force and legacy_cache.exists() and video_file.exists():
        cached = json.loads(legacy_cache.read_text(encoding="utf-8"))
        if not _cached_result_needs_longer_range(cached, req.maxDuration):
            cached["streamUrl"] = f"/api/videos/yt/{vid}/stream"
            cached["downloadedMp4"] = True
            _save_project_record(
                cached,
                project_id=pid,
                source_type="youtube",
                youtube_id=vid,
                youtube_url=f"https://www.youtube.com/watch?v={vid}",
                source_path=str(video_file),
            )
            return {"cached": True, "autoRemembered": True, "result": cached}

    jid = _create_job("正在下載 YouTube 高畫質影片並執行一鍵完整 AI 分析（OCR＋骨架＋25fps球軌＋純球桌對決切割＋戰略教練）...")

    def worker():
        try:
            meta = download_youtube_video(
                req.url,
                str(VIDEOS_DIR),
                cookies_browser=req.cookiesBrowser,
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res = analyze_video_file(
                meta["video_path"],
                table_roi=req.tableRoi,
                scoreboard_roi=req.scoreboardRoi,
                table_orientation=req.tableOrientation,
                sensitivity=req.sensitivity,
                sample_fps=req.sampleFps,
                max_duration=req.maxDuration,
                enable_scoreboard_ocr=True,
                enable_high_fps_tracking=req.enableHighFpsTracking,
                enable_pose_tracking=req.enablePoseTracking,
                auto_cut_fixed_table=req.autoCutFixedTable,
                cuts_dir=str(CUTS_DIR),
                cut_id=f"yt_{vid}_v32",
                hint_player_a=meta["player_a"],
                hint_player_b=meta["player_b"],
                progress_cb=lambda p, m: _update_job(jid, 30 + int(p * 0.70), m),
            )
            res["youtube"] = {
                "id": vid,
                "url": meta["url"],
                "title": meta["title"],
                "channel": meta["channel"],
                "thumbnail": meta["thumbnail"],
                "tournament": meta["tournament"],
                "round": meta["round"],
            }
            res["videoName"] = meta["title"]
            res["streamUrl"] = f"/api/videos/yt/{vid}/stream"
            res["downloadedMp4"] = True
            _save_project_record(
                res,
                project_id=pid,
                source_type="youtube",
                title=meta["title"],
                youtube_id=vid,
                youtube_url=meta["url"],
                source_path=meta["video_path"],
            )
            _finish_job(jid, res)
        except Exception as dl_err:
            # Graceful fallback to YouTube Storyboard Pre-Scan so user is never blocked!
            _update_job(jid, 45, f"YouTube 影片串流受限，自動切換為多機位時間軸分析... ({str(dl_err)[:60]})")
            try:
                fb = analyze_youtube_storyboard(
                    req.url,
                    progress_cb=lambda p, m: _update_job(jid, 50 + int(p * 0.50), m),
                )
                fb["downloadFallbackReason"] = str(dl_err)[:240]
                fb["downloadedMp4"] = False
                _save_project_record(
                    fb,
                    project_id=pid,
                    source_type="youtube",
                    title=(fb.get("youtube") or {}).get("title"),
                    youtube_id=vid,
                    youtube_url=f"https://www.youtube.com/watch?v={vid}",
                )
                _finish_job(jid, fb)
            except Exception as exc2:
                _fail_job(jid, f"下載失敗 ({dl_err}) 且預掃描失敗 ({exc2})")

    threading.Thread(target=worker, daemon=True).start()
    return {"cached": False, "jobId": jid}


@app.get("/api/videos/yt/{video_id}/stream")
def stream_youtube_downloaded(video_id: str, request: Request):
    vid = extract_youtube_id(video_id)
    if not vid:
        raise HTTPException(status_code=400, detail="無效的 YouTube ID")
    return _stream_file_range(VIDEOS_DIR / f"yt_{vid}.mp4", request)


@app.post("/api/demo/wtt-broadcast")
def api_demo_wtt_broadcast(force: bool = False):
    """Run (or return cached) full SpinLab Pro 3.0 AI pipeline on the 720p WTT 6-Angle Demo."""
    ensure_wtt_demo_video(str(WTT_DEMO_MP4))
    cache_file = ANALYSES_DIR / "wtt_demo_broadcast_ai_v32.json"
    cut_file = CUTS_DIR / "demo_wtt_v31.mp4"
    if cache_file.exists() and cut_file.exists() and not force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["streamUrl"] = "/api/videos/demo-wtt/stream"
        _register_cut_metadata(cached, str(WTT_DEMO_MP4))
        return {"cached": True, "videoId": "demo-wtt", "streamUrl": "/api/videos/demo-wtt/stream", "result": cached}

    jid = _create_job("正在對 720p WTT 示範執行 OCR 計分、25fps 彈跳旋轉、RTMO-s 雙人骨架/球拍、6 大視角分類切割合併與 AI 教練診斷...")

    def worker():
        try:
            res = analyze_video_file(
                str(WTT_DEMO_MP4),
                table_roi={"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22},
                table_orientation="horizontal_wtt",
                sample_fps=4.0,
                enable_scoreboard_ocr=True,
                enable_high_fps_tracking=True,
                enable_pose_tracking=True,
                auto_cut_fixed_table=True,
                cuts_dir=str(CUTS_DIR),
                cut_id="demo_wtt_v31",
                hint_player_a="WANG CHUQIN (王楚欽)",
                hint_player_b="LIN YUN-JU (林昀儒)",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res["streamUrl"] = "/api/videos/demo-wtt/stream"
            res["videoName"] = "WTT 新加坡大滿貫示範 (720p 骨架/球拍/短長球實測＋6大視角分類切割)"
            _register_cut_metadata(res, str(WTT_DEMO_MP4))
            cache_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            _finish_job(jid, res)
        except Exception as exc:
            _fail_job(jid, str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"cached": False, "jobId": jid, "videoId": "demo-wtt", "streamUrl": "/api/videos/demo-wtt/stream"}


@app.get("/api/videos/demo-wtt/stream")
def stream_demo_wtt(request: Request):
    ensure_wtt_demo_video(str(WTT_DEMO_MP4))
    return _stream_file_range(WTT_DEMO_MP4, request)


# ==========================================
# Multi-Angle Categorized Cut, Bundle ZIP & Per-Rally Clip Endpoints
# ==========================================
def _safe_cut_id(cut_id: str) -> str:
    clean = "".join(ch for ch in cut_id if ch.isalnum() or ch in ("_", "-"))
    if not clean:
        raise HTTPException(status_code=400, detail="無效的剪輯 ID")
    return clean


@app.get("/api/cuts/{cut_id}/stream")
def stream_fixed_table_cut(cut_id: str, request: Request):
    cid = _safe_cut_id(cut_id)
    return _stream_file_range(CUTS_DIR / f"{cid}.mp4", request)


@app.get("/api/cuts/{cut_id}/download")
def download_fixed_table_cut(cut_id: str):
    cid = _safe_cut_id(cut_id)
    path = CUTS_DIR / f"{cid}.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail="找不到純固定球桌連續檔案")
    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename=f"SpinLabPro3_{cid}_01_fixed_table.mp4",
    )


@app.get("/api/cuts/{cut_id}/category/{cat_key}/stream")
def stream_categorized_cut(cut_id: str, cat_key: str, request: Request):
    cid = _safe_cut_id(cut_id)
    path = get_category_mp4_path(CUTS_DIR, cid, cat_key)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail=f"找不到分類視角檔案 ({cat_key})")
    return _stream_file_range(path, request)


@app.get("/api/cuts/{cut_id}/category/{cat_key}/download")
def download_categorized_cut(cut_id: str, cat_key: str):
    cid = _safe_cut_id(cut_id)
    path = get_category_mp4_path(CUTS_DIR, cid, cat_key)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail=f"找不到分類視角檔案 ({cat_key})")
    meta = SHOT_CATEGORY_META[cat_key]
    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename=f"SpinLabPro3_{cid}_{meta['code']}_{cat_key}.mp4",
    )


@app.get("/api/cuts/{cut_id}/bundle.zip")
def download_categorized_zip_bundle(cut_id: str):
    cid = _safe_cut_id(cut_id)
    with CUT_LOCK:
        reg = CUT_REGISTRY.get(cid)
    if not reg and cid == "demo_wtt_v31" and WTT_DEMO_MP4.exists():
        for cname in ("wtt_demo_broadcast_ai_v32.json", "wtt_demo_broadcast_ai_v31.json"):
            cf = ANALYSES_DIR / cname
            if cf.exists():
                _register_cut_metadata(json.loads(cf.read_text(encoding="utf-8")), str(WTT_DEMO_MP4))
                with CUT_LOCK:
                    reg = CUT_REGISTRY.get(cid)
                break
    clean_cut_meta = reg.get("cleanCut") if reg else None
    zip_path = build_categorized_zip_bundle(CUTS_DIR, cid, clean_cut_meta)
    if not zip_path.exists() or zip_path.stat().st_size < 100:
        raise HTTPException(status_code=404, detail="找不到可供打包的分類切割檔案")
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"SpinLabPro3_{cid}_MultiAngle_Bundle.zip",
    )


@app.get("/api/cuts/{cut_id}/rally/{rally_id}/download")
def download_single_rally_clip(cut_id: str, rally_id: int):
    cid = _safe_cut_id(cut_id)
    with CUT_LOCK:
        meta = CUT_REGISTRY.get(cid)
    if not meta:
        # Try recovering from saved demo or analysis JSON
        if cid in ("demo_wtt_v31", "demo_wtt_v30") and WTT_DEMO_MP4.exists():
            for cname in ("wtt_demo_broadcast_ai_v32.json", "wtt_demo_broadcast_ai_v31.json"):
                cf = ANALYSES_DIR / cname
                if cf.exists():
                    _register_cut_metadata(json.loads(cf.read_text(encoding="utf-8")), str(WTT_DEMO_MP4))
                    with CUT_LOCK:
                        meta = CUT_REGISTRY.get(cid)
                    break
    if not meta:
        raise HTTPException(status_code=404, detail="找不到此分析的原始影片對應資料，請重新執行分析")

    r_info = meta["rallies"].get(int(rally_id))
    if not r_info:
        raise HTTPException(status_code=404, detail=f"找不到回合 #{rally_id}")

    clip_path = CLIPS_DIR / f"{cid}_rally_{int(rally_id):02d}.mp4"
    if not clip_path.exists():
        export_single_rally_clip(
            source_video_path=meta["sourcePath"],
            start_sec=max(0.0, r_info["start"] - 0.55),
            end_sec=r_info["end"] + 0.40,
            output_path=str(clip_path),
        )
    return FileResponse(
        str(clip_path),
        media_type="video/mp4",
        filename=f"SpinLabPro3_{cid}_Rally_{int(rally_id):02d}.mp4",
    )


@app.post("/api/upload")
async def api_upload_video(file: UploadFile = File(...)):
    orig_name = file.filename or "match.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in (".mp4", ".mov", ".webm", ".mkv", ".avi"):
        ext = ".mp4"
    vid = uuid.uuid4().hex[:12]
    dest = UPLOADS_DIR / f"{vid}{ext}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    return {
        "videoId": vid,
        "filename": orig_name,
        "streamUrl": f"/api/videos/upload/{vid}/stream",
        "sizeBytes": dest.stat().st_size,
    }


def _resolve_video_path(video_id: str) -> Path:
    if video_id == "demo-wtt":
        ensure_wtt_demo_video(str(WTT_DEMO_MP4))
        return WTT_DEMO_MP4
    for p in UPLOADS_DIR.glob(f"{video_id}.*"):
        return p
    raise HTTPException(status_code=404, detail="找不到指定的影片 ID")


@app.get("/api/videos/upload/{video_id}/stream")
def stream_uploaded_video(video_id: str, request: Request):
    path = _resolve_video_path(video_id)
    return _stream_file_range(path, request)


@app.post("/api/analyze/video")
def api_analyze_video(req: AnalyzeVideoRequest):
    path = _resolve_video_path(req.videoId)
    jid = _create_job("啟動 SpinLab Pro 3.1 完整分析引擎（自動球桌定位 → OCR+重播 → 25fps 球體彈跳 → RTMO-s 骨架/球拍 → 純球桌對決切割 → AI 戰略教練）...")

    def worker():
        try:
            res = analyze_video_file(
                str(path),
                table_roi=req.tableRoi,
                scoreboard_roi=req.scoreboardRoi,
                table_orientation=req.tableOrientation,
                sensitivity=req.sensitivity,
                ball_color=req.ballColor,
                sample_fps=req.sampleFps,
                start_sec=req.startSec,
                max_duration=req.maxDuration,
                hint_player_a=req.playerAHint,
                hint_player_b=req.playerBHint,
                enable_scoreboard_ocr=req.enableOcr,
                enable_high_fps_tracking=req.enableHighFpsTracking,
                enable_pose_tracking=req.enablePoseTracking,
                auto_cut_fixed_table=req.autoCutFixedTable,
                cuts_dir=str(CUTS_DIR),
                cut_id=f"up_{req.videoId}_v32",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res["videoId"] = req.videoId
            res["streamUrl"] = f"/api/videos/upload/{req.videoId}/stream"
            res["downloadedMp4"] = True
            _save_project_record(
                res,
                project_id=f"up_{req.videoId}",
                source_type="upload",
                title=req.videoName or path.name,
                video_id=req.videoId,
                source_path=str(path),
            )
            _finish_job(jid, res)
        except Exception as exc:
            _fail_job(jid, str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"jobId": jid}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="找不到分析工作 ID")
        return JSONResponse(job)


# ==========================================
# Persistent Project Memory Library, YouTube-URL Auto-Recall & 1-Click Export/Import (.spinlab.json)
# ==========================================
@app.get("/api/projects")
def api_list_projects():
    with PROJECTS_LOCK:
        entries = _read_projects_index_unlocked()
    enriched = [_enrich_project_entry(e) for e in entries]
    return {"count": len(enriched), "projects": enriched}


@app.get("/api/projects/lookup")
def api_lookup_project_by_url(url: str = ""):
    vid = extract_youtube_id(url)
    if not vid:
        return {"found": False}
    pid = f"yt_{vid}"
    proj_file = ANALYSES_DIR / f"proj_{pid}.json"
    if proj_file.exists():
        entry, res = _load_project_by_id(pid)
        return {"found": True, "project": entry, "result": res}
    # Check legacy yt_hd cache files too
    for legacy_name in (f"yt_hd_v32_{vid}.json", f"yt_hd_v30_{vid}.json"):
        lf = ANALYSES_DIR / legacy_name
        if lf.exists():
            cached = json.loads(lf.read_text(encoding="utf-8"))
            vpath = VIDEOS_DIR / f"yt_{vid}.mp4"
            entry = _save_project_record(
                cached,
                project_id=pid,
                source_type="youtube",
                youtube_id=vid,
                youtube_url=f"https://www.youtube.com/watch?v={vid}",
                source_path=str(vpath) if vpath.exists() else None,
            )
            enriched, res = _load_project_by_id(pid)
            return {"found": True, "project": enriched, "result": res}
    return {"found": False}


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str):
    entry, res = _load_project_by_id(project_id)
    return {"project": entry, "result": res}


@app.put("/api/projects/{project_id}")
async def api_update_project(project_id: str, request: Request):
    """Persist user edits (manual rally tags, win/loss overrides, notes, ROI) back to disk."""
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="無效的專案更新格式")
    entry, existing = _load_project_by_id(project_id)
    for key in ("rallies", "replays", "players", "tableRoi", "scoreboardRoi", "tableOrientation", "videoName"):
        if key in payload:
            existing[key] = payload[key]
    vpath, _ = _find_local_video_for_project(entry)
    updated = _save_project_record(
        existing,
        project_id=entry["projectId"],
        source_type=entry.get("sourceType") or "upload",
        title=existing.get("videoName") or entry.get("title"),
        youtube_id=entry.get("youtubeId"),
        youtube_url=entry.get("youtubeUrl"),
        video_id=entry.get("videoId"),
        source_path=str(vpath) if vpath else None,
    )
    return {"ok": True, "project": _enrich_project_entry(updated)}


@app.get("/api/projects/{project_id}/export")
def api_export_project(project_id: str):
    entry, res = _load_project_by_id(project_id)
    package = {
        "schema": "spinlab-pro-project",
        "schemaVersion": "3.1",
        "exportedAt": datetime.datetime.now().isoformat(timespec="seconds"),
        "project": {
            "projectId": entry["projectId"],
            "sourceType": entry.get("sourceType"),
            "youtubeId": entry.get("youtubeId"),
            "youtubeUrl": entry.get("youtubeUrl"),
            "videoId": entry.get("videoId"),
            "title": entry.get("title"),
        },
        "result": res,
    }
    safe_name = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", str(entry.get("title") or entry["projectId"]))[:48].strip("_") or "match"
    raw_bytes = json.dumps(package, ensure_ascii=False, indent=2).encode("utf-8")
    from urllib.parse import quote

    fname_ascii = f"SpinLabPro_{entry['projectId']}.spinlab.json"
    fname_utf8 = quote(f"SpinLabPro_{safe_name}.spinlab.json")
    return Response(
        content=raw_bytes,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=\"{fname_ascii}\"; filename*=UTF-8''{fname_utf8}",
        },
    )


@app.post("/api/projects/import")
async def api_import_project(request: Request):
    """Import a portable .spinlab.json project (raw JSON body or multipart file upload), persist to memory, and auto-link local MP4 if present."""
    ctype = (request.headers.get("content-type") or "").lower()
    raw_obj: Any = None
    if "multipart/form-data" in ctype:
        form = await request.form()
        up = form.get("file")
        if up is None:
            raise HTTPException(status_code=400, detail="請選擇要匯入的 .spinlab.json 分析檔")
        content = await up.read()
        raw_obj = json.loads(content.decode("utf-8"))
    else:
        raw_obj = await request.json()

    if not isinstance(raw_obj, dict):
        raise HTTPException(status_code=400, detail="分析檔格式不正確（必須是 JSON 物件）")

    # Support both wrapped {schema, project, result} format AND direct raw analysis result JSON
    if isinstance(raw_obj.get("result"), dict):
        proj_meta = raw_obj.get("project") if isinstance(raw_obj.get("project"), dict) else {}
        res = dict(raw_obj["result"])
    elif "rallies" in raw_obj:
        proj_meta = {}
        res = dict(raw_obj)
    else:
        raise HTTPException(status_code=400, detail="檔案缺少 SpinLab Pro 回合時間軸資料（rallies）")

    yt_obj = res.get("youtube") if isinstance(res.get("youtube"), dict) else {}
    yt_url = proj_meta.get("youtubeUrl") or yt_obj.get("url")
    yt_id = proj_meta.get("youtubeId") or yt_obj.get("id") or extract_youtube_id(yt_url or "")
    vid = proj_meta.get("videoId") or res.get("videoId")
    title = proj_meta.get("title") or res.get("videoName") or yt_obj.get("title") or "匯入分析專案"
    pid = f"yt_{yt_id}" if yt_id else (proj_meta.get("projectId") or (f"up_{vid}" if vid else f"imp_{uuid.uuid4().hex[:10]}"))

    probe_entry = {"youtubeId": yt_id, "videoId": vid}
    vpath, _ = _find_local_video_for_project(probe_entry)
    saved_entry = _save_project_record(
        res,
        project_id=pid,
        source_type="youtube" if yt_id else "imported",
        title=title,
        youtube_id=yt_id,
        youtube_url=yt_url or (f"https://www.youtube.com/watch?v={yt_id}" if yt_id else None),
        video_id=vid,
        source_path=str(vpath) if vpath else None,
    )
    enriched, loaded_res = _load_project_by_id(saved_entry["projectId"])
    return {"ok": True, "project": enriched, "result": loaded_res}


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str):
    pid = _safe_project_id(project_id)
    with PROJECTS_LOCK:
        entries = _read_projects_index_unlocked()
        kept = [e for e in entries if e.get("projectId") != pid]
        _write_projects_index_unlocked(kept)
    rfile = ANALYSES_DIR / f"proj_{pid}.json"
    if rfile.exists():
        try:
            rfile.unlink()
        except OSError:
            pass
    return {"ok": True, "deleted": pid}


# ==========================================
# Real-time Browser HD Capture AI Scan (for YouTube)
# ==========================================
@app.post("/api/live-scan/start")
def api_live_scan_start(req: LiveScanStartRequest):
    sid = uuid.uuid4().hex[:12]
    session = LiveScanSession(
        session_id=sid,
        duration=req.duration,
        player_a_hint=req.playerAHint,
        player_b_hint=req.playerBHint,
        table_roi=req.tableRoi,
        scoreboard_roi=req.scoreboardRoi,
        table_orientation=req.tableOrientation,
    )
    with SESSIONS_LOCK:
        LIVE_SESSIONS[sid] = session
    return {"sessionId": sid}


@app.post("/api/live-scan/{session_id}/frame")
def api_live_scan_frame(session_id: str, req: LiveScanFrameRequest):
    with SESSIONS_LOCK:
        session = LIVE_SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="即時掃描階段已過期")
    return session.process_frame_b64(req.image, req.videoTime)


@app.post("/api/live-scan/{session_id}/finish")
def api_live_scan_finish(session_id: str):
    with SESSIONS_LOCK:
        session = LIVE_SESSIONS.pop(session_id, None)
    if not session:
        raise HTTPException(status_code=404, detail="即時掃描階段不存在")
    return {"result": session.finalize()}
