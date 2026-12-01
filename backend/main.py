"""SpinLab Pro v2 — FastAPI Backend Server.

Provides:
  - Curated & live-searchable WTT YouTube match catalog
  - Instant YouTube Storyboard + Heatmap Multi-Angle AI Pre-Scan
  - Real-time Browser HD Capture (getDisplayMedia) RapidOCR + Replay AI Sessions
  - Full HD Video Upload & Broadcast AI Analysis (Scoreboard OCR + Optical Flow + 6-Signal Replay Filter)
  - Built-in 720p WTT Multi-Angle Broadcast Demo MP4 with HTTP 206 Range Streaming
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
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
from wtt_catalog import get_curated_matches, search_wtt_youtube

setup_bundled_binaries()

BASE_DIR = get_bundle_dir()
FRONTEND_DIR = BASE_DIR / "frontend"
CACHE_DIR = get_data_dir()
VIDEOS_DIR = CACHE_DIR / "videos"
UPLOADS_DIR = CACHE_DIR / "uploads"
ANALYSES_DIR = CACHE_DIR / "analyses"

for d in (VIDEOS_DIR, UPLOADS_DIR, ANALYSES_DIR):
    d.mkdir(parents=True, exist_ok=True)

WTT_DEMO_MP4 = VIDEOS_DIR / "wtt_demo_broadcast_v21.mp4"

app = FastAPI(title="SpinLab Pro 2.1 — AI 桌球多視角與 25fps 球體彈跳分析系統", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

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
    maxDuration: float = 240.0
    sampleFps: float = 4.0
    sensitivity: int = 65
    cookiesBrowser: Optional[str] = None
    scoreboardRoi: Optional[Dict[str, float]] = None
    tableRoi: Optional[Dict[str, float]] = None
    tableOrientation: str = "auto"
    enableHighFpsTracking: bool = True


class AnalyzeVideoRequest(BaseModel):
    videoId: str
    tableRoi: Optional[Dict[str, float]] = None
    scoreboardRoi: Optional[Dict[str, float]] = None
    tableOrientation: str = "auto"
    sensitivity: int = 65
    ballColor: str = "auto"
    sampleFps: float = 4.0
    startSec: float = 0.0
    maxDuration: float = 240.0
    enableOcr: bool = True
    enableHighFpsTracking: bool = True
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
@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>SpinLab Pro v2 Frontend Not Found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "version": "2.1.0",
        "desktopFrozen": is_frozen(),
        "ffmpegAvailable": shutil.which("ffmpeg") is not None,
        "dataDir": str(CACHE_DIR),
        "engines": [
            "RapidOCR Broadcast Scoreboard Reader",
            "6-Signal Multi-Angle AI Replay Detector",
            "Farneback Optical Flow Slow-Motion Analyzer",
            "Pass 2 25fps 3-Frame Diff Ball & True Bounce Tracker (Short/Long)",
            "YouTube WTT HD Downloader & Honest Storyboard Pre-Scanner",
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

    cache_file = ANALYSES_DIR / f"yt_prescan_v21_{vid}.json"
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


@app.post("/api/youtube/download-analyze")
def api_youtube_download_analyze(req: YouTubeDownloadAnalyzeRequest):
    """Full Windows Desktop workflow: Download YouTube HD MP4 via yt_dlp + run Pass 1 OCR/Replay + Pass 2 25fps Ball Bounce Tracking."""
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址")

    cache_file = ANALYSES_DIR / f"yt_hd_v21_{vid}.json"
    video_file = VIDEOS_DIR / f"yt_{vid}.mp4"
    if cache_file.exists() and video_file.exists() and not req.force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["streamUrl"] = f"/api/videos/yt/{vid}/stream"
        cached["downloadedMp4"] = True
        return {"cached": True, "result": cached}

    jid = _create_job("正在下載 YouTube 高畫質影片並啟動滿血計分板 OCR + 25fps 球體彈跳追蹤...")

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
                hint_player_a=meta["player_a"],
                hint_player_b=meta["player_b"],
                progress_cb=lambda p, m: _update_job(jid, 35 + int(p * 0.65), m),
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
            cache_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            _finish_job(jid, res)
        except Exception as dl_err:
            # Graceful fallback to YouTube Storyboard Pre-Scan so user is never blocked!
            _update_job(jid, 45, f"YouTube 影片串流受限，自動切換為多機位預掃描模式... ({str(dl_err)[:60]})")
            try:
                fb = analyze_youtube_storyboard(
                    req.url,
                    progress_cb=lambda p, m: _update_job(jid, 50 + int(p * 0.50), m),
                )
                fb["downloadFallbackReason"] = str(dl_err)[:240]
                fb["downloadedMp4"] = False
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
    """Run (or return cached) full 2-Pass HD RapidOCR + Replay AI + 25fps Bounce Tracking on the 720p WTT Demo."""
    ensure_wtt_demo_video(str(WTT_DEMO_MP4))
    cache_file = ANALYSES_DIR / "wtt_demo_broadcast_ai_v21.json"
    if cache_file.exists() and not force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["streamUrl"] = "/api/videos/demo-wtt/stream"
        return {"cached": True, "videoId": "demo-wtt", "streamUrl": "/api/videos/demo-wtt/stream", "result": cached}

    jid = _create_job("正在對 720p WTT 多視角示範執行 RapidOCR 計分板辨識、重播過濾與 25fps 球體彈跳追蹤...")

    def worker():
        try:
            res = analyze_video_file(
                str(WTT_DEMO_MP4),
                table_roi={"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22},
                table_orientation="horizontal_wtt",
                sample_fps=4.0,
                enable_scoreboard_ocr=True,
                enable_high_fps_tracking=True,
                hint_player_a="WANG CHUQIN (王楚欽)",
                hint_player_b="LIN YUN-JU (林昀儒)",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res["streamUrl"] = "/api/videos/demo-wtt/stream"
            res["videoName"] = "WTT 新加坡大滿貫示範 (720p 多視角＋25fps 短/長球實測)"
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
    jid = _create_job("啟動後端 Python AI 引擎（Pass 1 OCR+重播過濾 → Pass 2 25fps 球體彈跳追蹤）...")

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
                progress_cb=lambda p, m: _update_job(jid, p, m),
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
