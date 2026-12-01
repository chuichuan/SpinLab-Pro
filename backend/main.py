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

app = FastAPI(title="SpinLab Pro 3.0 — AI 桌球骨架、手拍球追蹤與戰略教練系統", version="3.0.0")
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
    enablePoseTracking: bool = True
    autoCutFixedTable: bool = True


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
        return HTMLResponse("<h1>SpinLab Pro 3.0 Frontend Not Found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    ms = get_model_status()
    return {
        "status": "ok",
        "version": "3.0.1",
        "desktopFrozen": is_frozen(),
        "uiReady": UI_READY_EVENT.is_set(),
        "ffmpegAvailable": shutil.which("ffmpeg") is not None,
        "poseModelReady": ms["poseModelReady"],
        "handModelReady": ms["handModelReady"],
        "dataDir": str(CACHE_DIR),
        "engines": [
            "RapidOCR Broadcast Scoreboard Reader",
            "6-Signal Multi-Angle AI Replay Detector",
            "FFmpeg 6-Angle Categorized Video Cutter",
            "Pass 2A 25fps Ball + Short/Long Bounce + CVPRW-2025 Spin Physics",
            "Pass 2B RTMO-s ONNX 17-Keypoint Skeleton + RTMDet-Nano-Hand + Racket Blade",
            "AI Strategic & Playstyle Coaching Playbook Engine",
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

    cache_file = ANALYSES_DIR / f"yt_prescan_v30_{vid}.json"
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
    """Full Windows Desktop workflow: Download YouTube HD MP4 + OCR/Replay + 25fps Ball/Spin + RTMO-s Skeleton/Racket + Fixed-Table Auto-Cut + AI Coach."""
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址")

    cache_file = ANALYSES_DIR / f"yt_hd_v30_{vid}.json"
    video_file = VIDEOS_DIR / f"yt_{vid}.mp4"
    if cache_file.exists() and video_file.exists() and not req.force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["streamUrl"] = f"/api/videos/yt/{vid}/stream"
        cached["downloadedMp4"] = True
        _register_cut_metadata(cached, str(video_file))
        return {"cached": True, "result": cached}

    jid = _create_job("正在下載 YouTube 高畫質影片並啟動滿血計分板 OCR + 25fps 球體彈跳 + RTMO-s 骨架/球拍 + 自動切割固定球桌...")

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
                cut_id=f"yt_{vid}_v30",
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
            _register_cut_metadata(res, meta["video_path"])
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
    """Run (or return cached) full SpinLab Pro 3.0 AI pipeline on the 720p WTT 6-Angle Demo."""
    ensure_wtt_demo_video(str(WTT_DEMO_MP4))
    cache_file = ANALYSES_DIR / "wtt_demo_broadcast_ai_v31.json"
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
        cf = ANALYSES_DIR / "wtt_demo_broadcast_ai_v31.json"
        if cf.exists():
            _register_cut_metadata(json.loads(cf.read_text(encoding="utf-8")), str(WTT_DEMO_MP4))
            with CUT_LOCK:
                reg = CUT_REGISTRY.get(cid)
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
            cf = ANALYSES_DIR / "wtt_demo_broadcast_ai_v31.json"
            if cf.exists():
                _register_cut_metadata(json.loads(cf.read_text(encoding="utf-8")), str(WTT_DEMO_MP4))
                with CUT_LOCK:
                    meta = CUT_REGISTRY.get(cid)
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
    jid = _create_job("啟動 SpinLab Pro 3.0 引擎（OCR+重播過濾 → 25fps 彈跳旋轉 → RTMO-s 骨架/球拍 → 自動切割固定球桌 → AI 教練）...")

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
                cut_id=f"up_{req.videoId}_v30",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            _register_cut_metadata(res, str(path))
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
