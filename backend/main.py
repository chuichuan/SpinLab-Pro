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

import cv2
import numpy as np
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
    map_point_to_zone,
)
from coaching_engine import compute_tactical_analytics, generate_coaching_playbook
from custom_models import get_custom_models_status, reload_custom_models
from demo_generator import ensure_wtt_demo_video
from hw_scheduler import detect_hardware_profile
from llm_copilot import (
    llm_generate_tactical_dossier,
    load_llm_config,
    mask_llm_config,
    save_llm_config,
    test_llm_connection,
    vlm_calibrate_match_opening,
    vlm_review_rally_collage,
)
from paths import get_bundle_dir, get_data_dir, get_models_dir, is_frozen, setup_bundled_binaries
from player_identity import (
    detect_match_format,
    load_teaching_memory,
    resolve_match_servers,
    save_handedness_teaching,
    save_table_prior_teaching,
)
from pose_racket_tracker import KP_L_WRIST, KP_R_WRIST, get_model_status
from table_tracker import (
    default_net_from_quad,
    order_quad_points,
    quad_to_roi,
    sample_table_color_prior,
)
from training_factory import (
    add_training_sample_from_frame,
    batch_approve_high_confidence,
    build_training_dataset_zip,
    delete_training_sample,
    get_dataset_summary,
    get_training_dir,
    harvest_training_samples_from_project,
    list_training_samples,
    update_training_sample,
    vlm_batch_preverify_pending_samples,
)
from video_cutter import (
    SHOT_CATEGORY_META,
    build_categorized_zip_bundle,
    export_single_rally_clip,
    get_category_mp4_path,
)
from wtt_catalog import (
    MATCH_SEARCH_PRESETS,
    get_curated_matches,
    search_table_tennis_youtube,
    search_wtt_youtube,
)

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

app = FastAPI(title="SpinLab Pro 5.0 — 特寫防假球閘門・雙打4人與ITTF發球輪轉・AI訓練AI收集工廠・全網台灣各級賽事雷達", version="5.0.0")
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
    tableQuad: Optional[List[List[float]]] = None
    tableOrientation: str = "auto"
    enableHighFpsTracking: bool = True
    enablePoseTracking: bool = True
    autoCutFixedTable: bool = True


class AnalyzeVideoRequest(BaseModel):
    videoId: str
    videoName: Optional[str] = None
    tableRoi: Optional[Dict[str, float]] = None
    tableQuad: Optional[List[List[float]]] = None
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


class TeachActionRequest(BaseModel):
    action: str  # "set_handedness" | "swap_sides" | "set_table_quad" | "mark_non_table" | "set_first_server" | "set_match_format"
    player: Optional[str] = None  # "A" | "B"
    hand: Optional[str] = None  # "left" | "right"
    scope: Optional[str] = "game"  # "rally" | "game" | "from_rally" | "all"
    rallyId: Optional[int] = None
    gameNum: Optional[int] = None
    firstServer: Optional[str] = None  # "A" | "B"
    matchFormat: Optional[str] = None  # "singles" | "doubles"
    quad: Optional[List[List[float]]] = None  # [[tl_x,tl_y],[tr_x,tr_y],[br_x,br_y],[bl_x,bl_y]]
    t: Optional[float] = None
    remember: bool = True


class TrainingHarvestRequest(BaseModel):
    maxSamples: int = 24


class TrainingCaptureFrameRequest(BaseModel):
    t: float = 0.0
    category: str = "main_table_play"
    status: str = "approved"
    tableQuad: Optional[List[List[float]]] = None
    ballPoint: Optional[List[float]] = None
    aiNote: str = ""


class TrainingSampleUpdateRequest(BaseModel):
    category: Optional[str] = None
    status: Optional[str] = None  # "pending" | "approved" | "rejected"
    tableQuad: Optional[List[List[float]]] = None
    ballPoint: Optional[List[float]] = None
    clearBall: bool = False
    aiNote: Optional[str] = None


class TrainingBatchApproveRequest(BaseModel):
    minConfidence: float = 0.80


class TrainingVlmPreverifyRequest(BaseModel):
    maxItems: int = 6


class LLMConfigUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    provider: Optional[str] = None  # "gemini" | "openai" | "custom"
    model: Optional[str] = None
    apiKey: Optional[str] = None
    baseUrl: Optional[str] = None
    autoCalibrate: Optional[bool] = None
    clearApiKey: bool = False
    resetUsage: bool = False


class LLMCalibrateRequest(BaseModel):
    timestampSec: Optional[float] = None
    applyToProject: bool = True
    rememberHandedness: bool = True


class LLMRallyReviewRequest(BaseModel):
    rallyId: int
    applyCorrection: bool = False


class LLMDossierRequest(BaseModel):
    focusPlayer: str = "A"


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
        return HTMLResponse("<h1>SpinLab Pro 5.0 Frontend Not Found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    ms = get_model_status()
    hw = detect_hardware_profile()
    mem = load_teaching_memory(CACHE_DIR)
    llm_masked = mask_llm_config(load_llm_config(CACHE_DIR))
    custom_ms = get_custom_models_status()
    train_sum = get_dataset_summary(CACHE_DIR)
    return {
        "status": "ok",
        "version": "5.0.0",
        "desktopFrozen": is_frozen(),
        "uiReady": UI_READY_EVENT.is_set(),
        "ffmpegAvailable": shutil.which("ffmpeg") is not None,
        "jsRuntimeAvailable": any(shutil.which(x) is not None for x in ("qjs", "qjs.exe", "deno", "deno.exe", "node", "node.exe")),
        "poseModelReady": ms["poseModelReady"],
        "handModelReady": ms["handModelReady"],
        "customModels": custom_ms,
        "trainingSummary": train_sum,
        "hardware": hw,
        "llmCopilot": {
            "enabled": llm_masked["enabled"],
            "ready": llm_masked["ready"],
            "provider": llm_masked["provider"],
            "model": llm_masked["model"],
            "usage": llm_masked["usage"],
        },
        "teachingMemoryCount": {
            "players": len(mem.get("playerHandedness") or {}),
            "tables": len(mem.get("tablePriors") or {}),
            "corrections": int(mem.get("correctionsCount") or 0),
        },
        "dataDir": str(CACHE_DIR),
        "engines": [
            "Hard Closeup / Non-Table Gate (Wooden-Floor Safe Face Filter -> ZERO Fake Balls on Player Shots)",
            "Dynamic Per-Frame 4-Corner Table Quad + Auto-Drop-In Custom ONNX (camera_cls / table_pose / ball_tracknet)",
            "Doubles 4-Player Tracking (A1/A2 vs B1/B2) + ITTF Singles & Doubles Serve-Rotation State Machine",
            "AI-Trains-AI Active Learning Collector + Human Gatekeeper Workbench + 1-Click Free Colab GPU Exporter",
            "All-Web Multi-Tier Table Tennis Match Radar (Taiwan Elementary/Youth/Club/Doubles/Team/WTT)",
            "Cut Pure-Table FIRST + Parallel Multi-Thread Per-Game Scheduler (Auto CPU/CUDA/DirectML)",
            "9-Technique Skeleton+Physics FH/BH Stroke Classifier + Optional 0-Token-Default VLM/LLM Co-Pilot",
        ],
    }


@app.get("/api/teaching-memory")
def api_get_teaching_memory():
    return load_teaching_memory(CACHE_DIR)


@app.get("/api/llm/config")
def api_get_llm_config():
    return mask_llm_config(load_llm_config(CACHE_DIR))


@app.post("/api/llm/config")
def api_update_llm_config(req: LLMConfigUpdateRequest):
    saved = save_llm_config(CACHE_DIR, req.model_dump())
    return {"ok": True, "config": mask_llm_config(saved)}


@app.post("/api/llm/test")
def api_test_llm(req: Optional[LLMConfigUpdateRequest] = None):
    cfg = load_llm_config(CACHE_DIR)
    if req is not None:
        patch = req.model_dump()
        if patch.get("provider"):
            cfg["provider"] = str(patch["provider"]).strip().lower()
        if patch.get("model"):
            cfg["model"] = str(patch["model"]).strip()
        if patch.get("baseUrl") is not None:
            cfg["baseUrl"] = str(patch["baseUrl"]).strip().rstrip("/")
        ak = str(patch.get("apiKey") or "").strip()
        if ak and "•" not in ak and "****" not in ak:
            cfg["apiKey"] = ak
    try:
        return test_llm_connection(cfg, CACHE_DIR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/wtt/catalog")
def api_wtt_catalog(
    category: str = "all",
    format: str = "all",
    taiwan_only: bool = False,
    q: str = "",
):
    items = get_curated_matches(category=category, format_filter=format, taiwan_only=taiwan_only, query=q)
    return {"count": len(items), "matches": items, "presets": MATCH_SEARCH_PRESETS}


@app.get("/api/wtt/search")
@app.get("/api/matches/search")
def api_wtt_search(q: str = "", tier: str = "all", limit: int = 12):
    try:
        items = search_table_tennis_youtube(q, tier=tier, limit=limit)
        return {"count": len(items), "tier": tier, "matches": items, "presets": MATCH_SEARCH_PRESETS}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"YouTube 全網桌球賽事搜尋失敗：{exc}") from exc


@app.post("/api/youtube/prescan")
def api_youtube_prescan(req: YouTubeRequest):
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址（例如 https://www.youtube.com/watch?v=...）")

    cache_file = ANALYSES_DIR / f"yt_prescan_v40_{vid}.json"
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
    """Detect older v3.1.0 6-min truncated caches so full-match requests automatically upgrade them."""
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
    """Full Windows Desktop workflow: Download YouTube HD MP4 + Cut Pure-Table FIRST + Parallel Per-Game AI Analysis."""
    vid = extract_youtube_id(req.url)
    if not vid:
        raise HTTPException(status_code=400, detail="請貼上有效的 YouTube 影片網址")

    pid = f"yt_{vid}"
    video_file = VIDEOS_DIR / f"yt_{vid}.mp4"
    proj_file = ANALYSES_DIR / f"proj_{pid}.json"
    legacy_cache = ANALYSES_DIR / f"yt_hd_v32_{vid}.json"

    # Instant YouTube-URL Auto-Memory: if already analyzed with v4.0 (has tableTimeline) for the full range, load instantly!
    if not req.force and proj_file.exists():
        entry, cached = _load_project_by_id(pid)
        needs_upgrade = video_file.exists() and (
            _cached_result_needs_longer_range(cached, req.maxDuration)
            or not cached.get("tableTimeline")
        )
        if not needs_upgrade and (
            video_file.exists()
            or (cached.get("dataProvenance") != "prescan_camera_only" and len(cached.get("rallies") or []) > 0)
        ):
            return {"cached": True, "autoRemembered": True, "project": entry, "result": cached}
    if not req.force and legacy_cache.exists() and video_file.exists():
        cached = json.loads(legacy_cache.read_text(encoding="utf-8"))
        if not _cached_result_needs_longer_range(cached, req.maxDuration) and cached.get("tableTimeline"):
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

    jid = _create_job("正在下載 YouTube 高畫質影片並啟動 v5.0 防特寫球桌閘門 → 先切純球桌 → 每局並行深度分析...")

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
                table_quad=req.tableQuad,
                source_key=f"yt_{vid}",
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
                cut_id=f"yt_{vid}_v40",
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
            _maybe_auto_vlm_calibrate(res, meta["video_path"], progress_cb=lambda p, m: _update_job(jid, p, m))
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
    """Run (or return cached) full SpinLab Pro 4.0 AI pipeline on the 720p WTT 6-Angle Demo."""
    ensure_wtt_demo_video(str(WTT_DEMO_MP4))
    cache_file = ANALYSES_DIR / "wtt_demo_broadcast_ai_v40.json"
    cut_file = CUTS_DIR / "demo_wtt_v40.mp4"
    if cache_file.exists() and cut_file.exists() and not force:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["streamUrl"] = "/api/videos/demo-wtt/stream"
        cached["projectId"] = "demo_wtt"
        _register_cut_metadata(cached, str(WTT_DEMO_MP4))
        return {"cached": True, "videoId": "demo-wtt", "streamUrl": "/api/videos/demo-wtt/stream", "result": cached}

    jid = _create_job("正在執行 SpinLab 4.0 WTT 示範（動態四點球桌鎖定＋先切純球桌＋每局並行骨架與 9 技動作分析）...")

    def worker():
        try:
            res = analyze_video_file(
                str(WTT_DEMO_MP4),
                table_roi={"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22},
                source_key="demo_wtt",
                table_orientation="horizontal_wtt",
                sample_fps=4.0,
                enable_scoreboard_ocr=True,
                enable_high_fps_tracking=True,
                enable_pose_tracking=True,
                auto_cut_fixed_table=True,
                cuts_dir=str(CUTS_DIR),
                cut_id="demo_wtt_v40",
                hint_player_a="WANG CHUQIN (王楚欽)",
                hint_player_b="LIN YUN-JU (林昀儒)",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res["streamUrl"] = "/api/videos/demo-wtt/stream"
            res["videoName"] = "WTT 新加坡大滿貫示範 (SpinLab 4.0 動態四點球桌＋9技動作實測)"
            res["projectId"] = "demo_wtt"
            _register_cut_metadata(res, str(WTT_DEMO_MP4))
            _save_project_record(
                res,
                project_id="demo_wtt",
                source_type="demo",
                title=res["videoName"],
                source_path=str(WTT_DEMO_MP4),
            )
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
    jid = _create_job("啟動 SpinLab Pro 5.0（防特寫 0 假球閘門 → 先切純球桌 → 每局並行球軌/4人骨架/9技動作 → ITTF發球輪轉 → AI戰略教練）...")

    def worker():
        try:
            res = analyze_video_file(
                str(path),
                table_roi=req.tableRoi,
                table_quad=req.tableQuad,
                source_key=f"up_{req.videoId}",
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
                cut_id=f"up_{req.videoId}_v40",
                progress_cb=lambda p, m: _update_job(jid, p, m),
            )
            res["videoId"] = req.videoId
            res["streamUrl"] = f"/api/videos/upload/{req.videoId}/stream"
            res["downloadedMp4"] = True
            _maybe_auto_vlm_calibrate(res, str(path), progress_cb=lambda p, m: _update_job(jid, p, m))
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
    """Persist user edits (manual rally tags, win/loss overrides, notes, ROI, tableQuad) back to disk."""
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="無效的專案更新格式")
    entry, existing = _load_project_by_id(project_id)
    for key in ("rallies", "replays", "players", "tableRoi", "tableQuad", "scoreboardRoi", "tableOrientation", "videoName"):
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


def _recompute_zones_and_analytics(res: Dict[str, Any]) -> None:
    """Re-map all bounce zones via current tableQuad/tableRoi + player handedness + side swaps and refresh analytics."""
    orient = res.get("tableOrientation") or "horizontal_wtt"
    roi = res.get("tableRoi") or {"x": 0.34, "y": 0.41, "w": 0.32, "h": 0.22}
    t_quad = res.get("tableQuad")
    pose_res = res.get("poseTracking") or {}
    p_bio = pose_res.get("playerBiomechanics") or {}
    id_track = pose_res.get("identityTracking") or {}
    slot_map_all = id_track.get("slotToPlayer") or {}
    dom_a = (p_bio.get("A") or {}).get("dominantHand") or "right"
    dom_b = (p_bio.get("B") or {}).get("dominantHand") or "right"

    rallies = res.get("rallies") or []
    bounce_events = res.get("bounceEvents") or []
    impact_events = res.get("impactEvents") or []

    for r in rallies:
        rk = str(r["id"])
        smap = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
        slot0_hand = dom_a if smap.get("slot0", "A") == "A" else dom_b
        slot1_hand = dom_b if smap.get("slot1", "B") == "B" else dom_a
        rb = r.get("bounces") or []
        for b in rb:
            b["zone"] = map_point_to_zone(
                float(b["x"]), float(b["y"]), roi, orient,
                slot0_dom_hand=slot0_hand, slot1_dom_hand=slot1_hand,
                table_quad=t_quad,
            )
            b["isShort"] = "短" in b["zone"]
            b["depth"] = "short" if b["isShort"] else "long"
            tside = b.get("tableSide") or b.get("side")
            if tside in ("left", "near", "L"):
                b["receiverPlayer"] = smap.get("slot0", "A")
            elif tside in ("right", "far", "R"):
                b["receiverPlayer"] = smap.get("slot1", "B")
        if rb:
            r["zone"] = rb[-1]["zone"]
            r["shortBounces"] = sum(1 for b in rb if b.get("isShort"))
            r["longBounces"] = sum(1 for b in rb if not b.get("isShort"))

    for b in bounce_events:
        rk = str(b.get("rallyId", ""))
        smap = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
        slot0_hand = dom_a if smap.get("slot0", "A") == "A" else dom_b
        slot1_hand = dom_b if smap.get("slot1", "B") == "B" else dom_a
        b["zone"] = map_point_to_zone(
            float(b["x"]), float(b["y"]), roi, orient,
            slot0_dom_hand=slot0_hand, slot1_dom_hand=slot1_hand,
            table_quad=t_quad,
        )
        b["isShort"] = "短" in b["zone"]
        b["depth"] = "short" if b["isShort"] else "long"
        tside = b.get("tableSide") or b.get("side")
        if tside in ("left", "near", "L"):
            b["receiverPlayer"] = smap.get("slot0", "A")
        elif tside in ("right", "far", "R"):
            b["receiverPlayer"] = smap.get("slot1", "B")

    short_total = sum(1 for b in bounce_events if b.get("isShort"))
    long_total = sum(1 for b in bounce_events if not b.get("isShort"))
    res["bounceSummary"] = {"total": len(bounce_events), "short": short_total, "long": long_total}

    players = res.get("players") or {"A": "選手 A", "B": "選手 B"}
    players_meta = {"A": players.get("A", "選手 A"), "B": players.get("B", "選手 B"), "playerA": players.get("A", "選手 A"), "playerB": players.get("B", "選手 B")}
    tactical = compute_tactical_analytics(
        rallies=rallies,
        bounces=bounce_events,
        impacts=impact_events,
        pose_biomech=p_bio,
    )
    res["tacticalAnalytics"] = tactical
    res["coachingPlaybook"] = generate_coaching_playbook(
        players=players_meta,
        rallies=rallies,
        tactical=tactical,
        pose_result=pose_res,
        data_provenance=res.get("dataProvenance") or "hd_25fps_pose_racket_measured",
    )


@app.post("/api/projects/{project_id}/teach")
def api_teach_project_ai(project_id: str, req: TeachActionRequest):
    """Interactive User AI Teaching & Live Correction Loop (SpinLab Pro 4.0).

    Lets the user directly correct AI whenever anything is off and teaches AI to remember:
      - `set_handedness`: 1-click flip Player A or B Left/Right hand + saves player name to ai_teaching_memory.json!
      - `swap_sides`: 1-click swap A <-> B sides for this rally / this game / from this rally onward!
      - `set_table_quad`: Drag 4 corners on video frame -> learns table CIE-Lab surface color + updates homography/zones!
      - `mark_non_table`: Mark a false-positive rally segment as replay/non-main-table and remove from stats!
    """
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    if vpath is None and entry["projectId"] == "demo_wtt" and WTT_DEMO_MP4.exists():
        vpath = WTT_DEMO_MP4

    action = (req.action or "").strip().lower()
    message = ""

    if action == "set_handedness":
        p_side = (req.player or "").upper()
        hand = (req.hand or "").lower()
        if p_side not in ("A", "B") or hand not in ("left", "right"):
            raise HTTPException(status_code=400, detail="請指定 player ('A'|'B') 與 hand ('left'|'right')")
        pose_res = res.setdefault("poseTracking", {"enabled": True, "poseTimeline": [], "playerBiomechanics": {}})
        p_bio = pose_res.setdefault("playerBiomechanics", {})
        pb = p_bio.setdefault(p_side, {})
        zh_hand = "左手持拍" if hand == "left" else "右手持拍"
        pb["dominantHand"] = hand
        pb["dominantHandLabel"] = zh_hand
        pb["dominantHandConfidence"] = 1.0
        pb["dominantHandSource"] = "user_taught"
        pb["dominantHandEvidence"] = "🎓 使用者手動修正教學（AI 已永久記憶此選手持拍手）"

        # Swap playWrist & domHand across poseTimeline
        wr_idx = KP_L_WRIST if hand == "left" else KP_R_WRIST
        for pf in (pose_res.get("poseTimeline") or []):
            pd = (pf.get("players") or {}).get(p_side)
            if pd:
                pd["domHand"] = hand
                pd["domHandConf"] = 1.0
                kpts = pd.get("kpts")
                if isinstance(kpts, list) and len(kpts) > wr_idx:
                    pd["playWrist"] = [kpts[wr_idx][0], kpts[wr_idx][1]]

        p_name = ((res.get("players") or {}).get(p_side) or f"選手 {p_side}").strip()
        if req.remember:
            save_handedness_teaching(CACHE_DIR, p_name, hand)
        _recompute_zones_and_analytics(res)
        message = f"🎓 已學會！{p_name} 設為「{zh_hand}」，並重算落點正反手與永久寫入 AI 教學記憶。"

    elif action == "swap_sides":
        scope = (req.scope or "game").lower()
        rallies = res.get("rallies") or []
        target_rids = set()
        if scope == "rally" and req.rallyId is not None:
            target_rids.add(int(req.rallyId))
        elif scope == "game":
            g_target = req.gameNum
            if g_target is None and req.rallyId is not None:
                for r in rallies:
                    if int(r["id"]) == int(req.rallyId):
                        g_target = int(r.get("gameNum") or 1)
                        break
            g_target = int(g_target or 1)
            for r in rallies:
                if int(r.get("gameNum") or 1) == g_target:
                    target_rids.add(int(r["id"]))
        elif scope == "from_rally" and req.rallyId is not None:
            for r in rallies:
                if int(r["id"]) >= int(req.rallyId):
                    target_rids.add(int(r["id"]))
        else:
            for r in rallies:
                target_rids.add(int(r["id"]))

        if not target_rids:
            raise HTTPException(status_code=400, detail="找不到要修正換邊的回合範圍")

        orient = res.get("tableOrientation") or "horizontal_wtt"
        def _flip_side_lbl(s: str) -> str:
            return {"left": "right", "right": "left", "near": "far", "far": "near"}.get(s, s)

        pose_res = res.setdefault("poseTracking", {"enabled": True, "poseTimeline": [], "playerBiomechanics": {}})
        id_track = pose_res.setdefault("identityTracking", {})
        slot_map_all = id_track.setdefault("slotToPlayer", {})
        court_map_all = id_track.setdefault("rallyCourtSides", {})

        for r in rallies:
            rid = int(r["id"])
            if rid not in target_rids:
                continue
            rk = str(rid)
            cur_cs = r.get("courtSides") or ({"A": "left", "B": "right"} if orient == "horizontal_wtt" else {"A": "near", "B": "far"})
            new_cs = {"A": _flip_side_lbl(cur_cs["A"]), "B": _flip_side_lbl(cur_cs["B"])}
            r["courtSides"] = new_cs
            r["sidesSwapped"] = not bool(r.get("sidesSwapped", False))
            court_map_all[rk] = {"A": new_cs["A"], "B": new_cs["B"], "swapped": r["sidesSwapped"]}
            cur_sm = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
            slot_map_all[rk] = {"slot0": cur_sm.get("slot1", "B"), "slot1": cur_sm.get("slot0", "A")}
            for s in (r.get("strokeSequence") or []):
                if s.get("player") == "A":
                    s["player"] = "B"
                elif s.get("player") == "B":
                    s["player"] = "A"

        # Swap A <-> B (and A2 <-> B2 for doubles!) in poseTimeline & strokeEvents for affected rallies
        for pf in (pose_res.get("poseTimeline") or []):
            if int(pf.get("rallyId") or -1) in target_rids:
                pf["sidesSwapped"] = not bool(pf.get("sidesSwapped", False))
                pls = pf.get("players") or {}
                pa, pb = pls.get("A"), pls.get("B")
                pa2, pb2 = pls.get("A2"), pls.get("B2")
                new_pls: Dict[str, Any] = {}
                if pb is not None:
                    new_pls["A"] = pb
                if pa is not None:
                    new_pls["B"] = pa
                if pb2 is not None:
                    new_pls["A2"] = pb2
                if pa2 is not None:
                    new_pls["B2"] = pa2
                pf["players"] = new_pls

        for st in (res.get("strokeEvents") or []):
            if int(st.get("rallyId") or -1) in target_rids:
                st["player"] = "B" if st.get("player") == "A" else "A"
        for st in (pose_res.get("strokeEvents") or []):
            if int(st.get("rallyId") or -1) in target_rids:
                st["player"] = "B" if st.get("player") == "A" else "A"

        _recompute_zones_and_analytics(res)
        message = f"🎓 已修正換邊！共更新 {len(target_rids)} 個回合的 A/B 選手歸屬、骨架標籤與落點區。"

    elif action == "set_table_quad":
        if not req.quad or len(req.quad) != 4:
            raise HTTPException(status_code=400, detail="請提供 4 個球桌角點座標 [[tl_x,tl_y],[tr_x,tr_y],[br_x,br_y],[bl_x,bl_y]]")
        ordered = order_quad_points(np.array(req.quad, dtype=np.float32))
        clean_quad = [[round(float(np.clip(p[0], 0.0, 1.0)), 4), round(float(np.clip(p[1], 0.0, 1.0)), 4)] for p in ordered]
        orient = res.get("tableOrientation") or "horizontal_wtt"
        new_roi = quad_to_roi(clean_quad)
        new_net = default_net_from_quad(clean_quad, orient)

        # Sample real CIE-Lab color surface prior AND auto-record a gold approved sample into AI Training Factory!
        prior_obj: Dict[str, Any] = {"quad": clean_quad, "roi": new_roi}
        saved_train_sample = False
        if vpath and vpath.exists():
            cap = cv2.VideoCapture(str(vpath))
            if cap.isOpened():
                if req.t is not None and req.t >= 0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, float(req.t) * 1000.0)
                ok_f, frame_bgr = cap.read()
                cap.release()
                if ok_f and frame_bgr is not None:
                    prior_obj = sample_table_color_prior(frame_bgr, clean_quad)
                    try:
                        add_training_sample_from_frame(
                            CACHE_DIR,
                            frame_bgr,
                            category="main_table_play",
                            status="approved",
                            source_project_id=entry["projectId"],
                            source_title=str(res.get("videoName") or entry.get("title") or entry["projectId"]),
                            timestamp_sec=float(req.t or 0.0),
                            table_quad=clean_quad,
                            net_line=new_net,
                            ai_confidence=1.0,
                            ai_note="🎓 來自「四點球桌手動修正教學」黃金核准樣本",
                        )
                        saved_train_sample = True
                    except Exception:
                        pass

        if req.remember:
            src_key = f"yt_{entry['youtubeId']}" if entry.get("youtubeId") else (f"up_{entry['videoId']}" if entry.get("videoId") else entry["projectId"])
            save_table_prior_teaching(CACHE_DIR, src_key, prior_obj)

        res["tableQuad"] = clean_quad
        res["tableNetLine"] = new_net
        res["tableRoi"] = new_roi
        # Update tableTimeline entries smoothly to the user-taught quad & net
        tl = res.get("tableTimeline") or []
        if tl:
            for item in tl:
                item["quad"] = clean_quad
                item["netLine"] = new_net
                item["roi"] = new_roi
                item["confidence"] = 1.0
                item["palette"] = "user_taught"
        else:
            res["tableTimeline"] = [
                {"t": float(req.t or 0.0), "quad": clean_quad, "netLine": new_net, "roi": new_roi, "confidence": 1.0, "palette": "user_taught"}
            ]
        _recompute_zones_and_analytics(res)
        lab_hint = f"（已取樣桌面色彩 Lab={prior_obj['labMean']}）" if prior_obj.get("labMean") else ""
        tr_hint = "並自動收錄進「AI 訓練工廠」黃金樣本！" if saved_train_sample else ""
        message = f"🎓 已學會球桌四點位置！{lab_hint}已套用透視校正、重算全部落點區{tr_hint}"

    elif action == "mark_non_table":
        if req.rallyId is None:
            raise HTTPException(status_code=400, detail="請指定要標記為非主球桌的 rallyId")
        rid_del = int(req.rallyId)
        rallies = res.get("rallies") or []
        removed = [r for r in rallies if int(r["id"]) == rid_del]
        if not removed:
            raise HTTPException(status_code=404, detail=f"找不到回合 #{rid_del}")
        res["rallies"] = [r for r in rallies if int(r["id"]) != rid_del]
        r0 = removed[0]
        res.setdefault("replays", []).append(
            {
                "id": len(res.get("replays") or []) + 1,
                "start": r0.get("start", 0.0),
                "end": r0.get("end", 0.0),
                "label": "使用者標記：非主球桌／重播片段",
                "reason": "🎓 使用者手動教學排除非主球桌畫面",
            }
        )
        res["bounceEvents"] = [b for b in (res.get("bounceEvents") or []) if int(b.get("rallyId") or -1) != rid_del]
        res["impactEvents"] = [im for im in (res.get("impactEvents") or []) if int(im.get("rallyId") or -1) != rid_del]
        res["strokeEvents"] = [st for st in (res.get("strokeEvents") or []) if int(st.get("rallyId") or -1) != rid_del]
        saved_neg = False
        if vpath and vpath.exists():
            try:
                t_mid = 0.5 * (float(r0.get("start", 0.0)) + float(r0.get("end", 0.0)))
                cap = cv2.VideoCapture(str(vpath))
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_mid) * 1000.0)
                    ok_f, frame_bgr = cap.read()
                    cap.release()
                    if ok_f and frame_bgr is not None:
                        add_training_sample_from_frame(
                            CACHE_DIR,
                            frame_bgr,
                            category="closeup_player",
                            status="approved",
                            source_project_id=entry["projectId"],
                            source_title=str(res.get("videoName") or entry.get("title") or entry["projectId"]),
                            timestamp_sec=t_mid,
                            ai_confidence=1.0,
                            ai_note=f"🎓 來自「標記非主球桌（回合 #{rid_del}）」黃金負樣本（無球桌／無球）",
                        )
                        saved_neg = True
            except Exception:
                pass
        _recompute_zones_and_analytics(res)
        neg_hint = "，並已自動存成「AI 訓練工廠」無球負樣本！" if saved_neg else "。"
        message = f"🎓 已將回合 #{rid_del} 標記為非主球桌並移出統計與純對決列表{neg_hint}"

    elif action == "set_first_server":
        rallies = res.get("rallies") or []
        g_target = req.gameNum
        if g_target is None and req.rallyId is not None:
            for r in rallies:
                if int(r["id"]) == int(req.rallyId):
                    g_target = int(r.get("gameNum") or 1)
                    break
        g_target = int(g_target or 1)
        cur_rot = res.get("serveRotation") or {}
        cur_first_map = dict(cur_rot.get("firstServerByGame") or {})
        existing_srv = str(cur_first_map.get(str(g_target)) or "A").upper()
        new_srv = (req.firstServer or req.player or ("B" if existing_srv == "A" else "A")).upper()
        if new_srv not in ("A", "B"):
            raise HTTPException(status_code=400, detail="請指定首發選手 'A' 或 'B'")
        overrides: Dict[int, str] = {}
        for k, v in cur_first_map.items():
            if str(k).isdigit() and str(v).upper() in ("A", "B"):
                overrides[int(k)] = str(v).upper()
        overrides[g_target] = new_srv

        pose_res = res.get("poseTracking") or {}
        id_trk = pose_res.get("identityTracking") or {}
        slot_map_int = {
            int(k): v for k, v in (id_trk.get("slotToPlayer") or {}).items() if str(k).isdigit()
        }
        m_fmt = str(res.get("matchFormat") or "singles")
        serve_rot = resolve_match_servers(
            rallies=rallies,
            match_format=m_fmt,
            slot_to_player=slot_map_int,
            toss_evidence_by_rally=pose_res.get("tossEvidenceByRally") or {},
            first_server_by_game_override=overrides,
        )
        res["serveRotation"] = serve_rot
        _recompute_zones_and_analytics(res)
        p_name = ((res.get("players") or {}).get(new_srv) or f"選手 {new_srv}").strip()
        message = f"🟡 已鎖定第 {g_target} 局由「{p_name}（{new_srv}）」首發！全場依 ITTF 規則自動推算每球發球與輪轉。"

    elif action == "set_match_format":
        new_fmt = (req.matchFormat or "").strip().lower()
        if new_fmt not in ("singles", "doubles"):
            new_fmt = "doubles" if str(res.get("matchFormat") or "singles") == "singles" else "singles"
        players = res.get("players") or {"A": "選手 A", "B": "選手 B"}
        fmt_info = detect_match_format(
            title="Doubles 雙打" if new_fmt == "doubles" else "",
            player_a=str(players.get("A") or "選手 A"),
            player_b=str(players.get("B") or "選手 B"),
            avg_court_players=4.0 if new_fmt == "doubles" else 2.0,
        )
        fmt_info["matchFormat"] = new_fmt
        fmt_info["labelZh"] = "雙打（4 人追蹤）" if new_fmt == "doubles" else "單打（2 人追蹤）"
        fmt_info["reason"] = "🎓 使用者手動切換賽制"
        res["matchFormat"] = new_fmt
        res["matchFormatInfo"] = fmt_info

        cur_rot = res.get("serveRotation") or {}
        overrides = {
            int(k): str(v).upper()
            for k, v in (cur_rot.get("firstServerByGame") or {}).items()
            if str(k).isdigit() and str(v).upper() in ("A", "B")
        }
        pose_res = res.get("poseTracking") or {}
        id_trk = pose_res.get("identityTracking") or {}
        slot_map_int = {
            int(k): v for k, v in (id_trk.get("slotToPlayer") or {}).items() if str(k).isdigit()
        }
        res["serveRotation"] = resolve_match_servers(
            rallies=res.get("rallies") or [],
            match_format=new_fmt,
            slot_to_player=slot_map_int,
            toss_evidence_by_rally=pose_res.get("tossEvidenceByRally") or {},
            first_server_by_game_override=overrides or None,
        )
        _recompute_zones_and_analytics(res)
        message = f"👥 已切換為「{fmt_info['labelZh']}」，並依 ITTF 規則重算所有回合發球輪轉！"

    else:
        raise HTTPException(status_code=400, detail=f"不支援的教學動作：{action}")

    updated = _save_project_record(
        res,
        project_id=entry["projectId"],
        source_type=entry.get("sourceType") or "upload",
        title=res.get("videoName") or entry.get("title"),
        youtube_id=entry.get("youtubeId"),
        youtube_url=entry.get("youtubeUrl"),
        video_id=entry.get("videoId"),
        source_path=str(vpath) if vpath else None,
    )
    return {
        "ok": True,
        "action": action,
        "message": message,
        "teachingMemory": load_teaching_memory(CACHE_DIR),
        "trainingSummary": get_dataset_summary(CACHE_DIR),
        "project": _enrich_project_entry(updated),
        "result": res,
    }


def _apply_vlm_calibration_to_result(
    res: Dict[str, Any],
    cal: Dict[str, Any],
    *,
    remember_handedness: bool = True,
) -> None:
    """Apply 1-frame VLM opening calibration (official names, handedness, sides) onto a project result."""
    players = res.setdefault("players", {"A": "選手 A", "B": "選手 B"})
    for side_k, cal_k in (("A", "playerAName"), ("B", "playerBName")):
        nm = str(cal.get(cal_k) or "").strip()
        if nm and nm not in ("選手 A", "選手 B", "Player A", "Player B"):
            players[side_k] = nm

    pose_res = res.setdefault("poseTracking", {"enabled": True, "poseTimeline": [], "playerBiomechanics": {}})
    p_bio = pose_res.setdefault("playerBiomechanics", {})

    for side_k, h_key, r_key, j_key in (
        ("A", "playerAHand", "playerAHandReason", "playerAJersey"),
        ("B", "playerBHand", "playerBHandReason", "playerBJersey"),
    ):
        hand = cal.get(h_key)
        if hand in ("left", "right"):
            pb = p_bio.setdefault(side_k, {})
            zh_hand = "左手持拍" if hand == "left" else "右手持拍"
            pb["dominantHand"] = hand
            pb["dominantHandLabel"] = zh_hand
            pb["dominantHandConfidence"] = max(0.95, float(cal.get("confidence") or 0.95))
            pb["dominantHandSource"] = "vlm_verified"
            reason = str(cal.get(r_key) or "").strip()
            pb["dominantHandEvidence"] = f"🧠 大模型開局 1 圖校準確認：{reason or zh_hand}"
            if cal.get(j_key):
                pb["jerseyColorLabel"] = str(cal[j_key])

            wr_idx = KP_L_WRIST if hand == "left" else KP_R_WRIST
            for pf in (pose_res.get("poseTimeline") or []):
                pd = (pf.get("players") or {}).get(side_k)
                if pd:
                    pd["domHand"] = hand
                    pd["domHandConf"] = pb["dominantHandConfidence"]
                    kpts = pd.get("kpts")
                    if isinstance(kpts, list) and len(kpts) > wr_idx:
                        pd["playWrist"] = [kpts[wr_idx][0], kpts[wr_idx][1]]

            if remember_handedness:
                save_handedness_teaching(CACHE_DIR, players.get(side_k) or f"選手 {side_k}", hand)

    # Check if VLM-detected leftPlayer at calibrated timestamp contradicts courtSides -> flip that game if needed
    vlm_left = cal.get("leftPlayer")
    orient = res.get("tableOrientation") or "horizontal_wtt"
    if vlm_left in ("A", "B") and orient == "horizontal_wtt":
        t_cal = float(cal.get("timestampSec") or 0.0)
        rallies = res.get("rallies") or []
        ref_rally = None
        for r in rallies:
            if float(r.get("start", 0.0)) - 1.5 <= t_cal <= float(r.get("end", 0.0)) + 1.5:
                ref_rally = r
                break
        if ref_rally is None and rallies:
            ref_rally = rallies[0]
        if ref_rally is not None:
            cur_cs = ref_rally.get("courtSides") or {"A": "left", "B": "right"}
            cur_left = "A" if cur_cs.get("A") == "left" else "B"
            if cur_left != vlm_left:
                # Flip every rally in the same game (or entire match if G1 baseline was inverted!)
                flip_all = int(ref_rally.get("gameNum") or 1) == 1
                id_track = pose_res.setdefault("identityTracking", {})
                slot_map_all = id_track.setdefault("slotToPlayer", {})
                court_map_all = id_track.setdefault("rallyCourtSides", {})
                flipped_rids = set()
                for r in rallies:
                    if not flip_all and int(r.get("gameNum") or 1) != int(ref_rally.get("gameNum") or 1):
                        continue
                    rid = int(r["id"])
                    flipped_rids.add(rid)
                    rk = str(rid)
                    cs0 = r.get("courtSides") or {"A": "left", "B": "right"}
                    new_cs = {
                        "A": "right" if cs0.get("A") == "left" else "left",
                        "B": "left" if cs0.get("A") == "left" else "right",
                    }
                    r["courtSides"] = new_cs
                    r["sidesSwapped"] = not bool(r.get("sidesSwapped", False))
                    court_map_all[rk] = {"A": new_cs["A"], "B": new_cs["B"], "swapped": r["sidesSwapped"]}
                    cur_sm = slot_map_all.get(rk, {"slot0": "A", "slot1": "B"})
                    slot_map_all[rk] = {"slot0": cur_sm.get("slot1", "B"), "slot1": cur_sm.get("slot0", "A")}
                for pf in (pose_res.get("poseTimeline") or []):
                    if int(pf.get("rallyId") or -1) in flipped_rids:
                        pls = pf.get("players") or {}
                        pa, pb = pls.get("A"), pls.get("B")
                        new_pls: Dict[str, Any] = {}
                        if pb is not None:
                            new_pls["A"] = pb
                        if pa is not None:
                            new_pls["B"] = pa
                        pf["players"] = new_pls

    res["vlmCalibration"] = cal
    _recompute_zones_and_analytics(res)


def _maybe_auto_vlm_calibrate(res: Dict[str, Any], video_path: str, progress_cb=None) -> None:
    """If user explicitly enabled LLM Co-Pilot + autoCalibrate, run 1-frame opening calibration (~1.5K tokens)."""
    try:
        cfg = load_llm_config(CACHE_DIR)
        if not cfg.get("enabled") or not cfg.get("autoCalibrate"):
            return
        if cfg.get("provider") in ("gemini", "openai") and not str(cfg.get("apiKey") or "").strip():
            return
        if progress_cb:
            progress_cb(97, "🧠 選配大模型：送出 1 張開局截圖（~1,500 Token）精準校準選手左右手與站位...")
        out = vlm_calibrate_match_opening(cfg, CACHE_DIR, video_path, res)
        _apply_vlm_calibration_to_result(res, out["calibration"], remember_handedness=True)
    except Exception as exc:
        # Optional cloud co-pilot must NEVER fail local CV analysis
        res["vlmAutoCalibrateWarning"] = str(exc)[:220]


@app.post("/api/projects/{project_id}/llm/calibrate")
def api_project_llm_calibrate(project_id: str, req: Optional[LLMCalibrateRequest] = None):
    """Mode 1: 1-Frame Opening Visual Calibration (~1,200-1,800 tokens, saves 99.8% vs raw video!)."""
    cfg = load_llm_config(CACHE_DIR)
    if not cfg.get("enabled"):
        raise HTTPException(status_code=400, detail="請先在右上角「🧠 大模型複核」開啟選配大模型並設定 API Key")
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    if vpath is None and entry["projectId"] == "demo_wtt" and WTT_DEMO_MP4.exists():
        vpath = WTT_DEMO_MP4
    if vpath is None or not vpath.exists():
        raise HTTPException(status_code=400, detail="此專案尚未有本機 HD 影片檔（請先下載 HD 影片或上傳影片再擷取 1 幀校準）")

    r = req or LLMCalibrateRequest()
    try:
        out = vlm_calibrate_match_opening(cfg, CACHE_DIR, str(vpath), res, timestamp_sec=r.timestampSec)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    cal = out["calibration"]
    if r.applyToProject:
        _apply_vlm_calibration_to_result(res, cal, remember_handedness=r.rememberHandedness)
    else:
        res["vlmCalibration"] = cal

    updated = _save_project_record(
        res,
        project_id=entry["projectId"],
        source_type=entry.get("sourceType") or "upload",
        title=res.get("videoName") or entry.get("title"),
        youtube_id=entry.get("youtubeId"),
        youtube_url=entry.get("youtubeUrl"),
        video_id=entry.get("videoId"),
        source_path=str(vpath),
    )
    return {
        "ok": True,
        "calibration": cal,
        "usage": out["usage"],
        "llmConfig": mask_llm_config(load_llm_config(CACHE_DIR)),
        "teachingMemory": load_teaching_memory(CACHE_DIR),
        "project": _enrich_project_entry(updated),
        "result": res,
    }


@app.post("/api/projects/{project_id}/llm/review-rally")
def api_project_llm_review_rally(project_id: str, req: LLMRallyReviewRequest):
    """Mode 2: 6-Frame 3x2 Single-Rally Collage Review (~1,800-2,600 tokens, counts as 1 single image!)."""
    cfg = load_llm_config(CACHE_DIR)
    if not cfg.get("enabled"):
        raise HTTPException(status_code=400, detail="請先在右上角「🧠 大模型複核」開啟選配大模型並設定 API Key")
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    if vpath is None and entry["projectId"] == "demo_wtt" and WTT_DEMO_MP4.exists():
        vpath = WTT_DEMO_MP4
    if vpath is None or not vpath.exists():
        raise HTTPException(status_code=400, detail="此專案尚未有本機 HD 影片檔，無法擷取 6 格回合拼圖")

    target_rally = None
    for rl in (res.get("rallies") or []):
        if int(rl.get("id") or -1) == int(req.rallyId):
            target_rally = rl
            break
    if target_rally is None:
        raise HTTPException(status_code=404, detail=f"找不到回合 #{req.rallyId}")

    try:
        out = vlm_review_rally_collage(cfg, CACHE_DIR, str(vpath), target_rally, res)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    rev = out["review"]
    target_rally["vlmReview"] = rev
    if req.applyCorrection:
        if rev.get("server") in ("A", "B"):
            target_rally["server"] = rev["server"]
        if rev.get("winner") == "A":
            target_rally["outcome"] = "win"
        elif rev.get("winner") == "B":
            target_rally["outcome"] = "loss"
        if rev.get("pointReason"):
            target_rally["note"] = f"🧠 {rev['pointReason']}"
        _recompute_zones_and_analytics(res)

    updated = _save_project_record(
        res,
        project_id=entry["projectId"],
        source_type=entry.get("sourceType") or "upload",
        title=res.get("videoName") or entry.get("title"),
        youtube_id=entry.get("youtubeId"),
        youtube_url=entry.get("youtubeUrl"),
        video_id=entry.get("videoId"),
        source_path=str(vpath),
    )
    return {
        "ok": True,
        "review": rev,
        "collageDataUrl": out["collageDataUrl"],
        "usage": out["usage"],
        "llmConfig": mask_llm_config(load_llm_config(CACHE_DIR)),
        "project": _enrich_project_entry(updated),
        "result": res,
    }


@app.post("/api/projects/{project_id}/llm/coach-dossier")
def api_project_llm_coach_dossier(project_id: str, req: Optional[LLMDossierRequest] = None):
    """Mode 3: Pure-Text National Head Coach Tactical Dossier (ZERO images, ~2,500-4,200 tokens!)."""
    cfg = load_llm_config(CACHE_DIR)
    if not cfg.get("enabled"):
        raise HTTPException(status_code=400, detail="請先在右上角「🧠 大模型複核」開啟選配大模型並設定 API Key")
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    focus = ((req.focusPlayer if req else "A") or "A").upper()
    if focus not in ("A", "B"):
        focus = "A"

    try:
        out = llm_generate_tactical_dossier(cfg, CACHE_DIR, res, focus_player=focus)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    res["llmDossier"] = out["dossier"]
    updated = _save_project_record(
        res,
        project_id=entry["projectId"],
        source_type=entry.get("sourceType") or "upload",
        title=res.get("videoName") or entry.get("title"),
        youtube_id=entry.get("youtubeId"),
        youtube_url=entry.get("youtubeUrl"),
        video_id=entry.get("videoId"),
        source_path=str(vpath) if vpath else None,
    )
    return {
        "ok": True,
        "dossier": out["dossier"],
        "usage": out["usage"],
        "llmConfig": mask_llm_config(load_llm_config(CACHE_DIR)),
        "project": _enrich_project_entry(updated),
        "result": res,
    }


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
# SpinLab Pro 5.0: "AI Trains AI" Active Learning Collector, Gatekeeper & ONNX Model Factory
# ==========================================
@app.get("/api/training/summary")
def api_training_summary():
    return {
        "summary": get_dataset_summary(CACHE_DIR),
        "customModels": get_custom_models_status(),
    }


@app.get("/api/training/samples")
def api_training_samples(status: str = "all", category: str = "all", limit: int = 80):
    out = list_training_samples(CACHE_DIR, status=status, category=category, limit=limit)
    out["customModels"] = get_custom_models_status()
    return out


@app.get("/api/training/frames/{filename}")
def api_training_frame(filename: str):
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or not safe_name.lower().endswith((".jpg", ".jpeg", ".png")):
        raise HTTPException(status_code=400, detail="無效的訓練影格檔名")
    img_path = get_training_dir(CACHE_DIR) / "frames" / safe_name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="找不到訓練影格圖片")
    return FileResponse(str(img_path), media_type="image/jpeg")


@app.post("/api/training/harvest/{project_id}")
def api_training_harvest(project_id: str, req: Optional[TrainingHarvestRequest] = None):
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    if vpath is None and entry["projectId"] == "demo_wtt" and WTT_DEMO_MP4.exists():
        vpath = WTT_DEMO_MP4
    if vpath is None or not vpath.exists():
        raise HTTPException(status_code=400, detail="此專案尚未有本機影片檔，無法收割訓練樣本（請先下載 HD 影片或上傳本地影片）")
    max_s = max(4, min(60, int(req.maxSamples if req else 24)))
    try:
        out = harvest_training_samples_from_project(
            CACHE_DIR,
            str(vpath),
            entry["projectId"],
            res,
            max_samples=max_s,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"收割訓練樣本失敗：{exc}") from exc
    return {"ok": True, **out, "customModels": get_custom_models_status()}


@app.post("/api/training/capture-frame/{project_id}")
def api_training_capture_frame(project_id: str, req: TrainingCaptureFrameRequest):
    entry, res = _load_project_by_id(project_id)
    vpath, _ = _find_local_video_for_project(entry)
    if vpath is None and entry["projectId"] == "demo_wtt" and WTT_DEMO_MP4.exists():
        vpath = WTT_DEMO_MP4
    if vpath is None or not vpath.exists():
        raise HTTPException(status_code=400, detail="此專案尚未有本機影片檔，無法擷取目前畫面")
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="無法開啟影片檔擷取畫面")
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(req.t)) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise HTTPException(status_code=400, detail="擷取指定秒數的影格失敗")

    use_quad = req.tableQuad if req.tableQuad else (res.get("tableQuad") if req.category == "main_table_play" else None)
    rec = add_training_sample_from_frame(
        CACHE_DIR,
        frame,
        category=req.category,
        status=req.status if req.status in ("pending", "approved", "rejected") else "approved",
        source_project_id=entry["projectId"],
        source_title=str(res.get("videoName") or entry.get("title") or entry["projectId"]),
        timestamp_sec=float(req.t),
        table_quad=use_quad,
        ball_point=req.ballPoint,
        ai_confidence=1.0 if req.status == "approved" else 0.75,
        ai_note=req.aiNote or "📸 手動擷取目前比賽畫面進入訓練庫",
    )
    return {
        "ok": True,
        "sample": {**rec, "imageUrl": f"/api/training/frames/{rec['imageFile']}"},
        "summary": get_dataset_summary(CACHE_DIR),
    }


@app.post("/api/training/samples/{sample_id}")
def api_training_update_sample(sample_id: str, req: TrainingSampleUpdateRequest):
    try:
        updated = update_training_sample(CACHE_DIR, sample_id, req.model_dump(exclude_unset=True))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "sample": updated, "summary": get_dataset_summary(CACHE_DIR)}


@app.delete("/api/training/samples/{sample_id}")
def api_training_delete_sample(sample_id: str):
    deleted = delete_training_sample(CACHE_DIR, sample_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"找不到訓練樣本：{sample_id}")
    return {"ok": True, "deleted": sample_id, "summary": get_dataset_summary(CACHE_DIR)}


@app.post("/api/training/batch-approve")
def api_training_batch_approve(req: Optional[TrainingBatchApproveRequest] = None):
    thr = float(req.minConfidence if req else 0.80)
    changed = batch_approve_high_confidence(CACHE_DIR, min_confidence=thr)
    return {"ok": True, "approvedCount": changed, "summary": get_dataset_summary(CACHE_DIR)}


@app.post("/api/training/vlm-preverify")
def api_training_vlm_preverify(req: Optional[TrainingVlmPreverifyRequest] = None):
    cfg = load_llm_config(CACHE_DIR)
    if not cfg.get("enabled"):
        raise HTTPException(status_code=400, detail="請先在右上角「🧠 大模型複核」開啟選配大模型並設定 API Key，即可讓大模型幫您批次預審！")
    max_n = max(1, min(6, int(req.maxItems if req else 6)))
    try:
        out = vlm_batch_preverify_pending_samples(CACHE_DIR, cfg, max_items=max_n)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **out, "llmConfig": mask_llm_config(load_llm_config(CACHE_DIR))}


@app.get("/api/training/export-zip")
def api_training_export_zip(include_pending: bool = False):
    zip_bytes = build_training_dataset_zip(CACHE_DIR, include_pending=include_pending)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="SpinLabPro_Training_Dataset.zip"',
        },
    )


@app.post("/api/training/upload-onnx")
async def api_training_upload_onnx(slot: str = "camera_cls", file: UploadFile = File(...)):
    slot_map = {
        "camera_cls": "camera_cls.onnx",
        "table_pose": "table_pose.onnx",
        "ball_tracknet": "ball_tracknet.onnx",
        "ball_det": "ball_det.onnx",
    }
    clean_slot = (slot or "").strip().lower()
    if clean_slot not in slot_map:
        raise HTTPException(status_code=400, detail=f"不支援的模型槽位：{slot}（請選 camera_cls / table_pose / ball_tracknet / ball_det）")
    orig = (file.filename or "").lower()
    if not orig.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="請上傳副檔名為 .onnx 的訓練完成模型檔")
    raw = await file.read()
    if len(raw) < 10_000:
        raise HTTPException(status_code=400, detail="上傳的 ONNX 模型檔案過小或毀損（需 > 10KB）")
    dest_dir = get_models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / slot_map[clean_slot]
    dest.write_bytes(raw)
    status = reload_custom_models()
    return {
        "ok": True,
        "slot": clean_slot,
        "filename": dest.name,
        "sizeMb": round(len(raw) / (1024 * 1024), 2),
        "customModels": status,
        "message": f"✅ 已匯入自訓模型 {dest.name}（{round(len(raw)/(1024*1024), 2)} MB），下次分析起立即自動接管！",
    }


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
