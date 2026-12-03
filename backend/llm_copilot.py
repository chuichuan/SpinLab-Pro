"""Optional Ultra-Low-Token Cloud / Local VLM & LLM Hybrid Co-Pilot (SpinLab Pro 4.1).

100% Optional & Default OFF (0 Token, 100% offline local CV/ONNX).
When enabled by the user, provides 3 ultra-low-token hybrid AI actions that save 95%-99%
tokens compared to uploading raw 50-minute YouTube videos:
  1. 1-Frame Opening Visual Calibration (~1,200-1,800 tokens):
     Verifies exact player names, Left/Right court sides, and Left/Right dominant hands
     from 1 single broadcast JPEG and writes directly to permanent AI teaching memory.
  2. 6-Frame 3x2 Rally Collage Technical Review (~1,800-2,600 tokens):
     Stitches 6 key frames of a single rally into ONE compact JPEG collage and returns
     exact serve type, stroke-by-stroke technique sequence, winner & error reason.
  3. Pure-Text National Head Coach Tactical Dossier (~2,500-4,200 tokens):
     Uploads ZERO images — only SpinLab Pro's compact structured JSON statistics — to
     produce a deep national-team-grade tactical breakdown, gameplan & training drills.

Supports Google Gemini REST API, OpenAI Chat Completions API, and any OpenAI-compatible
custom endpoint (including free local Ollama / LM Studio Qwen2.5-VL / OpenRouter) using
pure Python stdlib urllib (zero heavy SDK dependencies).
"""

from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Approximate official per-1M token pricing (USD) for transparent user cost estimation
MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
}

USD_TO_NTD = 32.5
RAW_54MIN_VIDEO_TOKENS = 972_000  # 54 min * 60s * ~300 tokens/s at standard 1 FPS

PROVIDER_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "gemini",
        "label": "Google Gemini（推薦・最省 Token）",
        "defaultModel": "gemini-2.5-flash",
        "models": [
            {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash（推薦・每場約 NT$0.05–0.3）"},
            {"id": "gemini-2.5-flash-lite", "label": "Gemini 2.5 Flash-Lite（極速極省）"},
            {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro（旗艦深度推理）"},
            {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash（經濟穩定）"},
        ],
        "requiresKey": True,
        "defaultBaseUrl": "",
    },
    {
        "id": "openai",
        "label": "OpenAI（GPT-4o-mini / GPT-4o）",
        "defaultModel": "gpt-4o-mini",
        "models": [
            {"id": "gpt-4o-mini", "label": "GPT-4o-mini（推薦・每場約 NT$0.08–0.4）"},
            {"id": "gpt-4.1-mini", "label": "GPT-4.1-mini（高精準視覺）"},
            {"id": "gpt-4o", "label": "GPT-4o（旗艦視覺模型）"},
        ],
        "requiresKey": True,
        "defaultBaseUrl": "https://api.openai.com/v1",
    },
    {
        "id": "custom",
        "label": "本機 Ollama / LM Studio / 自訂端點（可 $0 免費）",
        "defaultModel": "qwen2.5vl:7b",
        "models": [
            {"id": "qwen2.5vl:7b", "label": "Ollama 本機 Qwen2.5-VL 7B（$0 免費視覺）"},
            {"id": "llama3.2-vision:11b", "label": "Ollama 本機 Llama 3.2 Vision（$0 免費）"},
            {"id": "google/gemini-2.5-flash", "label": "OpenRouter Gemini 2.5 Flash"},
        ],
        "requiresKey": False,
        "defaultBaseUrl": "http://localhost:11434/v1",
    },
]


def get_llm_config_path(data_dir: Any) -> Path:
    return Path(data_dir) / "llm_config.json"


def _default_llm_config() -> Dict[str, Any]:
    return {
        "version": "4.1",
        "enabled": False,
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "apiKey": "",
        "baseUrl": "",
        "autoCalibrate": False,
        "usage": {
            "totalPromptTokens": 0,
            "totalOutputTokens": 0,
            "totalCalls": 0,
            "estimatedUsd": 0.0,
            "estimatedNtd": 0.0,
        },
    }


def load_llm_config(data_dir: Any) -> Dict[str, Any]:
    path = get_llm_config_path(data_dir)
    base = _default_llm_config()
    if not path.exists():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
        for k in ("enabled", "provider", "model", "apiKey", "baseUrl", "autoCalibrate"):
            if k in raw:
                base[k] = raw[k]
        if isinstance(raw.get("usage"), dict):
            for uk in base["usage"]:
                if uk in raw["usage"]:
                    base["usage"][uk] = raw["usage"][uk]
        return base
    except Exception:
        return base


def save_llm_config(data_dir: Any, patch: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_llm_config(data_dir)
    if "enabled" in patch and patch["enabled"] is not None:
        cfg["enabled"] = bool(patch["enabled"])
    if "provider" in patch and patch["provider"]:
        prov = str(patch["provider"]).strip().lower()
        if prov in ("gemini", "openai", "custom"):
            cfg["provider"] = prov
    if "model" in patch and patch["model"] is not None:
        m = str(patch["model"]).strip()
        if m:
            cfg["model"] = m
    if "baseUrl" in patch and patch["baseUrl"] is not None:
        cfg["baseUrl"] = str(patch["baseUrl"]).strip().rstrip("/")
    if "autoCalibrate" in patch and patch["autoCalibrate"] is not None:
        cfg["autoCalibrate"] = bool(patch["autoCalibrate"])
    if patch.get("clearApiKey"):
        cfg["apiKey"] = ""
    elif "apiKey" in patch and patch["apiKey"] is not None:
        ak = str(patch["apiKey"]).strip()
        # Only overwrite if user entered a real new key (not blank and not a masked placeholder)
        if ak and "•" not in ak and "****" not in ak:
            cfg["apiKey"] = ak
    if patch.get("resetUsage"):
        cfg["usage"] = _default_llm_config()["usage"]

    path = get_llm_config_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return cfg


def _mask_key(api_key: str) -> str:
    k = (api_key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "••••••••"
    return f"{k[:4]}••••••{k[-4:]}"


def mask_llm_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return UI-safe LLM configuration (NEVER exposes full API key)."""
    key = str(cfg.get("apiKey") or "").strip()
    prov = str(cfg.get("provider") or "gemini")
    is_local = prov == "custom" and (
        "localhost" in str(cfg.get("baseUrl") or "").lower()
        or "127.0.0.1" in str(cfg.get("baseUrl") or "").lower()
    )
    ready = bool(cfg.get("enabled")) and (bool(key) or prov == "custom")
    usage = cfg.get("usage") or _default_llm_config()["usage"]
    total_toks = int(usage.get("totalPromptTokens", 0)) + int(usage.get("totalOutputTokens", 0))
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "ready": ready,
        "provider": prov,
        "model": str(cfg.get("model") or "gemini-2.5-flash"),
        "baseUrl": str(cfg.get("baseUrl") or ""),
        "autoCalibrate": bool(cfg.get("autoCalibrate", False)),
        "hasApiKey": bool(key),
        "apiKeyMasked": _mask_key(key),
        "isLocalFree": is_local,
        "usage": {
            "totalPromptTokens": int(usage.get("totalPromptTokens", 0)),
            "totalOutputTokens": int(usage.get("totalOutputTokens", 0)),
            "totalTokens": total_toks,
            "totalCalls": int(usage.get("totalCalls", 0)),
            "estimatedUsd": round(float(usage.get("estimatedUsd", 0.0)), 6),
            "estimatedNtd": round(float(usage.get("estimatedNtd", 0.0)), 3),
        },
        "presets": PROVIDER_PRESETS,
    }


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, output_tokens: int, base_url: str = "") -> float:
    b_low = (base_url or "").lower()
    if provider == "custom" and ("localhost" in b_low or "127.0.0.1" in b_low or not b_low):
        return 0.0
    m_low = (model or "").lower()
    in_rate, out_rate = (0.15, 0.60)
    for k, rates in MODEL_PRICING_USD_PER_1M.items():
        if k in m_low:
            in_rate, out_rate = rates
            break
    return (max(0, prompt_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0


def record_token_usage(
    data_dir: Any,
    provider: str,
    model: str,
    prompt_tokens: int,
    output_tokens: int,
    base_url: str = "",
) -> Dict[str, Any]:
    usd = estimate_cost_usd(provider, model, prompt_tokens, output_tokens, base_url=base_url)
    ntd = usd * USD_TO_NTD
    cfg = load_llm_config(data_dir)
    u = cfg.setdefault("usage", _default_llm_config()["usage"])
    u["totalPromptTokens"] = int(u.get("totalPromptTokens", 0)) + int(prompt_tokens)
    u["totalOutputTokens"] = int(u.get("totalOutputTokens", 0)) + int(output_tokens)
    u["totalCalls"] = int(u.get("totalCalls", 0)) + 1
    u["estimatedUsd"] = round(float(u.get("estimatedUsd", 0.0)) + usd, 6)
    u["estimatedNtd"] = round(float(u.get("estimatedNtd", 0.0)) + ntd, 3)

    path = get_llm_config_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

    total_call_tokens = int(prompt_tokens) + int(output_tokens)
    saved_pct = round(max(0.0, (1.0 - total_call_tokens / float(RAW_54MIN_VIDEO_TOKENS)) * 100.0), 2)
    return {
        "promptTokens": int(prompt_tokens),
        "outputTokens": int(output_tokens),
        "totalTokens": total_call_tokens,
        "estimatedUsd": round(usd, 6),
        "estimatedNtd": round(ntd, 3),
        "savedPctVsRawVideo": saved_pct,
        "cumulativeUsage": cfg["usage"],
    }


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    """Robustly parse JSON object from LLM response (handles markdown code fences)."""
    s = (text or "").strip()
    if not s:
        raise ValueError("大模型回傳空白內容")
    # Direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Strip ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict):
            return obj
    # Brace slice fallback
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(s[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"無法從大模型回覆解析 JSON：{s[:220]}")


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_sec: float = 45.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:350]
        except Exception:
            pass
        raise RuntimeError(f"大模型 API HTTP {exc.code} 錯誤：{err_body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"無法連線至大模型 API（請確認網路或端點網址）：{exc.reason}") from exc


def call_multimodal_llm(
    cfg: Dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    images_jpeg_bytes: Optional[List[bytes]] = None,
    max_output_tokens: int = 1200,
    temperature: float = 0.15,
    timeout_sec: float = 45.0,
) -> Tuple[Dict[str, Any], int, int]:
    """Call Gemini, OpenAI, or OpenAI-compatible (Ollama/OpenRouter) endpoint and return (json_dict, prompt_toks, out_toks)."""
    provider = str(cfg.get("provider") or "gemini").strip().lower()
    model = str(cfg.get("model") or "gemini-2.5-flash").strip()
    api_key = str(cfg.get("apiKey") or "").strip()
    base_url = str(cfg.get("baseUrl") or "").strip().rstrip("/")
    imgs = images_jpeg_bytes or []

    if provider == "gemini":
        if not api_key:
            raise RuntimeError("請先在「大模型助手」設定填入 Google Gemini API Key")
        endpoint_base = base_url or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{endpoint_base}/models/{model}:generateContent?key={api_key}"
        parts: List[Dict[str, Any]] = [{"text": user_prompt}]
        for b in imgs:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(b).decode("ascii"),
                    }
                }
            )
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        raw = _post_json(url, payload, headers={"Content-Type": "application/json"}, timeout_sec=timeout_sec)
        cands = raw.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini 未回傳候選內容：{str(raw)[:260]}")
        out_parts = ((cands[0].get("content") or {}).get("parts")) or []
        text = "\n".join(str(p.get("text") or "") for p in out_parts if p.get("text"))
        meta = raw.get("usageMetadata") or {}
        p_toks = int(meta.get("promptTokenCount") or 0)
        o_toks = int(meta.get("candidatesTokenCount") or 0)
        return _extract_json_from_text(text), p_toks, o_toks

    # OpenAI or OpenAI-compatible custom endpoint (Ollama / LM Studio / OpenRouter / DeepSeek)
    if provider == "openai" and not api_key:
        raise RuntimeError("請先在「大模型助手」設定填入 OpenAI API Key")
    endpoint_base = base_url or ("https://api.openai.com/v1" if provider == "openai" else "http://localhost:11434/v1")
    url = endpoint_base if endpoint_base.endswith("/chat/completions") else f"{endpoint_base}/chat/completions"

    if imgs:
        user_content: Any = [{"type": "text", "text": user_prompt}]
        for b in imgs:
            b64 = base64.b64encode(b).decode("ascii")
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                }
            )
    else:
        user_content = user_prompt

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
    }
    try:
        raw = _post_json(url, payload, headers=headers, timeout_sec=timeout_sec)
    except RuntimeError as exc:
        # Some local Ollama models reject response_format; retry cleanly without it
        if provider == "custom" and "HTTP 400" in str(exc):
            payload.pop("response_format", None)
            raw = _post_json(url, payload, headers=headers, timeout_sec=timeout_sec)
        else:
            raise

    choices = raw.get("choices") or []
    if not choices:
        raise RuntimeError(f"大模型未回傳有效結果：{str(raw)[:260]}")
    text = str(((choices[0].get("message") or {}).get("content")) or "")
    u_obj = raw.get("usage") or {}
    p_toks = int(u_obj.get("prompt_tokens") or 0)
    o_toks = int(u_obj.get("completion_tokens") or 0)
    return _extract_json_from_text(text), p_toks, o_toks


def test_llm_connection(cfg: Dict[str, Any], data_dir: Any) -> Dict[str, Any]:
    """Run a tiny ~20-token ping to verify API Key, endpoint & model readiness."""
    t0 = time.time()
    parsed, p_toks, o_toks = call_multimodal_llm(
        cfg,
        system_prompt="You are a ping test service. Return valid JSON only.",
        user_prompt='Reply with {"ok": true, "greeting": "ready"}',
        images_jpeg_bytes=None,
        max_output_tokens=60,
        temperature=0.0,
        timeout_sec=20.0,
    )
    ms = int((time.time() - t0) * 1000)
    usage = record_token_usage(
        data_dir,
        str(cfg.get("provider") or "gemini"),
        str(cfg.get("model") or ""),
        p_toks,
        o_toks,
        base_url=str(cfg.get("baseUrl") or ""),
    )
    return {
        "ok": True,
        "latencyMs": ms,
        "provider": cfg.get("provider"),
        "model": cfg.get("model"),
        "reply": parsed,
        "usage": usage,
    }


def _read_video_frame_at(video_path: str, timestamp_sec: float) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total / max(1.0, fps) if total > 0 else max(1.0, timestamp_sec + 1.0)
        t_clamped = max(0.0, min(max(0.0, dur - 0.1), float(timestamp_sec)))
        cap.set(cv2.CAP_PROP_POS_MSEC, t_clamped * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_clamped * fps)))
            ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _encode_jpeg_resized(frame_bgr: np.ndarray, max_w: int = 960, quality: int = 82) -> bytes:
    h, w = frame_bgr.shape[:2]
    if w > max_w:
        nh = max(64, int(round(h * (max_w / float(w)))))
        frame_bgr = cv2.resize(frame_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 編碼失敗")
    return bytes(buf)


def extract_calibration_frame_jpeg(
    video_path: str,
    timestamp_sec: float,
    max_w: int = 960,
) -> bytes:
    """Grab 1 clean main-broadcast frame JPEG (~55-80 KB) for ultra-low-token opening calibration."""
    frame = _read_video_frame_at(video_path, timestamp_sec)
    if frame is None:
        raise RuntimeError(f"無法從影片時間點 {timestamp_sec:.1f}s 擷取校準畫面")
    return _encode_jpeg_resized(frame, max_w=max_w, quality=82)


def build_rally_collage_jpeg(
    video_path: str,
    start_sec: float,
    end_sec: float,
    num_frames: int = 6,
    table_quad: Optional[List[List[float]]] = None,
) -> bytes:
    """Stitch 6 evenly spaced rally keyframes into ONE compact 3x2 JPEG collage (counts as 1 single image!)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("無法開啟本機影片以建立 6 格回合拼圖")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total / max(1.0, fps) if total > 0 else max(end_sec + 1.0, 2.0)
        s_t = max(0.0, min(dur - 0.2, float(start_sec)))
        e_t = max(s_t + 0.4, min(dur - 0.05, float(end_sec)))
        times = np.linspace(s_t, e_t, num_frames).tolist()

        tile_w, tile_h = 360, 202
        tiles: List[np.ndarray] = []
        for idx, ts in enumerate(times):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                fr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            else:
                fr = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            # Subtle purple table outline if available so VLM sees table reference clearly
            if table_quad and len(table_quad) == 4:
                pts = np.array(
                    [[int(p[0] * tile_w), int(p[1] * tile_h)] for p in table_quad],
                    dtype=np.int32,
                )
                cv2.polylines(fr, [pts], True, (220, 90, 240), 1, cv2.LINE_AA)
            # Crisp timestamp badge on top-left of each tile
            rel_t = ts - s_t
            badge = f"#{idx + 1} +{rel_t:.1f}s"
            cv2.rectangle(fr, (4, 4), (112, 26), (15, 20, 32), -1)
            cv2.putText(fr, badge, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 245, 255), 1, cv2.LINE_AA)
            tiles.append(fr)

        # Pad to 6 tiles (3 cols x 2 rows)
        while len(tiles) < 6:
            tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
        row1 = np.hstack(tiles[0:3])
        row2 = np.hstack(tiles[3:6])
        grid = np.vstack([row1, row2])
        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("6 格回合拼圖編碼失敗")
        return bytes(buf)
    finally:
        cap.release()


def vlm_calibrate_match_opening(
    cfg: Dict[str, Any],
    data_dir: Any,
    video_path: str,
    res: Dict[str, Any],
    timestamp_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Mode 1: 1-Frame Opening Visual Calibration (~1,200-1,800 tokens total!)."""
    rallies = res.get("rallies") or []
    dur = float(res.get("duration") or 10.0)
    if timestamp_sec is not None:
        t_pick = float(timestamp_sec)
    elif rallies:
        r0 = rallies[0]
        t_pick = float(r0.get("start", 0.0)) + min(1.5, max(0.3, (float(r0.get("end", 2.0)) - float(r0.get("start", 0.0))) * 0.35))
    else:
        t_pick = min(8.0, dur * 0.25)

    jpeg_bytes = extract_calibration_frame_jpeg(video_path, t_pick, max_w=960)
    players = res.get("players") or {"A": "選手 A", "B": "選手 B"}
    title = str(res.get("videoName") or "")

    system_prompt = (
        "You are an expert ITTF/WTT table tennis video analyst. "
        "Inspect this single broadcast frame carefully and return ONLY a strict JSON object (Traditional Chinese for reasons/notes). "
        "Pay special attention to WHICH HAND each player holds the racket in (left vs right) — do NOT confuse side-camera perspective with left-handedness! "
        "If the player is a famous pro (e.g. Hugo Calderano, Truls Moregardh, Lin Yun-Ju, Wang Chuqin, Fan Zhendong, Ma Long, Felix Lebrun, Tomokazu Harimoto), verify both the visual racket hand and your knowledge of that pro player."
    )
    user_prompt = f"""影片標題：{title}
目前 OCR 選手名稱：A = {players.get('A', '選手 A')}，B = {players.get('B', '選手 B')}
擷取時間點：{t_pick:.1f} 秒

請只回傳以下嚴格 JSON 格式：
{{
  "playerAName": "選手 A 正式全名（若圖中或標題可辨識，否則沿用原名）",
  "playerBName": "選手 B 正式全名（若圖中或標題可辨識，否則沿用原名）",
  "leftPlayer": "A" 或 "B"（此刻站在畫面左側的選手）,
  "rightPlayer": "A" 或 "B"（此刻站在畫面右側的選手）,
  "playerAHand": "left" 或 "right"（選手 A 的真實持拍慣用手）,
  "playerBHand": "left" 或 "right"（選手 B 的真實持拍慣用手）,
  "playerAHandReason": "繁體中文簡短依據（例如：右手握橫拍紅膠皮）",
  "playerBHandReason": "繁體中文簡短依據",
  "playerAJersey": "選手 A 球衣顏色（例如：深藍衣、黑衣）",
  "playerBJersey": "選手 B 球衣顏色",
  "tableStyle": "球桌外觀描述（例如：WTT 霧面黑紫桌、ITTF 藍桌）",
  "confidence": 0.0 到 1.0 的數字,
  "notes": "一句繁體中文總結（含對局開局觀察）"
}}"""

    parsed, p_toks, o_toks = call_multimodal_llm(
        cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images_jpeg_bytes=[jpeg_bytes],
        max_output_tokens=700,
        temperature=0.1,
    )
    usage = record_token_usage(
        data_dir,
        str(cfg.get("provider") or "gemini"),
        str(cfg.get("model") or ""),
        p_toks,
        o_toks,
        base_url=str(cfg.get("baseUrl") or ""),
    )

    def _norm_hand(v: Any) -> Optional[str]:
        s = str(v or "").strip().lower()
        if s in ("left", "l", "左手", "左手持拍"):
            return "left"
        if s in ("right", "r", "右手", "右手持拍"):
            return "right"
        return None

    def _norm_side(v: Any) -> Optional[str]:
        s = str(v or "").strip().upper()
        return s if s in ("A", "B") else None

    cal = {
        "timestampSec": round(t_pick, 2),
        "playerAName": str(parsed.get("playerAName") or players.get("A") or "選手 A").strip(),
        "playerBName": str(parsed.get("playerBName") or players.get("B") or "選手 B").strip(),
        "leftPlayer": _norm_side(parsed.get("leftPlayer")),
        "rightPlayer": _norm_side(parsed.get("rightPlayer")),
        "playerAHand": _norm_hand(parsed.get("playerAHand")),
        "playerBHand": _norm_hand(parsed.get("playerBHand")),
        "playerAHandReason": str(parsed.get("playerAHandReason") or "").strip(),
        "playerBHandReason": str(parsed.get("playerBHandReason") or "").strip(),
        "playerAJersey": str(parsed.get("playerAJersey") or "").strip(),
        "playerBJersey": str(parsed.get("playerBJersey") or "").strip(),
        "tableStyle": str(parsed.get("tableStyle") or "").strip(),
        "confidence": round(float(parsed.get("confidence") or 0.90), 2),
        "notes": str(parsed.get("notes") or "").strip(),
        "provider": cfg.get("provider"),
        "model": cfg.get("model"),
        "usage": usage,
    }
    return {"calibration": cal, "usage": usage}


def vlm_review_rally_collage(
    cfg: Dict[str, Any],
    data_dir: Any,
    video_path: str,
    rally: Dict[str, Any],
    res: Dict[str, Any],
) -> Dict[str, Any]:
    """Mode 2: 6-Frame 3x2 Single-Rally Collage Review (~1,800-2,600 tokens total!)."""
    start_s = float(rally.get("start") or 0.0)
    end_s = float(rally.get("end") or (start_s + 3.0))
    collage_bytes = build_rally_collage_jpeg(
        video_path,
        start_s,
        end_s,
        num_frames=6,
        table_quad=res.get("tableQuad"),
    )
    players = res.get("players") or {"A": "選手 A", "B": "選手 B"}
    bio = ((res.get("poseTracking") or {}).get("playerBiomechanics")) or {}
    hand_a = (bio.get("A") or {}).get("dominantHandLabel") or "右手持拍"
    hand_b = (bio.get("B") or {}).get("dominantHandLabel") or "右手持拍"
    cs = rally.get("courtSides") or {"A": "left", "B": "right"}
    left_p = "A" if cs.get("A") == "left" else "B"
    right_p = "B" if left_p == "A" else "A"

    system_prompt = (
        "You are an elite ITTF/WTT table tennis technical coach reviewing a 6-frame chronological collage (#1 to #6) of a single rally. "
        "Use standard Chinese table tennis terminology (發球/擺短/搓切/反手擰拉/反手快撕/正手拉弧圈/爆沖扣殺/挑打/削球/防守反拉). "
        "Return ONLY valid JSON."
    )
    user_prompt = f"""這是第 #{rally.get('id')} 回合（第 {rally.get('gameNum', 1)} 局，開球前比數 {rally.get('scoreBefore', '--')}）依時間順序排列的 6 格關鍵畫面（#1 → #6）：
- 選手 A：{players.get('A')}（{hand_a}）｜選手 B：{players.get('B')}（{hand_b}）
- 本回合站位：畫面左側 = 選手 {left_p}（{players.get(left_p)}），畫面右側 = 選手 {right_p}（{players.get(right_p)}）
- 本機 CV 實測參考：估計發球方={rally.get('server', 'A')}，最高球速={rally.get('peakSpeed', '--')} km/h，落點區={rally.get('zone', '--')}，板數={rally.get('strokes', '--')}

請依據 6 格畫面輸出嚴格 JSON：
{{
  "server": "A" 或 "B",
  "serveType": "具體發球類型（例如：正手逆旋轉短球、反手急長發球）",
  "winner": "A" 或 "B" 或 "unknown",
  "pointReason": "得分或失誤原因（繁體中文，例如：B 反手擰拉後 A 正手反拉直線得分）",
  "rallySummaryZh": "2 句話精闢解讀此回合攻防焦點",
  "strokes": [
    {{"strokeNum": 1, "player": "A", "handSide": "FH", "categoryZh": "發", "techniqueLabel": "正手短發球", "detail": "短球落中路偏反手"}},
    {{"strokeNum": 2, "player": "B", "handSide": "BH", "categoryZh": "擰", "techniqueLabel": "反手擰拉", "detail": "台內搶先上手"}}
  ],
  "tacticalTip": "針對此回合給選手的 1 句實戰改進建議"
}}"""

    parsed, p_toks, o_toks = call_multimodal_llm(
        cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images_jpeg_bytes=[collage_bytes],
        max_output_tokens=950,
        temperature=0.15,
    )
    usage = record_token_usage(
        data_dir,
        str(cfg.get("provider") or "gemini"),
        str(cfg.get("model") or ""),
        p_toks,
        o_toks,
        base_url=str(cfg.get("baseUrl") or ""),
    )

    srv = str(parsed.get("server") or rally.get("server") or "A").strip().upper()
    if srv not in ("A", "B"):
        srv = "A"
    win = str(parsed.get("winner") or "unknown").strip().upper()
    if win not in ("A", "B"):
        win = "unknown"

    review = {
        "rallyId": int(rally.get("id") or 0),
        "server": srv,
        "serveType": str(parsed.get("serveType") or "發球").strip(),
        "winner": win,
        "pointReason": str(parsed.get("pointReason") or "").strip(),
        "rallySummaryZh": str(parsed.get("rallySummaryZh") or "").strip(),
        "strokes": parsed.get("strokes") if isinstance(parsed.get("strokes"), list) else [],
        "tacticalTip": str(parsed.get("tacticalTip") or "").strip(),
        "provider": cfg.get("provider"),
        "model": cfg.get("model"),
        "usage": usage,
        "reviewedAt": int(time.time()),
    }
    collage_data_url = "data:image/jpeg;base64," + base64.b64encode(collage_bytes).decode("ascii")
    return {"review": review, "collageDataUrl": collage_data_url, "usage": usage}


def _build_compact_match_digest(res: Dict[str, Any], focus_player: str = "A") -> Dict[str, Any]:
    """Compress full SpinLab Pro 4.0 match measurements into a tiny <2,000-token structured JSON digest."""
    players = res.get("players") or {"A": "選手 A", "B": "選手 B"}
    rallies = res.get("rallies") or []
    pose = res.get("poseTracking") or {}
    bio = pose.get("playerBiomechanics") or {}
    tact = res.get("tacticalAnalytics") or {}
    idt = pose.get("identityTracking") or {}

    def _bio_brief(p_id: str) -> Dict[str, Any]:
        b = bio.get(p_id) or {}
        return {
            "name": players.get(p_id),
            "dominantHand": b.get("dominantHandLabel") or b.get("dominantHand") or "未知",
            "jersey": b.get("jerseyColorLabel") or "",
            "stanceStyle": b.get("stanceLabel") or "",
            "avgDistTableM": b.get("avgDistToTableM"),
            "avgRacketSpeedMs": b.get("avgRacketSpeedMs"),
            "fhRatioPct": b.get("forehandRatioPct"),
            "techniqueBreakdown": b.get("techniqueBreakdown") or {},
        }

    # Summarize phase / zone / bounce counts
    wins = sum(1 for r in rallies if r.get("outcome") == "win")
    losses = sum(1 for r in rallies if r.get("outcome") == "loss")
    zones: Dict[str, int] = {}
    spins: Dict[str, int] = {}
    for r in rallies:
        z = str(r.get("zone") or "")
        if z:
            zones[z] = zones.get(z, 0) + 1
        sp = str(r.get("dominantSpin") or "")
        if sp:
            spins[sp] = spins.get(sp, 0) + 1

    # Top 18 key/longest/highest-speed rallies for tactical storytelling (keeps prompt tiny!)
    pivotal = sorted(
        rallies,
        key=lambda r: (
            1 if (r.get("scoreBefore") or "") in ("8-8", "9-8", "8-9", "9-9", "10-9", "9-10", "10-10") else 0,
            int(r.get("strokes") or 0),
            int(r.get("peakSpeed") or 0),
        ),
        reverse=True,
    )[:18]
    pivotal_brief = [
        {
            "id": r.get("id"),
            "game": r.get("gameNum"),
            "score": r.get("scoreBefore"),
            "server": r.get("server"),
            "phase": r.get("phase"),
            "outcome": r.get("outcome"),
            "strokes": r.get("strokes"),
            "peakSpeed": r.get("peakSpeed"),
            "zone": r.get("zone"),
            "spin": r.get("dominantSpin"),
            "seq": [f"{s.get('player')}{s.get('categoryZh')}{s.get('handSide', '')}" for s in (r.get("strokeSequence") or [])[:6]],
        }
        for r in pivotal
    ]

    return {
        "matchTitle": res.get("videoName") or "",
        "focusPlayer": focus_player,
        "durationSec": res.get("duration"),
        "totalRallies": len(rallies),
        "replaysFiltered": len(res.get("replays") or []),
        "sideSwaps": idt.get("swapCount", 0),
        "record": {"wins": wins, "losses": losses},
        "playerA": _bio_brief("A"),
        "playerB": _bio_brief("B"),
        "zoneDistribution": zones,
        "spinDistribution": spins,
        "tacticalSummary": {
            "shortLong": tact.get("shortLongSummary"),
            "serveReceive": tact.get("serveReceiveBreakdown"),
            "clutchPoints": tact.get("clutchSummary"),
        },
        "pivotalRallies": pivotal_brief,
    }


def llm_generate_tactical_dossier(
    cfg: Dict[str, Any],
    data_dir: Any,
    res: Dict[str, Any],
    focus_player: str = "A",
) -> Dict[str, Any]:
    """Mode 3: Pure-Text National Head Coach Tactical Dossier (ZERO images uploaded, ~2.5K-4K tokens!)."""
    digest = _build_compact_match_digest(res, focus_player=focus_player)
    focus_name = (res.get("players") or {}).get(focus_player) or f"選手 {focus_player}"
    opp_id = "B" if focus_player == "A" else "A"
    opp_name = (res.get("players") or {}).get(opp_id) or f"選手 {opp_id}"

    system_prompt = (
        "You are a World-Class National Table Tennis Head Coach (國家隊總教練兼情蒐分析師). "
        "You are given REAL computer-vision measured match telemetry from SpinLab Pro 4.0 (25fps ball tracking, 4-corner table homography, RTMO-s biomechanics & 9-technique strokes). "
        "Synthesize an insightful, concrete, actionable Traditional Chinese tactical report referencing actual numbers and rally IDs. Return ONLY valid JSON."
    )
    user_prompt = f"""請以「{focus_name}（主視角）」對陣「{opp_name}（對手）」的角度，根據下方 SpinLab Pro 4.0 實測數據撰寫國家隊等級賽後總評與下一場致勝劇本：

實測數據摘要 JSON：
{json.dumps(digest, ensure_ascii=False)}

請嚴格輸出以下 JSON 格式（全繁體中文，內容精準具體、避免空泛套話）：
{{
  "headline": "一句震撼直擊本質的整場比賽勝負評語",
  "executiveSummary": "3-4 句話完整總結本場攻防格局、節奏掌控與勝負關鍵",
  "playerAProfile": {{
    "name": "{(res.get('players') or {}).get('A', '選手 A')}",
    "strengths": ["優勢 1（引用實測數據）", "優勢 2"],
    "vulnerabilities": ["漏洞 1（引用實測數據）", "漏洞 2"]
  }},
  "playerBProfile": {{
    "name": "{(res.get('players') or {}).get('B', '選手 B')}",
    "strengths": ["優勢 1", "優勢 2"],
    "vulnerabilities": ["漏洞 1", "漏洞 2"]
  }},
  "keyTurningPoints": [
    {{"title": "轉折點標題", "rallyIds": [1], "analysis": "具體戰術拆解"}}
  ],
  "nextMatchGameplan": [
    {{"phase": "發球輪套路", "action": "具體發球落點與第三板銜接", "why": "針對對手哪個漏洞"}},
    {{"phase": "接發球破解", "action": "擺短／擰拉／劈長配比策略", "why": "如何打亂對手前三板"}},
    {{"phase": "相持與關鍵分", "action": "線路調動與站位調整", "why": "如何在 8-8 後穩拿分"}}
  ],
  "trainingDrills": [
    {{"name": "專項多球訓練 1", "setup": "發球機或陪練送球路線與旋轉", "goal": "量化目標與動作要點"}},
    {{"name": "專項多球訓練 2", "setup": "接發球銜接組合", "goal": "量化目標"}}
  ]
}}"""

    parsed, p_toks, o_toks = call_multimodal_llm(
        cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        images_jpeg_bytes=None,
        max_output_tokens=1600,
        temperature=0.25,
        timeout_sec=55.0,
    )
    usage = record_token_usage(
        data_dir,
        str(cfg.get("provider") or "gemini"),
        str(cfg.get("model") or ""),
        p_toks,
        o_toks,
        base_url=str(cfg.get("baseUrl") or ""),
    )
    dossier = {
        "focusPlayer": focus_player,
        "focusName": focus_name,
        "headline": str(parsed.get("headline") or "").strip(),
        "executiveSummary": str(parsed.get("executiveSummary") or "").strip(),
        "playerAProfile": parsed.get("playerAProfile") or {},
        "playerBProfile": parsed.get("playerBProfile") or {},
        "keyTurningPoints": parsed.get("keyTurningPoints") if isinstance(parsed.get("keyTurningPoints"), list) else [],
        "nextMatchGameplan": parsed.get("nextMatchGameplan") if isinstance(parsed.get("nextMatchGameplan"), list) else [],
        "trainingDrills": parsed.get("trainingDrills") if isinstance(parsed.get("trainingDrills"), list) else [],
        "provider": cfg.get("provider"),
        "model": cfg.get("model"),
        "usage": usage,
        "generatedAt": int(time.time()),
    }
    return {"dossier": dossier, "usage": usage}
