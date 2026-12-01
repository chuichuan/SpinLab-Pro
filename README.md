# SpinLab Pro 3.0 — AI 固定球桌切割・骨架手拍球追蹤・生物力學與戰略教練系統

全面升級自 SpinLab Pro 2.1，整合 **YouTube / WTT 賽事庫**、**RapidOCR 計分板辨識**、**6 訊號 AI 慢動作重播過濾**、**FFmpeg 純固定球桌連續影片自動切割**、**RTMO-s 17 關鍵點多人骨架 + RTMDet-Nano-Hand 手部 + 球拍揮拍弧線 + 25fps 球體彈跳／旋轉追蹤**，以及 **AI 戰略打法教練室**。

## 核心升級功能 (v3.0.0)

1. **自動固定球桌連續影片切割 (`backend/video_cutter.py`)**
   - 以 FFmpeg 自動剔除重播、選手特寫、轉場與觀眾片段，合成**純固定球桌視角連續 MP4**，並維持雙向時間戳對映（`raw_t ⇄ clean_t`），支援播放器一鍵切換與單一回合 MP4 裁切下載。
2. **4 合 1 視覺追蹤與即時畫布繪製 (`backend/pose_racket_tracker.py` + `backend/analyzer.py`)**
   - 內建純 ONNX 推論（零 PyTorch 依賴）：`RTMO-s` 雙人 17 關鍵點骨架、`RTMDet-Nano-Hand` 持拍手定位、紅／黑膠皮球拍拍面與揮拍弧線追蹤，以及 25fps 三幀差分球體彈跳（短球／長球）、擊球時機與著台踢射旋轉推算。
3. **專業運動科學與戰術指標 (`backend/coaching_engine.py`)**
   - 動力鏈傳導評分（肩 → 肘 → 腕 → 拍速）、膝角／肘角穩定度、站位遠近台距離（m）、步法跑動與還原時間、實測正反手比例、國家隊三段得分率基準對標，以及斜線／直線線路轉移矩陣。
4. **AI 戰略與打法教練室**
   - 自動輸出 6 維度戰力雷達圖、打法原型、附可點擊回放證據的瓶頸診斷、發球／接發球／相持／關鍵分 4 大戰略卡與客製化生物力學＋多球訓練課表。
5. **Windows x64 滿血離線獨立 EXE**
   - 透過 GitHub Actions 自動打包 FFmpeg、RapidOCR、`rtmo-s.onnx`、`rtmdet-nano-hand.onnx` 與 WebView2，免安裝 Python，下載即可離線執行。

## 開發模式啟動方式

```bash
pip install -r requirements.txt
PYTHONPATH=backend uvicorn main:app --host 0.0.0.0 --port 8765
```

啟動後開啟瀏覽器前往 `http://localhost:8765`。
