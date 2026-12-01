## SpinLab Pro 3.0.1 — Windows x64 滿血離線 AI 獨立執行版（修復黑畫面＋100% 離線前端＋6 大視角分類切割）

免安裝 Python、免安裝 FFmpeg、**免首次下載 AI 模型、免連網載入介面**！點兩下 `.exe` 即可離線秒開桌面視窗。內建完整 **RTMO-s 17 關鍵點多人骨架 ONNX 模型**、**RTMDet-Nano-Hand 手部偵測 ONNX 模型**、**RapidOCR 轉播計分板辨識**、**6 訊號 AI 重播自動過濾**、**FFmpeg 6 大運鏡視角分類切割合併**、**25fps 球體彈跳／旋轉物理追蹤** 與 **AI 戰略打法教練引擎**。

### v3.0.1 緊急修復（徹底根治 Windows 啟動黑畫面）
- **修復 `pywebview 6.2.1` x64 `WebView2Loader.dll` 與暫存資料夾衝突**：移除誤打包的 `win-arm64` DLL 並鎖定 64 位元 `WebView2Loader.dll` 載入路徑，改採穩定持久 `webview2_profile`，同步開啟原生視窗下載權限（`ALLOW_DOWNLOADS`）讓 MP4／ZIP 可直接儲存。
- **100% 離線內建前端套件（Tailwind / Chart.js / Lucide）**：不再依賴外部 CDN 阻塞畫面，離線環境也能 0.1 秒秒開介面；YouTube API 改為非阻塞背景載入。
- **8 秒黑畫面自動偵測與無縫容錯**：若電腦缺少 WebView2 Runtime 或顯卡驅動異常，啟動 8 秒內未收到畫面完成回報將自動改以 **Edge／Chrome 獨立應用程式視窗模式（`--app`）** 開啟，並將診斷記錄寫入 `SpinLabPro3_Data/spinlab_startup.log`。
- **實機 Windows GUI 渲染驗證**：CI 建置流程新增實機 WebView2 視窗渲染測試（`--self-test --gui-test`），確認實際渲染出 SpinLab Pro 3.0 畫面與所有前端模組才發布。

### v3.0.0 四大核心專業功能
1. **運鏡與拍攝視角 6 大分類自動切割合併庫（FFmpeg Multi-Angle Categorized Cutter）**：
   - 分析完成後自動分門別類切割合併成 6 支獨立連續 MP4（支援播放器一鍵切換與**一鍵打包下載全部 6 類 ZIP**）：`01 固定球桌主視角`、`02 選手發球平視視角`、`03 斜面側拍視角`、`04 REPLAY 慢動作重播`、`05 動態運鏡／跟拍鏡頭`、`06 選手特寫／場邊反應`。
2. **多人骨架 (`RTMO-s`) + 手部 (`RTMDet-Nano-Hand`) + 球拍拍面與揮拍弧線 + 球體四合一即時繪製**。
3. **世界級運動科學與生物力學指標（Frontiers 2025 & CVPRW 2025）**：動力鏈傳導評分、膝角／肘角、遠近台站位、步法距離、著台踢射旋轉與斜／直線線路矩陣。
4. **AI 戰略與打法教練室**：6 維戰力雷達、附可點擊 `[▶ 回放 R#X]` 證據的瓶頸診斷、4 大戰略卡與多球訓練課表。

### 下載說明（兩種版本二選一）
1. **`SpinLabPro3-v3.0.1-Windows-x64-Portable.zip`（推薦，解壓即用、啟動最快約 1.5 秒）**
   - 解壓縮後點兩下 `SpinLabPro3.exe` 即可啟動；資料夾內另附 `SpinLabPro3_BrowserAppMode.bat`（Edge/Chrome 獨立視窗模式）與 `SpinLabPro3_SafeMode_NoGPU.bat`（舊顯卡停用 GPU 模式）備用。
2. **`SpinLabPro3-v3.0.1-Windows-x64-Single.exe`（單一獨立執行檔）**
   - 免解壓縮，點兩下直接執行（首次開啟需 6–12 秒在暫存區解開內建 FFmpeg 與 AI 模型）。

### 常見提示
- 若 Windows SmartScreen 顯示未知發行者提示，點選「其他資訊」→「仍要執行」即可。
- 命令列進階參數：`SpinLabPro3.exe --browser`（Edge/Chrome 獨立視窗模式）或 `SpinLabPro3.exe --disable-gpu`（舊顯卡停用硬體加速模式）。
