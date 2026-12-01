(function () {
  'use strict';

  // ==========================================
  // 1. CONSTANTS & APPLICATION STATE
  // ==========================================
  const ZONES = ['正手短', '中路短', '反手短', '正手長', '中路長', '反手長'];
  const SKILLS = ['正手拉弧圈', '反手快撕', '擺短控制', '劈長搶攻', '反手擰拉', '發球直接/搶攻', '防守反擊', '中台對拉', '需 HD 逐格追蹤'];
  const PHASE_META = {
    serve:      { label: '發球搶攻段', color: '#22d3ee', bg: 'rgba(34,211,238,0.22)' },
    receive:    { label: '接發球搶攻段', color: '#fbbf24', bg: 'rgba(251,191,36,0.22)' },
    rally:      { label: '相持段', color: '#34d399', bg: 'rgba(52,211,153,0.22)' },
    unmeasured: { label: '主機位段 (未測板數)', color: '#94a3b8', bg: 'rgba(148,163,184,0.20)' }
  };

  const state = {
    mode: 'wtt-demo', // 'wtt-demo' | 'youtube' | 'video' | 'v1-demo'
    videoSourceMode: 'raw', // 'raw' | 'clean' (Fixed-Table Continuous Cut)
    rawStreamUrl: '/api/videos/demo-wtt/stream',
    analysisMode: 'hd_broadcast_ai',
    dataProvenance: 'hd_25fps_pose_racket_measured',
    tableOrientation: 'horizontal_wtt',
    videoName: 'WTT 新加坡大滿貫示範 (720p 骨架/球拍/短長球實測＋純固定球桌切割)',
    videoUrl: null,
    uploadedVideoId: null,
    uploadedFile: null,
    youtubeId: null,
    youtubeUrl: null,
    ytPlayer: null,
    ytApiReady: false,
    ytPendingVideoId: null,

    duration: 47.5,
    currentTime: 0,
    isPlaying: false,
    playbackRate: 1.0,
    skipReplaysOnPlay: true,

    isAnalyzing: false,
    cancelAnalysis: false,
    activeJobId: null,

    // Calibration ('table' | 'scoreboard' | null)
    editTarget: null,
    roiDragStart: null,
    roi: { x: 0.34, y: 0.41, w: 0.32, h: 0.22 },
    scoreboardRoi: { x: 0.03, y: 0.855, w: 0.28, h: 0.115 },

    // Match & Perspective
    players: { A: 'WANG CHUQIN (王楚欽)', B: 'LIN YUN-JU (林昀儒)' },
    perspective: 'A', // 'A' | 'B'
    mainCamCoverage: 0.70,

    settings: {
      engine: 'backend-ai',
      tableOrientation: 'auto',
      style: 'lhs-inverted',
      ballColor: 'auto',
      sensitivity: 65,
      fps: 4,
      enablePose: true,
      autoCutFixedTable: true,
      showSkeleton: true,
      showRacket: true,
      showTrajectory: true,
      showGrid: true,
      showScoreboardBox: true,
      showLabels: true
    },

    // Analytics outputs
    rallies: [],
    replays: [],
    shots: [],
    scoreEvents: [],
    scoreTimeline: [],
    bounceEvents: [],
    impactEvents: [],
    bounceSummary: { total: 0, short: 0, long: 0 },
    poseTracking: { enabled: false, poseTimeline: [], playerBiomechanics: {} },
    cleanCut: null,
    tacticalAnalytics: null,
    coachingPlaybook: null,
    energySeries: [],
    ballTracks: [],

    // WTT Match Catalog
    wttCatalog: [],
    activeWttFilter: 'all',

    // Live HD Browser Capture Scan
    liveScan: {
      active: false,
      sessionId: null,
      stream: null,
      timerId: null,
      framesSent: 0,
      busy: false
    },

    rafId: null,
    lastFrameTs: 0,
    charts: {
      coachRadar: null,
      threePhase: null,
      momentum: null,
      energy: null,
      strokes: null
    }
  };

  // ==========================================
  // 2. DOM REFERENCES
  // ==========================================
  const $ = (id) => document.getElementById(id);
  const el = {
    modeBadge: $('mode-badge'),
    btnOpenWtt: $('btn-open-wtt-library'),
    btnLoadWttDemo: $('btn-load-wtt-demo'),
    btnLoadV1Demo: $('btn-load-v1-demo'),
    videoInput: $('video-upload-input'),
    btnUpload: $('btn-upload'),
    btnAnalyze: $('btn-analyze'),
    btnAnalyzeLabel: $('btn-analyze-label'),
    btnExportQuick: $('btn-export-quick'),

    ytUrlInput: $('youtube-url-input'),
    btnDownloadYtHd: $('btn-download-youtube-hd'),
    btnLoadYt: $('btn-load-youtube'),
    quickWttChips: $('quick-wtt-chips'),

    progressBar: $('analysis-progress-bar'),
    progressText: $('analysis-status-text'),
    progressFill: $('analysis-progress-fill'),
    progressPct: $('analysis-progress-pct'),
    btnCancelAnalysis: $('btn-cancel-analysis'),

    sbNameA: $('sb-name-a'),
    sbNameB: $('sb-name-b'),
    sbGamesA: $('sb-games-a'),
    sbGamesB: $('sb-games-b'),
    sbPtsA: $('sb-pts-a'),
    sbPtsB: $('sb-pts-b'),
    sbServeA: $('sb-serve-a'),
    sbServeB: $('sb-serve-b'),
    liveVerdictPill: $('live-ai-verdict-pill'),
    liveVerdictText: $('live-ai-verdict-text'),
    btnPerspA: $('btn-persp-a'),
    btnPerspB: $('btn-persp-b'),
    btnHdLiveScan: $('btn-hd-live-scan'),
    btnHdLiveScanLabel: $('btn-hd-live-scan-label'),
    liveScanBanner: $('live-scan-banner'),
    liveScanTelemetry: $('live-scan-telemetry'),
    btnFinishLiveScan: $('btn-finish-live-scan'),
    btnCancelLiveScan: $('btn-cancel-live-scan'),

    dropzone: $('video-dropzone'),
    stage: $('stage-container'),
    video: $('main-video'),
    ytWrapper: $('yt-player-wrapper'),
    demoCanvas: $('demo-canvas'),
    overlayCanvas: $('overlay-canvas'),
    cvCanvas: $('cv-worker-canvas'),
    captureVideo: $('capture-hidden-video'),
    filenameLabel: $('video-filename-label'),

    cleanCutBar: $('clean-cut-bar'),
    categoryCutPills: $('category-cut-pills'),
    btnSrcRaw: $('btn-src-raw'),
    btnSrcClean: $('btn-src-clean'),
    cleanCutSummary: $('clean-cut-summary'),
    cleanCutUseHint: $('clean-cut-use-hint'),
    btnDownloadCleanCut: $('btn-download-clean-cut'),
    btnDownloadCleanLabel: $('btn-download-clean-label'),
    btnDownloadBundleZip: $('btn-download-bundle-zip'),
    btnAuditDownloadZip: $('btn-audit-download-zip'),
    categoryVaultGrid: $('category-vault-grid'),
    cleanCutCardDesc: $('clean-cut-card-desc'),
    cleanCutSegmentsTitle: $('clean-cut-segments-title'),
    cleanCutSegmentsList: $('clean-cut-segments-list'),

    hudSpeed: $('hud-speed'),
    hudStrokes: $('hud-strokes'),
    hudPhasePill: $('hud-phase-pill'),
    roiEditBanner: $('roi-edit-banner'),
    roiEditText: $('roi-edit-text'),
    btnRoiDone: $('btn-roi-done'),

    timeCurrent: $('time-current'),
    timeDuration: $('time-duration'),
    timelineInfo: $('timeline-rally-info'),
    timelineTrack: $('timeline-track'),
    timelineMarkers: $('timeline-markers'),
    timelinePlayhead: $('timeline-playhead'),
    replayTrack: $('replay-track'),
    replayMarkers: $('replay-markers'),
    replayPlayhead: $('replay-playhead'),

    btnPlayPause: $('btn-play-pause'),
    iconPlayPause: $('icon-play-pause'),
    btnStepBack: $('btn-step-back'),
    btnStepFwd: $('btn-step-fwd'),
    btnSkipBack: $('btn-skip-back'),
    btnSkipFwd: $('btn-skip-fwd'),
    btnSkipReplaysToggle: $('btn-skip-replays-toggle'),
    skipReplaysLabel: $('skip-replays-label'),
    btnQuickTag: $('btn-quick-tag'),

    kpiRallies: $('kpi-rallies'),
    kpiReplaysFiltered: $('kpi-replays-filtered'),
    kpiPeakSpeed: $('kpi-peak-speed'),
    kpiAvgSpeed: $('kpi-avg-speed'),
    kpiWinTitle: $('kpi-win-title'),
    kpiWinRate: $('kpi-win-rate'),
    kpiWinLoss: $('kpi-win-loss'),
    kpiMainCam: $('kpi-main-cam'),
    kpiAvgStrokes: $('kpi-avg-strokes'),

    provenanceBanner: $('provenance-banner'),
    provenanceBadge: $('provenance-badge'),
    provenanceText: $('provenance-text'),
    btnProvenanceUpgradeHd: $('btn-provenance-upgrade-hd'),

    btnCalibrateRoi: $('btn-calibrate-roi'),
    btnCalibrateSb: $('btn-calibrate-sb'),
    selectTableOrientation: $('select-table-orientation'),
    selectEngine: $('select-analysis-engine'),
    selectStyle: $('select-style'),
    selectBallColor: $('select-ball-color'),
    inputSensitivity: $('input-sensitivity'),
    valSensitivity: $('val-sensitivity'),
    inputFps: $('input-fps'),
    valFps: $('val-fps'),
    chkEnablePose: $('chk-enable-pose'),
    chkAutoCut: $('chk-auto-cut'),
    toggleSkeleton: $('toggle-skeleton'),
    toggleRacket: $('toggle-racket'),
    toggleTrajectory: $('toggle-trajectory'),
    toggleGrid: $('toggle-grid'),
    toggleSbBox: $('toggle-sb-box'),
    toggleLabels: $('toggle-labels'),

    // AI Coaching Room & Biomechanics DOM
    coachQualityBanner: $('coach-quality-banner'),
    coachQualityText: $('coach-quality-text'),
    coachArchetypeSubtitle: $('coach-archetype-subtitle'),
    coachHandednessBadge: $('coach-handedness-badge'),
    coachRadarLegend: $('coach-radar-legend'),
    coachBottlenecksList: $('coach-bottlenecks-list'),
    coachStrategyGrid: $('coach-strategy-grid'),
    coachDrillsList: $('coach-drills-list'),
    biomechStatusBar: $('biomech-status-bar'),
    biomechPlayersGrid: $('biomech-players-grid'),
    biomechPhysicsGrid: $('biomech-physics-grid'),

    badgeRallyCount: $('badge-rally-count'),
    badgeReplayCount: $('badge-replay-count'),
    p1Win: $('p1-win'), p1Use: $('p1-use'), p1Grade: $('p1-grade'),
    p2Win: $('p2-win'), p2Use: $('p2-use'), p2Grade: $('p2-grade'),
    p3Win: $('p3-win'), p3Use: $('p3-use'), p3Grade: $('p3-grade'),
    aiDiagnosisList: $('ai-diagnosis-list'),

    scoreEventsBadge: $('score-events-badge'),
    scoreEventsStrip: $('score-events-strip'),
    aiAuditList: $('ai-audit-list'),

    heatmapFilter: $('heatmap-filter'),
    heatmapCanvas: $('heatmap-canvas'),
    heatmapBounceSummary: $('heatmap-bounce-summary'),
    filterPhase: $('filter-phase'),
    filterOutcome: $('filter-outcome'),
    rallyTableBody: $('rally-table-body'),

    reportTextarea: $('report-textarea'),
    btnRegenerateReport: $('btn-regenerate-report'),
    btnCopyReport: $('btn-copy-report'),
    btnDownloadMd: $('btn-download-md'),
    btnDownloadCsv: $('btn-download-csv'),

    wttModal: $('wtt-modal'),
    btnCloseWttModal: $('btn-close-wtt-modal'),
    wttSearchInput: $('wtt-search-input'),
    btnWttLiveSearch: $('btn-wtt-live-search'),
    wttMatchGrid: $('wtt-match-grid'),

    toastContainer: $('toast-container')
  };

  // ==========================================
  // 3. UTILITIES
  // ==========================================
  function showToast(msg, type = 'info') {
    const colors = {
      info: 'bg-slate-900 border-cyan-500/50 text-cyan-200',
      success: 'bg-slate-900 border-emerald-500/50 text-emerald-200',
      warn: 'bg-slate-900 border-amber-500/50 text-amber-200',
      error: 'bg-slate-900 border-rose-500/50 text-rose-200'
    };
    const div = document.createElement('div');
    div.className = `pointer-events-auto px-3.5 py-2 rounded-lg border shadow-xl text-xs font-medium transition-all duration-200 max-w-sm ${colors[type] || colors.info}`;
    div.textContent = msg;
    el.toastContainer.appendChild(div);
    setTimeout(() => {
      div.style.opacity = '0';
      div.style.transform = 'translateY(6px)';
      setTimeout(() => div.remove(), 220);
    }, 3400);
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const d = Math.floor((sec % 1) * 10);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${d}`;
  }

  function formatDurShort(sec) {
    if (!sec) return '';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function shortPlayerName(name) {
    if (!name) return 'Player';
    const m = name.match(/\(([^)]+)\)/);
    if (m) return m[1];
    return name.length > 14 ? name.slice(0, 14) : name;
  }

  function getResolvedOrientation() {
    if (state.settings.tableOrientation === 'horizontal_wtt' || state.settings.tableOrientation === 'vertical_club') {
      return state.settings.tableOrientation;
    }
    if (state.mode === 'v1-demo') return 'vertical_club';
    if (state.tableOrientation === 'horizontal_wtt' || state.tableOrientation === 'vertical_club') {
      return state.tableOrientation;
    }
    const visRatio = (Math.max(0.05, state.roi.w) * 16) / Math.max(0.05, state.roi.h * 9);
    return visRatio >= 1.75 ? 'horizontal_wtt' : 'vertical_club';
  }

  function mapPointToZone(nx, ny) {
    const rx = Math.max(0, Math.min(1, (nx - state.roi.x) / Math.max(0.05, state.roi.w)));
    const ry = Math.max(0, Math.min(1, (ny - state.roi.y) / Math.max(0.05, state.roi.h)));
    const orient = getResolvedOrientation();
    if (orient === 'horizontal_wtt') {
      const isShort = Math.abs(rx - 0.5) < 0.25;
      const depth = isShort ? '短' : '長';
      const lane = rx >= 0.5
        ? (ry < 0.34 ? '正手' : ry < 0.67 ? '中路' : '反手')
        : (ry < 0.34 ? '反手' : ry < 0.67 ? '中路' : '正手');
      return `${lane}${depth}`;
    }
    const isShort = Math.abs(ry - 0.5) < 0.25;
    const depth = isShort ? '短' : '長';
    const lane = rx < 0.34 ? '反手' : rx < 0.67 ? '中路' : '正手';
    return `${lane}${depth}`;
  }

  function zoneToNormalizedCoord(zone) {
    const map = {
      '反手長': { x: 0.25, y: 0.24 },
      '中路長': { x: 0.50, y: 0.24 },
      '正手長': { x: 0.76, y: 0.24 },
      '反手短': { x: 0.26, y: 0.72 },
      '中路短': { x: 0.50, y: 0.72 },
      '正手短': { x: 0.75, y: 0.72 }
    };
    return map[zone] || { x: 0.5, y: 0.5 };
  }

  function extractYouTubeId(input) {
    const s = (input || '').trim();
    if (/^[A-Za-z0-9_-]{11}$/.test(s)) return s;
    const m = s.match(/(?:v=|\/v\/|\/embed\/|\/shorts\/|\/live\/|youtu\.be\/)([A-Za-z0-9_-]{11})/);
    return m ? m[1] : null;
  }

  function setProgressUI(visible, pct = 0, text = '') {
    if (visible) {
      el.progressBar.classList.remove('hidden');
      el.progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
      el.progressPct.textContent = `${Math.round(pct)}%`;
      if (text) el.progressText.textContent = text;
    } else {
      el.progressBar.classList.add('hidden');
    }
  }

  function setModeBadge(label, tone = 'cyan') {
    const map = {
      cyan: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
      rose: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
      emerald: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
      amber: 'bg-amber-500/15 text-amber-300 border-amber-500/30'
    };
    const dot = { cyan: 'bg-cyan-400', rose: 'bg-rose-400', emerald: 'bg-emerald-400', amber: 'bg-amber-400' }[tone] || 'bg-cyan-400';
    el.modeBadge.className = `hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium border ${map[tone] || map.cyan}`;
    el.modeBadge.innerHTML = `<span class="w-1.5 h-1.5 rounded-full ${dot}"></span>${escapeHtml(label)}`;
  }

  // ==========================================
  // 4. PERSPECTIVE LOGIC (Player A <-> Player B)
  // ==========================================
  function getEffectiveOutcome(r) {
    if (r.manualOutcome) return r.outcome;
    if (r.winner === 'A' || r.winner === 'B') {
      return r.winner === state.perspective ? 'win' : 'loss';
    }
    return r.outcome || 'unknown';
  }

  function getEffectivePhase(r) {
    if (r.manualPhase) return r.phase;
    if (r.strokes == null) return 'unmeasured';
    if (r.strokes >= 5) return 'rally';
    if (r.server === 'A' || r.server === 'B') {
      if (r.server === state.perspective) return r.strokes <= 3 ? 'serve' : 'rally';
      return 'receive';
    }
    return r.phase || 'rally';
  }

  function updatePerspectiveUI() {
    const nameA = shortPlayerName(state.players.A);
    const nameB = shortPlayerName(state.players.B);
    el.sbNameA.textContent = state.players.A || 'Player A';
    el.sbNameB.textContent = state.players.B || 'Player B';
    el.btnPerspA.textContent = nameA;
    el.btnPerspB.textContent = nameB;

    const activeCls = 'px-2.5 py-1 rounded-md font-semibold bg-cyan-500 text-slate-950 transition cursor-pointer';
    const idleCls = 'px-2.5 py-1 rounded-md font-medium text-slate-400 hover:text-white transition cursor-pointer';
    el.btnPerspA.className = state.perspective === 'A' ? activeCls : idleCls;
    el.btnPerspB.className = state.perspective === 'B' ? activeCls : idleCls;
    el.kpiWinTitle.textContent = `綜合得分率 (${state.perspective === 'A' ? nameA : nameB})`;
  }

  // ==========================================
  // 5. YOUTUBE IFRAME PLAYER ENGINE
  // ==========================================
  window.onYouTubeIframeAPIReady = function () {
    state.ytApiReady = true;
    if (state.ytPendingVideoId) {
      const vid = state.ytPendingVideoId;
      state.ytPendingVideoId = null;
      mountYouTubePlayer(vid);
    }
  };

  function ensureYouTubeIframeApi() {
    if (state.ytApiReady || state.ytScriptRequested) return;
    state.ytScriptRequested = true;
    const tag = document.createElement('script');
    tag.src = 'https://www.youtube.com/iframe_api';
    tag.async = true;
    document.head.appendChild(tag);
  }

  function mountYouTubePlayer(videoId) {
    if (!state.ytApiReady || !window.YT || !window.YT.Player) {
      state.ytPendingVideoId = videoId;
      ensureYouTubeIframeApi();
      return;
    }
    if (state.ytPlayer && typeof state.ytPlayer.loadVideoById === 'function') {
      state.ytPlayer.loadVideoById({ videoId, startSeconds: 0 });
      state.ytPlayer.pauseVideo();
      return;
    }
    state.ytPlayer = new YT.Player('yt-player-mount', {
      videoId,
      width: '100%',
      height: '100%',
      playerVars: {
        autoplay: 0,
        controls: 1,
        rel: 0,
        modestbranding: 1,
        playsinline: 1,
        enablejsapi: 1
      },
      events: {
        onReady: (ev) => {
          const d = ev.target.getDuration();
          if (d && d > 0) {
            state.duration = d;
            el.timeDuration.textContent = formatTime(d);
            renderTimelineMarkers();
          }
        },
        onStateChange: (ev) => {
          if (ev.data === YT.PlayerState.PLAYING) {
            state.isPlaying = true;
            updatePlayButtonUI();
            startPlaybackLoop();
          } else if (ev.data === YT.PlayerState.PAUSED || ev.data === YT.PlayerState.ENDED) {
            state.isPlaying = false;
            updatePlayButtonUI();
          }
        }
      }
    });
  }

  // ==========================================
  // 6. BACKEND JOB POLLER & RESULT HYDRATOR
  // ==========================================
  async function pollJob(jobId) {
    state.activeJobId = jobId;
    while (!state.cancelAnalysis && state.activeJobId === jobId) {
      const resp = await fetch(`/api/jobs/${jobId}`);
      if (!resp.ok) throw new Error('查詢分析進度失敗');
      const job = await resp.json();
      setProgressUI(true, job.progress || 5, job.message || 'AI 分析中...');
      if (job.status === 'completed') {
        return job.result;
      }
      if (job.status === 'failed') {
        throw new Error(job.error || '分析過程發生錯誤');
      }
      await new Promise((r) => setTimeout(r, 650));
    }
    return null;
  }

  function getActiveCategoryTrack() {
    if (!state.cleanCut || state.videoSourceMode === 'raw') return null;
    const catKey = state.videoSourceMode === 'clean' ? 'fixed_table' : state.videoSourceMode;
    const tracks = state.cleanCut.categoryTracks || [];
    const found = tracks.find((t) => t.key === catKey && t.available);
    if (found) return found;
    if (catKey === 'fixed_table' && state.cleanCut.streamUrl) {
      return {
        key: 'fixed_table',
        code: '01',
        label: '固定球桌主視角',
        shortLabel: '固定球桌',
        color: '#10b981',
        analysisUse: '落點短/長球實測、三段得分率、步法距離與球速物理基準',
        streamUrl: state.cleanCut.streamUrl,
        downloadUrl: state.cleanCut.downloadUrl,
        totalDuration: state.cleanCut.cleanDuration,
        segments: state.cleanCut.segments || [],
        available: true
      };
    }
    return null;
  }

  function isCategorizedPlayback() {
    return !!(getActiveCategoryTrack() && (state.mode === 'wtt-demo' || state.mode === 'video'));
  }

  function mapCleanToRawTime(cleanT, customSegments = null) {
    const segs = customSegments || getActiveCategoryTrack()?.segments || state.cleanCut?.segments || [];
    for (const s of segs) {
      if (cleanT >= s.cleanStart - 0.05 && cleanT <= s.cleanEnd + 0.05) {
        const clamped = Math.max(s.cleanStart, Math.min(s.cleanEnd, cleanT));
        return +(s.rawStart + (clamped - s.cleanStart)).toFixed(3);
      }
    }
    if (segs.length) {
      if (cleanT < segs[0].cleanStart) return segs[0].rawStart;
      return segs[segs.length - 1].rawEnd;
    }
    return cleanT;
  }

  function mapRawToCleanTime(rawT, customSegments = null) {
    const segs = customSegments || getActiveCategoryTrack()?.segments || state.cleanCut?.segments || [];
    for (const s of segs) {
      if (rawT >= s.rawStart - 0.15 && rawT <= s.rawEnd + 0.15) {
        const clamped = Math.max(s.rawStart, Math.min(s.rawEnd, rawT));
        return +(s.cleanStart + (clamped - s.rawStart)).toFixed(3);
      }
    }
    let best = null;
    let bestD = 1e9;
    for (const s of segs) {
      const d = Math.min(Math.abs(rawT - s.rawStart), Math.abs(rawT - s.rawEnd));
      if (d < bestD) { bestD = d; best = s; }
    }
    return best ? best.cleanStart : 0;
  }

  function hasRawTimeInActiveTrack(rawT) {
    const track = getActiveCategoryTrack();
    if (!track) return true;
    return (track.segments || []).some((s) => rawT >= s.rawStart - 0.2 && rawT <= s.rawEnd + 0.2);
  }

  function getActiveDuration() {
    const track = getActiveCategoryTrack();
    if (track && track.totalDuration > 0 && (state.mode === 'wtt-demo' || state.mode === 'video')) {
      return track.totalDuration;
    }
    return state.duration;
  }

  function formatBytesShort(bytes) {
    if (!bytes) return '0 KB';
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function renderCleanCutUI() {
    const cc = state.cleanCut;
    const tracks = cc?.categoryTracks || [];
    const availTracks = tracks.filter((t) => t.available);
    const canShow = !!(cc && (cc.streamUrl || availTracks.length > 0) && (state.mode === 'wtt-demo' || state.mode === 'video'));
    if (el.cleanCutBar) {
      el.cleanCutBar.classList.toggle('hidden', !canShow);
    }
    if (!canShow) {
      if (el.btnAuditDownloadZip) el.btnAuditDownloadZip.classList.add('hidden');
      if (el.categoryVaultGrid) el.categoryVaultGrid.innerHTML = '';
      if (el.cleanCutSegmentsList) {
        el.cleanCutSegmentsList.innerHTML = '<div class="col-span-full text-slate-500 py-3">此分析模式尚未產生視角分類切割檔（請上傳影片或使用「HD 下載＋切割＋骨架實測」）</div>';
      }
      return;
    }

    const activeTrack = getActiveCategoryTrack();
    const activeKey = activeTrack ? activeTrack.key : 'raw';

    // 1. Render Multi-Angle Switcher Pills right below the video player
    if (el.categoryCutPills) {
      const rawCls = activeKey === 'raw'
        ? 'btn-switch-cat px-2.5 py-1 rounded-md font-semibold bg-cyan-500 text-slate-950 transition cursor-pointer'
        : 'btn-switch-cat px-2.5 py-1 rounded-md font-medium text-slate-300 hover:text-white hover:bg-slate-800/80 transition cursor-pointer';
      const pillList = [
        `<button id="btn-src-raw" type="button" class="${rawCls}" data-cat="raw">原始轉播 (${cc.rawDuration}s)</button>`
      ];

      const renderTracks = availTracks.length ? availTracks : [{
        key: 'fixed_table', code: '01', shortLabel: '固定球桌', label: '固定球桌主視角', color: '#10b981',
        totalDuration: cc.cleanDuration, available: true, downloadUrl: cc.downloadUrl, segments: cc.segments || []
      }];

      renderTracks.forEach((tr) => {
        const isOn = activeKey === tr.key;
        const idAttr = tr.key === 'fixed_table' ? ' id="btn-src-clean"' : '';
        const cls = isOn
          ? 'btn-switch-cat inline-flex items-center gap-1 px-2.5 py-1 rounded-md font-bold text-slate-950 transition cursor-pointer shadow-sm'
          : 'btn-switch-cat inline-flex items-center gap-1 px-2 py-1 rounded-md font-medium text-slate-200 hover:bg-slate-800/90 transition cursor-pointer';
        const style = isOn ? `background:${tr.color};` : '';
        const dot = isOn ? '' : `<span class="w-1.5 h-1.5 rounded-full shrink-0" style="background:${tr.color}"></span>`;
        pillList.push(
          `<button${idAttr} type="button" class="${cls}" style="${style}" data-cat="${tr.key}" title="${escapeHtml(tr.label)}：${escapeHtml(tr.analysisUse || '')}">${dot}<span>${tr.code || ''} ${escapeHtml(tr.shortLabel || tr.label)} (${tr.totalDuration}s)</span></button>`
        );
      });
      el.categoryCutPills.innerHTML = pillList.join('');
    }

    // 2. Update Download MP4 & Bundle ZIP links + summary line
    const dlTrack = activeTrack || availTracks.find((t) => t.key === 'fixed_table') || availTracks[0];
    if (el.btnDownloadCleanCut && dlTrack) {
      el.btnDownloadCleanCut.href = dlTrack.downloadUrl || cc.downloadUrl || '#';
      if (el.btnDownloadCleanLabel) {
        el.btnDownloadCleanLabel.textContent = `下載「${dlTrack.shortLabel || '固定球桌'}」MP4`;
      }
    }
    const zipUrl = cc.bundleZipUrl || (cc.cutId ? `/api/cuts/${cc.cutId}/bundle.zip` : '');
    if (el.btnDownloadBundleZip) {
      el.btnDownloadBundleZip.href = zipUrl || '#';
      el.btnDownloadBundleZip.classList.toggle('hidden', !zipUrl);
    }
    if (el.btnAuditDownloadZip) {
      el.btnAuditDownloadZip.href = zipUrl || '#';
      el.btnAuditDownloadZip.classList.toggle('hidden', !zipUrl);
    }

    if (el.cleanCutSummary) {
      el.cleanCutSummary.textContent = activeTrack
        ? `目前播放：${activeTrack.code} ${activeTrack.label}（${activeTrack.segmentCount} 段合併 · ${activeTrack.totalDuration}s · ${formatBytesShort(activeTrack.fileSizeBytes)}）`
        : `已自動分門別類切割合併 ${availTracks.length || 1} 種視角 MP4 · 固定球桌 ${cc.cleanDuration}s / 原片 ${cc.rawDuration}s`;
    }
    if (el.cleanCutUseHint) {
      el.cleanCutUseHint.textContent = activeTrack?.analysisUse
        ? `精準分析用途：${activeTrack.analysisUse}`
        : '點上方任意視角按鈕可直接切換播放該分類的連續合併 MP4，或一鍵下載全部分類包 ZIP';
    }

    // 3. Render 6-Category Multi-Angle Vault Cards in Audit Tab
    if (el.cleanCutCardDesc) {
      el.cleanCutCardDesc.textContent = `原片 ${cc.rawDuration}s 已依鏡頭視角與運鏡特性自動分門別類切割合併為 ${availTracks.length || 1} 個獨立 MP4 檔案（固定球桌保留 ${cc.cleanDuration}s，其餘發球平視／斜面／重播／運鏡／特寫各自歸檔儲存）`;
    }
    if (el.categoryVaultGrid) {
      const displayTracks = tracks.length ? tracks : [];
      el.categoryVaultGrid.innerHTML = displayTracks.map((tr) => {
        const isCurrent = activeKey === tr.key;
        const borderCls = isCurrent
          ? 'border-cyan-400 bg-cyan-950/25 shadow-[0_0_0_1px_rgba(34,211,238,0.45)]'
          : (tr.available ? 'border-slate-800 bg-slate-950/85 hover:border-slate-600' : 'border-slate-800/60 bg-slate-950/40 opacity-55');
        return `
          <div class="rounded-xl border p-3 flex flex-col justify-between gap-2 transition ${borderCls}">
            <div class="space-y-1.5">
              <div class="flex items-center justify-between gap-1.5">
                <div class="flex items-center gap-1.5 min-w-0">
                  <span class="w-2.5 h-2.5 rounded-full shrink-0" style="background:${tr.color}"></span>
                  <span class="font-bold text-white truncate">${tr.code} ${escapeHtml(tr.label)}</span>
                </div>
                <span class="font-mono text-[10px] px-1.5 py-0.5 rounded ${tr.available ? 'bg-slate-800 text-slate-200' : 'bg-slate-900 text-slate-500'} shrink-0">
                  ${tr.available ? `${tr.segmentCount}段 · ${tr.totalDuration}s` : '本片未出現'}
                </span>
              </div>
              <p class="text-[11px] text-slate-400 leading-relaxed">${escapeHtml(tr.analysisUse || '')}</p>
            </div>
            <div class="flex items-center justify-between gap-2 pt-2 border-t border-slate-800/80 text-[11px]">
              <span class="font-mono text-[10px] text-slate-500">${tr.available ? `佔比 ${tr.sharePct}% · ${formatBytesShort(tr.fileSizeBytes)}` : '0s'}</span>
              ${tr.available ? `
                <div class="flex items-center gap-1.5">
                  <button type="button" class="btn-switch-cat px-2 py-1 rounded-md font-semibold text-[10px] cursor-pointer transition ${isCurrent ? 'bg-cyan-500 text-slate-950' : 'bg-slate-800 hover:bg-slate-700 text-cyan-300'}" data-cat="${tr.key}">
                    ${isCurrent ? '播放中' : '▶ 切換播放'}
                  </button>
                  <a href="${tr.downloadUrl}" download class="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-emerald-500/20 hover:bg-emerald-500/35 text-emerald-300 border border-emerald-500/30 font-semibold text-[10px] transition">
                    ⬇ MP4
                  </a>
                </div>
              ` : '<span class="text-[10px] text-slate-600">—</span>'}
            </div>
          </div>
        `;
      }).join('');
    }

    // 4. Render Segment Time-Mapping Grid for active category (default fixed_table)
    const segTrack = activeTrack || availTracks.find((t) => t.key === 'fixed_table') || availTracks[0];
    const segs = segTrack?.segments || cc.segments || [];
    if (el.cleanCutSegmentsTitle && segTrack) {
      el.cleanCutSegmentsTitle.textContent = `「${segTrack.code || '01'} ${segTrack.label}」切割合併時間軸對照段（共 ${segs.length} 段，原始時間 ↔ 分類合併時間）：`;
    }
    if (el.cleanCutSegmentsList) {
      el.cleanCutSegmentsList.innerHTML = segs.map((s) => `
        <button type="button" class="btn-jump-time text-left p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 hover:border-emerald-500/50 transition cursor-pointer" data-time="${s.rawStart}">
          <div class="flex items-center justify-between text-[11px] font-bold" style="color:${segTrack?.color || '#34d399'}">
            <span>連續段 #${s.index}${s.rallyIds?.length ? `（回合 ${s.rallyIds.map((id) => '#' + id).join(', ')}）` : (s.label ? ` · ${escapeHtml(s.label)}` : '')}</span>
            <span class="font-mono text-slate-400">${s.duration}s</span>
          </div>
          <div class="mt-1 font-mono text-[10px] text-slate-400">
            原始 ${formatTime(s.rawStart)}–${formatTime(s.rawEnd)} ↔ 分類檔 ${formatTime(s.cleanStart)}–${formatTime(s.cleanEnd)}
          </div>
        </button>
      `).join('');
    }
  }

  function switchVideoSource(targetMode, seekRawT = null) {
    const normMode = targetMode === 'clean' ? 'fixed_table' : targetMode;
    let destTrack = null;
    if (normMode !== 'raw') {
      const tracks = state.cleanCut?.categoryTracks || [];
      destTrack = tracks.find((t) => t.key === normMode && t.available);
      if (!destTrack && normMode === 'fixed_table' && state.cleanCut?.streamUrl) {
        destTrack = {
          key: 'fixed_table', label: '固定球桌主視角', shortLabel: '固定球桌',
          streamUrl: state.cleanCut.streamUrl, totalDuration: state.cleanCut.cleanDuration,
          segments: state.cleanCut.segments || [], available: true
        };
      }
      if (!destTrack) {
        showToast('此視角分類在本片尚未產生可播放檔案', 'warn');
        return;
      }
    }

    const wasPlaying = state.isPlaying;
    const prevRawT = seekRawT != null
      ? seekRawT
      : (isCategorizedPlayback() ? mapCleanToRawTime(el.video.currentTime || 0) : (el.video.currentTime || state.currentTime || 0));

    stopPlayback();
    state.videoSourceMode = normMode;
    const targetUrl = destTrack ? destTrack.streamUrl : (state.rawStreamUrl || state.videoUrl);
    if (targetUrl && el.video.getAttribute('data-active-src') !== targetUrl) {
      el.video.setAttribute('data-active-src', targetUrl);
      el.video.src = targetUrl;
      el.video.load();
    }

    const destPlayT = destTrack
      ? (seekRawT != null ? mapRawToCleanTime(prevRawT, destTrack.segments) : (normMode === 'fixed_table' ? mapRawToCleanTime(prevRawT, destTrack.segments) : 0))
      : prevRawT;
    const mappedRawTarget = destTrack ? mapCleanToRawTime(destPlayT, destTrack.segments) : prevRawT;

    const applySeek = () => {
      try { el.video.currentTime = Math.max(0, destPlayT); } catch (_) {}
      state.currentTime = mappedRawTarget;
      renderCleanCutUI();
      renderTimelineMarkers();
      renderCurrentFrame();
      if (wasPlaying) startPlayback();
    };
    if (el.video.readyState >= 1) {
      applySeek();
    } else {
      el.video.addEventListener('loadedmetadata', applySeek, { once: true });
    }
    showToast(
      destTrack
        ? `已切換至「${destTrack.code || ''} ${destTrack.label}」（${destTrack.totalDuration}s，共 ${destTrack.segmentCount || destTrack.segments?.length || 1} 段合併）`
        : '已切回「原始完整轉播影片」',
      'info'
    );
  }

  function renderProvenanceBanner() {
    if (!el.provenanceBanner) return;
    const prov = state.dataProvenance;
    const bs = state.bounceSummary || { total: 0, short: 0, long: 0 };
    const poseOn = !!(state.poseTracking && state.poseTracking.enabled);
    const bioA = state.poseTracking?.playerBiomechanics?.A;
    const bioB = state.poseTracking?.playerBiomechanics?.B;
    const orientZh = getResolvedOrientation() === 'horizontal_wtt' ? 'WTT 橫向左右視角' : '自拍直向上下視角';

    el.provenanceBanner.classList.remove('hidden');
    el.btnProvenanceUpgradeHd.classList.add('hidden');

    if (prov === 'hd_25fps_pose_racket_measured' || prov === 'hd_25fps_ball_tracking') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-emerald-500/35 bg-emerald-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-emerald-500/20 text-emerald-300 shrink-0';
      el.provenanceBadge.textContent = poseOn ? 'v3.0 25fps 球體彈跳 ＋ RTMO-s 骨架/球拍實測' : '25fps 真實球體彈跳實測';
      const poseTxt = poseOn
        ? `｜RTMO-s 骨架覆蓋率 ${bioA?.poseCoveragePct ?? 0}% / ${bioB?.poseCoveragePct ?? 0}%`
        : '';
      const cutTxt = state.cleanCut ? `｜已自動切割 ${state.cleanCut.cleanDuration}s 純固定球桌檔` : '';
      el.provenanceText.textContent = `球桌座標：${orientZh}｜實測 ${bs.total} 次著台彈跳（${bs.short} 短 / ${bs.long} 長）${poseTxt}${cutTxt}`;
    } else if (prov === 'prescan_camera_only') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-amber-500/40 bg-amber-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-amber-500/20 text-amber-300 shrink-0';
      el.provenanceBadge.textContent = '3 秒快掃模式（僅實測鏡頭與重播）';
      el.provenanceText.textContent = '縮圖僅 ~0.5fps，系統不虛構球速、短長球、骨架或戰略建議。點擊右側「HD 下載＋切割＋骨架實測」即可取得完整實測與教練處方！';
      if (state.youtubeUrl) el.btnProvenanceUpgradeHd.classList.remove('hidden');
    } else if (prov === 'v1_demo') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-slate-700 bg-slate-900/80 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-slate-800 text-slate-300 shrink-0';
      el.provenanceBadge.textContent = '固定機位互動示範（模擬資料）';
      el.provenanceText.textContent = '此模式為原版互動教學示範資料。欲檢視真實 RTMO-s 骨架、球拍與短長球實測，請切回「WTT 多視角示範」或上傳影片。';
    } else {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-cyan-500/35 bg-cyan-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-cyan-500/20 text-cyan-300 shrink-0';
      el.provenanceBadge.textContent = 'HD 視覺分析模式';
      el.provenanceText.textContent = `球桌座標：${orientZh}｜已完成計分板 OCR 與 AI 重播過濾。`;
    }
  }

  function applyAnalysisResult(res) {
    if (!res) return;
    state.analysisMode = res.analysisMode || 'hd_broadcast_ai';
    state.dataProvenance = res.dataProvenance || (res.analysisMode === 'youtube_storyboard_ai' ? 'prescan_camera_only' : 'hd_pass1_coarse');
    if (res.tableOrientation) state.tableOrientation = res.tableOrientation;
    if (res.duration && res.duration > 0) state.duration = res.duration;
    if (res.players) state.players = res.players;
    if (res.tableRoi) state.roi = res.tableRoi;
    if (res.scoreboardRoi) state.scoreboardRoi = res.scoreboardRoi;
    if (typeof res.mainCamCoverage === 'number') state.mainCamCoverage = res.mainCamCoverage;
    if (res.streamUrl) state.rawStreamUrl = res.streamUrl;

    state.rallies = (res.rallies || []).map((r, idx) => ({ ...r, id: r.id || idx + 1 }));
    state.replays = (res.replays || []).map((rp, idx) => ({ ...rp, id: rp.id || idx + 1 }));
    state.shots = res.shots || [];
    state.scoreEvents = res.scoreEvents || [];
    state.scoreTimeline = res.scoreTimeline || [];
    state.bounceEvents = res.bounceEvents || [];
    state.impactEvents = res.impactEvents || [];
    state.bounceSummary = res.bounceSummary || {
      total: state.bounceEvents.length,
      short: state.bounceEvents.filter((b) => b.isShort).length,
      long: state.bounceEvents.filter((b) => !b.isShort).length
    };
    state.poseTracking = res.poseTracking || { enabled: false, poseTimeline: [], playerBiomechanics: {} };
    state.cleanCut = res.cleanCut || null;
    state.tacticalAnalytics = res.tacticalAnalytics || null;
    state.coachingPlaybook = res.coachingPlaybook || null;
    state.energySeries = res.energySeries || [];
    state.ballTracks = res.ballTracks || [];

    // Reset to raw source if clean cut unavailable
    if (!state.cleanCut) state.videoSourceMode = 'raw';

    renderCleanCutUI();
    renderProvenanceBanner();
    updatePerspectiveUI();
    syncStageCanvasSizes();
    renderAllAnalytics();
    renderCurrentFrame();
  }

  // ==========================================
  // 7. SOURCE LOADERS (WTT Demo / YouTube / Upload / v1 Demo)
  // ==========================================
  function switchStageVisibility(mode) {
    el.video.classList.toggle('hidden', !(mode === 'wtt-demo' || mode === 'video'));
    el.ytWrapper.classList.toggle('hidden', mode !== 'youtube');
    el.demoCanvas.classList.toggle('hidden', mode !== 'v1-demo');
    el.btnHdLiveScan.classList.toggle('hidden', mode !== 'youtube');
    const topLeftHud = $('stage-hud-top-left');
    const topRightPill = $('upload-hint-pill');
    if (topLeftHud) topLeftHud.classList.toggle('hidden', mode === 'youtube');
    if (topRightPill) topRightPill.classList.toggle('sm:flex', mode !== 'youtube');
  }

  async function loadWttBroadcastDemo(forceReanalyze = false) {
    stopPlayback();
    stopHdLiveScan(false);
    state.mode = 'wtt-demo';
    state.videoSourceMode = 'raw';
    state.rawStreamUrl = '/api/videos/demo-wtt/stream';
    state.uploadedVideoId = 'demo-wtt';
    state.youtubeId = null;
    state.currentTime = 0;
    state.perspective = 'A';
    switchStageVisibility('wtt-demo');
    setModeBadge('WTT 3.0 骨架＋球拍＋6視角切割示範', 'cyan');
    el.filenameLabel.textContent = 'WTT 新加坡大滿貫示範：王楚欽 vs 林昀儒 (720p 多機位)';

    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    el.btnAnalyze.disabled = true;
    setProgressUI(true, 10, '正在準備 720p WTT 6視角示範與 v3.0 骨架/球拍/戰略分析...');

    try {
      const resp = await fetch(`/api/demo/wtt-broadcast?force=${forceReanalyze}`, { method: 'POST' });
      const data = await resp.json();
      const streamUrl = data.streamUrl || '/api/videos/demo-wtt/stream';
      state.rawStreamUrl = streamUrl;
      el.video.setAttribute('data-active-src', streamUrl);
      el.video.src = streamUrl;
      el.video.load();

      const result = data.cached ? data.result : await pollJob(data.jobId);
      if (result) {
        applyAnalysisResult(result);
        const catCnt = result.cleanCut?.activeCategoryCount || 1;
        const cutNote = result.cleanCut ? `，已自動切割合併 ${catCnt} 種視角 MP4` : '';
        showToast(`SpinLab Pro 3.0 分析完成！識別 ${result.rallies.length} 回合、過濾 ${result.replays.length} 重播${cutNote}`, 'success');
      }
    } catch (err) {
      showToast(`載入 WTT 多視角示範失敗：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      el.btnAnalyze.disabled = false;
      setProgressUI(false);
    }
  }

  async function loadYouTubeMatch(urlOrId, force = false) {
    const vid = extractYouTubeId(urlOrId);
    if (!vid) {
      // Treat as WTT search query!
      openWttModal();
      el.wttSearchInput.value = urlOrId;
      runWttLiveSearch();
      return;
    }

    stopPlayback();
    stopHdLiveScan(false);
    closeWttModal();

    state.mode = 'youtube';
    state.youtubeId = vid;
    state.youtubeUrl = `https://www.youtube.com/watch?v=${vid}`;
    state.currentTime = 0;
    state.perspective = 'A';
    el.ytUrlInput.value = state.youtubeUrl;

    switchStageVisibility('youtube');
    setModeBadge('YouTube WTT 轉播模式', 'rose');
    el.filenameLabel.textContent = `YouTube 載入中：${vid}`;
    mountYouTubePlayer(vid);

    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    el.btnAnalyze.disabled = true;
    el.btnAnalyzeLabel.textContent = 'AI 掃描中...';
    setProgressUI(true, 8, '正在讀取 YouTube WTT 賽事與真實影格圖集進行多機位 AI 分析...');

    try {
      const resp = await fetch('/api/youtube/prescan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: state.youtubeUrl, force })
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'YouTube 預掃描失敗');
      }
      const data = await resp.json();
      const result = data.cached ? data.result : await pollJob(data.jobId);
      if (result) {
        state.videoName = result.youtube?.title || `YouTube WTT (${vid})`;
        el.filenameLabel.textContent = state.videoName;
        applyAnalysisResult(result);
        showToast(
          `YouTube 多機位 AI 預掃描完成！偵測 ${result.rallies.length} 個實戰片段、自動過濾 ${result.replays.length} 段斜角重播。可點擊「啟動 HD 畫面同步 OCR 掃描」讀取精準比數！`,
          'success'
        );
      }
    } catch (err) {
      showToast(`YouTube 預掃描錯誤：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      el.btnAnalyze.disabled = false;
      el.btnAnalyzeLabel.textContent = '重新 AI 分析';
      setProgressUI(false);
    }
  }

  async function downloadAndAnalyzeYouTubeMatch(urlOrId, force = false) {
    const vid = extractYouTubeId(urlOrId);
    if (!vid) {
      openWttModal();
      el.wttSearchInput.value = urlOrId;
      runWttLiveSearch();
      return;
    }

    stopPlayback();
    stopHdLiveScan(false);
    closeWttModal();

    state.youtubeId = vid;
    state.youtubeUrl = `https://www.youtube.com/watch?v=${vid}`;
    el.ytUrlInput.value = state.youtubeUrl;

    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    el.btnAnalyze.disabled = true;
    el.btnAnalyzeLabel.textContent = 'HD 下載分析中...';
    setProgressUI(true, 4, '正在下載 YouTube 720p MP4 並啟動 RapidOCR 計分板與 AI 重播過濾...');

    try {
      const resp = await fetch('/api/youtube/download-analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: state.youtubeUrl,
          force,
          maxDuration: 360,
          sampleFps: state.settings.fps,
          sensitivity: state.settings.sensitivity,
          tableRoi: state.roi,
          scoreboardRoi: state.scoreboardRoi,
          tableOrientation: state.settings.tableOrientation,
          enableHighFpsTracking: true,
          enablePoseTracking: state.settings.enablePose,
          autoCutFixedTable: state.settings.autoCutFixedTable
        })
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'YouTube 下載深度分析失敗');
      }
      const data = await resp.json();
      const result = data.cached ? data.result : await pollJob(data.jobId);
      if (result) {
        if (result.downloadedMp4 && result.streamUrl) {
          // Full local HD MP4 playback with pixel-accurate overlays & frame stepping!
          state.mode = 'video';
          state.videoSourceMode = 'raw';
          state.rawStreamUrl = result.streamUrl;
          state.uploadedVideoId = null;
          state.videoName = result.videoName || result.youtube?.title || `YouTube HD (${vid})`;
          switchStageVisibility('video');
          el.video.setAttribute('data-active-src', result.streamUrl);
          el.video.src = result.streamUrl;
          el.video.load();
          el.filenameLabel.textContent = `HD 本機快取：${state.videoName}`;
          setModeBadge('YouTube HD 3.0 骨架＋球拍＋純球桌切割', 'emerald');
          applyAnalysisResult(result);
          showToast(
            `YouTube HD 深度分析完成！辨識 ${result.rallies.length} 回合、過濾 ${result.replays.length} 重播${result.cleanCut ? '，已自動輸出純固定球桌連續檔！' : '！'}`,
            'success'
          );
        } else {
          // Graceful fallback to YouTube IFrame + Storyboard AI Pre-Scan
          state.mode = 'youtube';
          state.videoSourceMode = 'raw';
          state.videoName = result.youtube?.title || `YouTube WTT (${vid})`;
          switchStageVisibility('youtube');
          mountYouTubePlayer(vid);
          el.filenameLabel.textContent = state.videoName;
          setModeBadge('YouTube 多機位 AI 預掃描', 'rose');
          applyAnalysisResult(result);
          showToast('此影片串流受限，已自動切換為 YouTube 多機位 AI 預掃描（亦可使用 HD 畫面同步掃描）', 'warn');
        }
      }
    } catch (err) {
      showToast(`YouTube HD 分析失敗：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      el.btnAnalyze.disabled = false;
      el.btnAnalyzeLabel.textContent = '重新 AI 分析';
      setProgressUI(false);
    }
  }

  async function handleLocalVideoFile(file) {
    if (!file || !file.type.startsWith('video/')) {
      showToast('請上傳有效的影片格式（MP4、MOV、WebM）', 'error');
      return;
    }
    stopPlayback();
    stopHdLiveScan(false);
    if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
    state.videoUrl = URL.createObjectURL(file);
    state.rawStreamUrl = state.videoUrl;
    state.videoSourceMode = 'raw';
    state.cleanCut = null;
    state.poseTracking = { enabled: false, poseTimeline: [], playerBiomechanics: {} };
    state.uploadedFile = file;
    state.uploadedVideoId = null;
    state.youtubeId = null;
    state.mode = 'video';
    state.videoName = file.name;
    state.currentTime = 0;

    switchStageVisibility('video');
    el.video.setAttribute('data-active-src', state.videoUrl);
    el.video.src = state.videoUrl;
    el.video.load();
    renderCleanCutUI();
    el.filenameLabel.textContent = `已載入：${file.name}`;
    setModeBadge('本機影片 AI 模式', 'emerald');

    el.video.onloadedmetadata = () => {
      state.duration = Number.isFinite(el.video.duration) && el.video.duration > 0 ? el.video.duration : 10;
      el.timeDuration.textContent = formatTime(state.duration);
      state.rallies = [];
      state.replays = [];
      state.scoreEvents = [];
      state.scoreTimeline = [];
      state.energySeries = [];
      state.ballTracks = [];
      state.players = { A: '我方選手 (Player A)', B: '對手 (Player B)' };
      updatePerspectiveUI();
      syncStageCanvasSizes();
      renderAllAnalytics();
      renderCurrentFrame();
      showToast(`已載入影片（${formatTime(state.duration)}），可先校正球桌/計分板區域再點擊「執行 AI 分析」`, 'info');
    };
  }

  // Legacy v1 synthetic fixed-angle demo (kept intact!)
  function buildV1DemoData() {
    const demoRallies = [
      { id: 1, start: 1.0, end: 3.4, strokes: 3, peakSpeed: 68, avgSpeed: 54, phase: 'serve', zone: '正手長', skill: '發球直接/搶攻', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 0-0 → 1-0', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '逆旋轉發短球後正手側身搶拉直線' },
      { id: 2, start: 5.2, end: 8.8, strokes: 6, peakSpeed: 76, avgSpeed: 61, phase: 'rally', zone: '反手長', skill: '反手快撕', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 1-0 → 2-0', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '反手相持加速壓制對手反手底線' },
      { id: 3, start: 10.6, end: 12.8, strokes: 2, peakSpeed: 49, avgSpeed: 42, phase: 'receive', zone: '中路短', skill: '擺短控制', outcome: 'loss', winner: 'B', server: 'B', scoreLabel: 'G1 2-0 → 2-1', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '接發球冒高被對手直接挑打' },
      { id: 4, start: 14.5, end: 18.6, strokes: 7, peakSpeed: 84, avgSpeed: 66, phase: 'rally', zone: '正手長', skill: '正手拉弧圈', outcome: 'win', winner: 'A', server: 'B', scoreLabel: 'G1 2-1 → 3-1', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '反手轉正手大角度變線得分' },
      { id: 5, start: 20.4, end: 22.7, strokes: 3, peakSpeed: 72, avgSpeed: 58, phase: 'serve', zone: '中路長', skill: '發球直接/搶攻', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 3-1 → 4-1', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '發急長球偷襲中路追身' },
      { id: 6, start: 24.5, end: 27.1, strokes: 4, peakSpeed: 64, avgSpeed: 51, phase: 'receive', zone: '反手短', skill: '反手擰拉', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 4-1 → 5-1', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '台內反手擰拉直接搶先上手' },
      { id: 7, start: 29.0, end: 33.4, strokes: 8, peakSpeed: 88, avgSpeed: 69, phase: 'rally', zone: '正手長', skill: '中台對拉', outcome: 'loss', winner: 'B', server: 'B', scoreLabel: 'G1 5-1 → 5-2', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '退台後正手拉球稍高遭反撕' },
      { id: 8, start: 35.1, end: 37.5, strokes: 3, peakSpeed: 70, avgSpeed: 56, phase: 'serve', zone: '反手短', skill: '發球直接/搶攻', outcome: 'loss', winner: 'B', server: 'B', scoreLabel: 'G1 5-2 → 5-3', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '發短球偏長被對手反手直接擰拉' },
      { id: 9, start: 39.2, end: 42.1, strokes: 4, peakSpeed: 67, avgSpeed: 55, phase: 'receive', zone: '正手長', skill: '劈長搶攻', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 5-3 → 6-3', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '劈長正手底線後第四板快帶得分' },
      { id: 10, start: 43.8, end: 46.8, strokes: 6, peakSpeed: 79, avgSpeed: 63, phase: 'rally', zone: '中路長', skill: '防守反擊', outcome: 'win', winner: 'A', server: 'A', scoreLabel: 'G1 6-3 → 7-3', cameraAngle: '固定訓練機位', liveConfidence: 0.99, aiReasons: ['固定機位訓練模式'], note: '連續防住兩板爆衝後變線反拉制勝' }
    ];
    const energySeries = [];
    const ballTracks = [];
    for (let i = 0; i <= 240; i++) {
      const t = +(i * 0.2).toFixed(1);
      const active = demoRallies.find((r) => t >= r.start && t <= r.end);
      if (active) {
        const prog = (t - active.start) / Math.max(0.2, active.end - active.start);
        const energy = +(35 + Math.abs(Math.sin(prog * active.strokes * Math.PI)) * 55).toFixed(1);
        const speed = +(active.avgSpeed + Math.sin(prog * Math.PI) * (active.peakSpeed - active.avgSpeed)).toFixed(1);
        energySeries.push({ t, energy, speed });
        const target = zoneToNormalizedCoord(active.zone);
        const cycle = (prog * active.strokes) % 2;
        const p = cycle < 1 ? cycle : 2 - cycle;
        const bx = state.roi.x + state.roi.w * (0.5 + (target.x - 0.5) * p + Math.sin(prog * 9) * 0.08);
        const by = state.roi.y + state.roi.h * (0.92 - p * (0.92 - target.y * 0.55));
        ballTracks.push({ t, x: bx, y: by, speed, zone: active.zone });
      } else {
        energySeries.push({ t, energy: +(4 + Math.sin(t * 2) * 2).toFixed(1), speed: 0 });
      }
    }
    return { demoRallies, energySeries, ballTracks };
  }

  function loadV1DemoMode() {
    stopPlayback();
    stopHdLiveScan(false);
    state.mode = 'v1-demo';
    state.analysisMode = 'v1_demo';
    state.dataProvenance = 'v1_demo';
    state.tableOrientation = 'vertical_club';
    state.duration = 48.0;
    state.currentTime = 0;
    state.videoName = '固定機位互動示範：右手橫拍對拉實戰 (48s)';
    state.roi = { x: 0.16, y: 0.28, w: 0.68, h: 0.54 };
    state.players = { A: '我方選手 (示範)', B: '對手 (示範)' };
    state.perspective = 'A';
    state.mainCamCoverage = 1.0;

    switchStageVisibility('v1-demo');
    setModeBadge('固定機位示範 (原版 v1)', 'amber');
    el.filenameLabel.textContent = state.videoName;

    const d = buildV1DemoData();
    state.rallies = d.demoRallies;
    state.replays = [];
    state.bounceEvents = [];
    state.bounceSummary = { total: 0, short: 0, long: 0 };
    state.scoreEvents = d.demoRallies.map((r, i) => ({
      t: r.end,
      prev_points: [i, 0],
      new_points: r.scoreLabel.split('→')[1].trim().split('-').map(Number),
      winner: r.winner,
      winner_name: r.winner === 'A' ? state.players.A : state.players.B,
      event_type: 'point'
    }));
    state.scoreTimeline = [];
    state.energySeries = d.energySeries;
    state.ballTracks = d.ballTracks;

    renderProvenanceBanner();
    updatePerspectiveUI();
    syncStageCanvasSizes();
    renderAllAnalytics();
    renderCurrentFrame();
    showToast('已切換回原版固定機位示範球桌，按空白鍵播放檢視！', 'info');
  }

  // ==========================================
  // 8. ANALYSIS TRIGGER (Routes to Backend AI / YouTube / Browser CV)
  // ==========================================
  async function runAnalysis() {
    if (state.isAnalyzing) return;

    if (state.mode === 'wtt-demo') {
      await loadWttBroadcastDemo(true);
      return;
    }
    if (state.mode === 'youtube' && state.youtubeUrl) {
      await loadYouTubeMatch(state.youtubeUrl, true);
      return;
    }
    if (state.mode === 'v1-demo') {
      loadV1DemoMode();
      return;
    }

    // Local uploaded video
    if (!state.uploadedFile && !state.uploadedVideoId) {
      showToast('請先上傳影片或從上方 WTT 賽事庫點選比賽', 'warn');
      return;
    }

    if (state.settings.engine === 'browser-fast') {
      await runBrowserFastCvAnalysis();
      return;
    }

    // Backend Python HD Broadcast AI (RapidOCR + 6-Signal Replay Filter + Optical Flow)
    stopPlayback();
    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    el.btnAnalyze.disabled = true;
    el.btnAnalyzeLabel.textContent = 'Python AI 分析中...';
    setProgressUI(true, 5, '正在上傳影片至後端 Python AI 視覺引擎...');

    try {
      if (!state.uploadedVideoId) {
        const fd = new FormData();
        fd.append('file', state.uploadedFile);
        const upResp = await fetch('/api/upload', { method: 'POST', body: fd });
        if (!upResp.ok) throw new Error('影片上傳失敗');
        const upData = await upResp.json();
        state.uploadedVideoId = upData.videoId;
      }

      setProgressUI(true, 10, '啟動 SpinLab Pro 3.0 引擎（OCR+重播 → 25fps 彈跳旋轉 → RTMO-s 骨架/球拍 → 純固定球桌切割）...');
      const anResp = await fetch('/api/analyze/video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          videoId: state.uploadedVideoId,
          tableRoi: state.roi,
          scoreboardRoi: state.scoreboardRoi,
          tableOrientation: state.settings.tableOrientation,
          sensitivity: state.settings.sensitivity,
          ballColor: state.settings.ballColor,
          sampleFps: state.settings.fps,
          maxDuration: 240,
          enableOcr: true,
          enableHighFpsTracking: true,
          enablePoseTracking: state.settings.enablePose,
          autoCutFixedTable: state.settings.autoCutFixedTable
        })
      });
      if (!anResp.ok) throw new Error('啟動分析任務失敗');
      const { jobId } = await anResp.json();
      const result = await pollJob(jobId);
      if (result) {
        applyAnalysisResult(result);
        const cutMsg = result.cleanCut ? `，已輸出 ${result.cleanCut.cleanDuration}s 純固定球桌檔` : '';
        showToast(
          `SpinLab Pro 3.0 分析完成！偵測 ${result.rallies.length} 回合、過濾 ${result.replays.length} 重播${cutMsg}`,
          'success'
        );
      }
    } catch (err) {
      showToast(`後端 AI 分析失敗：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      el.btnAnalyze.disabled = false;
      el.btnAnalyzeLabel.textContent = '重新 AI 分析';
      setProgressUI(false);
    }
  }

  // Preserved v1 Browser-Only Fast Fixed-Angle CV Engine
  function seekVideoTo(timeSec) {
    return new Promise((resolve) => {
      const clamped = Math.max(0, Math.min(state.duration, timeSec));
      const onSeeked = () => {
        el.video.removeEventListener('seeked', onSeeked);
        resolve();
      };
      el.video.addEventListener('seeked', onSeeked);
      el.video.currentTime = clamped;
      setTimeout(() => {
        el.video.removeEventListener('seeked', onSeeked);
        resolve();
      }, 320);
    });
  }

  async function runBrowserFastCvAnalysis() {
    stopPlayback();
    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    el.btnAnalyze.disabled = true;
    setProgressUI(true, 4, '啟動瀏覽器快速固定機位動態追蹤...');

    const procW = 240, procH = 135;
    el.cvCanvas.width = procW;
    el.cvCanvas.height = procH;
    const cvCtx = el.cvCanvas.getContext('2d', { willReadFrequently: true });

    const fps = Math.max(5, state.settings.fps);
    const step = 1 / fps;
    const maxDur = Math.min(state.duration, 180);
    const totalSteps = Math.max(1, Math.floor(maxDur / step));

    const rx0 = Math.floor(state.roi.x * procW);
    const ry0 = Math.floor(state.roi.y * procH);
    const rx1 = Math.min(procW, Math.ceil((state.roi.x + state.roi.w) * procW));
    const ry1 = Math.min(procH, Math.ceil((state.roi.y + state.roi.h) * procH));
    const roiPixels = Math.max(1, (rx1 - rx0) * (ry1 - ry0));
    const diffThresh = Math.round(16 + ((100 - state.settings.sensitivity) / 100) * 28);

    let prevData = null, prevBall = null;
    const energySeries = [], ballTracks = [];

    for (let i = 0; i <= totalSteps; i++) {
      if (state.cancelAnalysis) break;
      const t = +(i * step).toFixed(2);
      await seekVideoTo(t);
      cvCtx.drawImage(el.video, 0, 0, procW, procH);
      const frame = cvCtx.getImageData(0, 0, procW, procH).data;
      let motionSum = 0, bwx = 0, bwy = 0, bws = 0;

      if (prevData) {
        for (let y = ry0; y < ry1; y++) {
          for (let x = rx0; x < rx1; x++) {
            const idx = (y * procW + x) * 4;
            const r = frame[idx], g = frame[idx + 1], b = frame[idx + 2];
            const diff = (Math.abs(r - prevData[idx]) + Math.abs(g - prevData[idx + 1]) + Math.abs(b - prevData[idx + 2])) / 3;
            if (diff > diffThresh) {
              motionSum += diff;
              const isWhite = r > 185 && g > 185 && b > 175 && Math.abs(r - b) < 35;
              const isOrange = r > 195 && g > 110 && g < 195 && b < 110;
              const match = state.settings.ballColor === 'white' ? isWhite : state.settings.ballColor === 'orange' ? isOrange : (isWhite || isOrange);
              if (match) { bwx += x * diff; bwy += y * diff; bws += diff; }
            }
          }
        }
      }
      prevData = new Uint8ClampedArray(frame);
      const energy = +Math.min(100, (motionSum / roiPixels) * 3.8).toFixed(1);
      let spd = 0;
      if (bws > 80) {
        const bx = (bwx / bws) / procW;
        const by = (bwy / bws) / procH;
        if (prevBall && t - prevBall.t <= step * 2.5) {
          const dx = (bx - prevBall.x) / Math.max(0.1, state.roi.w);
          const dy = (by - prevBall.y) / Math.max(0.1, state.roi.h);
          spd = +Math.min(125, (Math.hypot(dx * 1.525, dy * 2.74) / Math.max(0.04, t - prevBall.t)) * 3.6).toFixed(1);
        }
        ballTracks.push({ t, x: bx, y: by, speed: spd, zone: mapPointToZone(bx, by) });
        prevBall = { t, x: bx, y: by };
      } else {
        prevBall = null;
      }
      energySeries.push({ t, energy, speed: spd });
      if (i % 4 === 0) setProgressUI(true, (i / totalSteps) * 100, `瀏覽器快速分析 ${formatTime(t)} / ${formatTime(maxDur)}`);
    }

    // Simple signal segmentation
    const avgE = energySeries.reduce((s, d) => s + d.energy, 0) / Math.max(1, energySeries.length);
    const activeThresh = Math.max(5.5, avgE * 0.85 - (state.settings.sensitivity - 50) * 0.14);
    const segs = [];
    let cur = null, idle = null;
    for (const pt of energySeries) {
      if (pt.energy >= activeThresh) {
        if (!cur) cur = { start: pt.t, end: pt.t, points: [pt] };
        else { cur.end = pt.t; cur.points.push(pt); }
        idle = null;
      } else if (cur) {
        if (idle === null) idle = pt.t;
        if (pt.t - idle >= 1.6) {
          if (cur.end - cur.start >= 0.7) segs.push(cur);
          cur = null; idle = null;
        }
      }
    }
    if (cur && cur.end - cur.start >= 0.7) segs.push(cur);

    state.energySeries = energySeries;
    state.ballTracks = ballTracks;
    state.replays = [];
    state.rallies = segs.map((seg, idx) => {
      const tracks = ballTracks.filter((b) => b.t >= seg.start && b.t <= seg.end);
      const dur = Math.max(0.5, seg.end - seg.start);
      const strokes = Math.max(2, Math.min(25, Math.round(dur * 1.45)));
      const speeds = tracks.map((b) => b.speed).filter((s) => s > 8);
      const peakSpeed = speeds.length ? Math.round(Math.max(...speeds)) : Math.round(48 + Math.min(44, avgE * 1.2));
      const avgSpeed = speeds.length ? Math.round(speeds.reduce((a, b) => a + b, 0) / speeds.length) : Math.round(peakSpeed * 0.78);
      const phase = strokes <= 3 ? (idx % 2 === 0 ? 'serve' : 'receive') : strokes === 4 ? 'receive' : 'rally';
      return {
        id: idx + 1, start: +seg.start.toFixed(1), end: +seg.end.toFixed(1),
        strokes, peakSpeed, avgSpeed, phase, zone: ZONES[idx % ZONES.length],
        skill: phase === 'serve' ? '發球直接/搶攻' : '正手拉弧圈',
        outcome: 'unknown', winner: 'unknown', server: idx % 2 === 0 ? 'A' : 'B',
        scoreLabel: '固定機位模式', cameraAngle: '固定機位', liveConfidence: 0.90,
        aiReasons: ['瀏覽器固定機位偵測'], note: '瀏覽器快速偵測回合'
      };
    });

    state.isAnalyzing = false;
    el.btnAnalyze.disabled = false;
    setProgressUI(false);
    renderAllAnalytics();
    renderCurrentFrame();
    showToast(`瀏覽器快速分析完成，共偵測 ${state.rallies.length} 個回合！`, 'success');
  }

  // ==========================================
  // 9. YOUTUBE HD LIVE-CAPTURE OCR SCANNER
  // ==========================================
  async function startHdLiveScan() {
    if (state.liveScan.active) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      showToast('此瀏覽器不支援畫面擷取 API，請改用桌面版 Chrome/Edge 或上傳本機影片', 'warn');
      return;
    }

    try {
      showToast('請在瀏覽器彈窗選擇「目前分頁」，SpinLab 將即時擷取 YouTube HD 畫面送給 RapidOCR 讀分！', 'info');
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { displaySurface: 'browser', frameRate: 10 },
        audio: false,
        preferCurrentTab: true
      });

      const startResp = await fetch('/api/live-scan/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          duration: state.duration || 300,
          playerAHint: state.players.A,
          playerBHint: state.players.B,
          tableRoi: state.roi,
          scoreboardRoi: state.scoreboardRoi
        })
      });
      const { sessionId } = await startResp.json();

      el.captureVideo.srcObject = stream;
      await el.captureVideo.play();

      state.liveScan = { active: true, sessionId, stream, timerId: null, framesSent: 0, busy: false };
      el.liveScanBanner.classList.remove('hidden');
      el.btnHdLiveScan.classList.add('hidden');

      stream.getVideoTracks()[0].addEventListener('ended', () => {
        if (state.liveScan.active) finishHdLiveScan();
      });

      // Start playing YouTube video automatically
      if (state.ytPlayer && typeof state.ytPlayer.playVideo === 'function') {
        state.ytPlayer.playVideo();
      }

      const off = el.cvCanvas;
      off.width = 960;
      off.height = 540;
      const ctx = off.getContext('2d');

      state.liveScan.timerId = setInterval(async () => {
        if (!state.liveScan.active || state.liveScan.busy) return;
        const vidW = el.captureVideo.videoWidth;
        const vidH = el.captureVideo.videoHeight;
        if (!vidW || !vidH) return;

        // Crop precisely to #stage-container inside the captured tab viewport
        const rect = el.stage.getBoundingClientRect();
        const scaleX = vidW / Math.max(1, window.innerWidth);
        const scaleY = vidH / Math.max(1, window.innerHeight);
        const sx = Math.max(0, rect.left * scaleX);
        const sy = Math.max(0, rect.top * scaleY);
        const sw = Math.min(vidW - sx, rect.width * scaleX);
        const sh = Math.min(vidH - sy, rect.height * scaleY);
        if (sw < 100 || sh < 60) return;

        ctx.drawImage(el.captureVideo, sx, sy, sw, sh, 0, 0, 960, 540);
        const imgB64 = off.toDataURL('image/jpeg', 0.82);
        const ytTime = state.ytPlayer && state.ytPlayer.getCurrentTime ? state.ytPlayer.getCurrentTime() : state.currentTime;

        state.liveScan.busy = true;
        try {
          const r = await fetch(`/api/live-scan/${state.liveScan.sessionId}/frame`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: imgB64, videoTime: ytTime })
          });
          if (r.ok) {
            const res = await r.json();
            state.liveScan.framesSent = res.framesScanned || state.liveScan.framesSent + 1;
            const scoreStr = (res.pointsA !== null && res.pointsB !== null)
              ? `計分板 ${res.gamesA ?? '-'}-${res.gamesB ?? '-'} (${res.pointsA}-${res.pointsB})`
              : (res.hudPresent ? '計分板偵測中' : '計分板隱藏');
            el.liveScanTelemetry.textContent = `已掃描 ${state.liveScan.framesSent} 格 @ ${formatTime(ytTime)} · ${scoreStr} · ${res.cameraAngle} ${res.isReplayFrame ? '[重播]' : ''}`;
            if (res.pointsA !== null && res.pointsB !== null) {
              el.sbPtsA.textContent = res.pointsA;
              el.sbPtsB.textContent = res.pointsB;
              if (res.gamesA !== null) el.sbGamesA.textContent = res.gamesA;
              if (res.gamesB !== null) el.sbGamesB.textContent = res.gamesB;
            }
          }
        } catch (_) {
          // ignore transient frame error
        } finally {
          state.liveScan.busy = false;
        }
      }, 650);
    } catch (err) {
      showToast(`無法啟動 HD 畫面擷取：${err.message}`, 'warn');
    }
  }

  async function finishHdLiveScan() {
    if (!state.liveScan.active) return;
    const sid = state.liveScan.sessionId;
    stopHdLiveScan(false);
    setProgressUI(true, 65, '正在執行桌球計分板狀態機與 6 訊號 AI 重播過濾...');
    try {
      const resp = await fetch(`/api/live-scan/${sid}/finish`, { method: 'POST' });
      if (!resp.ok) throw new Error('彙整掃描結果失敗');
      const { result } = await resp.json();
      applyAnalysisResult(result);
      showToast(`HD 即時 OCR 掃描完成！辨識 ${result.scoreEvents.length} 次得分、${result.rallies.length} 個實戰回合，過濾 ${result.replays.length} 段重播！`, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setProgressUI(false);
    }
  }

  function stopHdLiveScan(notify = true) {
    if (state.liveScan.timerId) clearInterval(state.liveScan.timerId);
    if (state.liveScan.stream) state.liveScan.stream.getTracks().forEach((t) => t.stop());
    state.liveScan = { active: false, sessionId: null, stream: null, timerId: null, framesSent: 0, busy: false };
    el.liveScanBanner.classList.add('hidden');
    if (state.mode === 'youtube') el.btnHdLiveScan.classList.remove('hidden');
    if (notify) showToast('已中止 HD 畫面同步掃描', 'info');
  }

  // ==========================================
  // 10. STAGE RENDERING & SYNCED SCOREBOARD HUD
  // ==========================================
  function syncStageCanvasSizes() {
    const rect = el.stage.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (el.demoCanvas.width !== w || el.demoCanvas.height !== h) {
      el.demoCanvas.width = w;
      el.demoCanvas.height = h;
    }
    if (el.overlayCanvas.width !== w || el.overlayCanvas.height !== h) {
      el.overlayCanvas.width = w;
      el.overlayCanvas.height = h;
    }
  }

  function renderV1DemoCourt(ctx, w, h, t) {
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    bgGrad.addColorStop(0, '#0c1526');
    bgGrad.addColorStop(1, '#111d32');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    const rx = state.roi.x * w, ry = state.roi.y * h, rw = state.roi.w * w, rh = state.roi.h * h;
    const topInset = rw * 0.12;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(rx + topInset, ry);
    ctx.lineTo(rx + rw - topInset, ry);
    ctx.lineTo(rx + rw, ry + rh);
    ctx.lineTo(rx, ry + rh);
    ctx.closePath();
    const tableGrad = ctx.createLinearGradient(0, ry, 0, ry + rh);
    tableGrad.addColorStop(0, '#134e8a');
    tableGrad.addColorStop(1, '#1d4ed8');
    ctx.fillStyle = tableGrad;
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = '#f8fafc';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(rx + rw * 0.5, ry);
    ctx.lineTo(rx + rw * 0.5, ry + rh);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = 'rgba(248,250,252,0.65)';
    ctx.stroke();

    const netY = ry + rh * 0.48;
    ctx.beginPath();
    ctx.moveTo(rx + topInset * 0.45 - 8, netY);
    ctx.lineTo(rx + rw - topInset * 0.45 + 8, netY);
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(226,232,240,0.9)';
    ctx.stroke();
    ctx.restore();
  }

  function updateSyncedScoreboardAndVerdict(t) {
    // 1. Update live WTT scoreboard from scoreTimeline (if OCR timeline exists)
    if (state.scoreTimeline.length) {
      let best = state.scoreTimeline[0];
      let bestDt = Math.abs(best.t - t);
      for (const s of state.scoreTimeline) {
        const dt = Math.abs(s.t - t);
        if (dt < bestDt) { best = s; bestDt = dt; }
      }
      if (best && best.points_a !== null && best.points_b !== null) {
        el.sbGamesA.textContent = best.games_a ?? 0;
        el.sbGamesB.textContent = best.games_b ?? 0;
        el.sbPtsA.textContent = best.points_a;
        el.sbPtsB.textContent = best.points_b;
        el.sbServeA.style.opacity = best.server === 'A' ? '1' : '0';
        el.sbServeB.style.opacity = best.server === 'B' ? '1' : '0';
      }
    } else {
      el.sbGamesA.textContent = '-';
      el.sbGamesB.textContent = '-';
      el.sbPtsA.textContent = '--';
      el.sbPtsB.textContent = '--';
      el.sbServeA.style.opacity = '0';
      el.sbServeB.style.opacity = '0';
    }

    // 2. Live AI Camera & Replay Verdict Pill
    const activeReplay = state.replays.find((rp) => t >= rp.start && t <= rp.end);
    const activeRally = state.rallies.find((r) => t >= r.start && t <= r.end);
    if (activeReplay) {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-rose-500/20 text-rose-300 border border-rose-500/45';
      el.liveVerdictText.textContent = `AI 判定：慢動作重播 (${Math.round(activeReplay.replay_probability * 100)}%) · 已排除統計`;
    } else if (activeRally) {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/35';
      el.liveVerdictText.textContent = `${activeRally.cameraAngle || '主轉播機位'} · 實戰回合 #${activeRally.id}`;
    } else {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/80 text-slate-300 border border-slate-700';
      el.liveVerdictText.textContent = '回合間隙 / 球員特寫';
    }
  }

  const COCO_BONES = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16]
  ];

  function drawPoseAndRacketOverlay(ctx, t, w, h) {
    const tl = state.poseTracking?.poseTimeline;
    if (!tl || !tl.length) return;
    if (!state.settings.showSkeleton && !state.settings.showRacket) return;

    // Binary search nearest bracketing keyframes around raw timestamp t
    let lo = 0, hi = tl.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tl[mid].t < t) lo = mid + 1;
      else hi = mid;
    }
    const f1 = tl[lo];
    const f0 = lo > 0 ? tl[lo - 1] : f1;
    const minDist = Math.min(Math.abs(t - f0.t), Math.abs(t - f1.t));
    if (minDist > 0.35) return;

    const span = f1.t - f0.t;
    const alpha = (span > 0.005 && span <= 0.42 && t >= f0.t && t <= f1.t) ? (t - f0.t) / span : (Math.abs(t - f0.t) <= Math.abs(t - f1.t) ? 0 : 1);

    const palette = {
      A: { bone: '#22d3ee', joint: '#e0f2fe', arm: '#34d399', labelBg: 'rgba(8,47,73,0.86)', name: shortPlayerName(state.players.A) },
      B: { bone: '#fb923c', joint: '#ffedd5', arm: '#f43f5e', labelBg: 'rgba(67,20,7,0.86)', name: shortPlayerName(state.players.B) }
    };

    const phaseColors = {
      backswing: 'rgba(56,189,248,0.85)',
      forward: 'rgba(251,191,36,0.92)',
      contact: 'rgba(244,63,94,0.98)',
      follow_through: 'rgba(192,132,252,0.85)',
      ready: 'rgba(148,163,184,0.55)'
    };

    ['A', 'B'].forEach((side) => {
      const p0 = f0.players?.[side];
      const p1 = f1.players?.[side];
      const pRef = alpha < 0.5 ? (p0 || p1) : (p1 || p0);
      if (!pRef || !pRef.kpts) return;
      const col = palette[side];

      // Smoothly interpolate 17 COCO keypoints
      const kpts = pRef.kpts.map((kp, idx) => {
        const k0 = p0?.kpts?.[idx];
        const k1 = p1?.kpts?.[idx];
        if (k0 && k1 && k0[2] >= 0.2 && k1[2] >= 0.2) {
          return [
            (k0[0] + (k1[0] - k0[0]) * alpha) * w,
            (k0[1] + (k1[1] - k0[1]) * alpha) * h,
            Math.min(k0[2], k1[2])
          ];
        }
        return [kp[0] * w, kp[1] * h, kp[2]];
      });

      // 1. Dual-Player Skeleton Layer
      if (state.settings.showSkeleton) {
        ctx.save();
        // Center-of-Mass vertical plumb line from mid-hip
        if (pRef.hipCenter) {
          const hx = pRef.hipCenter[0] * w, hy = pRef.hipCenter[1] * h;
          ctx.strokeStyle = side === 'A' ? 'rgba(34,211,238,0.35)' : 'rgba(251,146,60,0.35)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(hx, hy - 14);
          ctx.lineTo(hx, hy + 68);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Draw bones (highlight dominant playing arm!)
        const isLeftDom = pRef.domHand === 'left';
        COCO_BONES.forEach(([a, b]) => {
          const ka = kpts[a], kb = kpts[b];
          if (!ka || !kb || ka[2] < 0.24 || kb[2] < 0.24) return;
          const isPlayArm = isLeftDom
            ? ((a === 5 && b === 7) || (a === 7 && b === 9))
            : ((a === 6 && b === 8) || (a === 8 && b === 10));
          ctx.beginPath();
          ctx.moveTo(ka[0], ka[1]);
          ctx.lineTo(kb[0], kb[1]);
          ctx.strokeStyle = isPlayArm ? col.arm : col.bone;
          ctx.lineWidth = isPlayArm ? 3.2 : 2.1;
          ctx.lineCap = 'round';
          ctx.stroke();
        });

        // Draw joints
        kpts.forEach((kp, idx) => {
          if (kp[2] < 0.24) return;
          if (idx >= 1 && idx <= 4) return; // keep head clean (draw nose only)
          const isPlayWrist = (isLeftDom && idx === 9) || (!isLeftDom && idx === 10);
          ctx.beginPath();
          ctx.arc(kp[0], kp[1], isPlayWrist ? 4.8 : (idx === 0 ? 4.2 : 3.0), 0, Math.PI * 2);
          ctx.fillStyle = isPlayWrist ? '#fbbf24' : col.joint;
          ctx.fill();
          ctx.strokeStyle = col.bone;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        });

        // Live Knee / Elbow Biomechanics Mini Pill above head
        if (state.settings.showLabels && pRef.bbox) {
          const bx = pRef.bbox[0] * w;
          const by = Math.max(18, pRef.bbox[1] * h - 6);
          const handZh = pRef.domHand === 'left' ? '左手' : '右手';
          const kneeStr = pRef.kneeDeg != null ? `膝${Math.round(pRef.kneeDeg)}°` : '';
          const elbowStr = pRef.elbowDeg != null ? `肘${Math.round(pRef.elbowDeg)}°` : '';
          const pillTxt = `${col.name} (${handZh}) ${kneeStr} ${elbowStr}`.trim();
          ctx.font = '600 10px Inter, Noto Sans TC, sans-serif';
          const tw = ctx.measureText(pillTxt).width + 10;
          const px = Math.min(w - tw - 4, Math.max(4, bx));
          ctx.fillStyle = col.labelBg;
          ctx.strokeStyle = col.bone;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(px, by - 14, tw, 17, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#f8fafc';
          ctx.fillText(pillTxt, px + 5, by - 2);
        }
        ctx.restore();
      }

      // 2. Hand Box + Racket Blade + Multi-Phase Gradient Swing Arc Layer
      if (state.settings.showRacket) {
        ctx.save();

        // Draw RTMDet-Nano-Hand bounding box if detected
        if (pRef.handBox) {
          const [hx1, hy1, hx2, hy2] = pRef.handBox;
          ctx.strokeStyle = 'rgba(52,211,153,0.85)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 2]);
          ctx.strokeRect(hx1 * w, hy1 * h, (hx2 - hx1) * w, (hy2 - hy1) * h);
          ctx.setLineDash([]);
        }

        // Draw 0.70s Swing Arc Trail from recent racket positions
        const trail = [];
        for (let k = Math.max(0, lo - 14); k <= lo; k++) {
          const fk = tl[k];
          if (!fk || fk.t > t || t - fk.t > 0.72) continue;
          const rk = fk.players?.[side]?.racket;
          if (rk) trail.push({ x: rk.x * w, y: rk.y * h, t: fk.t, phase: rk.phase });
        }
        if (trail.length > 1) {
          for (let i = 1; i < trail.length; i++) {
            const aPt = trail[i - 1], bPt = trail[i];
            if (bPt.t - aPt.t > 0.28) continue;
            const frac = i / trail.length;
            ctx.beginPath();
            ctx.moveTo(aPt.x, aPt.y);
            ctx.lineTo(bPt.x, bPt.y);
            ctx.strokeStyle = phaseColors[bPt.phase] || 'rgba(251,191,36,0.8)';
            ctx.globalAlpha = 0.25 + frac * 0.75;
            ctx.lineWidth = 1.8 + frac * 3.0;
            ctx.lineCap = 'round';
            ctx.stroke();
          }
          ctx.globalAlpha = 1.0;
        }

        // Draw current interpolated Racket Blade Oval + Tilt Indicator
        const r0 = p0?.racket, r1 = p1?.racket;
        const rkCur = pRef.racket;
        if (rkCur) {
          const rx = (r0 && r1 ? (r0.x + (r1.x - r0.x) * alpha) : rkCur.x) * w;
          const ry = (r0 && r1 ? (r0.y + (r1.y - r0.y) * alpha) : rkCur.y) * h;
          const radAng = ((rkCur.angleDeg || 0) * Math.PI) / 180;

          ctx.translate(rx, ry);
          ctx.rotate(radAng);
          ctx.beginPath();
          ctx.ellipse(0, 0, 10, 7, 0, 0, Math.PI * 2);
          ctx.fillStyle = rkCur.blade ? 'rgba(244,63,94,0.78)' : 'rgba(251,191,36,0.45)';
          ctx.fill();
          ctx.strokeStyle = rkCur.blade ? '#ffffff' : '#fbbf24';
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.setTransform(1, 0, 0, 1, 0, 0);

          if (state.settings.showLabels && (rkCur.speedMs >= 0.8 || rkCur.blade)) {
            const sideTag = rkCur.side ? `${rkCur.side}·` : '';
            const rkTxt = `拍 ${sideTag}${rkCur.speedMs ? rkCur.speedMs.toFixed(1) + 'm/s' : ''}`;
            ctx.font = '700 9.5px Inter, Noto Sans TC, sans-serif';
            ctx.fillStyle = '#fde68a';
            ctx.fillText(rkTxt, rx + 11, ry - 6);
          }
        }
        ctx.restore();
      }
    });
  }

  function renderOverlayCanvas(t) {
    const ctx = el.overlayCanvas.getContext('2d');
    const w = el.overlayCanvas.width;
    const h = el.overlayCanvas.height;
    ctx.clearRect(0, 0, w, h);

    // For YouTube mode, only draw calibration boxes if calibrating (don't block YouTube controls)
    const showFullOverlay = state.mode !== 'youtube' || state.editTarget !== null;
    const orient = getResolvedOrientation();

    if (showFullOverlay) {
      // 1. Table ROI & Orientation-Accurate Short/Long Grid
      const rx = state.roi.x * w, ry = state.roi.y * h, rw = state.roi.w * w, rh = state.roi.h * h;
      if (state.settings.showGrid || state.editTarget === 'table') {
        ctx.save();
        ctx.strokeStyle = state.editTarget === 'table' ? '#fbbf24' : 'rgba(34,211,238,0.48)';
        ctx.lineWidth = state.editTarget === 'table' ? 2.5 : 1.3;
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.setLineDash([]);

        if (orient === 'horizontal_wtt') {
          ctx.strokeStyle = 'rgba(248,250,252,0.55)';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(rx + rw * 0.5, ry - 4);
          ctx.lineTo(rx + rw * 0.5, ry + rh + 4);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(251,191,36,0.38)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          [0.25, 0.75].forEach((f) => {
            ctx.beginPath();
            ctx.moveTo(rx + rw * f, ry);
            ctx.lineTo(rx + rw * f, ry + rh);
            ctx.stroke();
          });
          ctx.setLineDash([]);

          ctx.strokeStyle = 'rgba(34,211,238,0.22)';
          for (let r = 1; r <= 2; r++) {
            ctx.beginPath();
            ctx.moveTo(rx, ry + (rh * r) / 3);
            ctx.lineTo(rx + rw, ry + (rh * r) / 3);
            ctx.stroke();
          }

          ctx.fillStyle = 'rgba(226,232,240,0.72)';
          ctx.font = '600 9px Inter, sans-serif';
          ctx.textAlign = 'center';
          const lblY = Math.max(12, ry - 5);
          ctx.fillText('長球', rx + rw * 0.125, lblY);
          ctx.fillStyle = 'rgba(34,211,238,0.85)';
          ctx.fillText('短球', rx + rw * 0.375, lblY);
          ctx.fillText('短球', rx + rw * 0.625, lblY);
          ctx.fillStyle = 'rgba(226,232,240,0.72)';
          ctx.fillText('長球', rx + rw * 0.875, lblY);
        } else {
          ctx.strokeStyle = 'rgba(248,250,252,0.55)';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(rx - 4, ry + rh * 0.5);
          ctx.lineTo(rx + rw + 4, ry + rh * 0.5);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(251,191,36,0.38)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          [0.25, 0.75].forEach((f) => {
            ctx.beginPath();
            ctx.moveTo(rx, ry + rh * f);
            ctx.lineTo(rx + rw, ry + rh * f);
            ctx.stroke();
          });
          ctx.setLineDash([]);

          ctx.strokeStyle = 'rgba(34,211,238,0.22)';
          for (let c = 1; c <= 2; c++) {
            ctx.beginPath();
            ctx.moveTo(rx + (rw * c) / 3, ry);
            ctx.lineTo(rx + (rw * c) / 3, ry + rh);
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      // 1B. Multi-Player RTMO-s Skeleton + Hand + Racket Blade + Swing Arc Layer
      drawPoseAndRacketOverlay(ctx, t, w, h);

      // 2. Scoreboard OCR ROI Box
      if ((state.settings.showScoreboardBox && state.mode !== 'v1-demo') || state.editTarget === 'scoreboard') {
        const sx = state.scoreboardRoi.x * w;
        const sy = state.scoreboardRoi.y * h;
        const sw = state.scoreboardRoi.w * w;
        const sh = state.scoreboardRoi.h * h;
        ctx.save();
        ctx.strokeStyle = state.editTarget === 'scoreboard' ? '#f43f5e' : 'rgba(244,63,94,0.65)';
        ctx.lineWidth = state.editTarget === 'scoreboard' ? 2.5 : 1.5;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(sx, sy, sw, sh);
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(244,63,94,0.85)';
        ctx.font = '600 10px Inter, sans-serif';
        ctx.fillText('OCR 計分板鎖定框', sx + 4, Math.max(12, sy - 4));
        ctx.restore();
      }

      // 3. Ball Trajectory, Real 25fps Table Bounce Rings (with Spin Tag), and Impact Starbursts
      const recent = state.ballTracks.filter((b) => b.t <= t && b.t >= t - 1.0);
      if (state.settings.showTrajectory && recent.length > 1) {
        ctx.save();
        for (let i = 1; i < recent.length; i++) {
          const p0 = recent[i - 1], p1 = recent[i];
          if (p1.t - p0.t > 0.25) continue;
          const alpha = Math.max(0.1, 1 - (t - p1.t) / 1.0);
          ctx.beginPath();
          ctx.moveTo(p0.x * w, p0.y * h);
          ctx.lineTo(p1.x * w, p1.y * h);
          ctx.strokeStyle = `rgba(34,211,238,${alpha * 0.9})`;
          ctx.lineWidth = 1.8 + alpha * 2.0;
          ctx.stroke();
        }
        ctx.restore();
      }

      const recentBounces = (state.bounceEvents || []).filter((b) => b.t <= t && b.t >= t - 1.5);
      if (state.settings.showTrajectory && recentBounces.length) {
        ctx.save();
        recentBounces.forEach((b) => {
          const age = Math.max(0, t - b.t);
          const alpha = Math.max(0.15, 1 - age / 1.5);
          const bx = b.x * w, by = b.y * h;
          const ringColor = b.isShort ? `rgba(34,211,238,${alpha})` : `rgba(251,191,36,${alpha})`;
          ctx.beginPath();
          ctx.arc(bx, by, 7 + age * 8, 0, Math.PI * 2);
          ctx.strokeStyle = ringColor;
          ctx.lineWidth = 2.2;
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(bx, by, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = ringColor;
          ctx.fill();
          if (state.settings.showLabels && age < 0.95) {
            const spinShort = b.spinType === 'heavy_topspin' ? '·強上旋' : b.spinType === 'backspin_push' ? '·下旋' : '';
            const bTag = `${b.isShort ? '短' : '長'}·${b.zone}${spinShort}`;
            ctx.font = '700 10px Inter, Noto Sans TC, sans-serif';
            ctx.fillStyle = b.isShort ? '#67e8f9' : '#fde68a';
            ctx.fillText(bTag, bx + 9, by + 4);
          }
        });
        ctx.restore();
      }

      // Impact Starbursts (Racket-Ball Contact Timing!)
      const recentImpacts = (state.impactEvents || []).filter((imp) => imp.t <= t && imp.t >= t - 0.75);
      if ((state.settings.showTrajectory || state.settings.showRacket) && recentImpacts.length) {
        ctx.save();
        recentImpacts.forEach((imp) => {
          const age = Math.max(0, t - imp.t);
          const alpha = Math.max(0.15, 1 - age / 0.75);
          const ix = imp.x * w, iy = imp.y * h;
          const col = imp.timing === 'rising' ? `rgba(52,211,153,${alpha})` : imp.timing === 'falling' ? `rgba(244,63,94,${alpha})` : `rgba(56,189,248,${alpha})`;
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.0;
          const rIn = 4, rOut = 10 + age * 8;
          for (let s = 0; s < 6; s++) {
            const ang = (s * Math.PI) / 3;
            ctx.beginPath();
            ctx.moveTo(ix + Math.cos(ang) * rIn, iy + Math.sin(ang) * rIn);
            ctx.lineTo(ix + Math.cos(ang) * rOut, iy + Math.sin(ang) * rOut);
            ctx.stroke();
          }
          if (state.settings.showLabels && age < 0.55 && imp.timingLabel) {
            ctx.font = '700 9.5px Inter, Noto Sans TC, sans-serif';
            ctx.fillStyle = imp.timing === 'rising' ? '#6ee7b7' : imp.timing === 'falling' ? '#fda4af' : '#7dd3fc';
            ctx.fillText(`✦ ${imp.timingLabel}`, ix + 10, iy - 6);
          }
        });
        ctx.restore();
      }

      const curPt = recent[recent.length - 1];
      if (curPt && Math.abs(t - curPt.t) < 0.28) {
        const cx = curPt.x * w, cy = curPt.y * h;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, 5.2, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.shadowColor = '#22d3ee';
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.restore();

        if (state.settings.showLabels) {
          const tag = `${curPt.zone} · ${Math.round(curPt.speed || 0)} km/h`;
          ctx.save();
          ctx.font = '600 11px Inter, sans-serif';
          const tw = ctx.measureText(tag).width + 12;
          const lx = Math.min(w - tw - 6, Math.max(6, cx + 10));
          const ly = Math.max(24, cy - 12);
          ctx.fillStyle = 'rgba(15,23,42,0.88)';
          ctx.strokeStyle = 'rgba(34,211,238,0.6)';
          ctx.beginPath();
          ctx.roundRect(lx, ly - 14, tw, 20, 5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#e0f2fe';
          ctx.fillText(tag, lx + 6, ly);
          ctx.restore();
        }
      }
    }

    // 4. Replay On-Stage Warning Banner (clear visual cue when scrubbing into a replay!)
    const activeReplay = state.replays.find((rp) => t >= rp.start && t <= rp.end);
    if (activeReplay && state.mode !== 'youtube' && state.videoSourceMode !== 'clean' && state.videoSourceMode !== 'fixed_table') {
      ctx.save();
      ctx.fillStyle = 'rgba(190, 18, 60, 0.88)';
      ctx.beginPath();
      ctx.roundRect(w - 220, h - 38, 208, 26, 6);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 11px Inter, Noto Sans TC, sans-serif';
      ctx.fillText(`AI 重播偵測 (${Math.round(activeReplay.replay_probability * 100)}%) · 不計入統計`, w - 210, h - 21);
      ctx.restore();
    }

    // 5. Update Telemetry HUD
    const activeRally = state.rallies.find((r) => t >= r.start && t <= r.end);
    const recentPt = state.ballTracks.findLast ? state.ballTracks.findLast((b) => b.t <= t && t - b.t < 0.35) : null;
    if (activeRally) {
      const prog = (t - activeRally.start) / Math.max(0.2, activeRally.end - activeRally.start);
      if (activeRally.strokes != null) {
        const curStroke = Math.min(activeRally.strokes, Math.max(1, Math.ceil(prog * activeRally.strokes)));
        el.hudStrokes.textContent = `${curStroke} / ${activeRally.strokes} 板`;
      } else {
        el.hudStrokes.textContent = '需 HD 實測';
      }
      const dispSpd = recentPt ? Math.round(recentPt.speed || 0) : (activeRally.peakSpeed != null ? activeRally.peakSpeed : null);
      el.hudSpeed.textContent = dispSpd != null ? `${dispSpd} km/h` : '--';
      const pm = PHASE_META[getEffectivePhase(activeRally)] || PHASE_META.rally;
      el.hudPhasePill.textContent = `回合 #${activeRally.id} · ${pm.label}`;
      el.hudPhasePill.style.color = pm.color;
    } else if (activeReplay) {
      el.hudSpeed.textContent = '慢動作';
      el.hudStrokes.textContent = '重播過濾';
      el.hudPhasePill.textContent = `AI 重播 #${activeReplay.id}`;
      el.hudPhasePill.style.color = '#fb7185';
    } else {
      el.hudSpeed.textContent = '0 km/h';
      el.hudStrokes.textContent = '0 板';
      el.hudPhasePill.textContent = '回合間隙';
      el.hudPhasePill.style.color = '#94a3b8';
    }

    updateSyncedScoreboardAndVerdict(t);
  }

  function renderCurrentFrame() {
    let playT = state.currentTime;
    let rawT = state.currentTime;
    const isCat = isCategorizedPlayback();

    if (state.mode === 'wtt-demo' || state.mode === 'video') {
      playT = el.video.currentTime || 0;
      rawT = isCat ? mapCleanToRawTime(playT) : playT;
    } else if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.getCurrentTime === 'function') {
      playT = state.ytPlayer.getCurrentTime() || state.currentTime;
      rawT = playT;
    }

    state.currentTime = rawT;
    const activeDur = getActiveDuration();
    el.timeCurrent.textContent = isCat ? `${formatTime(playT)} (原 ${formatTime(rawT)})` : formatTime(playT);
    el.timeDuration.textContent = formatTime(activeDur);
    const pct = activeDur > 0 ? Math.min(100, Math.max(0, (playT / activeDur) * 100)) : 0;
    el.timelinePlayhead.style.left = `${pct}%`;
    el.replayPlayhead.style.left = `${pct}%`;

    if (state.mode === 'v1-demo') {
      const ctx = el.demoCanvas.getContext('2d');
      renderV1DemoCourt(ctx, el.demoCanvas.width, el.demoCanvas.height, rawT);
    }
    renderOverlayCanvas(rawT);
  }

  // ==========================================
  // 11. PLAYBACK ENGINE (With Auto-Skip AI Replays & Categorized-Cut Sync!)
  // ==========================================
  function updatePlayButtonUI() {
    el.iconPlayPause.setAttribute('data-lucide', state.isPlaying ? 'pause' : 'play');
    lucide.createIcons();
  }

  function startPlaybackLoop() {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.lastFrameTs = performance.now();

    const loop = (now) => {
      if (!state.isPlaying) return;
      const dt = (now - state.lastFrameTs) / 1000;
      state.lastFrameTs = now;
      const isCat = isCategorizedPlayback();

      if (state.mode === 'v1-demo') {
        state.currentTime += dt * state.playbackRate;
        if (state.currentTime >= state.duration) state.currentTime = 0;
      } else if (state.mode === 'wtt-demo' || state.mode === 'video') {
        if (el.video.ended) { stopPlayback(); return; }
        state.currentTime = isCat ? mapCleanToRawTime(el.video.currentTime) : el.video.currentTime;
      } else if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.getCurrentTime === 'function') {
        state.currentTime = state.ytPlayer.getCurrentTime() || 0;
      }

      // Auto-skip AI-detected replays only when playing raw video!
      if (!isCat && state.skipReplaysOnPlay && state.replays.length) {
        const hitReplay = state.replays.find((rp) => state.currentTime >= rp.start + 0.15 && state.currentTime < rp.end - 0.15);
        if (hitReplay) {
          jumpToTime(hitReplay.end + 0.1);
          showToast(`已自動跳過 AI 偵測重播 #${hitReplay.id} (${formatTime(hitReplay.start)}–${formatTime(hitReplay.end)})`, 'info');
        }
      }

      renderCurrentFrame();
      state.rafId = requestAnimationFrame(loop);
    };
    state.rafId = requestAnimationFrame(loop);
  }

  function startPlayback() {
    if (state.isAnalyzing) return;
    state.isPlaying = true;
    updatePlayButtonUI();
    if (state.mode === 'wtt-demo' || state.mode === 'video') {
      el.video.playbackRate = state.playbackRate;
      el.video.play().catch(() => {});
    } else if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.playVideo === 'function') {
      state.ytPlayer.setPlaybackRate(state.playbackRate);
      state.ytPlayer.playVideo();
    }
    startPlaybackLoop();
  }

  function stopPlayback() {
    state.isPlaying = false;
    if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = null; }
    if ((state.mode === 'wtt-demo' || state.mode === 'video') && !el.video.paused) el.video.pause();
    if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.pauseVideo === 'function') {
      try { state.ytPlayer.pauseVideo(); } catch (_) {}
    }
    updatePlayButtonUI();
  }

  function jumpToTime(rawSec, isAlreadyPlaySpace = false) {
    const activeTrack = getActiveCategoryTrack();
    const isCat = isCategorizedPlayback();
    // If jumping to a raw timestamp that does NOT exist in the active auxiliary category track,
    // gracefully switch to fixed_table (if inside a rally) or raw so playback seeks accurately!
    if (isCat && !isAlreadyPlaySpace && !hasRawTimeInActiveTrack(rawSec)) {
      const ft = (state.cleanCut?.categoryTracks || []).find((t) => t.key === 'fixed_table' && t.available);
      const inFt = ft && (ft.segments || []).some((s) => rawSec >= s.rawStart - 0.2 && rawSec <= s.rawEnd + 0.2);
      switchVideoSource(inFt ? 'fixed_table' : 'raw', rawSec);
      return;
    }

    let playSec = rawSec;
    let mappedRaw = rawSec;

    if (isCat && activeTrack) {
      if (isAlreadyPlaySpace) {
        playSec = Math.max(0, Math.min(activeTrack.totalDuration || 9999, rawSec));
        mappedRaw = mapCleanToRawTime(playSec);
      } else {
        mappedRaw = Math.max(0, Math.min(state.duration || 9999, rawSec));
        playSec = mapRawToCleanTime(mappedRaw);
      }
    } else {
      mappedRaw = Math.max(0, Math.min(state.duration || 9999, rawSec));
      playSec = mappedRaw;
    }

    state.currentTime = mappedRaw;
    if ((state.mode === 'wtt-demo' || state.mode === 'video') && el.video.src) {
      el.video.currentTime = playSec;
    } else if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.seekTo === 'function') {
      state.ytPlayer.seekTo(playSec, true);
    }
    renderCurrentFrame();
  }

  // ==========================================
  // 12. ANALYTICS COMPUTATION & RENDERING
  // ==========================================
  function computeMetrics() {
    const rallies = state.rallies;
    const total = rallies.length;
    const measuredStrokeRallies = rallies.filter((r) => r.strokes != null);
    const avgStrokes = measuredStrokeRallies.length
      ? measuredStrokeRallies.reduce((s, r) => s + r.strokes, 0) / measuredStrokeRallies.length
      : null;

    const measuredPeakSpeeds = rallies.filter((r) => r.peakSpeed != null).map((r) => r.peakSpeed);
    const measuredAvgSpeeds = rallies.filter((r) => r.avgSpeed != null).map((r) => r.avgSpeed);
    const peakSpeed = measuredPeakSpeeds.length ? Math.max(...measuredPeakSpeeds) : null;
    const avgSpeed = measuredAvgSpeeds.length
      ? Math.round(measuredAvgSpeeds.reduce((s, v) => s + v, 0) / measuredAvgSpeeds.length)
      : null;

    const wins = rallies.filter((r) => getEffectiveOutcome(r) === 'win').length;
    const losses = rallies.filter((r) => getEffectiveOutcome(r) === 'loss').length;
    const decided = wins + losses;
    const winRate = decided ? Math.round((wins / decided) * 100) : 0;

    const measuredTotal = measuredStrokeRallies.length;
    const calcPhase = (phaseKey) => {
      const list = rallies.filter((r) => getEffectivePhase(r) === phaseKey);
      const pDecided = list.filter((r) => ['win', 'loss'].includes(getEffectiveOutcome(r)));
      const pWins = list.filter((r) => getEffectiveOutcome(r) === 'win').length;
      return {
        count: list.length,
        useRate: measuredTotal ? Math.round((list.length / measuredTotal) * 100) : 0,
        winRate: pDecided.length ? Math.round((pWins / pDecided.length) * 100) : 0,
        decided: pDecided.length
      };
    };

    return {
      total, measuredTotal, avgStrokes, peakSpeed, avgSpeed, wins, losses, decided, winRate,
      replaysCount: state.replays.length,
      phases: { serve: calcPhase('serve'), receive: calcPhase('receive'), rally: calcPhase('rally') }
    };
  }

  function renderAllAnalytics() {
    const m = computeMetrics();

    // KPI Cards
    el.kpiRallies.textContent = m.total;
    el.kpiReplaysFiltered.textContent = `過濾 ${m.replaysCount} 重播`;
    el.kpiPeakSpeed.textContent = m.peakSpeed != null ? m.peakSpeed : '--';
    el.kpiAvgSpeed.textContent = m.avgSpeed != null ? m.avgSpeed : '--';
    el.kpiWinRate.textContent = m.decided ? `${m.winRate}%` : '--';
    el.kpiWinLoss.textContent = `${m.wins}勝 ${m.losses}負`;
    el.kpiMainCam.textContent = `${Math.round((state.mainCamCoverage || 0) * 100)}%`;
    el.kpiAvgStrokes.textContent = m.avgStrokes != null ? m.avgStrokes.toFixed(1) : '--';
    el.badgeRallyCount.textContent = m.total;
    el.badgeReplayCount.textContent = m.replaysCount;

    // Timelines
    renderTimelineMarkers();

    // 3-Phase Cards
    const setGrade = (node, win, target, decided) => {
      if (!decided) { node.textContent = state.dataProvenance === 'prescan_camera_only' ? '需 HD 實測' : '待標記'; return; }
      node.textContent = win >= target ? '優秀達標' : win >= target - 12 ? '接近標準' : '重點加強';
    };
    el.p1Win.textContent = m.phases.serve.decided ? `${m.phases.serve.winRate}%` : '--';
    el.p1Use.textContent = m.measuredTotal ? `${m.phases.serve.useRate}%` : '--';
    setGrade(el.p1Grade, m.phases.serve.winRate, 65, m.phases.serve.decided);

    el.p2Win.textContent = m.phases.receive.decided ? `${m.phases.receive.winRate}%` : '--';
    el.p2Use.textContent = m.measuredTotal ? `${m.phases.receive.useRate}%` : '--';
    setGrade(el.p2Grade, m.phases.receive.winRate, 50, m.phases.receive.decided);

    el.p3Win.textContent = m.phases.rally.decided ? `${m.phases.rally.winRate}%` : '--';
    el.p3Use.textContent = m.measuredTotal ? `${m.phases.rally.useRate}%` : '--';
    setGrade(el.p3Grade, m.phases.rally.winRate, 50, m.phases.rally.decided);

    renderCoachingRoom();
    renderBiomechanicsTab();
    renderThreePhaseChart(m);
    renderDiagnosis(m);
    renderMomentumAndAudit();
    renderHeatmap();
    renderEnergyChart();
    renderStrokesChart();
    renderRallyTable();
    generateReportText(m);
  }

  function renderCoachingRoom() {
    if (!el.coachQualityText) return;
    const cb = state.coachingPlaybook;
    if (!cb || !cb.ready || !cb.playerProfile) {
      el.coachQualityBanner.className = 'rounded-xl px-3.5 py-2.5 border border-amber-500/40 bg-amber-500/10 text-xs text-amber-200 flex items-center gap-2';
      el.coachQualityText.textContent = cb?.dataQualityNote || '目前模式為輕量預掃描或尚未實測球體與骨架，請執行「HD 下載＋切割＋骨架實測」或上傳影片以解鎖完整 AI 戰略建議與打法處方。';
      el.coachArchetypeSubtitle.textContent = '待 25fps 球體與骨架實測';
      el.coachHandednessBadge.textContent = '--';
      el.coachRadarLegend.innerHTML = '';
      el.coachBottlenecksList.innerHTML = '<div class="p-4 rounded-xl bg-slate-950/70 border border-slate-800 text-xs text-slate-400">尚未執行 25fps 球體與 RTMO-s 骨架實測，系統拒絕虛構戰略與打法建議。</div>';
      el.coachStrategyGrid.innerHTML = '';
      el.coachDrillsList.innerHTML = '';
      if (state.charts.coachRadar) { state.charts.coachRadar.destroy(); state.charts.coachRadar = null; }
      return;
    }

    el.coachQualityBanner.className = 'rounded-xl px-3.5 py-2.5 border border-emerald-500/35 bg-emerald-500/10 text-xs text-emerald-200 flex items-center gap-2';
    el.coachQualityText.textContent = cb.dataQualityNote;

    const prof = cb.playerProfile;
    el.coachArchetypeSubtitle.textContent = prof.archetype || '--';
    el.coachHandednessBadge.textContent = `${shortPlayerName(state.players.A)}：${prof.handednessA || '--'} ｜ ${shortPlayerName(state.players.B)}：${prof.handednessB || '--'}`;

    // 1. 6-Dimension Radar Chart
    const radarItems = prof.radar || [];
    const radarCanvas = $('chart-coach-radar');
    if (radarCanvas && radarItems.length) {
      const ctx = radarCanvas.getContext('2d');
      if (state.charts.coachRadar) state.charts.coachRadar.destroy();
      state.charts.coachRadar = new Chart(ctx, {
        type: 'radar',
        data: {
          labels: radarItems.map((x) => x.label),
          datasets: [{
            label: `${shortPlayerName(state.players.A)} 戰力評分`,
            data: radarItems.map((x) => x.score != null ? x.score : 0),
            backgroundColor: 'rgba(34,211,238,0.22)',
            borderColor: '#22d3ee',
            borderWidth: 2,
            pointBackgroundColor: '#34d399',
            pointBorderColor: '#0f172a',
            pointRadius: 3.5
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            r: {
              min: 0,
              max: 100,
              ticks: { stepSize: 25, display: false },
              grid: { color: 'rgba(71,85,105,0.45)' },
              angleLines: { color: 'rgba(71,85,105,0.45)' },
              pointLabels: { color: '#cbd5e1', font: { size: 11, weight: '600' } }
            }
          },
          plugins: { legend: { display: false } }
        }
      });

      el.coachRadarLegend.innerHTML = radarItems.map((x) => {
        const sc = x.score != null ? x.score : '--';
        const tone = x.score == null ? 'text-slate-500' : x.score >= 78 ? 'text-emerald-300' : x.score >= 58 ? 'text-cyan-300' : 'text-amber-300';
        return `<div class="px-2 py-1 rounded bg-slate-950/90 border border-slate-800 flex items-center justify-between"><span class="text-slate-400 font-sans">${escapeHtml(x.label)}</span><span class="font-bold ${tone}">${sc}</span></div>`;
      }).join('');
    }

    // 2. Root-Cause Bottlenecks (with clickable replay buttons!)
    const sevStyle = {
      high: { border: 'border-rose-500/40 bg-rose-500/10', badge: 'bg-rose-500/20 text-rose-300', label: '優先突破' },
      medium: { border: 'border-amber-500/35 bg-amber-500/10', badge: 'bg-amber-500/20 text-amber-300', label: '重點優化' },
      info: { border: 'border-emerald-500/35 bg-emerald-500/10', badge: 'bg-emerald-500/20 text-emerald-300', label: '整體良好' }
    };
    el.coachBottlenecksList.innerHTML = (cb.bottlenecks || []).map((b) => {
      const st = sevStyle[b.severity] || sevStyle.info;
      const rallyBtns = (b.rallyIds || []).map((rid) => {
        const rObj = state.rallies.find((x) => x.id === rid);
        if (!rObj) return '';
        return `<button type="button" class="btn-jump-time inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-900 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/35 text-[10px] font-mono cursor-pointer transition" data-time="${rObj.start}">▶ 回放 R#${rid} (${formatTime(rObj.start)})</button>`;
      }).join('');
      return `
        <div class="p-3 rounded-xl border ${st.border} space-y-1.5">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div class="flex items-center gap-1.5">
              <span class="px-1.5 py-0.5 rounded text-[10px] font-bold ${st.badge}">${st.label}</span>
              <span class="text-[10px] text-slate-400">${escapeHtml(b.category)}</span>
            </div>
            <div class="flex items-center gap-1 flex-wrap">${rallyBtns}</div>
          </div>
          <div class="text-xs font-bold text-white">${escapeHtml(b.title)}</div>
          <div class="text-[11px] font-mono text-cyan-200/90">${escapeHtml(b.evidence)}</div>
          <p class="text-[11px] text-slate-300 leading-relaxed">${escapeHtml(b.explanation)}</p>
        </div>
      `;
    }).join('');

    // 3. Match Strategy Playbook (4 Cards)
    const ms = cb.matchStrategy || {};
    const stratCards = [
      { key: 'servePlan', icon: 'target', color: 'text-cyan-300 border-cyan-500/30', pills: ms.servePlan?.targetZones },
      { key: 'receivePlan', icon: 'shield', color: 'text-amber-300 border-amber-500/30', pills: ms.receivePlan?.priorityOrder },
      { key: 'rallyPatterns', icon: 'git-branch', color: 'text-emerald-300 border-emerald-500/30', pills: ms.rallyPatterns?.keyCombos },
      { key: 'clutchPlan', icon: 'flame', color: 'text-rose-300 border-rose-500/30', pills: [] }
    ];
    el.coachStrategyGrid.innerHTML = stratCards.map((sc) => {
      const item = ms[sc.key];
      if (!item) return '';
      const pillsHtml = (sc.pills || []).length
        ? `<div class="flex flex-wrap gap-1 pt-2">${sc.pills.map((p) => `<span class="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-[10px] text-slate-200">${escapeHtml(p)}</span>`).join('')}</div>`
        : '';
      return `
        <div class="studio-subcard rounded-xl p-3.5 border ${sc.color} flex flex-col justify-between gap-2">
          <div class="space-y-1.5">
            <h4 class="text-xs font-bold ${sc.color.split(' ')[0]} flex items-center gap-1.5">
              <i data-lucide="${sc.icon}" class="w-3.5 h-3.5"></i>
              <span>${escapeHtml(item.title)}</span>
            </h4>
            <p class="text-[11px] text-slate-300 leading-relaxed">${escapeHtml(item.recommendation)}</p>
          </div>
          ${pillsHtml}
        </div>
      `;
    }).join('');

    // 4. Biomechanics & Multi-Ball Training Drills
    el.coachDrillsList.innerHTML = (cb.playstyleAndDrills || []).map((d, idx) => `
      <div class="studio-subcard rounded-xl p-3.5 border border-slate-800 space-y-1.5">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <span class="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 text-[10px] font-bold">課表 #${idx + 1} · ${escapeHtml(d.focus)}</span>
          <span class="text-[10px] font-mono text-amber-300">${escapeHtml(d.volume)}</span>
        </div>
        <div class="text-xs font-bold text-white">${escapeHtml(d.title)}</div>
        <div class="text-[11px] font-mono text-emerald-300">${escapeHtml(d.metricRef)}</div>
        <p class="text-[11px] text-slate-300 leading-relaxed">動作要領：${escapeHtml(d.cue)}</p>
      </div>
    `).join('');

    lucide.createIcons();
  }

  function renderBiomechanicsTab() {
    if (!el.biomechPlayersGrid) return;
    const pose = state.poseTracking || {};
    const tac = state.tacticalAnalytics || {};
    const bioA = pose.playerBiomechanics?.A;
    const bioB = pose.playerBiomechanics?.B;

    if (!pose.enabled || (!bioA && !bioB)) {
      el.biomechStatusBar.innerHTML = `<span class="text-amber-300">尚未啟用或未偵測到 RTMO-s 雙人骨架（${escapeHtml(pose.reason || '請執行 HD 下載＋切割＋骨架實測或上傳影片')}）</span>`;
      el.biomechPlayersGrid.innerHTML = '<div class="col-span-full p-6 rounded-xl bg-slate-950/70 border border-slate-800 text-xs text-slate-400 text-center">請上傳比賽影片或執行「HD 下載＋切割＋骨架實測」以啟動 RTMO-s 17 關節點骨架、RTMDet-Nano-Hand 手部與球拍追蹤。</div>';
    } else {
      el.biomechStatusBar.innerHTML = `
        <span class="font-semibold text-cyan-200">${escapeHtml(pose.engine || 'RTMO-s + Hand + Racket')} · 採樣 ${pose.sampleFps || '--'} fps（共 ${pose.analyzedFrames || 0} 實戰影格）</span>
        <span class="text-[11px] text-slate-300">畫布已同步繪製雙人 17 點骨架、手部偵測框、球拍傾角與揮拍軌跡弧線</span>
      `;

      const renderPlayerCard = (side, name, bio, accent) => {
        if (!bio) return '';
        const depth = bio.stanceDepth || {};
        const nearP = depth.nearPct ?? 0, midP = depth.midPct ?? 0, farP = depth.farPct ?? 0;
        const fhP = bio.forehandPct, bhP = bio.backhandPct;
        const kneeTone = bio.avgKneeFlexionDeg == null ? 'text-slate-400' : (bio.avgKneeFlexionDeg <= 150 ? 'text-emerald-300' : 'text-amber-300');
        return `
          <div class="studio-subcard rounded-xl p-4 border ${accent.border} space-y-3">
            <div class="flex items-center justify-between flex-wrap gap-2">
              <div>
                <h3 class="text-sm font-bold ${accent.title}">${escapeHtml(name)}</h3>
                <p class="text-[11px] text-slate-400">骨架覆蓋 ${bio.poseCoveragePct ?? 0}% · 手部偵測 ${bio.handDetectionPct ?? 0}% · 球拍膠皮辨識 ${bio.racketBladeDetectPct ?? 0}%</p>
              </div>
              <span class="px-2.5 py-1 rounded-md text-[11px] font-bold ${accent.pill}">${escapeHtml(bio.dominantHandLabel || '自動判定')}</span>
            </div>

            <div class="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs font-mono">
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">動能鏈發力分數</div>
                <div class="text-base font-bold text-emerald-300">${bio.kineticChainScore != null ? bio.kineticChainScore + ' / 100' : '--'}</div>
              </div>
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">峰值 / 平均拍速</div>
                <div class="text-base font-bold text-amber-300">${bio.peakRacketSpeedMs != null ? bio.peakRacketSpeedMs + ' m/s' : '--'}</div>
              </div>
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">膝屈曲角 (理想≤148°)</div>
                <div class="text-base font-bold ${kneeTone}">${bio.avgKneeFlexionDeg != null ? bio.avgKneeFlexionDeg + '°' : '--'}</div>
              </div>
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">肘角 / 波動標準差</div>
                <div class="text-sm font-bold text-slate-100">${bio.avgElbowAngleDeg != null ? `${bio.avgElbowAngleDeg}° (±${bio.elbowAngleStdDeg ?? '--'})` : '--'}</div>
              </div>
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">步法跑動總距離</div>
                <div class="text-sm font-bold text-cyan-300">${bio.footworkDistanceM != null ? bio.footworkDistanceM + ' m' : '--'}</div>
              </div>
              <div class="p-2 rounded-lg bg-slate-950/90 border border-slate-800">
                <div class="text-[10px] text-slate-400 font-sans">擊球平均回位時間</div>
                <div class="text-sm font-bold text-slate-100">${bio.avgRecoverySec != null ? bio.avgRecoverySec + ' s' : '--'}</div>
              </div>
            </div>

            <!-- Kinetic Chain Cascade: Shoulder -> Elbow -> Wrist -> Racket -->
            <div class="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 text-[11px]">
              <div class="text-slate-400 mb-1">Frontiers 2025 動能鏈速度傳導 (P85 m/s)</div>
              <div class="flex items-center justify-between font-mono text-slate-200">
                <span>肩 <b class="text-slate-300">${bio.shoulderSpeedP85Ms ?? '--'}</b></span>
                <span class="text-slate-600">→</span>
                <span>肘 <b class="text-cyan-300">${bio.elbowSpeedP85Ms ?? '--'}</b></span>
                <span class="text-slate-600">→</span>
                <span>腕 <b class="text-emerald-300">${bio.wristSpeedP85Ms ?? '--'}</b></span>
                <span class="text-slate-600">→</span>
                <span>拍頭 <b class="text-amber-300">${bio.peakRacketSpeedMs ?? '--'}</b></span>
              </div>
            </div>

            <!-- Forehand / Backhand & Table Depth Bars -->
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[11px]">
              <div class="space-y-1">
                <div class="flex justify-between text-slate-400">
                  <span>實測正手 vs 反手揮拍</span>
                  <span class="font-mono text-slate-200">${fhP != null ? `正 ${fhP}% / 反 ${bhP}%` : '樣本不足'}</span>
                </div>
                <div class="h-2 rounded-full bg-slate-800 overflow-hidden flex">
                  <div class="bg-cyan-400 h-full" style="width:${fhP ?? 50}%"></div>
                  <div class="bg-rose-400 h-full" style="width:${bhP ?? 50}%"></div>
                </div>
              </div>
              <div class="space-y-1">
                <div class="flex justify-between text-slate-400">
                  <span>站位深度 (均距台 ${depth.avgDistM ?? '--'}m)</span>
                  <span class="font-mono text-slate-200">近${nearP}% · 中${midP}% · 遠${farP}%</span>
                </div>
                <div class="h-2 rounded-full bg-slate-800 overflow-hidden flex">
                  <div class="bg-emerald-400 h-full" style="width:${nearP}%"></div>
                  <div class="bg-amber-400 h-full" style="width:${midP}%"></div>
                  <div class="bg-violet-400 h-full" style="width:${farP}%"></div>
                </div>
              </div>
            </div>
          </div>
        `;
      };

      el.biomechPlayersGrid.innerHTML =
        renderPlayerCard('A', state.players.A, bioA, { border: 'border-cyan-500/35', title: 'text-cyan-300', pill: 'bg-cyan-500/20 text-cyan-200' }) +
        renderPlayerCard('B', state.players.B, bioB, { border: 'border-orange-500/35', title: 'text-orange-300', pill: 'bg-orange-500/20 text-orange-200' });
    }

    // Bottom 3-Column Physics & Tactical Matrix (Spin + Contact Timing + Line Transitions)
    const spin = tac.spinSummary || {};
    const tim = tac.contactTiming || {};
    const lm = tac.lineMatrix || {};
    const tmp = tac.tempo || {};

    el.biomechPhysicsGrid.innerHTML = `
      <div class="studio-subcard rounded-xl p-3.5 space-y-2.5">
        <h4 class="text-xs font-bold text-cyan-300 flex items-center gap-1.5">
          <i data-lucide="orbit" class="w-3.5 h-3.5"></i>
          <span>物理旋轉估算 (CVPRW 2025 彈跳速比)</span>
        </h4>
        <div class="grid grid-cols-3 gap-1.5 text-center font-mono text-xs">
          <div class="p-2 rounded bg-slate-950 border border-slate-800">
            <div class="text-[10px] text-rose-300 font-sans">強上旋前衝</div>
            <div class="font-bold text-white">${spin.heavyTopspinCount ?? 0}</div>
          </div>
          <div class="p-2 rounded bg-slate-950 border border-slate-800">
            <div class="text-[10px] text-amber-300 font-sans">上旋/快帶</div>
            <div class="font-bold text-white">${spin.topspinDriveCount ?? 0}</div>
          </div>
          <div class="p-2 rounded bg-slate-950 border border-slate-800">
            <div class="text-[10px] text-cyan-300 font-sans">下旋控球</div>
            <div class="font-bold text-white">${spin.backspinPushCount ?? 0}</div>
          </div>
        </div>
        <div class="text-[11px] text-slate-400 flex items-center justify-between pt-1 border-t border-slate-800">
          <span>實測總彈跳樣本：${spin.measuredCount ?? 0} 次</span>
          <span class="font-mono text-emerald-300">均過網弧高 ${spin.avgNetClearanceCm != null ? spin.avgNetClearanceCm + ' cm' : '--'}</span>
        </div>
      </div>

      <div class="studio-subcard rounded-xl p-3.5 space-y-2.5">
        <h4 class="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
          <i data-lucide="timer" class="w-3.5 h-3.5"></i>
          <span>拍球接觸時機與節奏（上升/高點/下降期）</span>
        </h4>
        <div class="space-y-1.5 text-[11px]">
          <div class="flex justify-between">
            <span class="text-emerald-300">上升期 (搶點快攻)</span>
            <span class="font-mono text-white">${tim.risingPct != null ? `${tim.risingPct}% (${tim.risingCount}次)` : '--'}</span>
          </div>
          <div class="h-1.5 bg-slate-800 rounded-full overflow-hidden"><div class="h-full bg-emerald-400" style="width:${tim.risingPct || 0}%"></div></div>
          <div class="flex justify-between">
            <span class="text-cyan-300">高點期 (標準發力)</span>
            <span class="font-mono text-white">${tim.peakPct != null ? `${tim.peakPct}% (${tim.peakCount}次)` : '--'}</span>
          </div>
          <div class="h-1.5 bg-slate-800 rounded-full overflow-hidden"><div class="h-full bg-cyan-400" style="width:${tim.peakPct || 0}%"></div></div>
          <div class="flex justify-between">
            <span class="text-rose-300">下降期 (加轉/偏晚)</span>
            <span class="font-mono text-white">${tim.fallingPct != null ? `${tim.fallingPct}% (${tim.fallingCount}次)` : '--'}</span>
          </div>
          <div class="h-1.5 bg-slate-800 rounded-full overflow-hidden"><div class="h-full bg-rose-400" style="width:${tim.fallingPct || 0}%"></div></div>
        </div>
        <div class="text-[11px] text-slate-400 flex items-center justify-between pt-1 border-t border-slate-800">
          <span>回合節奏：${tmp.avgShotsPerSec != null ? tmp.avgShotsPerSec + ' 板/秒' : '--'}</span>
          <span class="text-amber-300">搶先上手：${tmp.firstAttackRatePct != null ? tmp.firstAttackRatePct + '%' : '--'}</span>
        </div>
      </div>

      <div class="studio-subcard rounded-xl p-3.5 space-y-2.5">
        <h4 class="text-xs font-bold text-amber-300 flex items-center gap-1.5">
          <i data-lucide="shuffle" class="w-3.5 h-3.5"></i>
          <span>線路轉移矩陣（斜線 vs 直線變線）</span>
        </h4>
        <div class="flex items-center justify-between text-xs font-mono">
          <span class="text-cyan-300">斜線對角 ${lm.diagonalPct != null ? lm.diagonalPct + '%' : '--'}</span>
          <span class="text-amber-300">直線變線 ${lm.straightPct != null ? lm.straightPct + '%' : '--'}</span>
        </div>
        <div class="h-2 bg-slate-800 rounded-full overflow-hidden flex">
          <div class="bg-cyan-400 h-full" style="width:${lm.diagonalPct || 50}%"></div>
          <div class="bg-amber-400 h-full" style="width:${lm.straightPct || 50}%"></div>
        </div>
        <div class="space-y-1 pt-1 text-[11px] max-h-24 overflow-y-auto">
          ${(lm.topTransitions || []).length
            ? lm.topTransitions.slice(0, 4).map((tr) => `<div class="flex justify-between text-slate-300"><span>${escapeHtml(tr.pattern)}</span><span class="font-mono text-cyan-300">${tr.count} 次</span></div>`).join('')
            : '<div class="text-slate-500">尚無足夠連續落點轉移樣本</div>'}
        </div>
      </div>
    `;
    lucide.createIcons();
  }

  const CAT_TIMELINE_META = {
    fixed_table: { color: '#10b981', bg: 'rgba(16,185,129,0.38)', short: '桌' },
    serve_eye_level: { color: '#38bdf8', bg: 'rgba(56,189,248,0.48)', short: '發' },
    oblique_side: { color: '#f59e0b', bg: 'rgba(245,158,11,0.48)', short: '斜' },
    replay_slowmo: { color: '#ef4444', bg: 'rgba(239,68,68,0.52)', short: 'RP' },
    camera_pan: { color: '#a855f7', bg: 'rgba(168,85,247,0.52)', short: '運' },
    closeup_reaction: { color: '#94a3b8', bg: 'rgba(148,163,184,0.34)', short: '特' }
  };

  function renderTimelineMarkers() {
    el.timelineMarkers.innerHTML = '';
    el.replayMarkers.innerHTML = '';
    const activeTrack = getActiveCategoryTrack();
    const isCat = isCategorizedPlayback();
    const isFixedClean = isCat && activeTrack?.key === 'fixed_table';
    const activeDur = getActiveDuration();
    if (!activeDur) return;

    // Track 1: Live Rallies (or active auxiliary category merged segments!)
    if (isCat && activeTrack && !isFixedClean) {
      (activeTrack.segments || []).forEach((seg) => {
        const left = (seg.cleanStart / activeDur) * 100;
        const width = Math.max(2.0, (Math.max(0.2, seg.duration) / activeDur) * 100);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.left = `${left}%`;
        btn.style.width = `${width}%`;
        btn.style.backgroundColor = `${activeTrack.color}38`;
        btn.style.borderColor = activeTrack.color;
        btn.className = 'absolute top-1 bottom-1 rounded border text-[9px] font-mono text-white hover:brightness-125 transition overflow-hidden cursor-pointer';
        btn.title = `${activeTrack.label} 段 #${seg.index}｜原始 ${formatTime(seg.rawStart)}–${formatTime(seg.rawEnd)} (${seg.duration}s)`;
        btn.innerHTML = `<span>#${seg.index}</span>`;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          jumpToTime(seg.cleanStart, true);
          el.timelineInfo.textContent = `${activeTrack.code} ${activeTrack.label} · 合併段 #${seg.index}｜原始 ${formatTime(seg.rawStart)}–${formatTime(seg.rawEnd)}`;
        });
        el.timelineMarkers.appendChild(btn);
      });
    } else {
      state.rallies.forEach((r) => {
        const sT = isFixedClean ? (r.cleanStart != null ? r.cleanStart : mapRawToCleanTime(r.start)) : r.start;
        const eT = isFixedClean ? (r.cleanEnd != null ? r.cleanEnd : mapRawToCleanTime(r.end)) : r.end;
        const left = (sT / activeDur) * 100;
        const width = Math.max(1.2, (Math.max(0.2, eT - sT) / activeDur) * 100);
        const pm = PHASE_META[getEffectivePhase(r)] || PHASE_META.rally;
        const out = getEffectiveOutcome(r);
        const strokeTxt = r.strokes != null ? `${r.strokes}板` : '未測板數';
        const zoneTxt = r.zone || '未測落點';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.left = `${left}%`;
        btn.style.width = `${width}%`;
        btn.style.backgroundColor = pm.bg;
        btn.style.borderColor = pm.color;
        btn.className = 'absolute top-1 bottom-1 rounded border text-[9px] font-mono text-white/95 hover:brightness-125 transition overflow-hidden cursor-pointer';
        btn.title = `回合 #${r.id} (${formatTime(r.start)}) · ${r.scoreLabel || ''} · ${pm.label} · ${strokeTxt}`;
        btn.innerHTML = `<span>${r.id}</span>${out === 'win' ? '<span class="absolute bottom-0 inset-x-0 h-0.5 bg-emerald-400"></span>' : out === 'loss' ? '<span class="absolute bottom-0 inset-x-0 h-0.5 bg-rose-500"></span>' : ''}`;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          jumpToTime(r.start);
          el.timelineInfo.textContent = `實戰回合 #${r.id}｜${r.scoreLabel ? r.scoreLabel + ' · ' : ''}${pm.label} · ${strokeTxt} · ${zoneTxt}`;
        });
        el.timelineMarkers.appendChild(btn);
      });
    }

    // Track 2: 6-Category Multi-Angle Broadcast Map (or active category summary banner)
    if (isCat && activeTrack) {
      el.replayMarkers.innerHTML = `<div class="w-full h-full flex items-center justify-center text-[9px] font-medium" style="color:${activeTrack.color};background:${activeTrack.color}18">正在播放分類合併檔：${activeTrack.code} ${escapeHtml(activeTrack.label)}（${activeTrack.segmentCount} 段 · 共 ${activeTrack.totalDuration}s）</div>`;
      return;
    }

    const shots = state.shots || [];
    if (shots.length > 0) {
      shots.forEach((sh) => {
        const cat = sh.cutCategory || (sh.isReplay ? 'replay_slowmo' : sh.angle === 'main_broadcast' ? 'fixed_table' : sh.angle === 'serve_eye_level' ? 'serve_eye_level' : sh.angle === 'camera_pan' ? 'camera_pan' : (sh.angle === 'oblique_side' || sh.angle === 'diagonal_replay_angle') ? 'oblique_side' : sh.angle === 'transition_wipe' ? null : 'closeup_reaction');
        if (!cat || !CAT_TIMELINE_META[cat]) return;
        const meta = CAT_TIMELINE_META[cat];
        const left = (sh.start / activeDur) * 100;
        const width = Math.max(0.8, ((sh.end - sh.start) / activeDur) * 100);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.left = `${left}%`;
        btn.style.width = `${width}%`;
        if (cat === 'replay_slowmo') {
          btn.className = 'replay-stripe-block absolute top-0.5 bottom-0.5 rounded-sm text-[8px] font-mono text-rose-100 hover:brightness-125 transition overflow-hidden cursor-pointer';
        } else {
          btn.style.backgroundColor = meta.bg;
          btn.style.borderLeft = `1px solid ${meta.color}`;
          btn.className = 'absolute top-0.5 bottom-0.5 rounded-sm text-[8px] font-mono text-white/90 hover:brightness-125 transition overflow-hidden cursor-pointer';
        }
        const label = sh.cutCategoryLabel || sh.angle_zh || cat;
        btn.title = `${label} (${formatTime(sh.start)}–${formatTime(sh.end)}, ${sh.duration}s)`;
        btn.textContent = width >= 3.2 ? meta.short : '';
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          jumpToTime(sh.start);
          el.timelineInfo.textContent = `視角分類：${label} (${formatTime(sh.start)}–${formatTime(sh.end)})`;
        });
        el.replayMarkers.appendChild(btn);
      });
    } else {
      state.replays.forEach((rp) => {
        const left = (rp.start / activeDur) * 100;
        const width = Math.max(1.4, ((rp.end - rp.start) / activeDur) * 100);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.left = `${left}%`;
        btn.style.width = `${width}%`;
        btn.className = 'replay-stripe-block absolute top-0.5 bottom-0.5 rounded-sm text-[8px] font-mono text-rose-100 hover:brightness-125 transition overflow-hidden cursor-pointer';
        btn.title = `AI 排除重播 #${rp.id} (${formatTime(rp.start)}–${formatTime(rp.end)}) · 機率 ${Math.round(rp.replay_probability * 100)}% · ${(rp.reasons || []).join('、')}`;
        btn.textContent = `R${rp.id}`;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          jumpToTime(rp.start);
          el.timelineInfo.textContent = `AI 重播檢視 #${rp.id} (${Math.round(rp.replay_probability * 100)}%)｜${(rp.reasons || []).join(' · ')}`;
        });
        el.replayMarkers.appendChild(btn);
      });
    }
  }

  function renderThreePhaseChart(m) {
    const ctx = $('chart-three-phase').getContext('2d');
    if (state.charts.threePhase) state.charts.threePhase.destroy();
    state.charts.threePhase = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['發球搶攻段 (1,3板)', '接發球搶攻段 (2,4板)', '相持段 (5板+)'],
        datasets: [
          {
            label: '得分率 (%)',
            data: [m.phases.serve.winRate, m.phases.receive.winRate, m.phases.rally.winRate],
            backgroundColor: ['rgba(34,211,238,0.82)', 'rgba(251,191,36,0.82)', 'rgba(52,211,153,0.82)'],
            borderRadius: 6
          },
          {
            label: '使用率 (%)',
            data: [m.phases.serve.useRate, m.phases.receive.useRate, m.phases.rally.useRate],
            backgroundColor: 'rgba(148,163,184,0.32)',
            borderColor: 'rgba(148,163,184,0.65)',
            borderWidth: 1,
            borderRadius: 6
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, max: 100, grid: { color: 'rgba(51,65,85,0.35)' }, ticks: { color: '#94a3b8' } },
          x: { grid: { display: false }, ticks: { color: '#cbd5e1', font: { size: 11 } } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } }
      }
    });
  }

  function renderDiagnosis(m) {
    const items = [];
    const activePlayer = state.perspective === 'A' ? state.players.A : state.players.B;
    if (m.total === 0) {
      el.aiDiagnosisList.innerHTML = '<p class="text-slate-400">尚未有分析回合，請貼上 YouTube 網址、點選 WTT 賽事庫或上傳影片執行 AI 分析。</p>';
      return;
    }

    if (m.replaysCount > 0) {
      items.push({
        color: 'border-rose-500/35 bg-rose-500/10',
        title: `AI 重播過濾引擎已自動排除 ${m.replaysCount} 段慢動作重播`,
        desc: `主轉播機位覆蓋率 ${Math.round((state.mainCamCoverage || 0) * 100)}%。所有斜角慢動作與非計分回放已隔離於「AI 重播辨識」分頁，確保三段得分率與落點熱區不被重播污染。`
      });
    }

    if (m.phases.serve.decided > 0) {
      items.push({
        color: m.phases.serve.winRate >= 65 ? 'border-cyan-500/35 bg-cyan-500/10' : 'border-amber-500/35 bg-amber-500/10',
        title: `${shortPlayerName(activePlayer)} — 發球搶攻段 (${m.phases.serve.winRate}%)`,
        desc: m.phases.serve.winRate >= 65
          ? '前三板發搶壓迫效率出色，發球落點與第三板主動上手銜接緊密。'
          : '發球搶攻得分率低於 65% 基準，建議加強逆旋轉短球配合急長球偷襲與第三板半出台起板品質。'
      });
    }
    if (m.phases.receive.decided > 0) {
      items.push({
        color: 'border-amber-500/35 bg-amber-500/10',
        title: `${shortPlayerName(activePlayer)} — 接發球搶攻段 (${m.phases.receive.winRate}%)`,
        desc: m.phases.receive.winRate >= 50
          ? '接發球控制穩健，能有效透過反手擰拉或擺短限制對手第三板搶攻。'
          : '接發球偏被動，建議強化台內擺短弧線與反手主動擰拉，減少冒高給對手直接爆衝。'
      });
    }
    if (m.phases.rally.decided > 0) {
      const stTxt = m.avgStrokes != null ? `平均 ${m.avgStrokes.toFixed(1)} 板/回合` : '未測板數';
      const spTxt = m.peakSpeed != null ? `實測最高球速 ${m.peakSpeed} km/h` : '未測球速';
      items.push({
        color: 'border-emerald-500/35 bg-emerald-500/10',
        title: `${shortPlayerName(activePlayer)} — 相持段 (${m.phases.rally.winRate}%)`,
        desc: `相持段佔比 ${m.phases.rally.useRate}%（${stTxt}，${spTxt}）。${m.phases.rally.winRate >= 50 ? '多板相持厚度佳，變線壓迫具優勢。' : '相持轉線還原待強化，可增加中路追身落點打亂對手節奏。'}`
      });
    }
    if (state.bounceSummary && state.bounceSummary.total > 0) {
      const bs = state.bounceSummary;
      const shortPct = Math.round((bs.short / bs.total) * 100);
      items.push({
        color: 'border-cyan-500/35 bg-cyan-500/10',
        title: `25fps 球體著台實測：${bs.short} 次短球 (${shortPct}%) / ${bs.long} 次長球 (${100 - shortPct}%)`,
        desc: shortPct >= 35
          ? '本場台內短球（擺短/控短）與長球銜接比例均衡，可於「落點熱區」分頁檢視 6 區實際著台分布。'
          : '本場以長球底線相持為主，可搭配更多網前擺短與劈長變化調動對手前後站位。'
      });
    }
    if (!m.decided) {
      items.push({
        color: 'border-amber-500/35 bg-amber-500/10',
        title: state.dataProvenance === 'prescan_camera_only'
          ? '3 秒快掃僅實測鏡頭與重播 — 點擊「HD 下載深度分析」解鎖 25fps 實測'
          : '已完成鏡頭分析 — 可標記得失分檢視三段勝率',
        desc: `已識別 ${m.total} 個主機位實戰段並排除 ${m.replaysCount} 段重播。為確保數據真實，快掃模式不虛構球速、板數與短長球；請點選「HD 下載深度分析 (OCR)」下載高畫質影片進行 25fps 球體彈跳追蹤與計分板讀分！`
      });
    }

    el.aiDiagnosisList.innerHTML = items.map((it) => `
      <div class="rounded-lg border p-2.5 ${it.color}">
        <div class="font-bold text-slate-100 mb-0.5">${escapeHtml(it.title)}</div>
        <p class="text-slate-300 leading-relaxed">${escapeHtml(it.desc)}</p>
      </div>
    `).join('');
  }

  function renderMomentumAndAudit() {
    // 1. Score Momentum Chart from OCR scoreEvents
    const evs = state.scoreEvents || [];
    el.scoreEventsBadge.textContent = `${evs.length} 次 OCR 得分事件`;
    const ctx = $('chart-momentum').getContext('2d');
    if (state.charts.momentum) state.charts.momentum.destroy();

    const pIsA = state.perspective === 'A';
    const labels = evs.length ? evs.map((e, i) => `#${i + 1} (${e.new_points[0]}-${e.new_points[1]})`) : ['尚未讀取計分板'];
    const diffs = evs.length ? evs.map((e) => (pIsA ? e.new_points[0] - e.new_points[1] : e.new_points[1] - e.new_points[0])) : [0];

    state.charts.momentum = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: `${shortPlayerName(pIsA ? state.players.A : state.players.B)} 分差動能`,
          data: diffs,
          borderColor: '#10b981',
          backgroundColor: 'rgba(16,185,129,0.14)',
          fill: true,
          tension: 0.25,
          pointRadius: 4,
          pointBackgroundColor: diffs.map((v) => (v >= 0 ? '#34d399' : '#fb7185'))
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, elements) => {
          if (elements.length && evs[elements[0].index]) {
            jumpToTime(Math.max(0, evs[elements[0].index].t - 2.5));
          }
        },
        scales: {
          y: { grid: { color: 'rgba(51,65,85,0.35)' }, ticks: { stepSize: 1, color: '#94a3b8' } },
          x: { grid: { display: false }, ticks: { color: '#94a3b8', font: { size: 10 } } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } }
      }
    });

    // Score events quick jump list
    if (!evs.length) {
      el.scoreEventsStrip.innerHTML = '<div class="text-slate-500 text-center py-3">此來源尚未執行 HD 計分板 OCR（可啟動「HD 畫面同步 OCR 掃描」或載入「WTT 多視角示範」查看即時讀分）</div>';
    } else {
      el.scoreEventsStrip.innerHTML = evs.map((ev, idx) => {
        const winCls = (ev.winner === state.perspective) ? 'text-emerald-300' : 'text-rose-300';
        return `
          <div class="flex items-center justify-between px-2 py-1 rounded bg-slate-900/80 hover:bg-slate-800/80 transition cursor-pointer btn-jump-time" data-time="${Math.max(0, ev.t - 2.5)}">
            <span class="font-mono text-cyan-300">${formatTime(ev.t)}</span>
            <span class="font-mono text-slate-200">${ev.prev_points[0]}-${ev.prev_points[1]} → <strong>${ev.new_points[0]}-${ev.new_points[1]}</strong></span>
            <span class="font-semibold ${winCls}">${escapeHtml(shortPlayerName(ev.winner_name))} 得分</span>
          </div>
        `;
      }).join('');
    }

    // 2. Combined AI Audit Log (Replays + Live Rallies sorted chronologically)
    const combined = [
      ...state.replays.map((rp) => ({ kind: 'replay', start: rp.start, end: rp.end, item: rp })),
      ...state.rallies.map((r) => ({ kind: 'live', start: r.start, end: r.end, item: r }))
    ].sort((a, b) => a.start - b.start);

    if (!combined.length) {
      el.aiAuditList.innerHTML = '<div class="text-xs text-slate-500 text-center py-8">尚未有鏡頭與重播 AI 稽核資料</div>';
      return;
    }

    el.aiAuditList.innerHTML = combined.map((entry) => {
      const isRep = entry.kind === 'replay';
      const it = entry.item;
      const confPct = Math.round(((isRep ? it.replay_probability : it.liveConfidence) || 0.85) * 100);
      const reasons = (isRep ? it.reasons : it.aiReasons) || [];
      return `
        <div class="rounded-lg border p-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${isRep ? 'border-rose-500/40 bg-rose-500/8' : 'border-slate-800 bg-slate-900/60'}">
          <div class="space-y-1 min-w-0">
            <div class="flex items-center gap-2 flex-wrap">
              <button type="button" class="btn-jump-time inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-cyan-500/20 text-cyan-300 font-mono text-[11px] cursor-pointer" data-time="${it.start}">
                ▶ ${formatTime(it.start)}–${formatTime(it.end)}
              </button>
              <span class="px-2 py-0.5 rounded text-[11px] font-bold ${isRep ? 'bg-rose-500/25 text-rose-200' : 'bg-emerald-500/20 text-emerald-300'}">
                ${isRep ? `AI 排除重播 #${it.id} (${confPct}%)` : `實戰回合 #${it.id} (${confPct}%)`}
              </span>
              <span class="text-[11px] text-slate-400">${escapeHtml(isRep ? it.camera_angle : (it.cameraAngle || '主轉播機位'))}</span>
              ${(!isRep && it.scoreLabel) ? `<span class="text-[11px] font-mono text-amber-300">${escapeHtml(it.scoreLabel)}</span>` : ''}
            </div>
            <div class="flex items-center gap-1.5 flex-wrap">
              ${reasons.map((rs) => `<span class="px-1.5 py-0.5 rounded bg-slate-950/90 border border-slate-800 text-[10px] text-slate-300">${escapeHtml(rs)}</span>`).join('')}
            </div>
          </div>
          <div class="shrink-0">
            <button type="button" class="btn-override-audit px-2.5 py-1 rounded-md text-[11px] font-medium border transition cursor-pointer ${isRep ? 'bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border-emerald-500/35' : 'bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border-rose-500/35'}" data-kind="${entry.kind}" data-id="${it.id}">
              ${isRep ? '轉為實戰回合' : '標記為重播排除'}
            </button>
          </div>
        </div>
      `;
    }).join('');
  }

  function renderHeatmap() {
    const canvas = el.heatmapCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const filter = el.heatmapFilter.value;
    const filtered = state.rallies.filter((r) => {
      if (filter === 'win') return getEffectiveOutcome(r) === 'win';
      if (filter === 'loss') return getEffectiveOutcome(r) === 'loss';
      if (['serve', 'receive', 'rally'].includes(filter)) return getEffectivePhase(r) === filter;
      return true;
    });

    const pad = 16, tw = w - pad * 2, th = h - pad * 2;
    ctx.fillStyle = '#0f3d75';
    ctx.fillRect(pad, pad, tw, th);
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 2;
    ctx.strokeRect(pad, pad, tw, th);

    // Bottom edge = Net side (短球側)
    ctx.strokeStyle = 'rgba(226,232,240,0.85)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(pad - 6, pad + th);
    ctx.lineTo(pad + tw + 6, pad + th);
    ctx.stroke();

    // Prefer real 25fps per-bounce landings when available; fall back to non-null rally zones
    const filteredBounces = [];
    filtered.forEach((r) => {
      if (Array.isArray(r.bounces) && r.bounces.length) {
        r.bounces.forEach((b) => filteredBounces.push(b));
      }
    });
    const useRealBounces = filteredBounces.length > 0;

    const counts = {};
    ZONES.forEach((z) => { counts[z] = 0; });
    let totalCounted = 0;
    if (useRealBounces) {
      filteredBounces.forEach((b) => {
        if (counts[b.zone] !== undefined) { counts[b.zone]++; totalCounted++; }
      });
    } else {
      filtered.forEach((r) => {
        if (r.zone && counts[r.zone] !== undefined) { counts[r.zone]++; totalCounted++; }
      });
    }

    const shortTotal = (counts['正手短'] || 0) + (counts['中路短'] || 0) + (counts['反手短'] || 0);
    const longTotal = (counts['正手長'] || 0) + (counts['中路長'] || 0) + (counts['反手長'] || 0);
    if (el.heatmapBounceSummary) {
      if (totalCounted === 0) {
        el.heatmapBounceSummary.innerHTML = '<span class="text-amber-300">尚未有 25fps 實測落點（3 秒快掃不虛構落點，請按「HD 下載」實測）</span>';
      } else {
        const sPct = Math.round((shortTotal / totalCounted) * 100);
        const lPct = 100 - sPct;
        const srcTag = useRealBounces ? '25fps 著台實測' : '回合落點統計';
        el.heatmapBounceSummary.innerHTML = `
          <span class="text-slate-400">${srcTag} (${totalCounted} 球)</span>
          <span class="font-mono"><span class="text-cyan-300 font-bold">短球 ${shortTotal} (${sPct}%)</span> · <span class="text-amber-300 font-bold">長球 ${longTotal} (${lPct}%)</span></span>
        `;
      }
    }

    const layout = [
      { zone: '反手長', col: 0, row: 0 }, { zone: '中路長', col: 1, row: 0 }, { zone: '正手長', col: 2, row: 0 },
      { zone: '反手短', col: 0, row: 1 }, { zone: '中路短', col: 1, row: 1 }, { zone: '正手短', col: 2, row: 1 }
    ];
    const cellW = tw / 3, cellH = th / 2;
    const maxCount = Math.max(1, ...Object.values(counts));

    layout.forEach(({ zone, col, row }) => {
      const cx = pad + col * cellW, cy = pad + row * cellH;
      const cnt = counts[zone];
      const ratio = cnt / maxCount;
      if (cnt > 0) {
        const alpha = 0.20 + ratio * 0.60;
        ctx.fillStyle = ratio > 0.65 ? `rgba(244,63,94,${alpha})` : ratio > 0.35 ? `rgba(251,191,36,${alpha})` : `rgba(34,211,238,${alpha})`;
        ctx.fillRect(cx + 2, cy + 2, cellW - 4, cellH - 4);
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.25)';
      ctx.lineWidth = 1;
      ctx.strokeRect(cx, cy, cellW, cellH);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '600 12px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(zone, cx + cellW / 2, cy + cellH / 2 - 6);
      ctx.fillStyle = cnt > 0 ? '#ffffff' : '#94a3b8';
      ctx.font = '700 15px ui-monospace, monospace';
      const pct = totalCounted ? Math.round((cnt / totalCounted) * 100) : 0;
      ctx.fillText(totalCounted ? `${cnt} (${pct}%)` : '--', cx + cellW / 2, cy + cellH / 2 + 16);
    });

    if (totalCounted === 0 && state.dataProvenance === 'prescan_camera_only') {
      ctx.fillStyle = 'rgba(2, 6, 23, 0.78)';
      ctx.fillRect(pad + 6, pad + th * 0.28, tw - 12, th * 0.44);
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(pad + 6, pad + th * 0.28, tw - 12, th * 0.44);
      ctx.fillStyle = '#fde68a';
      ctx.font = '700 12px Inter, Noto Sans TC, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('3 秒快掃不虛構落點', w / 2, h / 2 - 8);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 11px Inter, Noto Sans TC, sans-serif';
      ctx.fillText('請按「HD 下載深度分析」啟動 25fps 實測', w / 2, h / 2 + 14);
    }
  }

  function renderEnergyChart() {
    const ctx = $('chart-energy').getContext('2d');
    if (state.charts.energy) state.charts.energy.destroy();
    const step = Math.max(1, Math.ceil(state.energySeries.length / 120));
    const sampled = state.energySeries.filter((_, i) => i % step === 0);
    const hasSpeed = sampled.some((d) => d.speed != null && d.speed > 0);

    const datasets = [
      {
        label: state.mode === 'youtube' ? '實戰動態 / YouTube 重看熱度' : '動作動態能量',
        data: sampled.map((d) => d.energy),
        borderColor: '#22d3ee',
        backgroundColor: 'rgba(34,211,238,0.14)',
        fill: true,
        tension: 0.3,
        pointRadius: 0
      }
    ];
    if (hasSpeed) {
      datasets.push({
        label: state.dataProvenance === 'hd_25fps_ball_tracking' ? '25fps 實測球速 (km/h)' : '球速 (km/h)',
        data: sampled.map((d) => d.speed),
        borderColor: '#fbbf24',
        borderWidth: 1.5,
        tension: 0.3,
        pointRadius: 0
      });
    }

    state.charts.energy = new Chart(ctx, {
      type: 'line',
      data: {
        labels: sampled.map((d) => `${d.t.toFixed(1)}s`),
        datasets
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        onClick: (_, elements) => {
          if (elements.length && sampled[elements[0].index]) jumpToTime(sampled[elements[0].index].t);
        },
        scales: {
          y: { beginAtZero: true, grid: { color: 'rgba(51,65,85,0.35)' }, ticks: { color: '#94a3b8', font: { size: 10 } } },
          x: { grid: { display: false }, ticks: { color: '#94a3b8', maxTicksLimit: 10, font: { size: 10 } } }
        },
        plugins: { legend: { labels: { color: '#cbd5e1', font: { size: 11 } } } }
      }
    });
  }

  function renderStrokesChart() {
    const ctx = $('chart-strokes').getContext('2d');
    if (state.charts.strokes) state.charts.strokes.destroy();
    const buckets = [0, 0, 0, 0];
    state.rallies.forEach((r) => {
      if (r.strokes == null) return;
      if (r.strokes <= 2) buckets[0]++;
      else if (r.strokes <= 4) buckets[1]++;
      else if (r.strokes <= 6) buckets[2]++;
      else buckets[3]++;
    });
    state.charts.strokes = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: ['1–2 板 (發接直接)', '3–4 板 (搶攻段)', '5–6 板 (短相持)', '7 板以上 (長相持)'],
        datasets: [{ label: '回合數', data: buckets, backgroundColor: ['#38bdf8', '#fbbf24', '#34d399', '#f43f5e'], borderRadius: 6 }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, ticks: { stepSize: 1, color: '#94a3b8' }, grid: { color: 'rgba(51,65,85,0.35)' } },
          x: { grid: { display: false }, ticks: { color: '#cbd5e1', font: { size: 11 } } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  function renderRallyTable() {
    const fPhase = el.filterPhase.value;
    const fOutcome = el.filterOutcome.value;
    const rows = state.rallies.filter((r) => {
      if (fPhase !== 'all' && getEffectivePhase(r) !== fPhase) return false;
      if (fOutcome !== 'all' && getEffectiveOutcome(r) !== fOutcome) return false;
      return true;
    });

    if (!rows.length) {
      el.rallyTableBody.innerHTML = '<tr><td colspan="10" class="px-4 py-8 text-center text-slate-400">目前篩選條件下沒有實戰回合紀錄</td></tr>';
      return;
    }

    el.rallyTableBody.innerHTML = rows.map((r) => {
      const effPhase = getEffectivePhase(r);
      const effOut = getEffectiveOutcome(r);
      const strokeSpeedHtml = (r.strokes != null && r.peakSpeed != null)
        ? `${r.strokes}板 · <span class="text-amber-300">${r.peakSpeed}</span> km/h`
        : '<span class="text-slate-500">需 HD 25fps 實測</span>';
      const bouncePill = (r.bounces && r.bounces.length)
        ? `<span class="ml-1 text-[10px] font-mono text-slate-400">(<span class="text-cyan-300">${r.shortBounces || 0}短</span>/<span class="text-amber-300">${r.longBounces || 0}長</span>)</span>`
        : '';
      const spinBadge = r.dominantSpin
        ? `<span class="block text-[10px] text-emerald-300 mt-0.5">${escapeHtml(r.dominantSpin)}</span>`
        : '';
      const clipBtn = r.clipDownloadUrl
        ? `<a href="${r.clipDownloadUrl}" download class="inline-flex items-center justify-center p-1 rounded text-emerald-400 hover:bg-emerald-500/15 transition" title="下載此單球固定球桌片段 MP4"><i data-lucide="scissors" class="w-3.5 h-3.5"></i></a>`
        : '';
      return `
        <tr class="hover:bg-slate-800/40 transition" data-id="${r.id}">
          <td class="px-3 py-2 font-mono text-slate-400">#${r.id}</td>
          <td class="px-3 py-2">
            <button type="button" class="btn-jump-rally inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-cyan-500/20 text-cyan-300 font-mono transition cursor-pointer" data-time="${r.start}">
              ▶ ${formatTime(r.start)}
            </button>
          </td>
          <td class="px-3 py-2 font-mono text-[11px] text-amber-300 whitespace-nowrap">${escapeHtml(r.scoreLabel || '--')}</td>
          <td class="px-3 py-2 font-mono text-slate-200 whitespace-nowrap">${strokeSpeedHtml}${spinBadge}</td>
          <td class="px-3 py-2">
            <select class="rally-phase-sel rounded bg-slate-950 border border-slate-700 px-1.5 py-1 text-xs text-slate-200" data-id="${r.id}">
              ${effPhase === 'unmeasured' ? '<option value="unmeasured" selected>未實測 (待HD)</option>' : ''}
              <option value="serve" ${effPhase === 'serve' ? 'selected' : ''}>發球搶攻段</option>
              <option value="receive" ${effPhase === 'receive' ? 'selected' : ''}>接發球搶攻段</option>
              <option value="rally" ${effPhase === 'rally' ? 'selected' : ''}>相持段</option>
            </select>
          </td>
          <td class="px-3 py-2 whitespace-nowrap">
            <select class="rally-zone-sel rounded bg-slate-950 border border-slate-700 px-1.5 py-1 text-xs text-slate-200" data-id="${r.id}">
              ${!r.zone ? '<option value="" selected>未實測</option>' : ''}
              ${ZONES.map((z) => `<option value="${z}" ${r.zone === z ? 'selected' : ''}>${z}</option>`).join('')}
            </select>${bouncePill}
          </td>
          <td class="px-3 py-2">
            <select class="rally-skill-sel rounded bg-slate-950 border border-slate-700 px-1.5 py-1 text-xs text-slate-200" data-id="${r.id}">
              ${SKILLS.map((s) => `<option value="${s}" ${r.skill === s ? 'selected' : ''}>${s}</option>`).join('')}
            </select>
          </td>
          <td class="px-3 py-2">
            <div class="inline-flex rounded-md overflow-hidden border border-slate-700 text-[11px]">
              <button type="button" class="btn-outcome px-2 py-1 transition cursor-pointer ${effOut === 'win' ? 'bg-emerald-500 text-slate-950 font-bold' : 'bg-slate-900 text-slate-400 hover:text-white'}" data-id="${r.id}" data-val="win">得分</button>
              <button type="button" class="btn-outcome px-2 py-1 transition cursor-pointer ${effOut === 'loss' ? 'bg-rose-500 text-white font-bold' : 'bg-slate-900 text-slate-400 hover:text-white'}" data-id="${r.id}" data-val="loss">失分</button>
            </div>
          </td>
          <td class="px-3 py-2">
            <input type="text" class="rally-note-input w-40 rounded bg-slate-950 border border-slate-700 px-2 py-1 text-xs text-slate-200 focus:outline-none focus:border-cyan-500" data-id="${r.id}" value="${escapeHtml(r.note || '')}" />
          </td>
          <td class="px-3 py-2 text-right whitespace-nowrap">
            <div class="inline-flex items-center gap-1">
              ${clipBtn}
              <button type="button" class="btn-delete-rally p-1 rounded text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition cursor-pointer" data-id="${r.id}" title="刪除此回合">
                <i data-lucide="trash-2" class="w-3.5 h-3.5"></i>
              </button>
            </div>
          </td>
        </tr>
      `;
    }).join('');
    lucide.createIcons();
  }

  function generateReportText(m) {
    const activePlayer = state.perspective === 'A' ? state.players.A : state.players.B;
    const oppPlayer = state.perspective === 'A' ? state.players.B : state.players.A;
    const styleText = el.selectStyle.options[el.selectStyle.selectedIndex]?.text || '';
    const bs = state.bounceSummary || { total: 0, short: 0, long: 0 };
    const pose = state.poseTracking || {};
    const bioA = pose.playerBiomechanics?.A;
    const bioB = pose.playerBiomechanics?.B;
    const cb = state.coachingPlaybook;
    const provLabel = (state.dataProvenance === 'hd_25fps_pose_racket_measured' || state.dataProvenance === 'hd_25fps_ball_tracking')
      ? `SpinLab Pro 3.0 實測（25fps 著台 ${bs.total} 次：${bs.short} 短 / ${bs.long} 長${pose.enabled ? `；RTMO-s 骨架覆蓋 ${bioA?.poseCoveragePct ?? 0}% / ${bioB?.poseCoveragePct ?? 0}%` : ''}）`
      : state.dataProvenance === 'prescan_camera_only'
        ? 'YouTube 3 秒快掃（僅實測鏡頭與重播；球速/短長球/骨架與戰略需執行 HD 下載實測）'
        : state.dataProvenance === 'v1_demo'
          ? '固定機位示範資料'
          : 'HD 視覺分析';
    const strokesSummary = m.avgStrokes != null ? `平均 ${m.avgStrokes.toFixed(1)} 板/回合` : '板數未實測';
    const speedSummary = m.peakSpeed != null ? `最高球速 ${m.peakSpeed} km/h` : '球速未實測';
    const lines = [
      `# SpinLab Pro 3.0 — AI 桌球骨架、手拍球追蹤與戰略檢討報告`,
      `- **賽事影片**：${state.videoName}${state.youtubeUrl ? ` (${state.youtubeUrl})` : ''}`,
      `- **數據來源透明度**：${provLabel}`,
      `- **對陣選手 (OCR / 賽事識別)**：${state.players.A} vs ${state.players.B}`,
      `- **統計分析視角**：**${activePlayer}**（對手：${oppPlayer}）`,
      `- **打法設定**：${styleText}`,
      `- **純固定球桌自動切割**：${state.cleanCut ? `原片 ${state.cleanCut.rawDuration}s → 純對打連續檔 ${state.cleanCut.cleanDuration}s（共 ${state.cleanCut.segmentCount} 段，已移除 ${state.cleanCut.removedSec}s 重播與特寫）` : '未產生'}`,
      `- **AI 多機位與重播過濾**：主轉播機位覆蓋率 ${Math.round((state.mainCamCoverage || 0) * 100)}%，共識別 **${m.total}** 個實戰回合，自動過濾排除 **${m.replaysCount}** 段慢動作重播`,
      `- **綜合戰績**：${m.wins} 得分 / ${m.losses} 失分（得分率 ${m.decided ? m.winRate + '%' : '待標記'}，${strokesSummary}，${speedSummary}）`,
      ``,
      `## 三段式技術統計（${shortPlayerName(activePlayer)} 視角）`,
      `| 技術階段 | 回合數 | 使用率 | 得分率 | 國家隊參考基準 |`,
      `| :--- | :---: | :---: | :---: | :---: |`,
      `| 發球搶攻段 (1、3板) | ${m.phases.serve.count} | ${m.measuredTotal ? m.phases.serve.useRate + '%' : '--'} | ${m.phases.serve.decided ? m.phases.serve.winRate + '%' : '--'} | ≥ 65% |`,
      `| 接發球搶攻段 (2、4板) | ${m.phases.receive.count} | ${m.measuredTotal ? m.phases.receive.useRate + '%' : '--'} | ${m.phases.receive.decided ? m.phases.receive.winRate + '%' : '--'} | ≥ 50% |`,
      `| 相持段 (5板及以上) | ${m.phases.rally.count} | ${m.measuredTotal ? m.phases.rally.useRate + '%' : '--'} | ${m.phases.rally.decided ? m.phases.rally.winRate + '%' : '--'} | ≥ 50% |`,
      ...(pose.enabled && bioA ? [
        ``,
        `## 雙人骨架與生物力學實測（RTMO-s ONNX + 球拍追蹤）`,
        `- **${state.players.A}**：${bioA.dominantHandLabel}｜動能鏈 ${bioA.kineticChainScore ?? '--'}/100｜峰值拍速 ${bioA.peakRacketSpeedMs ?? '--'} m/s｜膝屈角 ${bioA.avgKneeFlexionDeg ?? '--'}°｜肘角 ${bioA.avgElbowAngleDeg ?? '--'}° (±${bioA.elbowAngleStdDeg ?? '--'})｜步法跑動 ${bioA.footworkDistanceM ?? '--'} m`,
        ...(bioB ? [`- **${state.players.B}**：${bioB.dominantHandLabel}｜動能鏈 ${bioB.kineticChainScore ?? '--'}/100｜峰值拍速 ${bioB.peakRacketSpeedMs ?? '--'} m/s｜膝屈角 ${bioB.avgKneeFlexionDeg ?? '--'}°｜肘角 ${bioB.avgElbowAngleDeg ?? '--'}° (±${bioB.elbowAngleStdDeg ?? '--'})｜步法跑動 ${bioB.footworkDistanceM ?? '--'} m`] : [])
      ] : []),
      ...(cb && cb.ready && cb.matchStrategy ? [
        ``,
        `## AI 戰略建議與打法處方（${cb.playerProfile?.archetype || ''}）`,
        `- **發球配球**：${cb.matchStrategy.servePlan?.recommendation || ''}`,
        `- **接發球戰術**：${cb.matchStrategy.receivePlan?.recommendation || ''}`,
        `- **相持變線**：${cb.matchStrategy.rallyPatterns?.recommendation || ''}`,
        `- **關鍵分套路**：${cb.matchStrategy.clutchPlan?.recommendation || ''}`,
        ``,
        `### 建議多球訓練課表`,
        ...(cb.playstyleAndDrills || []).map((d, i) => `${i + 1}. **${d.title}**（${d.volume}）— ${d.metricRef}｜要領：${d.cue}`)
      ] : []),
      ``,
      `## 實戰關鍵回合紀錄（已自動排除重播）`,
      ...state.rallies.map((r) => {
        const effOut = getEffectiveOutcome(r);
        const res = effOut === 'win' ? '得分' : effOut === 'loss' ? '失分' : '未標記';
        const pm = PHASE_META[getEffectivePhase(r)] || PHASE_META.unmeasured;
        const stSpd = (r.strokes != null && r.peakSpeed != null) ? `${r.strokes}板 (${r.peakSpeed} km/h)` : '需HD實測';
        const bInfo = (r.bounces && r.bounces.length) ? ` [${r.shortBounces || 0}短/${r.longBounces || 0}長${r.dominantSpin ? '·' + r.dominantSpin : ''}]` : '';
        return `- [${formatTime(r.start)}] 回合 #${r.id}｜${r.scoreLabel || '未讀分'}｜${pm.label}｜${stSpd}｜${r.zone || '未測落點'}${bInfo}｜${r.skill}｜**${res}** — ${r.note || ''}`;
      }),
      ...(state.replays.length ? [
        ``,
        `## AI 自動排除之慢動作重播清單`,
        ...state.replays.map((rp) => `- [${formatTime(rp.start)}–${formatTime(rp.end)}] 重播 #${rp.id}（重播信心 ${Math.round(rp.replay_probability * 100)}%）｜${rp.camera_angle}｜依據：${(rp.reasons || []).join('、')}`)
      ] : [])
    ];
    el.reportTextarea.value = lines.join('\n');
  }

  // ==========================================
  // 13. WTT MATCH CATALOG & LIVE SEARCH MODAL
  // ==========================================
  async function loadWttCatalog() {
    try {
      const resp = await fetch('/api/wtt/catalog');
      const data = await resp.json();
      state.wttCatalog = data.matches || [];
      renderQuickWttChips();
      renderWttModalGrid(state.wttCatalog);
    } catch (_) {}
  }

  function renderQuickWttChips() {
    const featured = state.wttCatalog.slice(0, 6);
    el.quickWttChips.innerHTML = featured.map((m) => `
      <button type="button" class="btn-quick-wtt shrink-0 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700/90 hover:border-cyan-500/50 transition cursor-pointer" data-id="${m.id}">
        ${m.taiwan_player ? '<span class="w-1.5 h-1.5 rounded-full bg-cyan-400"></span>' : '<span class="w-1.5 h-1.5 rounded-full bg-rose-400"></span>'}
        <span>${escapeHtml(m.player_a_zh)} vs ${escapeHtml(m.player_b_zh)}</span>
        <span class="text-[10px] text-slate-500">${escapeHtml(m.round)}</span>
      </button>
    `).join('') + `
      <button type="button" id="btn-more-wtt-inline" class="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-semibold bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/35 transition cursor-pointer">
        + 全部 ${state.wttCatalog.length} 場 WTT 賽事與搜尋
      </button>
    `;
    const moreBtn = $('btn-more-wtt-inline');
    if (moreBtn) moreBtn.addEventListener('click', openWttModal);
  }

  function renderWttModalGrid(matches) {
    if (!matches.length) {
      el.wttMatchGrid.innerHTML = '<div class="col-span-full py-12 text-center text-sm text-slate-400">找不到符合條件的 WTT 賽事，請嘗試上方「即時搜尋 YouTube WTT」</div>';
      return;
    }
    el.wttMatchGrid.innerHTML = matches.map((m) => `
      <div class="match-card studio-subcard rounded-xl overflow-hidden flex flex-col cursor-pointer btn-select-wtt-card" data-id="${m.id}">
        <div class="relative aspect-video bg-slate-950 overflow-hidden">
          <img src="${m.thumbnail}" alt="${escapeHtml(m.title)}" loading="lazy" class="w-full h-full object-cover" />
          <div class="absolute top-2 left-2 flex items-center gap-1">
            <span class="px-1.5 py-0.5 rounded bg-slate-950/85 text-[10px] font-bold text-cyan-300 border border-cyan-500/30">${escapeHtml(m.category)} · ${escapeHtml(m.round)}</span>
            ${m.taiwan_player ? '<span class="px-1.5 py-0.5 rounded bg-emerald-500/90 text-[10px] font-bold text-slate-950">台灣選手</span>' : ''}
          </div>
          ${m.duration ? `<span class="absolute bottom-2 right-2 px-1.5 py-0.5 rounded bg-black/80 text-[10px] font-mono text-white">${formatDurShort(m.duration)}</span>` : ''}
        </div>
        <div class="p-3 flex-1 flex flex-col justify-between gap-2">
          <div>
            <div class="text-xs font-bold text-white leading-snug line-clamp-2">${escapeHtml(m.title_zh || m.title)}</div>
            <div class="text-[11px] text-slate-400 mt-1 truncate">${escapeHtml(m.tournament)} · ${escapeHtml(m.channel)}</div>
          </div>
          <div class="flex items-center justify-between gap-1 pt-1">
            <div class="flex items-center gap-1 flex-wrap">
              ${(m.tags || []).slice(0, 2).map((tg) => `<span class="px-1.5 py-0.5 rounded bg-slate-900 text-[10px] text-slate-400 border border-slate-800">${escapeHtml(tg)}</span>`).join('')}
            </div>
            <span class="text-[11px] font-semibold text-cyan-400 shrink-0">載入分析 →</span>
          </div>
        </div>
      </div>
    `).join('');
  }

  function applyWttFilter(filterKey) {
    state.activeWttFilter = filterKey;
    document.querySelectorAll('.wtt-filter-btn').forEach((b) => {
      const act = b.dataset.filter === filterKey;
      b.className = act
        ? 'wtt-filter-btn px-2.5 py-1 rounded-md bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold cursor-pointer'
        : 'wtt-filter-btn px-2.5 py-1 rounded-md bg-slate-900 text-slate-300 border border-slate-700 hover:border-slate-500 cursor-pointer';
    });
    const list = state.wttCatalog.filter((m) => {
      if (filterKey === 'taiwan') return m.taiwan_player;
      if (filterKey === 'MS' || filterKey === 'WS') return m.category === filterKey;
      if (filterKey === 'full' || filterKey === 'highlights') return m.format === filterKey;
      return true;
    });
    renderWttModalGrid(list);
  }

  async function runWttLiveSearch() {
    const q = el.wttSearchInput.value.trim();
    if (!q) { applyWttFilter('all'); return; }
    el.wttMatchGrid.innerHTML = '<div class="col-span-full py-12 text-center text-xs text-cyan-300">正在即時搜尋 YouTube WTT 官方比賽影片...</div>';
    try {
      const resp = await fetch(`/api/wtt/search?q=${encodeURIComponent(q)}&limit=12`);
      const data = await resp.json();
      renderWttModalGrid(data.matches || []);
    } catch (err) {
      el.wttMatchGrid.innerHTML = `<div class="col-span-full py-12 text-center text-xs text-rose-400">搜尋失敗：${escapeHtml(err.message)}</div>`;
    }
  }

  function openWttModal() {
    el.wttModal.classList.remove('hidden');
    lucide.createIcons();
  }
  function closeWttModal() {
    el.wttModal.classList.add('hidden');
  }

  // ==========================================
  // 14. EXPORT HELPERS
  // ==========================================
  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  }

  function exportCSV() {
    const headers = ['回合編號', '開始(s)', '結束(s)', '局數比數', '發球方', '板數', '最高球速(km/h)', '三段分類', '落點', '短球次數', '長球次數', '技術', '得失分', '數據來源', '主要旋轉', '備註'];
    const rows = state.rallies.map((r) => [
      r.id, r.start, r.end, `"${r.scoreLabel || ''}"`,
      r.server === 'A' ? state.players.A : r.server === 'B' ? state.players.B : '',
      r.strokes != null ? r.strokes : '',
      r.peakSpeed != null ? r.peakSpeed : '',
      (PHASE_META[getEffectivePhase(r)] || PHASE_META.unmeasured).label,
      r.zone || '',
      r.shortBounces || 0,
      r.longBounces || 0,
      r.skill || '',
      getEffectiveOutcome(r) === 'win' ? '得分' : getEffectiveOutcome(r) === 'loss' ? '失分' : '未標記',
      `"${r.dataSource || state.dataProvenance || ''}"`,
      `"${r.dominantSpin || ''}"`,
      `"${(r.note || '').replace(/"/g, '""')}"`
    ]);
    const csv = '\uFEFF' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    downloadFile('spinlab_pro_v30_analysis.csv', csv, 'text/csv;charset=utf-8;');
    showToast('已下載 SpinLab Pro 3.0 CSV 數據表（含短/長球、物理旋轉與數據來源）', 'success');
  }

  function exportMarkdown() {
    downloadFile('spinlab_pro_v30_report.md', el.reportTextarea.value, 'text/markdown;charset=utf-8;');
    showToast('已下載 SpinLab Pro 3.0 Markdown 賽後檢討與戰略報告', 'success');
  }

  function switchTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('hidden', p.id !== `tab-${tabName}`));
    if (tabName === 'coach' && state.charts.coachRadar) {
      state.charts.coachRadar.resize();
    } else if (tabName === 'heatmap') {
      renderHeatmap();
      if (state.charts.energy) state.charts.energy.resize();
      if (state.charts.strokes) state.charts.strokes.resize();
    } else if (tabName === 'three-phase' && state.charts.threePhase) {
      state.charts.threePhase.resize();
    } else if (tabName === 'ai-audit' && state.charts.momentum) {
      state.charts.momentum.resize();
    }
  }

  // ==========================================
  // 15. EVENT BINDING
  // ==========================================
  function bindEvents() {
    el.btnOpenWtt.addEventListener('click', openWttModal);
    el.btnCloseWttModal.addEventListener('click', closeWttModal);
    el.wttModal.addEventListener('click', (e) => { if (e.target === el.wttModal) closeWttModal(); });

    el.btnLoadWttDemo.addEventListener('click', () => loadWttBroadcastDemo(false));
    el.btnLoadV1Demo.addEventListener('click', loadV1DemoMode);

    // Multi-Angle Categorized Video Source Switcher (Player Bar + 6-Category Vault)
    const onSwitchCatClick = (e) => {
      const btn = e.target.closest('.btn-switch-cat');
      if (btn && btn.dataset.cat) switchVideoSource(btn.dataset.cat);
    };
    if (el.categoryCutPills) el.categoryCutPills.addEventListener('click', onSwitchCatClick);
    if (el.categoryVaultGrid) el.categoryVaultGrid.addEventListener('click', onSwitchCatClick);

    el.btnDownloadYtHd.addEventListener('click', () => {
      const val = el.ytUrlInput.value.trim();
      if (!val) { openWttModal(); return; }
      downloadAndAnalyzeYouTubeMatch(val, false);
    });
    el.btnLoadYt.addEventListener('click', () => {
      const val = el.ytUrlInput.value.trim();
      if (!val) { openWttModal(); return; }
      loadYouTubeMatch(val, false);
    });
    el.ytUrlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') el.btnDownloadYtHd.click();
    });

    el.quickWttChips.addEventListener('click', (e) => {
      const btn = e.target.closest('.btn-quick-wtt');
      if (btn) loadYouTubeMatch(btn.dataset.id, false);
    });

    el.wttMatchGrid.addEventListener('click', (e) => {
      const card = e.target.closest('.btn-select-wtt-card');
      if (card) loadYouTubeMatch(card.dataset.id, false);
    });
    document.querySelectorAll('.wtt-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyWttFilter(btn.dataset.filter));
    });
    el.btnWttLiveSearch.addEventListener('click', runWttLiveSearch);
    el.wttSearchInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') runWttLiveSearch(); });

    // Perspective switcher
    el.btnPerspA.addEventListener('click', () => { state.perspective = 'A'; updatePerspectiveUI(); renderAllAnalytics(); });
    el.btnPerspB.addEventListener('click', () => { state.perspective = 'B'; updatePerspectiveUI(); renderAllAnalytics(); });

    // YouTube HD Live-Capture Scan
    el.btnHdLiveScan.addEventListener('click', startHdLiveScan);
    el.btnFinishLiveScan.addEventListener('click', finishHdLiveScan);
    el.btnCancelLiveScan.addEventListener('click', () => stopHdLiveScan(true));

    // Upload & Drag-Drop
    el.btnUpload.addEventListener('click', () => el.videoInput.click());
    el.videoInput.addEventListener('change', (e) => {
      if (e.target.files?.[0]) handleLocalVideoFile(e.target.files[0]);
      e.target.value = '';
    });
    ['dragenter', 'dragover'].forEach((evt) => el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.add('drop-active'); }));
    ['dragleave', 'drop'].forEach((evt) => el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.remove('drop-active'); }));
    el.dropzone.addEventListener('drop', (e) => { if (e.dataTransfer?.files?.[0]) handleLocalVideoFile(e.dataTransfer.files[0]); });

    el.btnAnalyze.addEventListener('click', runAnalysis);
    el.btnCancelAnalysis.addEventListener('click', () => { state.cancelAnalysis = true; state.activeJobId = null; setProgressUI(false); el.btnAnalyze.disabled = false; });
    el.btnExportQuick.addEventListener('click', () => { switchTab('report'); exportMarkdown(); });

    // Playback Controls
    el.btnPlayPause.addEventListener('click', () => state.isPlaying ? stopPlayback() : startPlayback());
    el.btnStepBack.addEventListener('click', () => {
      stopPlayback();
      const isCat = isCategorizedPlayback();
      jumpToTime((isCat ? (el.video.currentTime || 0) : state.currentTime) - 1 / 24, isCat);
    });
    el.btnStepFwd.addEventListener('click', () => {
      stopPlayback();
      const isCat = isCategorizedPlayback();
      jumpToTime((isCat ? (el.video.currentTime || 0) : state.currentTime) + 1 / 24, isCat);
    });
    el.btnSkipBack.addEventListener('click', () => {
      const isCat = isCategorizedPlayback();
      jumpToTime((isCat ? (el.video.currentTime || 0) : state.currentTime) - 3, isCat);
    });
    el.btnSkipFwd.addEventListener('click', () => {
      const isCat = isCategorizedPlayback();
      jumpToTime((isCat ? (el.video.currentTime || 0) : state.currentTime) + 3, isCat);
    });

    el.btnSkipReplaysToggle.addEventListener('click', () => {
      state.skipReplaysOnPlay = !state.skipReplaysOnPlay;
      el.skipReplaysLabel.textContent = `自動跳過重播：${state.skipReplaysOnPlay ? '開' : '關'}`;
      el.btnSkipReplaysToggle.className = state.skipReplaysOnPlay
        ? 'inline-flex items-center gap-1 px-2 h-8 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/35 text-[11px] font-medium transition cursor-pointer'
        : 'inline-flex items-center gap-1 px-2 h-8 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 text-[11px] font-medium transition cursor-pointer';
    });

    document.querySelectorAll('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spd = parseFloat(btn.dataset.speed);
        state.playbackRate = spd;
        if (state.mode === 'wtt-demo' || state.mode === 'video') el.video.playbackRate = spd;
        if (state.mode === 'youtube' && state.ytPlayer?.setPlaybackRate) state.ytPlayer.setPlaybackRate(spd);
        document.querySelectorAll('.speed-btn').forEach((b) => { b.className = 'speed-btn px-2 py-1 rounded-md text-slate-400 hover:text-white transition cursor-pointer'; });
        btn.className = 'speed-btn px-2 py-1 rounded-md bg-slate-800 text-cyan-300 font-semibold transition cursor-pointer';
      });
    });

    const handleScrub = (trackEl) => (e) => {
      const rect = trackEl.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const isCat = isCategorizedPlayback();
      jumpToTime(ratio * getActiveDuration(), isCat);
    };
    el.timelineTrack.addEventListener('click', handleScrub(el.timelineTrack));
    el.replayTrack.addEventListener('click', handleScrub(el.replayTrack));

    // Manual Rally Tag
    el.btnQuickTag.addEventListener('click', () => {
      const t = +state.currentTime.toFixed(1);
      const nextId = state.rallies.length ? Math.max(...state.rallies.map((r) => r.id)) + 1 : 1;
      state.rallies.push({
        id: nextId, start: t, end: +Math.min(state.duration, t + 2.5).toFixed(1),
        strokes: 3, peakSpeed: 68, avgSpeed: 54, phase: 'serve', zone: '正手長',
        skill: '正手拉弧圈', outcome: 'win', winner: state.perspective, server: state.perspective,
        scoreLabel: '手動標記', cameraAngle: '主轉播機位', liveConfidence: 1.0,
        aiReasons: ['使用者手動標記'], note: '手動標記關鍵回合'
      });
      state.rallies.sort((a, b) => a.start - b.start);
      renderAllAnalytics();
      showToast(`已在 ${formatTime(t)} 新增回合 #${nextId}`, 'success');
    });

    // Dual ROI Calibration (Table & Scoreboard)
    const startCalib = (target) => {
      state.editTarget = target;
      el.roiEditText.textContent = target === 'scoreboard'
        ? '在畫面上拖曳框選「轉播計分板區域」，讓 RapidOCR 精準讀取選手與比數'
        : '在畫面上拖曳框選「球桌範圍」，完成後點擊結束校正';
      el.roiEditBanner.classList.remove('hidden');
      el.overlayCanvas.classList.remove('pointer-events-none');
      el.overlayCanvas.classList.add('cursor-crosshair');
      renderCurrentFrame();
    };
    el.btnCalibrateRoi.addEventListener('click', () => startCalib('table'));
    el.btnCalibrateSb.addEventListener('click', () => startCalib('scoreboard'));
    el.btnRoiDone.addEventListener('click', () => {
      const doneTarget = state.editTarget;
      state.editTarget = null;
      el.roiEditBanner.classList.add('hidden');
      el.overlayCanvas.classList.add('pointer-events-none');
      el.overlayCanvas.classList.remove('cursor-crosshair');
      renderCurrentFrame();
      showToast(doneTarget === 'scoreboard' ? '計分板 OCR 框已更新，點擊「執行 AI 分析」套用' : '球桌校正區域已更新', 'success');
    });

    el.overlayCanvas.addEventListener('pointerdown', (e) => {
      if (!state.editTarget) return;
      const rect = el.overlayCanvas.getBoundingClientRect();
      state.roiDragStart = { x: (e.clientX - rect.left) / rect.width, y: (e.clientY - rect.top) / rect.height };
    });
    el.overlayCanvas.addEventListener('pointermove', (e) => {
      if (!state.editTarget || !state.roiDragStart) return;
      const rect = el.overlayCanvas.getBoundingClientRect();
      const cx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const cy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      const box = {
        x: Math.min(state.roiDragStart.x, cx),
        y: Math.min(state.roiDragStart.y, cy),
        w: Math.max(0.08, Math.abs(cx - state.roiDragStart.x)),
        h: Math.max(0.05, Math.abs(cy - state.roiDragStart.y))
      };
      if (state.editTarget === 'scoreboard') state.scoreboardRoi = box;
      else state.roi = box;
      renderCurrentFrame();
    });
    window.addEventListener('pointerup', () => { state.roiDragStart = null; });

    // Settings Controls
    if (el.selectTableOrientation) {
      el.selectTableOrientation.addEventListener('change', () => {
        state.settings.tableOrientation = el.selectTableOrientation.value;
        renderProvenanceBanner();
        renderCurrentFrame();
        showToast('已更新球桌拍攝視角座標，點擊「執行 AI 分析」套用至實測落點', 'info');
      });
    }
    if (el.btnProvenanceUpgradeHd) {
      el.btnProvenanceUpgradeHd.addEventListener('click', () => {
        if (state.youtubeUrl) downloadAndAnalyzeYouTubeMatch(state.youtubeUrl, false);
      });
    }
    if (el.chkEnablePose) el.chkEnablePose.addEventListener('change', () => { state.settings.enablePose = el.chkEnablePose.checked; });
    if (el.chkAutoCut) el.chkAutoCut.addEventListener('change', () => { state.settings.autoCutFixedTable = el.chkAutoCut.checked; });
    if (el.toggleSkeleton) el.toggleSkeleton.addEventListener('change', () => { state.settings.showSkeleton = el.toggleSkeleton.checked; renderCurrentFrame(); });
    if (el.toggleRacket) el.toggleRacket.addEventListener('change', () => { state.settings.showRacket = el.toggleRacket.checked; renderCurrentFrame(); });
    el.selectEngine.addEventListener('change', () => { state.settings.engine = el.selectEngine.value; });
    el.selectStyle.addEventListener('change', () => { state.settings.style = el.selectStyle.value; generateReportText(computeMetrics()); });
    el.selectBallColor.addEventListener('change', () => { state.settings.ballColor = el.selectBallColor.value; });
    el.inputSensitivity.addEventListener('input', () => { state.settings.sensitivity = Number(el.inputSensitivity.value); el.valSensitivity.textContent = `${state.settings.sensitivity}%`; });
    el.inputFps.addEventListener('input', () => { state.settings.fps = Number(el.inputFps.value); el.valFps.textContent = `${state.settings.fps} fps`; });
    el.toggleTrajectory.addEventListener('change', () => { state.settings.showTrajectory = el.toggleTrajectory.checked; renderCurrentFrame(); });
    el.toggleGrid.addEventListener('change', () => { state.settings.showGrid = el.toggleGrid.checked; renderCurrentFrame(); });
    el.toggleSbBox.addEventListener('change', () => { state.settings.showScoreboardBox = el.toggleSbBox.checked; renderCurrentFrame(); });
    el.toggleLabels.addEventListener('change', () => { state.settings.showLabels = el.toggleLabels.checked; renderCurrentFrame(); });

    // Tabs & Filters
    document.querySelectorAll('.tab-btn').forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));
    el.heatmapFilter.addEventListener('change', renderHeatmap);
    el.filterPhase.addEventListener('change', renderRallyTable);
    el.filterOutcome.addEventListener('change', renderRallyTable);

    // AI Audit Override & Jump
    document.addEventListener('click', (e) => {
      const jt = e.target.closest('.btn-jump-time');
      if (jt) { jumpToTime(parseFloat(jt.dataset.time)); return; }

      const ov = e.target.closest('.btn-override-audit');
      if (ov) {
        const kind = ov.dataset.kind;
        const id = Number(ov.dataset.id);
        if (kind === 'replay') {
          const rp = state.replays.find((x) => x.id === id);
          if (rp) {
            state.replays = state.replays.filter((x) => x.id !== id);
            const nextId = state.rallies.length ? Math.max(...state.rallies.map((r) => r.id)) + 1 : 1;
            state.rallies.push({
              id: nextId, start: rp.start, end: rp.end, strokes: 4, peakSpeed: 70, avgSpeed: 56,
              phase: 'rally', zone: '正手長', skill: '正手拉弧圈', outcome: 'unknown', winner: 'unknown',
              server: 'A', scoreLabel: '人工覆寫為實戰', cameraAngle: rp.camera_angle, liveConfidence: 1.0,
              aiReasons: ['使用者人工覆寫為實戰回合'], note: '從重播清單手動轉回實戰'
            });
            state.rallies.sort((a, b) => a.start - b.start);
            renderAllAnalytics();
            showToast(`已將原重播 #${id} 轉為實戰回合`, 'success');
          }
        } else {
          const r = state.rallies.find((x) => x.id === id);
          if (r) {
            state.rallies = state.rallies.filter((x) => x.id !== id);
            const nextId = state.replays.length ? Math.max(...state.replays.map((x) => x.id)) + 1 : 1;
            state.replays.push({
              id: nextId, start: r.start, end: r.end, duration: +(r.end - r.start).toFixed(1),
              classification: 'replay', confidence: 1.0, replay_probability: 1.0,
              camera_angle: r.cameraAngle || '人工標記重播', reasons: ['使用者手動標記為重播並排除統計'], excluded: true
            });
            state.replays.sort((a, b) => a.start - b.start);
            renderAllAnalytics();
            showToast(`已將回合 #${id} 移至重播清單並排除統計`, 'info');
          }
        }
      }
    });

    // Rally Table Delegated Events
    el.rallyTableBody.addEventListener('click', (e) => {
      const jumpBtn = e.target.closest('.btn-jump-rally');
      if (jumpBtn) { jumpToTime(parseFloat(jumpBtn.dataset.time)); return; }
      const outBtn = e.target.closest('.btn-outcome');
      if (outBtn) {
        const r = state.rallies.find((x) => x.id === Number(outBtn.dataset.id));
        if (r) {
          r.manualOutcome = true;
          r.outcome = r.outcome === outBtn.dataset.val ? 'unknown' : outBtn.dataset.val;
          renderAllAnalytics();
        }
        return;
      }
      const delBtn = e.target.closest('.btn-delete-rally');
      if (delBtn) {
        const id = Number(delBtn.dataset.id);
        state.rallies = state.rallies.filter((x) => x.id !== id);
        renderAllAnalytics();
        showToast(`已刪除回合 #${id}`, 'info');
      }
    });
    el.rallyTableBody.addEventListener('change', (e) => {
      const r = state.rallies.find((x) => x.id === Number(e.target.dataset.id));
      if (!r) return;
      if (e.target.classList.contains('rally-phase-sel')) { r.phase = e.target.value; r.manualPhase = true; }
      else if (e.target.classList.contains('rally-zone-sel')) r.zone = e.target.value;
      else if (e.target.classList.contains('rally-skill-sel')) r.skill = e.target.value;
      else if (e.target.classList.contains('rally-note-input')) r.note = e.target.value;
      renderAllAnalytics();
    });

    // Report Exports
    el.btnRegenerateReport.addEventListener('click', () => { generateReportText(computeMetrics()); showToast('已重新生成最新檢討報告', 'success'); });
    el.btnCopyReport.addEventListener('click', () => {
      navigator.clipboard?.writeText(el.reportTextarea.value)
        .then(() => showToast('已複製檢討筆記到剪貼簿', 'success'))
        .catch(() => showToast('複製失敗，請手動選取文字', 'warn'));
    });
    el.btnDownloadMd.addEventListener('click', exportMarkdown);
    el.btnDownloadCsv.addEventListener('click', exportCSV);

    // Keyboard Shortcuts
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); state.isPlaying ? stopPlayback() : startPlayback(); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); stopPlayback(); jumpToTime(state.currentTime - 1 / 24); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); stopPlayback(); jumpToTime(state.currentTime + 1 / 24); }
      else if (e.code === 'Escape') closeWttModal();
    });
    window.addEventListener('resize', () => { syncStageCanvasSizes(); renderCurrentFrame(); });
  }

  // ==========================================
  // 16. INIT
  // ==========================================
  window.addEventListener('DOMContentLoaded', async () => {
    if (window.lucide && typeof window.lucide.createIcons === 'function') {
      window.lucide.createIcons();
    }
    bindEvents();
    try { await loadWttCatalog(); } catch (_) {}
    try { await loadWttBroadcastDemo(false); } catch (_) {}
  });
})();
