(function () {
  'use strict';

  // ==========================================
  // 1. CONSTANTS & APPLICATION STATE (SpinLab Pro 3.1)
  // ==========================================
  const ZONES = ['正手短', '中路短', '反手短', '正手長', '中路長', '反手長'];
  const SKILLS = ['正手拉弧圈', '反手快撕', '擺短控制', '劈長搶攻', '反手擰拉', '發球直接/搶攻', '防守反擊', '中台對拉', '需 HD 逐格追蹤'];
  const PHASE_META = {
    serve:      { label: '發球搶攻段', color: '#22d3ee', bg: 'rgba(34,211,238,0.22)' },
    receive:    { label: '接發球搶攻段', color: '#fbbf24', bg: 'rgba(251,191,36,0.22)' },
    rally:      { label: '相持段', color: '#34d399', bg: 'rgba(52,211,153,0.22)' },
    unmeasured: { label: '主機位段 (未測板數)', color: '#94a3b8', bg: 'rgba(148,163,184,0.20)' }
  };
  const BASE_DOC_TITLE = 'SpinLab Pro 5.0 — 特寫防假球閘門・雙打4人與ITTF發球輪轉・AI訓練AI工廠・全網賽事雷達';

  const state = {
    mode: 'empty', // 'empty' | 'video' | 'youtube' | 'imported-novideo'
    projectId: null,
    videoSourceMode: 'raw', // 'raw' | 'fixed_table' | category key
    rawStreamUrl: null,
    analysisMode: 'hd_broadcast_ai',
    dataProvenance: null,
    tableOrientation: 'auto',
    videoName: '',
    videoUrl: null,
    uploadedVideoId: null,
    uploadedFile: null,
    youtubeId: null,
    youtubeUrl: null,
    ytPlayer: null,
    ytApiReady: false,
    ytPendingVideoId: null,
    ytScriptRequested: false,

    duration: 0,
    currentTime: 0,
    isPlaying: false,
    playbackRate: 1.0,
    pureDuelOnly: true, // Ultra-fast mode: skip ALL replays, closeups, slow-mo, transitions, and dead gaps!
    lastAutoHopTs: 0,

    isAnalyzing: false,
    cancelAnalysis: false,
    activeJobId: null,

    // Calibration ('table' 4-corner quad | 'scoreboard' rect | null)
    editTarget: null,
    roiDragStart: null,
    editingQuad: null,
    dragCornerIdx: -1,
    roi: { x: 0.28, y: 0.38, w: 0.44, h: 0.28 },
    tableQuad: null,       // [[tl_x,tl_y],[tr_x,tr_y],[br_x,br_y],[bl_x,bl_y]]
    tableNetLine: null,    // [[nt_x,nt_y],[nb_x,nb_y]]
    tableTimeline: [],     // [{t, quad, netLine, roi, confidence, palette}, ...]
    scoreboardRoi: { x: 0.03, y: 0.855, w: 0.28, h: 0.115 },

    // Optional Ultra-Low-Token LLM Co-Pilot (default OFF = 0 Token!)
    llmConfig: null,
    llmDossier: null,
    vlmCalibration: null,
    rallyCollageCache: {}, // rallyId -> dataUrl
    lastVlmReviewRallyKey: '',

    // Match & Perspective
    players: { A: '選手 A', B: '選手 B' },
    perspective: 'A', // 'A' | 'B'
    mainCamCoverage: 0,

    settings: {
      tableOrientation: 'auto',
      maxDuration: 0, // 0 = unlimited full match (30-90+ minutes!)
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
    matchFormat: 'singles',
    matchFormatInfo: null,
    serveRotation: null,
    rallies: [],
    replays: [],
    shots: [],
    scoreEvents: [],
    scoreTimeline: [],
    bounceEvents: [],
    impactEvents: [],
    strokeEvents: [],
    hardwarePlan: null,
    teachingMemory: { playerHandedness: {}, tablePriors: {}, correctionsCount: 0 },
    bounceSummary: { total: 0, short: 0, long: 0 },
    poseTracking: { enabled: false, poseTimeline: [], strokeEvents: [], playerBiomechanics: {} },
    cleanCut: null,
    tacticalAnalytics: null,
    coachingPlaybook: null,
    energySeries: [],
    ballTracks: [],
    userCalibratedTable: false,
    userCalibratedScoreboard: false,
    downloadFallbackReason: null,
    lastTelemetryDomTs: 0,
    lastSeqRallyKey: '',

    // Saved Memory Library & YouTube URL Lookup
    savedProjects: [],
    ytLookupMatch: null,
    ytLookupTimer: null,
    autoSaveTimer: null,
    titleFlashTimer: null,

    // All-Web Multi-Tier Match Catalog & Radar Presets
    wttCatalog: [],
    matchPresets: [],
    activeWttFilter: 'all',

    // SpinLab Pro 5.0: AI Training Factory & Gatekeeper Canvas State
    training: {
      summary: null,
      customModels: null,
      samples: [],
      statusFilter: 'pending',
      categoryFilter: 'all',
      selectedId: null,
      imgObj: null,
      imgUrlLoaded: '',
      dragCornerIdx: -1,
      uploadSlot: 'camera_cls',
      activeTab: false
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
    videoInput: $('video-upload-input'),
    btnUpload: $('btn-upload'),
    projectImportInput: $('project-import-input'),
    btnImportProject: $('btn-import-project'),
    btnExportProject: $('btn-export-project'),

    ytUrlInput: $('youtube-url-input'),
    btnOneclickAnalyze: $('btn-oneclick-analyze'),
    btnOneclickLabel: $('btn-oneclick-label'),
    btnForceReanalyze: $('btn-force-reanalyze'),
    ytMemoryPill: $('yt-memory-pill'),
    ytMemoryText: $('yt-memory-text'),
    btnYtMemoryLoad: $('btn-yt-memory-load'),
    btnYtMemoryRerun: $('btn-yt-memory-rerun'),
    savedProjectsBar: $('saved-projects-bar'),
    savedProjectsList: $('saved-projects-list'),
    quickWttChips: $('quick-wtt-chips'),

    progressBar: $('analysis-progress-bar'),
    progressText: $('analysis-status-text'),
    progressFill: $('analysis-progress-fill'),
    progressPct: $('analysis-progress-pct'),
    btnCancelAnalysis: $('btn-cancel-analysis'),

    completeBanner: $('analysis-complete-banner'),
    completeText: $('analysis-complete-text'),
    btnCompletePureDuel: $('btn-complete-pure-duel'),
    btnCompleteExport: $('btn-complete-export'),
    btnCompleteDismiss: $('btn-complete-dismiss'),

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

    dropzone: $('video-dropzone'),
    stage: $('stage-container'),
    video: $('main-video'),
    ytWrapper: $('yt-player-wrapper'),
    overlayCanvas: $('overlay-canvas'),
    stageEmptyWelcome: $('stage-empty-welcome'),
    btnWelcomeUpload: $('btn-welcome-upload'),
    btnWelcomeWtt: $('btn-welcome-wtt'),
    btnWelcomeImport: $('btn-welcome-import'),
    welcomeRecentWrap: $('welcome-recent-wrap'),
    welcomeRecentList: $('welcome-recent-list'),
    stageLinkVideoBanner: $('stage-link-video-banner'),
    linkVideoTitle: $('link-video-title'),
    btnStageLinkVideo: $('btn-stage-link-video'),
    stageHudTopLeft: $('stage-hud-top-left'),
    uploadHintPill: $('upload-hint-pill'),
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
    btnRoiCancel: $('btn-roi-cancel'),

    // v4.0 / v5.0 Live Right-Side Match Telemetry & Interactive AI Teaching DOM Refs
    liveFormatBadge: $('live-format-badge'),
    liveTableLockBadge: $('live-table-lock-badge'),
    liveHwPlanBadge: $('live-hw-plan-badge'),
    liveLeftCard: $('live-left-card'),
    liveRightCard: $('live-right-card'),
    liveLeftPosLbl: $('live-left-pos-lbl'),
    liveRightPosLbl: $('live-right-pos-lbl'),
    liveLeftServeBadge: $('live-left-serve-badge'),
    liveRightServeBadge: $('live-right-serve-badge'),
    liveServeRuleText: $('live-serve-rule-text'),
    liveServeSlotPill: $('live-serve-slot-pill'),
    liveLeftJersey: $('live-left-jersey'),
    liveRightJersey: $('live-right-jersey'),
    liveLeftName: $('live-left-name'),
    liveRightName: $('live-right-name'),
    liveLeftHand: $('live-left-hand'),
    liveRightHand: $('live-right-hand'),
    liveGamePill: $('live-game-pill'),
    liveSwapTag: $('live-swap-tag'),
    liveBallSpeed: $('live-ball-speed'),
    liveBallSpin: $('live-ball-spin'),
    liveBallZone: $('live-ball-zone'),
    liveBallNetTiming: $('live-ball-net-timing'),
    liveActAName: $('live-act-a-name'),
    liveActBName: $('live-act-b-name'),
    liveActAStance: $('live-act-a-stance'),
    liveActBStance: $('live-act-b-stance'),
    liveActACat: $('live-act-a-cat'),
    liveActBCat: $('live-act-b-cat'),
    liveActATech: $('live-act-a-tech'),
    liveActBTech: $('live-act-b-tech'),
    liveActAMetrics: $('live-act-a-metrics'),
    liveActBMetrics: $('live-act-b-metrics'),
    liveRallyTag: $('live-rally-tag'),
    liveRallyStrokeSeq: $('live-rally-stroke-seq'),
    liveVlmRallyReview: $('live-vlm-rally-review'),
    btnLlmReviewRally: $('btn-llm-review-rally'),
    btnLlmCalibrateOpening: $('btn-llm-calibrate-opening'),
    teachMemorySummary: $('teach-memory-summary'),
    btnTeachTableQuad: $('btn-teach-table-quad'),
    btnTeachFirstServer: $('btn-teach-first-server'),
    btnTeachMatchFormat: $('btn-teach-match-format'),
    lblTeachMatchFormat: $('lbl-teach-match-format'),
    btnTeachFlipA: $('btn-teach-flip-a'),
    btnTeachFlipB: $('btn-teach-flip-b'),
    lblTeachFlipA: $('lbl-teach-flip-a'),
    lblTeachFlipB: $('lbl-teach-flip-b'),
    btnTeachSwapSides: $('btn-teach-swap-sides'),
    btnTeachNonTable: $('btn-teach-non-table'),

    // SpinLab Pro 5.0: Match Radar Presets + AI Training Factory Workbench Refs
    matchPresetChips: $('match-preset-chips'),
    badgeTrainingPending: $('badge-training-pending'),
    onnxStatusCameraCls: $('onnx-status-camera_cls'),
    onnxStatusTablePose: $('onnx-status-table_pose'),
    onnxStatusBallTrack: $('onnx-status-ball_tracknet'),
    trainReadyCameraLbl: $('train-ready-camera-lbl'),
    trainReadyCameraBar: $('train-ready-camera-bar'),
    trainReadyTableLbl: $('train-ready-table-lbl'),
    trainReadyTableBar: $('train-ready-table-bar'),
    trainReadyBallLbl: $('train-ready-ball-lbl'),
    trainReadyBallBar: $('train-ready-ball-bar'),
    onnxUploadInput: $('onnx-upload-input'),
    btnTrainHarvest: $('btn-train-harvest'),
    btnTrainCaptureNow: $('btn-train-capture-now'),
    btnTrainVlmPreverify: $('btn-train-vlm-preverify'),
    btnTrainBatchApprove: $('btn-train-batch-approve'),
    btnTrainExportZip: $('btn-train-export-zip'),
    trainSummaryPill: $('train-summary-pill'),
    trainCategoryFilter: $('train-category-filter'),
    trainSampleList: $('train-sample-list'),
    trainCurTitle: $('train-cur-title'),
    trainCurNote: $('train-cur-note'),
    trainCurStatusBadge: $('train-cur-status-badge'),
    trainingReviewCanvas: $('training-review-canvas'),
    trainCanvasEmpty: $('train-canvas-empty'),
    btnTrainClearBall: $('btn-train-clear-ball'),
    btnTrainDeleteSample: $('btn-train-delete-sample'),
    btnTrainApproveNext: $('btn-train-approve-next'),

    // Optional LLM Co-Pilot Header, Coach Dossier & Settings Modal
    btnOpenLlmModal: $('btn-open-llm-modal'),
    llmHeaderDot: $('llm-header-dot'),
    llmHeaderLabel: $('llm-header-label'),
    btnLlmGenerateDossier: $('btn-llm-generate-dossier'),
    btnOpenLlmFromCoach: $('btn-open-llm-from-coach'),
    llmDossierUsageBadge: $('llm-dossier-usage-badge'),
    llmDossierBody: $('llm-dossier-body'),
    llmModal: $('llm-modal'),
    btnCloseLlmModal: $('btn-close-llm-modal'),
    btnLlmCancel: $('btn-llm-cancel'),
    btnLlmSave: $('btn-llm-save'),
    btnLlmTest: $('btn-llm-test'),
    llmToggleEnabled: $('llm-toggle-enabled'),
    llmProviderSelect: $('llm-provider-select'),
    llmModelSelect: $('llm-model-select'),
    llmModelCustom: $('llm-model-custom'),
    llmBaseUrlWrap: $('llm-baseurl-wrap'),
    llmBaseUrlInput: $('llm-baseurl-input'),
    llmApiKeyInput: $('llm-apikey-input'),
    llmKeyStatus: $('llm-key-status'),
    btnLlmClearKey: $('btn-llm-clear-key'),
    llmAutoCalibrate: $('llm-auto-calibrate'),
    llmUsageTokens: $('llm-usage-tokens'),
    llmUsageCost: $('llm-usage-cost'),
    llmUsageSaved: $('llm-usage-saved'),
    btnLlmResetUsage: $('btn-llm-reset-usage'),
    llmTestStatus: $('llm-test-status'),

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
    btnPrevRally: $('btn-prev-rally'),
    btnNextRally: $('btn-next-rally'),
    btnPureDuelToggle: $('btn-pure-duel-toggle'),
    pureDuelLabel: $('pure-duel-label'),
    btnStepBack: $('btn-step-back'),
    btnStepFwd: $('btn-step-fwd'),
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
    linkVideoInput: $('link-video-input'),
    btnLinkLocalVideo: $('btn-link-local-video'),

    btnCalibrateRoi: $('btn-calibrate-roi'),
    btnCalibrateSb: $('btn-calibrate-sb'),
    selectTableOrientation: $('select-table-orientation'),
    autoIdentityPanel: $('auto-identity-panel'),
    selectMaxDuration: $('select-max-duration'),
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
    overlayTrackStatus: $('overlay-track-status'),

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
    biomechIdentityBar: $('biomech-identity-bar'),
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
  // 3. UTILITIES & COMPLETION NOTIFICATIONS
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
    }, 3600);
  }

  function requestNotificationPermission() {
    try {
      if (typeof Notification !== 'undefined' && Notification.permission === 'default') {
        Notification.requestPermission().catch(() => {});
      }
    } catch (_) {}
  }

  function playCompletionChime() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const now = ctx.currentTime;
      const notes = [
        { freq: 523.25, start: 0.0, dur: 0.22 }, // C5
        { freq: 659.25, start: 0.14, dur: 0.22 }, // E5
        { freq: 783.99, start: 0.28, dur: 0.42 }  // G5
      ];
      notes.forEach((n) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(n.freq, now + n.start);
        gain.gain.setValueAtTime(0.0001, now + n.start);
        gain.gain.exponentialRampToValueAtTime(0.14, now + n.start + 0.025);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + n.start + n.dur);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + n.start);
        osc.stop(now + n.start + n.dur + 0.03);
      });
      setTimeout(() => { try { ctx.close(); } catch (_) {} }, 1100);
    } catch (_) {}
  }

  function stopTitleFlash() {
    if (state.titleFlashTimer) {
      clearInterval(state.titleFlashTimer);
      state.titleFlashTimer = null;
    }
    document.title = BASE_DOC_TITLE;
  }

  function notifyAnalysisComplete(res, { recalled = false } = {}) {
    const ralliesN = (res?.rallies || []).length;
    const replaysN = (res?.replays || []).length;
    const poseN = res?.poseTracking?.poseTimeline?.length || 0;
    const ballN = res?.ballTracks?.length || 0;
    const titleStr = res?.videoName || state.videoName || '比賽影片';
    const cutStr = res?.cleanCut ? ` · 已切出 ${res.cleanCut.cleanDuration}s 純球桌對決檔` : '';
    const summaryLine = recalled
      ? `✨ 已從記憶庫秒載「${titleStr}」：${ralliesN} 回合 · 過濾 ${replaysN} 重播 · 骨架 ${poseN} 格 · 球軌 ${ballN} 點${cutStr}`
      : `✅ 一鍵完整分析完成並已自動記憶！「${titleStr}」：${ralliesN} 回合 · 過濾 ${replaysN} 重播 · 骨架 ${poseN} 格 · 球軌 ${ballN} 點${cutStr}`;

    if (el.completeBanner && el.completeText) {
      el.completeText.textContent = summaryLine;
      el.completeBanner.classList.remove('hidden');
      if (window.lucide && typeof window.lucide.createIcons === 'function') {
        window.lucide.createIcons();
      }
    }

    if (!recalled) {
      playCompletionChime();
      // Flash window title until user focuses back
      stopTitleFlash();
      let tick = 0;
      state.titleFlashTimer = setInterval(() => {
        document.title = tick % 2 === 0 ? `✅ 分析完成 (${ralliesN}回合) — SpinLab Pro 4.0` : BASE_DOC_TITLE;
        tick++;
        if (tick >= 24) stopTitleFlash();
      }, 900);

      // Native desktop / browser notification
      try {
        if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
          const n = new Notification('SpinLab Pro 4.0 — 整場完整分析完成！', {
            body: `${titleStr}：辨識 ${ralliesN} 回合、排除 ${replaysN} 重播、骨架 ${poseN} 格、球軌 ${ballN} 點。點擊立即回看純球桌對決！`
          });
          n.onclick = () => {
            try { window.focus(); } catch (_) {}
            n.close();
          };
        }
      } catch (_) {}
    }
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    const d = Math.floor((sec % 1) * 10);
    if (h > 0) {
      return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${d}`;
    }
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${d}`;
  }

  function formatDurShort(sec) {
    if (!sec) return '';
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    if (h > 0) {
      return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    }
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
    if (state.tableOrientation === 'horizontal_wtt' || state.tableOrientation === 'vertical_club') {
      return state.tableOrientation;
    }
    const visRatio = (Math.max(0.05, state.roi.w) * 16) / Math.max(0.05, state.roi.h * 9);
    return visRatio >= 2.20 ? 'horizontal_wtt' : 'vertical_club';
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

  function updateOneClickButtonsUI() {
    const hasLoaded = state.mode !== 'empty';
    const hasMemoryHit = !!state.ytLookupMatch;
    if (el.btnForceReanalyze) {
      el.btnForceReanalyze.classList.toggle('hidden', !hasLoaded && !hasMemoryHit);
    }
    if (el.btnOneclickLabel && !state.isAnalyzing) {
      if (hasMemoryHit) {
        el.btnOneclickLabel.textContent = '秒載已記憶分析';
      } else if (state.mode === 'video' && (state.uploadedFile || state.uploadedVideoId)) {
        el.btnOneclickLabel.textContent = '重新完整分析';
      } else {
        el.btnOneclickLabel.textContent = '一鍵完整分析';
      }
    }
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
    el.sbNameA.textContent = state.players.A || '選手 A';
    el.sbNameB.textContent = state.players.B || '選手 B';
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
    return !!(getActiveCategoryTrack() && state.mode === 'video');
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
    if (track && track.totalDuration > 0 && state.mode === 'video') {
      return track.totalDuration;
    }
    return state.duration;
  }

  function hasFixedTableCutAvailable() {
    if (!state.cleanCut || state.mode !== 'video') return false;
    const tracks = state.cleanCut.categoryTracks || [];
    return !!(tracks.find((t) => t.key === 'fixed_table' && t.available) || state.cleanCut.streamUrl);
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
    const canShow = !!(cc && (cc.streamUrl || availTracks.length > 0) && state.mode === 'video');
    if (el.cleanCutBar) {
      el.cleanCutBar.classList.toggle('hidden', !canShow);
    }
    if (!canShow) {
      if (el.btnAuditDownloadZip) el.btnAuditDownloadZip.classList.add('hidden');
      if (el.categoryVaultGrid) el.categoryVaultGrid.innerHTML = '';
      if (el.cleanCutSegmentsList) {
        el.cleanCutSegmentsList.innerHTML = '<div class="col-span-full text-slate-500 py-3">尚未產生視角分類切割檔（上傳本機影片或執行 YouTube 一鍵完整分析即自動產出 6 大視角分類 MP4）</div>';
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
        : `已自動分門別類切割合併 ${availTracks.length || 1} 種視角 MP4 · 純球桌對決 ${cc.cleanDuration}s / 原片 ${cc.rawDuration}s`;
    }
    if (el.cleanCutUseHint) {
      el.cleanCutUseHint.textContent = activeTrack?.analysisUse
        ? `精準分析用途：${activeTrack.analysisUse}`
        : '點上方任意視角按鈕可直接切換播放該分類的連續合併 MP4，或一鍵下載全部分類 ZIP';
    }

    // 3. Render 6-Category Multi-Angle Vault Cards in Audit Tab
    if (el.cleanCutCardDesc) {
      el.cleanCutCardDesc.textContent = `原片 ${cc.rawDuration}s 已依鏡頭視角與運鏡特性自動分門別類切割合併為 ${availTracks.length || 1} 個獨立 MP4 檔案（固定球桌對決保留 ${cc.cleanDuration}s，其餘發球平視／斜面／重播／運鏡／特寫各自歸檔儲存）`;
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

  function switchVideoSource(targetMode, seekRawT = null, { silent = false } = {}) {
    const normMode = targetMode === 'clean' ? 'fixed_table' : targetMode;
    let destTrack = null;
    if (normMode !== 'raw') {
      const tracks = state.cleanCut?.categoryTracks || [];
      destTrack = tracks.find((t) => t.key === normMode && t.available);
      if (!destTrack && normMode === 'fixed_table' && state.cleanCut?.streamUrl) {
        destTrack = {
          key: 'fixed_table', code: '01', label: '固定球桌主視角', shortLabel: '固定球桌',
          streamUrl: state.cleanCut.streamUrl, totalDuration: state.cleanCut.cleanDuration,
          segments: state.cleanCut.segments || [], available: true
        };
      }
      if (!destTrack) {
        if (!silent) showToast('此視角分類在本片尚未產生可播放檔案', 'warn');
        return false;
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
    if (!silent) {
      showToast(
        destTrack
          ? `已切換至「${destTrack.code || ''} ${destTrack.label}」（${destTrack.totalDuration}s，共 ${destTrack.segmentCount || destTrack.segments?.length || 1} 段合併）`
          : '已切回「原始完整影片」',
        'info'
      );
    }
    return true;
  }

  function renderProvenanceBanner() {
    if (!el.provenanceBanner) return;
    if (state.mode === 'empty') {
      el.provenanceBanner.classList.add('hidden');
      return;
    }
    const prov = state.dataProvenance;
    const bs = state.bounceSummary || { total: 0, short: 0, long: 0 };
    const poseOn = !!(state.poseTracking && state.poseTracking.enabled);
    const bioA = state.poseTracking?.playerBiomechanics?.A;
    const bioB = state.poseTracking?.playerBiomechanics?.B;
    const orientZh = getResolvedOrientation() === 'horizontal_wtt' ? 'WTT 橫向左右視角' : '自拍直向上下視角';

    el.provenanceBanner.classList.remove('hidden');
    if (el.btnProvenanceUpgradeHd) el.btnProvenanceUpgradeHd.classList.add('hidden');
    if (el.btnLinkLocalVideo) el.btnLinkLocalVideo.classList.add('hidden');

    if (state.mode === 'imported-novideo') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-cyan-500/40 bg-cyan-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-cyan-500/20 text-cyan-300 shrink-0';
      el.provenanceBadge.textContent = '已匯入分析檔（可立即檢視時間點與戰術統計）';
      const poseCnt = state.poseTracking?.poseTimeline?.length || 0;
      const ballCnt = state.ballTracks?.length || 0;
      el.provenanceText.textContent = `共載入 ${state.rallies.length} 回合、骨架 ${poseCnt} 格、球軌 ${ballCnt} 點。點擊右側可關聯本機原始影片同步播放疊加畫面！`;
      if (el.btnLinkLocalVideo) el.btnLinkLocalVideo.classList.remove('hidden');
    } else if (prov === 'hd_25fps_pose_racket_measured' || prov === 'hd_25fps_ball_tracking') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-emerald-500/35 bg-emerald-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-emerald-500/20 text-emerald-300 shrink-0';
      el.provenanceBadge.textContent = poseOn ? 'v5.0 防特寫球桌閘門 ＋ 25fps 球軌 ＋ 9 技骨架實測' : 'v5.0 防特寫球桌閘門 ＋ 25fps 球軌實測';
      const poseTxt = poseOn
        ? `｜RTMO-s 骨架覆蓋率 ${bioA?.poseCoveragePct ?? 0}% / ${bioB?.poseCoveragePct ?? 0}%`
        : '';
      const cutTxt = state.cleanCut ? `｜純球桌對決檔 ${state.cleanCut.cleanDuration}s` : '';
      el.provenanceText.textContent = `球桌座標：${orientZh}｜實測 ${bs.total} 次著台彈跳（${bs.short} 短 / ${bs.long} 長）${poseTxt}${cutTxt}`;
      if (state.mode === 'youtube' && state.youtubeUrl && el.btnProvenanceUpgradeHd) {
        el.btnProvenanceUpgradeHd.classList.remove('hidden');
      }
    } else if (prov === 'prescan_camera_only') {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-amber-500/40 bg-amber-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-amber-500/20 text-amber-300 shrink-0';
      el.provenanceBadge.textContent = 'YouTube 時間軸模式（串流受限，已啟用純對決自動跳轉）';
      const fbWhy = state.downloadFallbackReason
        ? `（串流受限原因：${state.downloadFallbackReason.slice(0, 72)}）`
        : '';
      el.provenanceText.textContent = `已辨識實戰與重播時間點並可開啟「只看正中球桌對決」快看${fbWhy}；若需疊加骨架與 25fps 球軌，請點右側重試 HD 下載或上傳本機 MP4。`;
      if (state.youtubeUrl && el.btnProvenanceUpgradeHd) el.btnProvenanceUpgradeHd.classList.remove('hidden');
    } else {
      el.provenanceBanner.className = 'rounded-xl px-3.5 py-2 border border-cyan-500/35 bg-cyan-500/10 text-xs flex flex-wrap items-center justify-between gap-2';
      el.provenanceBadge.className = 'px-2 py-0.5 rounded-md font-bold text-[11px] bg-cyan-500/20 text-cyan-300 shrink-0';
      el.provenanceBadge.textContent = poseOn ? 'HD 視覺＋RTMO-s 骨架實測' : 'HD 視覺分析完成';
      const poseCnt = state.poseTracking?.poseTimeline?.length || 0;
      const ballCnt = state.ballTracks?.length || 0;
      el.provenanceText.textContent = `球桌座標：${orientZh}｜已實測骨架 ${poseCnt} 格、球體軌跡 ${ballCnt} 點，已完成計分板 OCR 與 AI 重播過濾。`;
    }
  }

  function updateOverlayTrackStatusPill() {
    if (!el.overlayTrackStatus) return;
    if (state.mode === 'empty') {
      el.overlayTrackStatus.className = 'text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 text-slate-400 border border-slate-800';
      el.overlayTrackStatus.textContent = '待命';
      return;
    }
    const poseCnt = state.poseTracking?.poseTimeline?.length || 0;
    const ballCnt = state.ballTracks?.length || 0;
    const bounceCnt = state.bounceEvents?.length || 0;
    if (poseCnt > 0 || ballCnt > 0) {
      el.overlayTrackStatus.className = 'text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/35';
      el.overlayTrackStatus.textContent = `骨架 ${poseCnt}格 · 球軌 ${ballCnt}點${bounceCnt ? ` · 彈跳 ${bounceCnt}` : ''}`;
    } else if (state.dataProvenance === 'prescan_camera_only') {
      el.overlayTrackStatus.className = 'text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/35';
      el.overlayTrackStatus.textContent = '時間軸模式（需 HD MP4 疊加骨架）';
    } else {
      el.overlayTrackStatus.className = 'text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 text-slate-400 border border-slate-800';
      el.overlayTrackStatus.textContent = '尚未偵測到骨架/球軌';
    }
  }

  function roiToDefaultQuad(roi, orient) {
    const x = roi?.x ?? 0.34, y = roi?.y ?? 0.41, w = roi?.w ?? 0.32, h = roi?.h ?? 0.22;
    const taper = orient === 'horizontal_wtt' ? 0.08 : 0.14;
    return [
      [+(x + w * taper).toFixed(4), +y.toFixed(4)],
      [+(x + w * (1 - taper)).toFixed(4), +y.toFixed(4)],
      [+(x + w).toFixed(4), +(y + h).toFixed(4)],
      [+x.toFixed(4), +(y + h).toFixed(4)]
    ];
  }

  function quadToRoi(quad) {
    const xs = quad.map((p) => p[0]);
    const ys = quad.map((p) => p[1]);
    const x0 = Math.max(0, Math.min(...xs));
    const x1 = Math.min(1, Math.max(...xs));
    const y0 = Math.max(0, Math.min(...ys));
    const y1 = Math.min(1, Math.max(...ys));
    return { x: +x0.toFixed(4), y: +y0.toFixed(4), w: +Math.max(0.05, x1 - x0).toFixed(4), h: +Math.max(0.04, y1 - y0).toFixed(4) };
  }

  function defaultNetFromQuad(quad, orient) {
    const [tl, tr, br, bl] = quad;
    if (orient === 'horizontal_wtt') {
      return [
        [+((tl[0] + tr[0]) * 0.5).toFixed(4), +((tl[1] + tr[1]) * 0.5).toFixed(4)],
        [+((bl[0] + br[0]) * 0.5).toFixed(4), +((bl[1] + br[1]) * 0.5).toFixed(4)]
      ];
    }
    return [
      [+((tl[0] + bl[0]) * 0.5).toFixed(4), +((tl[1] + bl[1]) * 0.5).toFixed(4)],
      [+((tr[0] + br[0]) * 0.5).toFixed(4), +((tr[1] + br[1]) * 0.5).toFixed(4)]
    ];
  }

  function getTableStateAt(t) {
    const orient = getResolvedOrientation();
    if (state.editTarget === 'table' && state.editingQuad && state.editingQuad.length === 4) {
      return {
        quad: state.editingQuad,
        netLine: defaultNetFromQuad(state.editingQuad, orient),
        confidence: 1.0,
        palette: 'editing'
      };
    }
    const tl = state.tableTimeline;
    if (tl && tl.length) {
      let lo = 0, hi = tl.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (tl[mid].t < t) lo = mid + 1;
        else hi = mid;
      }
      const f1 = tl[lo];
      const f0 = lo > 0 ? tl[lo - 1] : f1;
      const span = f1.t - f0.t;
      if (span > 0.001 && span <= 2.5 && t >= f0.t && t <= f1.t && f0.quad && f1.quad) {
        const alpha = Math.max(0, Math.min(1, (t - f0.t) / span));
        const q = f0.quad.map((p, idx) => [
          p[0] + (f1.quad[idx][0] - p[0]) * alpha,
          p[1] + (f1.quad[idx][1] - p[1]) * alpha
        ]);
        const net = (f0.netLine && f1.netLine)
          ? f0.netLine.map((p, idx) => [
              p[0] + (f1.netLine[idx][0] - p[0]) * alpha,
              p[1] + (f1.netLine[idx][1] - p[1]) * alpha
            ])
          : defaultNetFromQuad(q, orient);
        return { quad: q, netLine: net, confidence: f1.confidence ?? 0.85, palette: f1.palette || 'tracked' };
      }
      const nearest = Math.abs(t - f0.t) <= Math.abs(t - f1.t) ? f0 : f1;
      if (nearest && nearest.quad) {
        return {
          quad: nearest.quad,
          netLine: nearest.netLine || defaultNetFromQuad(nearest.quad, orient),
          confidence: nearest.confidence ?? 0.8,
          palette: nearest.palette || 'tracked'
        };
      }
    }
    const q = (state.tableQuad && state.tableQuad.length === 4) ? state.tableQuad : roiToDefaultQuad(state.roi, orient);
    return {
      quad: q,
      netLine: state.tableNetLine || defaultNetFromQuad(q, orient),
      confidence: state.tableQuad ? 0.8 : 0.5,
      palette: state.tableQuad ? 'static_quad' : 'default_roi'
    };
  }

  function updateTeachingMemorySummaryUI() {
    const mem = state.teachingMemory || {};
    const pCnt = Object.keys(mem.playerHandedness || {}).length;
    const tCnt = Object.keys(mem.tablePriors || {}).length;
    if (el.teachMemorySummary) {
      el.teachMemorySummary.textContent = `記憶庫：${pCnt} 選手 / ${tCnt} 球桌`;
    }
    const pA = (state.players?.A || 'A').slice(0, 10);
    const pB = (state.players?.B || 'B').slice(0, 10);
    const bioA = state.poseTracking?.playerBiomechanics?.A;
    const bioB = state.poseTracking?.playerBiomechanics?.B;
    const hA = bioA?.dominantHand === 'left' ? '左' : '右';
    const hB = bioB?.dominantHand === 'left' ? '左' : '右';
    if (el.lblTeachFlipA) el.lblTeachFlipA.textContent = `✋ ${pA}(${hA})⇄改`;
    if (el.lblTeachFlipB) el.lblTeachFlipB.textContent = `✋ ${pB}(${hB})⇄改`;
  }

  async function loadHealthAndTeachingMemory() {
    try {
      const resp = await fetch('/api/health');
      if (resp.ok) {
        const h = await resp.json();
        if (h.hardware && el.liveHwPlanBadge && !state.hardwarePlan) {
          el.liveHwPlanBadge.textContent = `⚡ ${h.hardware.label}`;
        }
      }
    } catch (_) {}
    try {
      const resp = await fetch('/api/teaching-memory');
      if (resp.ok) {
        state.teachingMemory = await resp.json();
        updateTeachingMemorySummaryUI();
      }
    } catch (_) {}
  }

  async function sendTeachAction(payload) {
    if (!state.projectId) {
      showToast('請先完成或載入一個分析專案，即可一鍵教 AI 修正與記憶！', 'warn');
      return null;
    }
    try {
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.projectId)}/teach`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'AI 教學修正失敗');
      }
      const data = await resp.json();
      if (data.teachingMemory) state.teachingMemory = data.teachingMemory;
      if (data.trainingSummary) {
        state.training.summary = data.trainingSummary;
        renderTrainingSummaryUI();
      }
      if (data.result) {
        const keepTime = state.currentTime;
        applyAnalysisResult(data.result, { autoPureDuel: false, preserveTime: true });
        state.currentTime = keepTime;
        renderCurrentFrame();
      }
      updateTeachingMemorySummaryUI();
      showToast(data.message || '🎓 AI 已學會並立即套用修正！', 'success');
      return data;
    } catch (err) {
      showToast(`教學修正失敗：${err.message}`, 'error');
      return null;
    }
  }

  function applyAnalysisResult(res, { autoPureDuel = false, preserveTime = false } = {}) {
    if (!res) return;
    if (res.projectId) state.projectId = res.projectId;
    if (res.videoId) state.uploadedVideoId = res.videoId;
    if (res.videoName) state.videoName = res.videoName;
    state.matchFormat = res.matchFormat || 'singles';
    state.matchFormatInfo = res.matchFormatInfo || null;
    state.serveRotation = res.serveRotation || null;
    state.analysisMode = res.analysisMode || 'hd_broadcast_ai';
    state.dataProvenance = res.dataProvenance || (res.analysisMode === 'youtube_storyboard_ai' ? 'prescan_camera_only' : 'hd_pass1_coarse');
    state.downloadFallbackReason = res.downloadFallbackReason || null;
    if (res.tableOrientation) state.tableOrientation = res.tableOrientation;
    if (res.duration && res.duration > 0) state.duration = res.duration;
    if (res.players) state.players = res.players;
    if (res.tableRoi) state.roi = res.tableRoi;
    state.tableQuad = res.tableQuad || (res.tableRoi ? roiToDefaultQuad(res.tableRoi, res.tableOrientation || 'horizontal_wtt') : null);
    state.tableNetLine = res.tableNetLine || (state.tableQuad ? defaultNetFromQuad(state.tableQuad, res.tableOrientation || 'horizontal_wtt') : null);
    state.tableTimeline = res.tableTimeline || [];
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
    state.poseTracking = res.poseTracking || { enabled: false, poseTimeline: [], strokeEvents: [], playerBiomechanics: {} };
    state.strokeEvents = res.strokeEvents || state.poseTracking.strokeEvents || [];
    state.hardwarePlan = res.hardwarePlan || state.poseTracking.hardwarePlan || null;
    state.bounceSummary = res.bounceSummary || {
      total: state.bounceEvents.length,
      short: state.bounceEvents.filter((b) => b.isShort).length,
      long: state.bounceEvents.filter((b) => !b.isShort).length
    };
    state.cleanCut = res.cleanCut || null;
    state.tacticalAnalytics = res.tacticalAnalytics || null;
    state.coachingPlaybook = res.coachingPlaybook || null;
    state.llmDossier = res.llmDossier || null;
    state.vlmCalibration = res.vlmCalibration || null;
    state.energySeries = res.energySeries || [];
    state.ballTracks = res.ballTracks || [];
    state.lastSeqRallyKey = '';
    state.lastVlmReviewRallyKey = '';
    renderLLMDossier();

    if (state.hardwarePlan && el.liveHwPlanBadge) {
      el.liveHwPlanBadge.textContent = `⚡ ${state.hardwarePlan.summary}`;
    }
    if (el.lblTeachMatchFormat) {
      el.lblTeachMatchFormat.textContent = state.matchFormat === 'doubles' ? '👥 切換單打' : '👥 切換雙打';
    }

    if (!state.cleanCut) state.videoSourceMode = 'raw';

    // Pick best initial timestamp where BOTH skeleton & ball are actively visible!
    const firstPoseT = state.poseTracking?.poseTimeline?.[0]?.t;
    const firstBallT = state.ballTracks?.[0]?.t;
    const firstRallyT = state.rallies?.[0]?.start;
    const bestStartRawT = firstPoseT != null && firstBallT != null
      ? Math.max(firstPoseT, Math.min(firstBallT + 0.15, firstPoseT + 0.6))
      : (firstPoseT ?? firstBallT ?? firstRallyT ?? 0);

    renderCleanCutUI();
    renderProvenanceBanner();
    updateOverlayTrackStatusPill();
    updatePerspectiveUI();
    updateOneClickButtonsUI();
    updateTeachingMemorySummaryUI();
    syncStageCanvasSizes();
    renderAllAnalytics();

    if (preserveTime) {
      renderCurrentFrame();
      return;
    }

    // Auto-switch into ultra-fast Pure Center-Table Duel cut MP4 when enabled & available!
    if (autoPureDuel && state.pureDuelOnly && hasFixedTableCutAvailable()) {
      switchVideoSource('fixed_table', bestStartRawT, { silent: true });
      return;
    }

    // Otherwise auto-seek HTML5 video straight to the first frame with active skeleton + ball!
    if (state.mode === 'video' && bestStartRawT > 0.25 && (el.video.currentTime || 0) < 0.35) {
      const doInitSeek = () => {
        syncStageCanvasSizes();
        try { el.video.currentTime = bestStartRawT; } catch (_) {}
        state.currentTime = bestStartRawT;
        renderCurrentFrame();
      };
      if (el.video.readyState >= 1) doInitSeek();
      else el.video.addEventListener('loadedmetadata', doInitSeek, { once: true });
    } else if (bestStartRawT > 0) {
      state.currentTime = bestStartRawT;
    }
    renderCurrentFrame();
  }

  // ==========================================
  // 7. PERSISTENT MEMORY LIBRARY, YOUTUBE-URL AUTO-RECALL & EXPORT/IMPORT (.spinlab.json)
  // ==========================================
  function switchStageVisibility(mode) {
    el.video.classList.toggle('hidden', mode !== 'video');
    el.ytWrapper.classList.toggle('hidden', mode !== 'youtube');
    if (el.stageEmptyWelcome) el.stageEmptyWelcome.classList.toggle('hidden', mode !== 'empty');
    if (el.stageLinkVideoBanner) el.stageLinkVideoBanner.classList.toggle('hidden', mode !== 'imported-novideo');
    if (el.stageHudTopLeft) el.stageHudTopLeft.classList.toggle('hidden', mode !== 'video');
    if (el.uploadHintPill) {
      const showPill = mode === 'video';
      el.uploadHintPill.classList.toggle('hidden', !showPill);
      el.uploadHintPill.classList.toggle('sm:flex', showPill);
    }
    updateOneClickButtonsUI();
  }

  async function loadSavedProjects() {
    try {
      const resp = await fetch('/api/projects');
      if (!resp.ok) return;
      const data = await resp.json();
      state.savedProjects = data.projects || [];
      renderSavedProjectsBar();
    } catch (_) {}
  }

  function renderSavedProjectsBar() {
    const list = state.savedProjects || [];
    if (el.savedProjectsBar) {
      el.savedProjectsBar.classList.toggle('hidden', list.length === 0);
    }
    if (el.savedProjectsList) {
      el.savedProjectsList.innerHTML = list.map((p) => {
        const isActive = state.projectId === p.projectId;
        const badge = p.youtubeId
          ? '<span class="px-1 py-0.2 rounded bg-rose-500/20 text-rose-300 text-[9px] font-bold">YT</span>'
          : p.sourceType === 'imported'
            ? '<span class="px-1 py-0.2 rounded bg-amber-500/20 text-amber-300 text-[9px] font-bold">匯入</span>'
            : '<span class="px-1 py-0.2 rounded bg-cyan-500/20 text-cyan-300 text-[9px] font-bold">本機</span>';
        const mp4Dot = p.hasLocalMp4
          ? '<span class="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" title="已快取本機影片與骨架"></span>'
          : '<span class="w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0" title="僅含時間軸紀錄"></span>';
        const cls = isActive
          ? 'inline-flex items-center gap-1.5 pl-2 pr-1 py-1 rounded-md text-[11px] font-semibold bg-emerald-500/20 text-emerald-200 border border-emerald-400/60 shrink-0'
          : 'inline-flex items-center gap-1.5 pl-2 pr-1 py-1 rounded-md text-[11px] font-medium bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700/90 hover:border-emerald-500/50 transition shrink-0';
        return `
          <div class="${cls}">
            <button type="button" class="btn-load-saved-proj inline-flex items-center gap-1.5 cursor-pointer max-w-[230px]" data-pid="${escapeHtml(p.projectId)}" title="${escapeHtml(p.title)}（${p.rallyCount || 0} 回合 · ${p.analyzedAt || ''}）">
              ${mp4Dot}
              ${badge}
              <span class="truncate">${escapeHtml(p.title)}</span>
              <span class="text-[10px] font-mono text-slate-400 shrink-0">${p.rallyCount || 0}球</span>
            </button>
            <button type="button" class="btn-del-saved-proj p-0.5 rounded text-slate-500 hover:text-rose-400 hover:bg-rose-500/15 cursor-pointer" data-pid="${escapeHtml(p.projectId)}" title="從記憶庫移除">×</button>
          </div>
        `;
      }).join('');
    }

    if (el.welcomeRecentWrap && el.welcomeRecentList) {
      const top = list.slice(0, 4);
      el.welcomeRecentWrap.classList.toggle('hidden', top.length === 0);
      el.welcomeRecentList.innerHTML = top.map((p) => `
        <button type="button" class="btn-load-saved-proj inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-900/95 hover:bg-slate-800 text-emerald-200 border border-emerald-500/35 transition cursor-pointer max-w-[240px]" data-pid="${escapeHtml(p.projectId)}">
          <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0"></span>
          <span class="truncate">${escapeHtml(p.title)}</span>
          <span class="font-mono text-[10px] text-slate-400 shrink-0">${p.rallyCount || 0}回合</span>
        </button>
      `).join('');
    }
  }

  function hydrateLoadedProject(project, res, { fromImport = false, recalled = true } = {}) {
    stopPlayback();
    if (!res) return;

    const pid = project?.projectId || res.projectId || null;
    const ytId = project?.youtubeId || res.youtube?.id || extractYouTubeId(project?.youtubeUrl || res.youtube?.url || '');
    const ytUrl = project?.youtubeUrl || res.youtube?.url || (ytId ? `https://www.youtube.com/watch?v=${ytId}` : null);

    state.projectId = pid;
    state.youtubeId = ytId || null;
    state.youtubeUrl = ytUrl || null;
    state.uploadedVideoId = project?.videoId || res.videoId || null;
    state.uploadedFile = null;
    state.videoName = res.videoName || project?.title || (ytId ? `YouTube (${ytId})` : '分析專案');
    state.videoSourceMode = 'raw';
    state.userCalibratedTable = false;
    state.userCalibratedScoreboard = false;
    state.ytLookupMatch = null;
    if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');
    if (ytUrl && el.ytUrlInput) el.ytUrlInput.value = ytUrl;

    if (res.downloadedMp4 && res.streamUrl) {
      state.mode = 'video';
      state.rawStreamUrl = res.streamUrl;
      switchStageVisibility('video');
      el.video.setAttribute('data-active-src', res.streamUrl);
      el.video.src = res.streamUrl;
      el.video.load();
      el.filenameLabel.textContent = state.videoName;
      setModeBadge(fromImport ? '已匯入分析檔（本機影片已自動連結）' : (ytId ? 'YouTube 已記憶秒載 · 完整實測' : '本機分析記憶秒載'), 'emerald');
      applyAnalysisResult(res, { autoPureDuel: true });
    } else if (ytId) {
      state.mode = 'youtube';
      state.rawStreamUrl = null;
      switchStageVisibility('youtube');
      mountYouTubePlayer(ytId);
      el.filenameLabel.textContent = state.videoName;
      setModeBadge(fromImport ? '已匯入 YouTube 時間點（純對決快看就緒）' : 'YouTube 時間軸記憶秒載', 'rose');
      applyAnalysisResult(res, { autoPureDuel: false });
    } else {
      state.mode = 'imported-novideo';
      state.rawStreamUrl = null;
      switchStageVisibility('imported-novideo');
      if (el.linkVideoTitle) {
        el.linkVideoTitle.textContent = `已匯入「${state.videoName}」：共 ${(res.rallies || []).length} 個回合時間點與完整統計！`;
      }
      el.filenameLabel.textContent = state.videoName;
      setModeBadge('已匯入分析檔（可檢視時間點或關聯影片）', 'amber');
      applyAnalysisResult(res, { autoPureDuel: false });
    }

    renderSavedProjectsBar();
    notifyAnalysisComplete(res, { recalled });
  }

  async function loadSavedProjectById(projectId) {
    if (!projectId) return;
    try {
      const resp = await fetch(`/api/projects/${encodeURIComponent(projectId)}`);
      if (!resp.ok) throw new Error('讀取記憶庫專案失敗');
      const data = await resp.json();
      hydrateLoadedProject(data.project, data.result, { fromImport: false, recalled: true });
      showToast(`已從記憶庫秒載「${data.project?.title || projectId}」（${(data.result?.rallies || []).length} 回合）`, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  async function deleteSavedProject(projectId) {
    if (!projectId) return;
    try {
      await fetch(`/api/projects/${encodeURIComponent(projectId)}`, { method: 'DELETE' });
      if (state.projectId === projectId) state.projectId = null;
      if (state.ytLookupMatch?.project?.projectId === projectId) {
        state.ytLookupMatch = null;
        if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');
      }
      await loadSavedProjects();
      updateOneClickButtonsUI();
      showToast('已從已分析記憶庫移除紀錄', 'info');
    } catch (err) {
      showToast(`刪除紀錄失敗：${err.message}`, 'error');
    }
  }

  async function checkYouTubeUrlMemory(rawInput) {
    const vid = extractYouTubeId(rawInput);
    if (!vid) {
      state.ytLookupMatch = null;
      if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');
      updateOneClickButtonsUI();
      return null;
    }
    try {
      const resp = await fetch(`/api/projects/lookup?url=${encodeURIComponent(rawInput)}`);
      if (!resp.ok) return null;
      const data = await resp.json();
      if (data.found && data.project) {
        state.ytLookupMatch = data;
        if (el.ytMemoryText) {
          const p = data.project;
          const mp4Tag = p.hasLocalMp4 ? '含本機HD影片＋骨架' : '含全部回合時間點';
          const isPartial = p.analyzedEnd && p.duration && p.analyzedEnd < p.duration - 15;
          if (isPartial) {
            el.ytMemoryText.textContent = `已記憶「${p.title}」（舊版僅分析前 ${formatDurShort(p.analyzedEnd)} / ${formatDurShort(p.duration)}，共 ${p.rallyCount || 0} 回合 — 按「強制重新分析」可補跑整場！）`;
          } else {
            el.ytMemoryText.textContent = `已記憶「${p.title}」（${p.rallyCount || 0} 回合 · ${p.poseFrames || 0} 骨架格 · ${mp4Tag}），免重算即可秒載！`;
          }
        }
        if (el.ytMemoryPill) el.ytMemoryPill.classList.remove('hidden');
        updateOneClickButtonsUI();
        return data;
      }
    } catch (_) {}
    state.ytLookupMatch = null;
    if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');
    updateOneClickButtonsUI();
    return null;
  }

  function scheduleAutoSaveProject() {
    if (!state.projectId) return;
    if (state.autoSaveTimer) clearTimeout(state.autoSaveTimer);
    state.autoSaveTimer = setTimeout(async () => {
      try {
        await fetch(`/api/projects/${encodeURIComponent(state.projectId)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            rallies: state.rallies,
            replays: state.replays,
            players: state.players,
            tableRoi: state.roi,
            scoreboardRoi: state.scoreboardRoi,
            tableOrientation: state.tableOrientation,
            videoName: state.videoName
          })
        });
        loadSavedProjects();
      } catch (_) {}
    }, 650);
  }

  async function exportProjectJson() {
    if (state.mode === 'empty' && !state.rallies.length) {
      showToast('目前尚無已分析的賽事可匯出，請先執行一鍵完整分析！', 'warn');
      return;
    }
    if (state.projectId) {
      // Flush any unsaved manual edits first before downloading from backend
      if (state.autoSaveTimer) {
        clearTimeout(state.autoSaveTimer);
        state.autoSaveTimer = null;
        try {
          await fetch(`/api/projects/${encodeURIComponent(state.projectId)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              rallies: state.rallies,
              replays: state.replays,
              players: state.players,
              tableRoi: state.roi,
              scoreboardRoi: state.scoreboardRoi,
              tableOrientation: state.tableOrientation,
              videoName: state.videoName
            })
          });
        } catch (_) {}
      }
      const a = document.createElement('a');
      a.href = `/api/projects/${encodeURIComponent(state.projectId)}/export`;
      a.download = `SpinLabPro_${state.projectId}.spinlab.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      showToast('已一鍵匯出 .spinlab.json 完整分析檔（下次匯入直接看全部時間點與數據！）', 'success');
      return;
    }
    // Client-side fallback packaging
    const pkg = {
      schema: 'spinlab-pro-project',
      schemaVersion: '3.1',
      exportedAt: new Date().toISOString(),
      project: {
        projectId: state.projectId || 'local_export',
        youtubeId: state.youtubeId,
        youtubeUrl: state.youtubeUrl,
        videoId: state.uploadedVideoId,
        title: state.videoName || 'SpinLab分析紀錄'
      },
      result: {
        videoName: state.videoName,
        duration: state.duration,
        players: state.players,
        tableRoi: state.roi,
        scoreboardRoi: state.scoreboardRoi,
        tableOrientation: state.tableOrientation,
        dataProvenance: state.dataProvenance,
        mainCamCoverage: state.mainCamCoverage,
        rallies: state.rallies,
        replays: state.replays,
        shots: state.shots,
        scoreEvents: state.scoreEvents,
        scoreTimeline: state.scoreTimeline,
        bounceEvents: state.bounceEvents,
        impactEvents: state.impactEvents,
        bounceSummary: state.bounceSummary,
        poseTracking: state.poseTracking,
        tacticalAnalytics: state.tacticalAnalytics,
        coachingPlaybook: state.coachingPlaybook,
        energySeries: state.energySeries,
        ballTracks: state.ballTracks,
        youtube: state.youtubeId ? { id: state.youtubeId, url: state.youtubeUrl, title: state.videoName } : undefined
      }
    };
    downloadFile('SpinLabPro_export.spinlab.json', JSON.stringify(pkg, null, 2), 'application/json;charset=utf-8;');
    showToast('已一鍵匯出 .spinlab.json 完整分析檔！', 'success');
  }

  async function importProjectFile(file) {
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append('file', file);
      const resp = await fetch('/api/projects/import', { method: 'POST', body: fd });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '匯入分析檔失敗，請確認檔案為 .spinlab.json');
      }
      const data = await resp.json();
      await loadSavedProjects();
      hydrateLoadedProject(data.project, data.result, { fromImport: true, recalled: true });
      const rCnt = (data.result?.rallies || []).length;
      showToast(`匯入成功並已加入記憶庫！載入「${data.project?.title}」共 ${rCnt} 個實戰回合時間點！`, 'success');
    } catch (err) {
      showToast(`匯入失敗：${err.message}`, 'error');
    }
  }

  function linkLocalVideoToCurrentProject(file) {
    if (!file || !file.type.startsWith('video/')) {
      showToast('請選擇有效的影片檔（MP4、MOV、WebM）', 'error');
      return;
    }
    stopPlayback();
    if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
    state.videoUrl = URL.createObjectURL(file);
    state.rawStreamUrl = state.videoUrl;
    state.videoSourceMode = 'raw';
    state.uploadedFile = file;
    state.mode = 'video';
    switchStageVisibility('video');
    el.video.setAttribute('data-active-src', state.videoUrl);
    el.video.src = state.videoUrl;
    el.video.load();
    el.filenameLabel.textContent = `已關聯影片：${file.name}`;
    setModeBadge('已匯入分析檔 ＋ 本機影片同步對照', 'emerald');
    renderProvenanceBanner();
    el.video.addEventListener('loadedmetadata', () => {
      if (Number.isFinite(el.video.duration) && el.video.duration > 0) {
        state.duration = el.video.duration;
        el.timeDuration.textContent = formatTime(state.duration);
      }
      const targetT = state.poseTracking?.poseTimeline?.[0]?.t ?? state.rallies?.[0]?.start ?? 0;
      if (targetT > 0.2) {
        try { el.video.currentTime = targetT; } catch (_) {}
        state.currentTime = targetT;
      }
      syncStageCanvasSizes();
      renderTimelineMarkers();
      renderCurrentFrame();
    }, { once: true });
    showToast(`已成功關聯「${file.name}」！不需重算，立即同步繪製已匯入的骨架、球軌與純球桌對決跳轉！`, 'success');
  }

  // ==========================================
  // 8. UNIFIED 1-CLICK FULL REAL ANALYSIS (YouTube & Local Upload)
  // ==========================================
  async function startOneClickAnalysis(force = false) {
    if (state.isAnalyzing) return;
    requestNotificationPermission();
    stopTitleFlash();

    const inputVal = (el.ytUrlInput?.value || '').trim();
    const ytId = extractYouTubeId(inputVal);

    // Case A: YouTube URL pasted or currently active YouTube match
    if (ytId) {
      if (!force && state.ytLookupMatch && state.ytLookupMatch.project?.youtubeId === ytId) {
        const matched = state.ytLookupMatch;
        hydrateLoadedProject(matched.project, matched.result, { fromImport: false, recalled: true });
        showToast(`已依 YouTube 網址自動記憶秒載「${matched.project?.title || ytId}」！`, 'success');
        return;
      }
      await downloadAndAnalyzeYouTubeMatch(inputVal, force);
      return;
    }

    // Case B: Non-URL search keyword in YouTube box
    if (inputVal && !(state.mode === 'video' && (state.uploadedFile || state.uploadedVideoId))) {
      openWttModal();
      el.wttSearchInput.value = inputVal;
      runWttLiveSearch();
      return;
    }

    // Case C: Currently loaded local video (re-analyze with updated ROI/settings)
    if (state.uploadedFile || state.uploadedVideoId) {
      await analyzeCurrentLocalVideo();
      return;
    }

    // Case D: Currently loaded YouTube match without input text
    if (state.youtubeUrl) {
      await downloadAndAnalyzeYouTubeMatch(state.youtubeUrl, force);
      return;
    }

    showToast('請貼上 YouTube 比賽網址、上傳本機影片，或從 WTT 賽事庫挑選實戰！', 'warn');
  }

  async function downloadAndAnalyzeYouTubeMatch(urlOrId, force = false) {
    const vid = extractYouTubeId(urlOrId);
    if (!vid) {
      openWttModal();
      el.wttSearchInput.value = urlOrId;
      runWttLiveSearch();
      return;
    }

    requestNotificationPermission();
    stopPlayback();
    stopTitleFlash();
    closeWttModal();
    if (el.completeBanner) el.completeBanner.classList.add('hidden');

    if (state.youtubeId !== vid) {
      state.userCalibratedTable = false;
      state.userCalibratedScoreboard = false;
    }
    state.youtubeId = vid;
    state.youtubeUrl = `https://www.youtube.com/watch?v=${vid}`;
    el.ytUrlInput.value = state.youtubeUrl;

    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    if (el.btnOneclickAnalyze) el.btnOneclickAnalyze.disabled = true;
    if (el.btnOneclickLabel) el.btnOneclickLabel.textContent = '完整分析中...';
    setProgressUI(true, 4, '正在檢查記憶庫與背景執行一鍵完整分析（完成將發出提示音與通知）...');

    try {
      const resp = await fetch('/api/youtube/download-analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: state.youtubeUrl,
          force,
          maxDuration: state.settings.maxDuration,
          sampleFps: state.settings.fps,
          sensitivity: state.settings.sensitivity,
          tableRoi: state.userCalibratedTable ? state.roi : null,
          tableQuad: state.userCalibratedTable ? state.tableQuad : null,
          scoreboardRoi: state.userCalibratedScoreboard ? state.scoreboardRoi : null,
          tableOrientation: state.settings.tableOrientation,
          enableHighFpsTracking: true,
          enablePoseTracking: state.settings.enablePose,
          autoCutFixedTable: state.settings.autoCutFixedTable
        })
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'YouTube 完整分析失敗');
      }
      const data = await resp.json();
      const result = data.cached ? data.result : await pollJob(data.jobId);
      if (result) {
        await loadSavedProjects();
        state.ytLookupMatch = null;
        if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');

        if (result.downloadedMp4 && result.streamUrl) {
          state.mode = 'video';
          state.videoSourceMode = 'raw';
          state.rawStreamUrl = result.streamUrl;
          state.uploadedVideoId = null;
          state.uploadedFile = null;
          state.videoName = result.videoName || result.youtube?.title || `YouTube HD (${vid})`;
          switchStageVisibility('video');
          el.video.setAttribute('data-active-src', result.streamUrl);
          el.video.src = result.streamUrl;
          el.video.load();
          el.filenameLabel.textContent = state.videoName;
          setModeBadge(data.autoRemembered ? 'YouTube 已記憶秒載 · 完整實測' : 'YouTube 完整實測 · 純球桌對決就緒', 'emerald');
          applyAnalysisResult(result, { autoPureDuel: true });
          notifyAnalysisComplete(result, { recalled: !!data.autoRemembered });
        } else {
          state.mode = 'youtube';
          state.videoSourceMode = 'raw';
          state.videoName = result.youtube?.title || result.videoName || `YouTube WTT (${vid})`;
          switchStageVisibility('youtube');
          mountYouTubePlayer(vid);
          el.filenameLabel.textContent = state.videoName;
          setModeBadge(data.autoRemembered ? 'YouTube 記憶秒載 · 純對決快看' : 'YouTube 時間軸模式 · 純對決快看', 'rose');
          applyAnalysisResult(result, { autoPureDuel: false });
          notifyAnalysisComplete(result, { recalled: !!data.autoRemembered });
        }
      }
    } catch (err) {
      showToast(`YouTube 完整分析失敗：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      if (el.btnOneclickAnalyze) el.btnOneclickAnalyze.disabled = false;
      setProgressUI(false);
      updateOneClickButtonsUI();
    }
  }

  async function handleLocalVideoFile(file, { autoAnalyze = true } = {}) {
    if (!file) return;
    // Allow drag-dropping .spinlab.json / .json directly onto the stage too!
    if (file.name.toLowerCase().endsWith('.json') || file.type === 'application/json') {
      await importProjectFile(file);
      return;
    }
    if (!file.type.startsWith('video/')) {
      showToast('請上傳有效的影片格式（MP4、MOV、WebM）或 .spinlab.json 分析檔', 'error');
      return;
    }
    requestNotificationPermission();
    stopPlayback();
    stopTitleFlash();
    if (el.completeBanner) el.completeBanner.classList.add('hidden');
    if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
    state.videoUrl = URL.createObjectURL(file);
    state.rawStreamUrl = state.videoUrl;
    state.videoSourceMode = 'raw';
    state.cleanCut = null;
    state.poseTracking = { enabled: false, poseTimeline: [], playerBiomechanics: {} };
    state.userCalibratedTable = false;
    state.userCalibratedScoreboard = false;
    state.downloadFallbackReason = null;
    state.projectId = null;
    state.uploadedFile = file;
    state.uploadedVideoId = null;
    state.youtubeId = null;
    state.youtubeUrl = null;
    state.ytLookupMatch = null;
    if (el.ytMemoryPill) el.ytMemoryPill.classList.add('hidden');
    state.mode = 'video';
    state.videoName = file.name;
    state.currentTime = 0;

    switchStageVisibility('video');
    el.video.setAttribute('data-active-src', state.videoUrl);
    el.video.src = state.videoUrl;
    el.video.load();
    renderCleanCutUI();
    updateOverlayTrackStatusPill();
    el.filenameLabel.textContent = file.name;
    setModeBadge('本機影片 · 啟動一鍵完整分析', 'cyan');

    el.video.onloadedmetadata = () => {
      state.duration = Number.isFinite(el.video.duration) && el.video.duration > 0 ? el.video.duration : 10;
      el.timeDuration.textContent = formatTime(state.duration);
      syncStageCanvasSizes();
      renderCurrentFrame();
    };

    if (autoAnalyze) {
      await analyzeCurrentLocalVideo();
    }
  }

  async function analyzeCurrentLocalVideo() {
    if (state.isAnalyzing) return;
    if (!state.uploadedFile && !state.uploadedVideoId) {
      showToast('請先上傳本機影片！', 'warn');
      return;
    }
    requestNotificationPermission();
    stopPlayback();
    stopTitleFlash();
    if (el.completeBanner) el.completeBanner.classList.add('hidden');

    state.isAnalyzing = true;
    state.cancelAnalysis = false;
    if (el.btnOneclickAnalyze) el.btnOneclickAnalyze.disabled = true;
    if (el.btnOneclickLabel) el.btnOneclickLabel.textContent = '完整分析中...';
    setProgressUI(true, 5, '正在上傳影片並啟動背景一鍵完整分析（完成後將通知您回看）...');

    try {
      if (!state.uploadedVideoId) {
        const fd = new FormData();
        fd.append('file', state.uploadedFile);
        const upResp = await fetch('/api/upload', { method: 'POST', body: fd });
        if (!upResp.ok) throw new Error('影片上傳失敗');
        const upData = await upResp.json();
        state.uploadedVideoId = upData.videoId;
        state.rawStreamUrl = upData.streamUrl || state.rawStreamUrl;
      }

      setProgressUI(true, 10, '背景完整實測中（自動球桌定位 → OCR+重播 → 25fps球軌彈跳 → RTMO-s骨架/球拍 → 純球桌對決切割）...');
      const anResp = await fetch('/api/analyze/video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          videoId: state.uploadedVideoId,
          videoName: state.videoName || state.uploadedFile?.name || '本機比賽影片',
          tableRoi: state.userCalibratedTable ? state.roi : null,
          tableQuad: state.userCalibratedTable ? state.tableQuad : null,
          scoreboardRoi: state.userCalibratedScoreboard ? state.scoreboardRoi : null,
          tableOrientation: state.settings.tableOrientation,
          sensitivity: state.settings.sensitivity,
          ballColor: state.settings.ballColor,
          sampleFps: state.settings.fps,
          maxDuration: state.settings.maxDuration,
          enableOcr: true,
          enableHighFpsTracking: true,
          enablePoseTracking: state.settings.enablePose,
          autoCutFixedTable: state.settings.autoCutFixedTable
        })
      });
      if (!anResp.ok) throw new Error('啟動完整分析任務失敗');
      const { jobId } = await anResp.json();
      const result = await pollJob(jobId);
      if (result) {
        if (result.streamUrl) {
          state.rawStreamUrl = result.streamUrl;
          el.video.setAttribute('data-active-src', result.streamUrl);
          el.video.src = result.streamUrl;
          el.video.load();
        }
        setModeBadge('本機影片 · 完整實測完成', 'emerald');
        applyAnalysisResult(result, { autoPureDuel: true });
        await loadSavedProjects();
        notifyAnalysisComplete(result, { recalled: false });
      }
    } catch (err) {
      showToast(`完整分析失敗：${err.message}`, 'error');
    } finally {
      state.isAnalyzing = false;
      if (el.btnOneclickAnalyze) el.btnOneclickAnalyze.disabled = false;
      setProgressUI(false);
      updateOneClickButtonsUI();
    }
  }

  // ==========================================
  // 10. STAGE RENDERING & SYNCED SCOREBOARD HUD
  // ==========================================
  function syncStageCanvasSizes() {
    const rect = el.stage.getBoundingClientRect();
    const w = Math.max(320, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (el.overlayCanvas.width !== w || el.overlayCanvas.height !== h) {
      el.overlayCanvas.width = w;
      el.overlayCanvas.height = h;
    }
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
    if (state.mode === 'empty') {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800/80 text-slate-300 border border-slate-700';
      el.liveVerdictText.textContent = '待命 · 請選擇賽事、上傳影片或匯入分析檔';
      return;
    }
    const activeReplay = state.replays.find((rp) => t >= rp.start && t <= rp.end);
    const activeRally = state.rallies.find((r) => t >= r.start && t <= r.end);
    if (activeReplay) {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-rose-500/20 text-rose-300 border border-rose-500/45';
      el.liveVerdictText.textContent = `AI 判定：慢動作重播 (${Math.round(activeReplay.replay_probability * 100)}%) · 已排除統計`;
    } else if (activeRally) {
      el.liveVerdictPill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/35';
      el.liveVerdictText.textContent = `${activeRally.cameraAngle || '固定球桌主視角'} · 實戰回合 #${activeRally.id}`;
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

  function getVideoRenderRect(stageW, stageH) {
    if (state.mode === 'video' && el.video && el.video.videoWidth > 0 && el.video.videoHeight > 0) {
      const vidAspect = el.video.videoWidth / el.video.videoHeight;
      const stageAspect = stageW / Math.max(1, stageH);
      if (Math.abs(vidAspect - stageAspect) > 0.015) {
        if (vidAspect > stageAspect) {
          const rh = stageW / vidAspect;
          return { ox: 0, oy: (stageH - rh) * 0.5, rw: stageW, rh };
        }
        const rw = stageH * vidAspect;
        return { ox: (stageW - rw) * 0.5, oy: 0, rw, rh: stageH };
      }
    }
    return { ox: 0, oy: 0, rw: stageW, rh: stageH };
  }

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
    if (minDist > 0.78) return;

    const span = f1.t - f0.t;
    const alpha = (span > 0.005 && span <= 0.98 && t >= f0.t && t <= f1.t) ? (t - f0.t) / span : (Math.abs(t - f0.t) <= Math.abs(t - f1.t) ? 0 : 1);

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
        if (k0 && k1 && k0[2] >= 0.18 && k1[2] >= 0.18) {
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
          if (!ka || !kb || ka[2] < 0.18 || kb[2] < 0.18) return;
          const isPlayArm = isLeftDom
            ? ((a === 5 && b === 7) || (a === 7 && b === 9))
            : ((a === 6 && b === 8) || (a === 8 && b === 10));
          ctx.beginPath();
          ctx.moveTo(ka[0], ka[1]);
          ctx.lineTo(kb[0], kb[1]);
          ctx.strokeStyle = isPlayArm ? col.arm : col.bone;
          ctx.lineWidth = isPlayArm ? 3.4 : 2.3;
          ctx.lineCap = 'round';
          ctx.stroke();
        });

        // Draw joints
        kpts.forEach((kp, idx) => {
          if (kp[2] < 0.18) return;
          if (idx >= 1 && idx <= 4) return; // keep head clean (draw nose only)
          const isPlayWrist = (isLeftDom && idx === 9) || (!isLeftDom && idx === 10);
          ctx.beginPath();
          ctx.arc(kp[0], kp[1], isPlayWrist ? 4.8 : (idx === 0 ? 4.2 : 3.1), 0, Math.PI * 2);
          ctx.fillStyle = isPlayWrist ? '#fbbf24' : col.joint;
          ctx.fill();
          ctx.strokeStyle = col.bone;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        });

        // Live Knee / Elbow Biomechanics + Auto Handedness + Swap Mini Pill above head
        if (state.settings.showLabels && pRef.bbox) {
          const bx = pRef.bbox[0] * w;
          const by = Math.max(18, pRef.bbox[1] * h - 6);
          const handZh = pRef.domHand === 'left' ? '左手' : '右手';
          const swapTag = (f1.sidesSwapped || f0.sidesSwapped) ? '🔄換邊 ' : '';
          const kneeStr = pRef.kneeDeg != null ? `膝${Math.round(pRef.kneeDeg)}°` : '';
          const elbowStr = pRef.elbowDeg != null ? `肘${Math.round(pRef.elbowDeg)}°` : '';
          const pillTxt = `${swapTag}${col.name} (${handZh}) ${kneeStr} ${elbowStr}`.trim();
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
          ctx.strokeStyle = 'rgba(52,211,153,0.9)';
          ctx.lineWidth = 1.6;
          ctx.setLineDash([3, 2]);
          ctx.strokeRect(hx1 * w, hy1 * h, (hx2 - hx1) * w, (hy2 - hy1) * h);
          ctx.setLineDash([]);
        }

        // Draw 0.75s Swing Arc Trail from recent racket positions
        const trail = [];
        for (let k = Math.max(0, lo - 16); k <= lo; k++) {
          const fk = tl[k];
          if (!fk || fk.t > t || t - fk.t > 0.78) continue;
          const rk = fk.players?.[side]?.racket;
          if (rk) trail.push({ x: rk.x * w, y: rk.y * h, t: fk.t, phase: rk.phase });
        }
        if (trail.length > 1) {
          for (let i = 1; i < trail.length; i++) {
            const aPt = trail[i - 1], bPt = trail[i];
            if (bPt.t - aPt.t > 0.60) continue;
            const frac = i / trail.length;
            ctx.beginPath();
            ctx.moveTo(aPt.x, aPt.y);
            ctx.lineTo(bPt.x, bPt.y);
            ctx.strokeStyle = phaseColors[bPt.phase] || 'rgba(251,191,36,0.85)';
            ctx.globalAlpha = 0.28 + frac * 0.72;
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

          ctx.save();
          ctx.translate(rx, ry);
          ctx.rotate(radAng);
          ctx.beginPath();
          ctx.ellipse(0, 0, 10, 7, 0, 0, Math.PI * 2);
          ctx.fillStyle = rkCur.blade ? 'rgba(244,63,94,0.82)' : 'rgba(251,191,36,0.52)';
          ctx.fill();
          ctx.strokeStyle = rkCur.blade ? '#ffffff' : '#fbbf24';
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.restore();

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

    // SpinLab Pro 5.0: Render Doubles Partner Skeletons (A2 sky-blue / B2 coral-rose) when present!
    if (state.settings.showSkeleton) {
      const partnerStyles = {
        A2: { bone: '#38bdf8', joint: '#bae6fd', labelBg: 'rgba(12,74,110,0.86)', tag: 'A2 雙打搭檔' },
        B2: { bone: '#fb7185', joint: '#ffe4e6', labelBg: 'rgba(136,19,55,0.86)', tag: 'B2 雙打搭檔' }
      };
      ['A2', 'B2'].forEach((pk) => {
        const pr0 = f0.players?.[pk];
        const pr1 = f1.players?.[pk];
        const prRef = alpha < 0.5 ? (pr0 || pr1) : (pr1 || pr0);
        if (!prRef || !prRef.kpts) return;
        const st = partnerStyles[pk];
        const pkpts = prRef.kpts.map((kp, idx) => {
          const k0 = pr0?.kpts?.[idx];
          const k1 = pr1?.kpts?.[idx];
          if (k0 && k1 && k0[2] >= 0.18 && k1[2] >= 0.18) {
            return [(k0[0] + (k1[0] - k0[0]) * alpha) * w, (k0[1] + (k1[1] - k0[1]) * alpha) * h, Math.min(k0[2], k1[2])];
          }
          return [kp[0] * w, kp[1] * h, kp[2]];
        });
        ctx.save();
        COCO_BONES.forEach(([a, b]) => {
          const ka = pkpts[a], kb = pkpts[b];
          if (!ka || !kb || ka[2] < 0.18 || kb[2] < 0.18) return;
          ctx.beginPath();
          ctx.moveTo(ka[0], ka[1]);
          ctx.lineTo(kb[0], kb[1]);
          ctx.strokeStyle = st.bone;
          ctx.lineWidth = 2.0;
          ctx.setLineDash([4, 2]);
          ctx.stroke();
        });
        ctx.setLineDash([]);
        pkpts.forEach((kp, idx) => {
          if (kp[2] < 0.18 || (idx >= 1 && idx <= 4)) return;
          ctx.beginPath();
          ctx.arc(kp[0], kp[1], 2.8, 0, Math.PI * 2);
          ctx.fillStyle = st.joint;
          ctx.fill();
        });
        if (state.settings.showLabels && prRef.bbox) {
          const rosterName = state.matchFormatInfo?.roster?.[pk] || st.tag;
          const bx = Math.max(4, Math.min(w - 90, prRef.bbox[0] * w));
          const by = Math.max(18, prRef.bbox[1] * h - 6);
          ctx.font = '600 9.5px Inter, Noto Sans TC, sans-serif';
          const tw = ctx.measureText(rosterName).width + 10;
          ctx.fillStyle = st.labelBg;
          ctx.strokeStyle = st.bone;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(bx, by - 13, tw, 16, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#f8fafc';
          ctx.fillText(rosterName, bx + 5, by - 2);
        }
        ctx.restore();
      });
    }
  }

  function drawDynamicTableQuadOverlay(ctx, t, w, h, orient) {
    if (!state.settings.showGrid && state.editTarget !== 'table') return null;
    const tState = getTableStateAt(t);
    if (!tState || !tState.quad || tState.quad.length !== 4) return null;

    const isEditing = state.editTarget === 'table';
    const q = tState.quad.map((p) => [p[0] * w, p[1] * h]);
    const [tl, tr, br, bl] = q;
    const lerpPt = (a, b, f) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];

    ctx.save();
    // Subtle translucent fill so user can immediately see whether table quad aligns with the real playing surface
    ctx.beginPath();
    ctx.moveTo(tl[0], tl[1]);
    ctx.lineTo(tr[0], tr[1]);
    ctx.lineTo(br[0], br[1]);
    ctx.lineTo(bl[0], bl[1]);
    ctx.closePath();
    ctx.fillStyle = isEditing ? 'rgba(217,70,239,0.22)' : 'rgba(192,38,211,0.08)';
    ctx.fill();

    // Crisp outer neon purple/magenta 4-corner border (matches WTT visual language!)
    ctx.strokeStyle = isEditing ? '#f0abfc' : 'rgba(217,70,239,0.88)';
    ctx.lineWidth = isEditing ? 2.8 : 2.1;
    ctx.shadowColor = 'rgba(217,70,239,0.55)';
    ctx.shadowBlur = isEditing ? 10 : 6;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Perspective 6-zone inner short/long grid
    ctx.strokeStyle = 'rgba(251,191,36,0.42)';
    ctx.lineWidth = 1.0;
    ctx.setLineDash([3, 3]);
    if (orient === 'horizontal_wtt') {
      [0.25, 0.75].forEach((f) => {
        const ptTop = lerpPt(tl, tr, f);
        const ptBot = lerpPt(bl, br, f);
        ctx.beginPath();
        ctx.moveTo(ptTop[0], ptTop[1]);
        ctx.lineTo(ptBot[0], ptBot[1]);
        ctx.stroke();
      });
      ctx.setLineDash([]);
      ctx.strokeStyle = 'rgba(34,211,238,0.25)';
      [1 / 3, 2 / 3].forEach((f) => {
        const ptL = lerpPt(tl, bl, f);
        const ptR = lerpPt(tr, br, f);
        ctx.beginPath();
        ctx.moveTo(ptL[0], ptL[1]);
        ctx.lineTo(ptR[0], ptR[1]);
        ctx.stroke();
      });
    } else {
      [0.25, 0.75].forEach((f) => {
        const ptL = lerpPt(tl, bl, f);
        const ptR = lerpPt(tr, br, f);
        ctx.beginPath();
        ctx.moveTo(ptL[0], ptL[1]);
        ctx.lineTo(ptR[0], ptR[1]);
        ctx.stroke();
      });
      ctx.setLineDash([]);
      ctx.strokeStyle = 'rgba(34,211,238,0.25)';
      [1 / 3, 2 / 3].forEach((f) => {
        const ptT = lerpPt(tl, tr, f);
        const ptB = lerpPt(bl, br, f);
        ctx.beginPath();
        ctx.moveTo(ptT[0], ptT[1]);
        ctx.lineTo(ptB[0], ptB[1]);
        ctx.stroke();
      });
    }

    // Center Net Line (crisp emerald green!)
    const net = tState.netLine || defaultNetFromQuad(tState.quad, orient);
    if (net && net.length === 2) {
      ctx.beginPath();
      ctx.moveTo(net[0][0] * w, net[0][1] * h);
      ctx.lineTo(net[1][0] * w, net[1][1] * h);
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2.6;
      ctx.shadowColor = 'rgba(16,185,129,0.65)';
      ctx.shadowBlur = 8;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    // Compact table lock pill above top edge
    if (state.settings.showLabels || isEditing) {
      const topMid = lerpPt(tl, tr, 0.5);
      const badgeTxt = isEditing
        ? '📐 拖曳四個角點對準球桌'
        : (tState.palette === 'user_taught'
          ? '🎓 球桌已教學鎖定'
          : `🟣 球桌鎖定 ${Math.round((tState.confidence || 0.8) * 100)}%`);
      ctx.font = '700 10px Inter, Noto Sans TC, sans-serif';
      const tw = ctx.measureText(badgeTxt).width + 12;
      const bx = Math.max(4, Math.min(w - tw - 4, topMid[0] - tw * 0.5));
      const by = Math.max(18, topMid[1] - 12);
      ctx.fillStyle = isEditing ? 'rgba(162,28,175,0.92)' : 'rgba(15,23,42,0.84)';
      ctx.strokeStyle = 'rgba(217,70,239,0.75)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by - 12, tw, 17, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f5d0fe';
      ctx.textAlign = 'left';
      ctx.fillText(badgeTxt, bx + 6, by);
    }

    // Draggable 4-corner handles when editing!
    if (isEditing) {
      const labels = ['① 左上', '② 右上', '③ 右下', '④ 左下'];
      q.forEach((pt, idx) => {
        const active = state.dragCornerIdx === idx;
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], active ? 11 : 9, 0, Math.PI * 2);
        ctx.fillStyle = active ? '#34d399' : '#f0abfc';
        ctx.fill();
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2.2;
        ctx.stroke();
        ctx.font = '800 10px Inter, Noto Sans TC, sans-serif';
        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'center';
        ctx.fillText(labels[idx], pt[0], pt[1] + (idx < 2 ? -14 : 20));
      });
    } else {
      // Subtle crisp corner dots so user can verify perspective lock at a glance
      q.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 3.2, 0, Math.PI * 2);
        ctx.fillStyle = '#f0abfc';
        ctx.fill();
      });
    }

    ctx.restore();
    return tState;
  }

  function updateLiveTelemetryPanel(t, activeRally, recentPt, tableState) {
    if (!el.liveTableLockBadge) return;
    const nowMs = performance.now();
    // Throttle rapid RAF DOM updates to ~14Hz while still updating immediately when paused/seeking
    if (state.isPlaying && (nowMs - state.lastTelemetryDomTs) < 70) return;
    state.lastTelemetryDomTs = nowMs;

    const orient = getResolvedOrientation();
    const bioA = state.poseTracking?.playerBiomechanics?.A || {};
    const bioB = state.poseTracking?.playerBiomechanics?.B || {};
    const nameA = state.players?.A || '選手 A';
    const nameB = state.players?.B || '選手 B';

    // 1. Table lock status pill
    if (tableState) {
      if (tableState.palette === 'user_taught') {
        el.liveTableLockBadge.textContent = '🎓 球桌教學鎖定';
        el.liveTableLockBadge.className = 'px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-400/45 text-[10px] font-mono';
      } else {
        const pct = Math.round((tableState.confidence || 0.75) * 100);
        el.liveTableLockBadge.textContent = `🟣 球桌鎖定 ${pct}%`;
        el.liveTableLockBadge.className = 'px-1.5 py-0.5 rounded bg-fuchsia-500/15 text-fuchsia-300 border border-fuchsia-500/35 text-[10px] font-mono';
      }
    }

    // 2. Find nearest pose frame around t
    let poseFrame = null;
    const ptl = state.poseTracking?.poseTimeline || [];
    if (ptl.length) {
      let lo = 0, hi = ptl.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (ptl[mid].t < t) lo = mid + 1;
        else hi = mid;
      }
      const c1 = ptl[lo];
      const c0 = lo > 0 ? ptl[lo - 1] : c1;
      const cand = Math.abs(t - c0.t) <= Math.abs(t - c1.t) ? c0 : c1;
      if (cand && Math.abs(t - cand.t) <= 1.2) poseFrame = cand;
    }

    // 3. Determine who is on Left/Near vs Right/Far & who is Serving (swap-aware!)
    const rRef = activeRally || state.rallies.find((r) => t >= r.start - 1.5 && t <= r.end + 1.5) || state.rallies[0];
    const swapped = !!(poseFrame?.sidesSwapped ?? rRef?.sidesSwapped);
    const courtA = rRef?.courtSides?.A || poseFrame?.players?.A?.courtSide || (swapped ? (orient === 'horizontal_wtt' ? 'right' : 'far') : (orient === 'horizontal_wtt' ? 'left' : 'near'));
    const aIsLeft = (courtA === 'left' || courtA === 'near');
    const leftId = aIsLeft ? 'A' : 'B';
    const rightId = aIsLeft ? 'B' : 'A';
    const leftBio = leftId === 'A' ? bioA : bioB;
    const rightBio = rightId === 'A' ? bioA : bioB;
    const leftName = leftId === 'A' ? nameA : nameB;
    const rightName = rightId === 'A' ? nameA : nameB;

    // Server from active rally or scoreTimeline
    let curServer = rRef?.server || null;
    if (!curServer && state.scoreTimeline?.length) {
      const nearSb = state.scoreTimeline.find((s) => Math.abs(s.t - t) <= 4.0);
      if (nearSb?.server) curServer = nearSb.server;
    }

    if (el.liveLeftPosLbl) el.liveLeftPosLbl.textContent = orient === 'horizontal_wtt' ? `左側 · ${leftId}` : `近端 · ${leftId}`;
    if (el.liveRightPosLbl) el.liveRightPosLbl.textContent = orient === 'horizontal_wtt' ? `右側 · ${rightId}` : `遠端 · ${rightId}`;
    if (el.liveLeftName) el.liveLeftName.textContent = leftName;
    if (el.liveRightName) el.liveRightName.textContent = rightName;
    if (el.liveLeftJersey) el.liveLeftJersey.style.background = leftBio.jerseyColorHex || (leftId === 'A' ? '#38bdf8' : '#f59e0b');
    if (el.liveRightJersey) el.liveRightJersey.style.background = rightBio.jerseyColorHex || (rightId === 'A' ? '#38bdf8' : '#f59e0b');

    const fmtHand = (bio) => {
      if (!bio?.dominantHand) return '自動識別持拍手';
      const lbl = bio.dominantHand === 'left' ? '左手持拍' : '右手持拍';
      const src = bio.dominantHandSource === 'user_taught' ? '🎓已教' : `${Math.round((bio.dominantHandConfidence || 0.85) * 100)}%`;
      return `${lbl} · ${src}`;
    };
    if (el.liveLeftHand) el.liveLeftHand.textContent = fmtHand(leftBio);
    if (el.liveRightHand) el.liveRightHand.textContent = fmtHand(rightBio);

    const leftServing = curServer === leftId;
    const rightServing = curServer === rightId;
    const isDoubles = state.matchFormat === 'doubles';
    const srvSlotLbl = rRef?.serverPlayerSlot || (curServer ? `${curServer}1` : '');
    const recvSlotLbl = rRef?.receiverPlayerSlot || '';
    if (el.liveFormatBadge) {
      el.liveFormatBadge.textContent = isDoubles ? '👥 雙打 4 人' : '單打';
      el.liveFormatBadge.className = isDoubles
        ? 'px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-200 border border-emerald-400/50 text-[10px] font-bold'
        : 'px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-200 border border-cyan-500/35 text-[10px] font-bold';
    }
    if (el.liveLeftServeBadge) {
      el.liveLeftServeBadge.classList.toggle('hidden', !leftServing);
      if (leftServing) el.liveLeftServeBadge.textContent = isDoubles ? `🟡 發球 ${srvSlotLbl}` : '🟡 發球';
    }
    if (el.liveRightServeBadge) {
      el.liveRightServeBadge.classList.toggle('hidden', !rightServing);
      if (rightServing) el.liveRightServeBadge.textContent = isDoubles ? `🟡 發球 ${srvSlotLbl}` : '🟡 發球';
    }
    if (el.liveServeRuleText) {
      el.liveServeRuleText.textContent = rRef?.serveRuleReason
        ? `🟡 ${rRef.serveRuleReason}`
        : (isDoubles ? '🟡 雙打 4 人輪轉（A1→B1→A2→B2 每 2 分換發）' : '🟡 ITTF 單打每 2 分換發（10-10 起每分輪發）');
    }
    if (el.liveServeSlotPill) {
      el.liveServeSlotPill.textContent = srvSlotLbl && recvSlotLbl ? `${srvSlotLbl}→${recvSlotLbl}` : (curServer ? `${curServer} 發` : '--');
    }
    if (el.liveLeftCard) {
      el.liveLeftCard.className = leftServing
        ? 'col-span-5 rounded-md px-2 py-1.5 bg-amber-500/12 border border-amber-400/60 transition'
        : 'col-span-5 rounded-md px-2 py-1.5 bg-slate-900/90 border border-slate-800 transition';
    }
    if (el.liveRightCard) {
      el.liveRightCard.className = rightServing
        ? 'col-span-5 rounded-md px-2 py-1.5 bg-amber-500/12 border border-amber-400/60 text-right transition'
        : 'col-span-5 rounded-md px-2 py-1.5 bg-slate-900/90 border border-slate-800 text-right transition';
    }
    if (el.liveGamePill) el.liveGamePill.textContent = `G${rRef?.gameNum || 1}`;
    if (el.liveSwapTag) el.liveSwapTag.classList.toggle('hidden', !swapped);

    // 4. Live Ball Physics (Speed, Spin, Zone, Net Clearance / Timing)
    let nearBounce = null;
    for (let i = (state.bounceEvents?.length || 0) - 1; i >= 0; i--) {
      const b = state.bounceEvents[i];
      if (b.t <= t + 0.12 && (t - b.t) <= 2.2) { nearBounce = b; break; }
    }
    let nearImpact = null;
    for (let i = (state.impactEvents?.length || 0) - 1; i >= 0; i--) {
      const im = state.impactEvents[i];
      if (im.t <= t + 0.12 && (t - im.t) <= 2.0) { nearImpact = im; break; }
    }
    const ptSpd = recentPt ? (recentPt.speed ?? recentPt.speedKmh ?? 0) : 0;
    const spdVal = ptSpd > 2 ? Math.round(ptSpd) : (nearImpact?.outSpeedKmh > 2 ? Math.round(nearImpact.outSpeedKmh) : (activeRally?.peakSpeed || null));
    if (el.liveBallSpeed) el.liveBallSpeed.textContent = spdVal ? `${spdVal} km/h` : '--';
    const SPIN_ZH = {
      heavy_topspin: '強前衝上旋',
      topspin_loop: '弧圈上旋',
      topspin_drive: '上旋快攻',
      backspin_push: '下旋切搓',
      flat_smash: '平擊爆沖',
      float_block: '快帶擋球',
    };
    const rawSpin = nearBounce?.spinLabel || activeRally?.dominantSpin || '';
    if (el.liveBallSpin) el.liveBallSpin.textContent = SPIN_ZH[rawSpin] || rawSpin || '--';
    if (el.liveBallZone) el.liveBallZone.textContent = nearBounce?.zone || recentPt?.zone || activeRally?.zone || '--';
    if (el.liveBallNetTiming) {
      const netStr = nearBounce?.netClearanceCm ? `${nearBounce.netClearanceCm}cm` : (recentPt?.netClearanceCm ? `${recentPt.netClearanceCm}cm` : '');
      const timStr = nearImpact?.timingLabel || recentPt?.contactTiming || '';
      el.liveBallNetTiming.textContent = [netStr, timStr].filter(Boolean).join(' · ') || '--';
    }

    // 5. Dual-Player Real-Time Skeleton 9-Technique Stroke Display (發/擰/撕/拉/殺/切/削/挑/防 + 正反手!)
    const findRecentStrokeFor = (pId) => {
      const pFrameAct = poseFrame?.players?.[pId]?.activeStroke;
      if (pFrameAct) return pFrameAct;
      const evs = state.strokeEvents || [];
      for (let i = evs.length - 1; i >= 0; i--) {
        const s = evs[i];
        if (s.player === pId && s.t <= t + 0.15 && (t - s.t) <= 2.2) return s;
      }
      return null;
    };

    const updatePlayerActionCard = (pId, pName, nameEl, stanceEl, catEl, techEl, metEl) => {
      const pd = poseFrame?.players?.[pId] || null;
      const stk = findRecentStrokeFor(pId);
      if (nameEl) nameEl.textContent = `${pName}`;
      const distVal = pd?.distTableM ?? pd?.distToTableM ?? null;
      const distStr = distVal != null
        ? `${distVal < 0.9 ? '近台' : distVal <= 1.65 ? '中台' : '遠台'} ${distVal.toFixed(1)}m`
        : (stk?.stanceZone || '--');
      if (stanceEl) stanceEl.textContent = distStr;
      if (catEl) catEl.textContent = stk?.categoryZh || (pd?.racket?.phase === 'contact' ? '擊' : '--');
      if (techEl) techEl.textContent = stk?.techniqueLabel || (pd ? '準備／移動中' : '待偵測動作');
      const rkVal = pd?.racket?.speedMs ?? pd?.racketSpeedMs ?? stk?.racketSpeedMs ?? null;
      const rkSpd = rkVal ? `${Number(rkVal).toFixed(1)}m/s` : '--';
      const knStr = pd?.kneeDeg != null ? `${Math.round(pd.kneeDeg)}°` : '--';
      const elStr = pd?.elbowDeg != null ? `${Math.round(pd.elbowDeg)}°` : '--';
      if (metEl) metEl.textContent = `拍速 ${rkSpd} · 膝 ${knStr} 肘 ${elStr}`;
    };
    updatePlayerActionCard('A', nameA, el.liveActAName, el.liveActAStance, el.liveActACat, el.liveActATech, el.liveActAMetrics);
    updatePlayerActionCard('B', nameB, el.liveActBName, el.liveActBStance, el.liveActBCat, el.liveActBTech, el.liveActBMetrics);

    // 6. Current Rally Stroke-by-Stroke Sequence Chips
    const rallySeq = (rRef?.strokeSequence && rRef.strokeSequence.length)
      ? rRef.strokeSequence
      : (rRef ? (state.strokeEvents || []).filter((s) => Number(s.rallyId) === Number(rRef.id)) : []);
    const seqKey = rRef ? `${rRef.id}_${rallySeq.length}` : 'none';
    if (el.liveRallyTag) el.liveRallyTag.textContent = rRef ? `回合 #${rRef.id} (${rRef.strokes || rallySeq.length || 0}板)` : '回合 --';
    if (el.liveRallyStrokeSeq && seqKey !== state.lastSeqRallyKey) {
      state.lastSeqRallyKey = seqKey;
      if (!rallySeq.length) {
        el.liveRallyStrokeSeq.innerHTML = '<span class="text-slate-500">本回合尚無骨架擊球事件（可檢視下方技術統計或切換回合）</span>';
      } else {
        el.liveRallyStrokeSeq.innerHTML = rallySeq.map((s, idx) => {
          const isA = s.player === 'A';
          const cls = isA
            ? 'bg-cyan-500/18 text-cyan-200 border-cyan-500/45 hover:bg-cyan-500/30'
            : 'bg-amber-500/18 text-amber-200 border-amber-500/45 hover:bg-amber-500/30';
          const isFH = s.handSide === 'FH' || s.side === '正手';
          return `${idx > 0 ? '<span class="text-slate-600">→</span>' : ''}<button type="button" class="btn-jump-time shrink-0 inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-bold transition cursor-pointer ${cls}" data-time="${s.t}" title="${escapeHtml(s.techniqueLabel)} (${s.stanceZone || ''} · 拍速 ${s.racketSpeedMs || 0}m/s)"><span>${s.player}</span><span class="px-1 rounded bg-slate-950/70">${escapeHtml(s.categoryZh || '?')}</span><span>${isFH ? '正' : '反'}</span></button>`;
        }).join('');
      }
    }

    // 7. Inline Optional VLM 6-Frame Rally Review Card
    const vlmRevKey = rRef ? `${rRef.id}_${rRef.vlmReview?.reviewedAt || 0}` : 'none';
    if (el.liveVlmRallyReview && vlmRevKey !== state.lastVlmReviewRallyKey) {
      state.lastVlmReviewRallyKey = vlmRevKey;
      renderLiveRallyVLMReview(rRef);
    }
  }

  function renderOverlayCanvas(t) {
    const ctx = el.overlayCanvas.getContext('2d');
    const stageW = el.overlayCanvas.width;
    const stageH = el.overlayCanvas.height;
    ctx.clearRect(0, 0, stageW, stageH);

    if (state.mode === 'empty' || state.mode === 'imported-novideo') {
      updateSyncedScoreboardAndVerdict(t);
      updateLiveTelemetryPanel(t, null, null, null);
      return;
    }

    const { ox, oy, rw: w, rh: h } = getVideoRenderRect(stageW, stageH);
    const hasTrackedData = (state.poseTracking?.poseTimeline?.length || 0) > 0 || (state.ballTracks?.length || 0) > 0 || (state.tableTimeline?.length || 0) > 0;
    const showFullOverlay = state.mode === 'video' || state.editTarget !== null || hasTrackedData;
    const orient = getResolvedOrientation();
    let tableState = null;

    if (showFullOverlay) {
      ctx.save();
      ctx.translate(ox, oy);

      // 1. Dynamic 4-Corner Tracked Table Quad + Glowing Emerald Center Net + Perspective Grid (v4.0!)
      tableState = drawDynamicTableQuadOverlay(ctx, t, w, h, orient);

      // 1B. Multi-Player RTMO-s Skeleton + Hand + Racket Blade + Swing Arc Layer
      drawPoseAndRacketOverlay(ctx, t, w, h);

      // 2. Scoreboard OCR ROI Box
      if (state.settings.showScoreboardBox || state.editTarget === 'scoreboard') {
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

      // 3. ZERO-SPAGHETTI Focused Physics-Continuous Ball Trail (strict jump-gate <= 0.16 & dt <= 0.16s!)
      const recent = state.ballTracks.filter((b) => b.t <= t && b.t >= t - 0.45);
      if (state.settings.showTrajectory && recent.length > 1) {
        ctx.save();
        for (let i = 1; i < recent.length; i++) {
          const p0 = recent[i - 1], p1 = recent[i];
          const dtStep = p1.t - p0.t;
          const distStep = Math.hypot(p1.x - p0.x, p1.y - p0.y);
          if (dtStep <= 0 || dtStep > 0.16 || distStep > 0.16) continue;
          const alpha = Math.max(0.18, 1 - (t - p1.t) / 0.45);
          ctx.beginPath();
          ctx.moveTo(p0.x * w, p0.y * h);
          ctx.lineTo(p1.x * w, p1.y * h);
          ctx.strokeStyle = `rgba(34,211,238,${alpha * 0.95})`;
          ctx.lineWidth = 2.0 + alpha * 2.4;
          ctx.lineCap = 'round';
          ctx.stroke();
        }
        ctx.restore();
      }

      const recentBounces = (state.bounceEvents || []).filter((b) => b.t <= t && b.t >= t - 1.35);
      if (state.settings.showTrajectory && recentBounces.length) {
        ctx.save();
        recentBounces.forEach((b) => {
          const age = Math.max(0, t - b.t);
          const alpha = Math.max(0.15, 1 - age / 1.35);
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
          if (state.settings.showLabels && age < 0.90) {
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
      const recentImpacts = (state.impactEvents || []).filter((imp) => imp.t <= t && imp.t >= t - 0.65);
      if ((state.settings.showTrajectory || state.settings.showRacket) && recentImpacts.length) {
        ctx.save();
        recentImpacts.forEach((imp) => {
          const age = Math.max(0, t - imp.t);
          const alpha = Math.max(0.15, 1 - age / 0.65);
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
          if (state.settings.showLabels && age < 0.50 && imp.timingLabel) {
            ctx.font = '700 9.5px Inter, Noto Sans TC, sans-serif';
            ctx.fillStyle = imp.timing === 'rising' ? '#6ee7b7' : imp.timing === 'falling' ? '#fda4af' : '#7dd3fc';
            ctx.fillText(`✦ ${imp.timingLabel}`, ix + 10, iy - 6);
          }
        });
        ctx.restore();
      }

      const curPt = recent[recent.length - 1];
      if (state.settings.showTrajectory && curPt && Math.abs(t - curPt.t) < 0.22) {
        const cx = curPt.x * w, cy = curPt.y * h;
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 2.2;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(cx, cy, 5.4, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.shadowColor = '#22d3ee';
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();

        if (state.settings.showLabels) {
          const curSpd = Math.round(curPt.speed ?? curPt.speedKmh ?? 0);
          const tag = curSpd >= 3 ? `${curPt.zone} · ${curSpd} km/h` : `${curPt.zone || '球體鎖定'}`;
          ctx.save();
          ctx.font = '600 11px Inter, sans-serif';
          const tw = ctx.measureText(tag).width + 12;
          const lx = Math.min(w - tw - 6, Math.max(6, cx + 12));
          const ly = Math.max(24, cy - 12);
          ctx.fillStyle = 'rgba(15,23,42,0.88)';
          ctx.strokeStyle = 'rgba(34,211,238,0.65)';
          ctx.beginPath();
          ctx.roundRect(lx, ly - 14, tw, 20, 5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#e0f2fe';
          ctx.fillText(tag, lx + 6, ly);
          ctx.restore();
        }
      }
      ctx.restore();
    }

    // 4. Replay On-Stage Warning Banner
    const activeReplay = state.replays.find((rp) => t >= rp.start && t <= rp.end);
    if (activeReplay && state.mode !== 'youtube' && state.videoSourceMode !== 'clean' && state.videoSourceMode !== 'fixed_table') {
      ctx.save();
      ctx.fillStyle = 'rgba(190, 18, 60, 0.88)';
      ctx.beginPath();
      ctx.roundRect(stageW - 220, stageH - 38, 208, 26, 6);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 11px Inter, Noto Sans TC, sans-serif';
      ctx.fillText(`AI 重播偵測 (${Math.round((activeReplay.replay_probability || 0.9) * 100)}%) · 不計入統計`, stageW - 210, stageH - 21);
      ctx.restore();
    }

    // 5. Update Top-Left Overlay HUD & Right-Side Live Match Telemetry Panel!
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
    updateLiveTelemetryPanel(t, activeRally, recentPt, tableState);
  }

  function renderCurrentFrame() {
    let playT = state.currentTime;
    let rawT = state.currentTime;
    const isCat = isCategorizedPlayback();

    if (state.mode === 'video') {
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

    renderOverlayCanvas(rawT);
  }

  // ==========================================
  // 11. ULTRA-FAST PLAYBACK ENGINE (Pure Center-Table Duel Fast-Review + Rally Hopper!)
  // ==========================================
  function updatePlayButtonUI() {
    if (!el.btnPlayPause) return;
    el.btnPlayPause.innerHTML = `<i id="icon-play-pause" data-lucide="${state.isPlaying ? 'pause' : 'play'}" class="w-4 h-4 fill-current"></i>`;
    el.iconPlayPause = $('icon-play-pause');
    if (window.lucide && typeof window.lucide.createIcons === 'function') {
      window.lucide.createIcons();
    }
  }

  function updatePureDuelUI() {
    if (!el.btnPureDuelToggle || !el.pureDuelLabel) return;
    el.pureDuelLabel.textContent = `只看正中球桌對決：${state.pureDuelOnly ? '開' : '關'}`;
    el.btnPureDuelToggle.className = state.pureDuelOnly
      ? 'inline-flex items-center gap-1 px-2.5 h-8 rounded-lg bg-emerald-500/20 text-emerald-300 border border-emerald-500/45 text-[11px] font-bold transition cursor-pointer'
      : 'inline-flex items-center gap-1 px-2.5 h-8 rounded-lg bg-slate-800 text-slate-400 border border-slate-700 text-[11px] font-medium transition cursor-pointer';
  }

  function enterPureDuelPlayback() {
    state.pureDuelOnly = true;
    updatePureDuelUI();
    if (el.completeBanner) el.completeBanner.classList.add('hidden');
    if (state.mode === 'video' && hasFixedTableCutAvailable()) {
      const startRawT = state.rallies?.[0]?.start ?? 0;
      if (state.videoSourceMode !== 'fixed_table') {
        switchVideoSource('fixed_table', startRawT, { silent: true });
      } else {
        jumpToTime(startRawT);
      }
      startPlayback();
      showToast('⚡ 已進入「只看正中球桌對決」純對決連續檔（已跳過所有重播、慢動作與特寫）！', 'success');
      return;
    }
    if (state.rallies.length) {
      jumpToTime(Math.max(0, state.rallies[0].start - 0.30));
    }
    if (state.mode === 'video' || state.mode === 'youtube') {
      startPlayback();
      showToast('⚡ 已開啟「只看正中球桌對決」極速跳看模式，自動略過所有重播／特寫／間隙！', 'success');
    } else {
      showToast('請先關聯本機影片或點選下方回合時間點檢視', 'info');
    }
  }

  function jumpNextRally() {
    if (!state.rallies.length) {
      showToast('尚無實戰回合可跳轉', 'warn');
      return;
    }
    const sorted = [...state.rallies].sort((a, b) => a.start - b.start);
    const next = sorted.find((r) => r.start > state.currentTime + 0.35) || sorted[0];
    jumpToTime(Math.max(0, next.start - 0.20));
    if (el.timelineInfo) {
      el.timelineInfo.textContent = `⏭ 跳至實戰回合 #${next.id}（${formatTime(next.start)}–${formatTime(next.end)}）`;
    }
  }

  function jumpPrevRally() {
    if (!state.rallies.length) {
      showToast('尚無實戰回合可跳轉', 'warn');
      return;
    }
    const sorted = [...state.rallies].sort((a, b) => a.start - b.start);
    const prevCandidates = sorted.filter((r) => r.start < state.currentTime - 0.65);
    const prev = prevCandidates.length ? prevCandidates[prevCandidates.length - 1] : sorted[sorted.length - 1];
    jumpToTime(Math.max(0, prev.start - 0.20));
    if (el.timelineInfo) {
      el.timelineInfo.textContent = `⏮ 回到實戰回合 #${prev.id}（${formatTime(prev.start)}–${formatTime(prev.end)}）`;
    }
  }

  function startPlaybackLoop() {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.lastFrameTs = performance.now();

    const loop = (now) => {
      if (!state.isPlaying) return;
      state.lastFrameTs = now;
      const isCat = isCategorizedPlayback();

      if (state.mode === 'video') {
        if (el.video.ended) { stopPlayback(); return; }
        state.currentTime = isCat ? mapCleanToRawTime(el.video.currentTime) : el.video.currentTime;
      } else if (state.mode === 'youtube' && state.ytPlayer && typeof state.ytPlayer.getCurrentTime === 'function') {
        state.currentTime = state.ytPlayer.getCurrentTime() || 0;
      }

      // Ultra-Fast Pure Center-Table Duel Hopper (when NOT already playing the continuous fixed_table cut!)
      if (!isCat && state.pureDuelOnly && state.rallies.length && now - state.lastAutoHopTs > 450) {
        const t = state.currentTime;
        const inLiveRally = state.rallies.some((r) => t >= r.start - 0.40 && t <= r.end + 0.30);
        if (!inLiveRally) {
          const nextRally = state.rallies.find((r) => r.start > t - 0.35 && r.end > t + 0.15);
          if (nextRally) {
            state.lastAutoHopTs = now;
            const hopTo = Math.max(0, nextRally.start - 0.28);
            jumpToTime(hopTo);
            if (el.timelineInfo) {
              el.timelineInfo.textContent = `⚡ 只看正中球桌對決：已自動跳過重播／特寫／間隙 → 回合 #${nextRally.id} (${formatTime(nextRally.start)})`;
            }
          } else {
            const lastEnd = state.rallies[state.rallies.length - 1].end;
            if (t > lastEnd + 0.35) {
              stopPlayback();
              showToast('⚡ 已極速快看完最後一個正中球桌實戰回合！', 'info');
              return;
            }
          }
        }
      }

      renderCurrentFrame();
      state.rafId = requestAnimationFrame(loop);
    };
    state.rafId = requestAnimationFrame(loop);
  }

  function startPlayback() {
    if (state.isAnalyzing || state.mode === 'empty' || state.mode === 'imported-novideo') return;
    // If pureDuelOnly is ON and we're starting from dead intro/gap on raw/YouTube, snap right to the upcoming live rally!
    if (!isCategorizedPlayback() && state.pureDuelOnly && state.rallies.length) {
      const t = state.currentTime;
      const inRally = state.rallies.some((r) => t >= r.start - 0.40 && t <= r.end + 0.30);
      if (!inRally) {
        const next = state.rallies.find((r) => r.end > t + 0.15) || state.rallies[0];
        if (next) jumpToTime(Math.max(0, next.start - 0.25));
      }
    }
    state.isPlaying = true;
    updatePlayButtonUI();
    if (state.mode === 'video') {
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
    if (state.mode === 'video' && !el.video.paused) el.video.pause();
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
    if (state.mode === 'video' && el.video.src) {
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

  function updateAutoIdentityPanel() {
    if (!el.autoIdentityPanel) return;
    const pose = state.poseTracking || {};
    const bioA = pose.playerBiomechanics?.A;
    const bioB = pose.playerBiomechanics?.B;
    const idt = pose.identityTracking || null;
    if (!pose.enabled || (!bioA && !bioB)) {
      el.autoIdentityPanel.innerHTML = '<span class="text-slate-400">待分析 · 免手動選左右手（自動套用每局／決勝局 5 分換邊與球衣 Re-ID）</span>';
      return;
    }
    const fmtChip = (name, bio, fallbackCol) => {
      if (!bio) return '';
      const hex = bio.jerseyColorHex || fallbackCol;
      const conf = bio.dominantHandConfidence != null ? ` ${Math.round(bio.dominantHandConfidence * 100)}%` : '';
      return `<span class="inline-flex items-center gap-1 mr-2"><span class="w-2 h-2 rounded-full border border-white/40 inline-block shrink-0" style="background:${escapeHtml(hex)}"></span><b class="text-white">${escapeHtml(shortPlayerName(name))}</b>：${escapeHtml(bio.dominantHandLabel || '自動')}<span class="text-slate-400 font-mono text-[10px]">${conf}</span></span>`;
    };
    const swapCnt = idt?.swapCount || 0;
    const swapBadge = swapCnt > 0
      ? `<span class="inline-flex items-center gap-1 px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/35 text-[10px]">🔄 換邊 ${swapCnt} 次</span>`
      : `<span class="inline-flex items-center gap-1 px-1.5 py-0.2 rounded bg-slate-800 text-slate-300 text-[10px]">🧭 ITTF+球衣鎖定</span>`;
    el.autoIdentityPanel.innerHTML = `<div class="flex flex-wrap items-center gap-y-0.5">${fmtChip(state.players.A, bioA, '#22d3ee')}${fmtChip(state.players.B, bioB, '#fb923c')}${swapBadge}</div>`;
  }

  function renderBiomechanicsTab() {
    updateAutoIdentityPanel();
    if (!el.biomechPlayersGrid) return;
    const pose = state.poseTracking || {};
    const tac = state.tacticalAnalytics || {};
    const bioA = pose.playerBiomechanics?.A;
    const bioB = pose.playerBiomechanics?.B;
    const idt = pose.identityTracking || null;

    if (!pose.enabled || (!bioA && !bioB)) {
      el.biomechStatusBar.innerHTML = `<span class="text-amber-300">尚未啟用或未偵測到 RTMO-s 雙人骨架（${escapeHtml(pose.reason || '請執行一鍵完整實測或上傳影片')}）</span>`;
      if (el.biomechIdentityBar) el.biomechIdentityBar.classList.add('hidden');
      el.biomechPlayersGrid.innerHTML = '<div class="col-span-full p-6 rounded-xl bg-slate-950/70 border border-slate-800 text-xs text-slate-400 text-center">請上傳比賽影片或貼上 YouTube 網址執行一鍵完整分析，自動啟動 RTMO-s 17 關節點骨架、自動左右手辨識、球衣 Re-ID 與 ITTF 換邊追蹤。</div>';
    } else {
      el.biomechStatusBar.innerHTML = `
        <span class="font-semibold text-cyan-200">${escapeHtml(pose.engine || 'RTMO-s + Hand + Jersey Re-ID + ITTF')} · 採樣 ${pose.sampleFps || '--'} fps（共 ${pose.analyzedFrames || 0} 實戰影格）</span>
        <span class="text-[11px] text-slate-300">雙人骨架、慣用手與球衣身分已跨局鎖定，換邊後青色/橘色骨架自動跟隨本人！</span>
      `;

      // Render v3.2 ITTF Side-Swap & Jersey Re-ID Identity Timeline Bar
      if (el.biomechIdentityBar) {
        if (idt) {
          el.biomechIdentityBar.classList.remove('hidden');
          const alignLabel = idt.alignmentMethod === 'serve_ball_motion_aligned_flipped'
            ? '首局發球＋首球自動反轉對齊計分板 A/B'
            : idt.alignmentMethod === 'serve_ball_motion_aligned'
              ? '首局發球＋首球已驗證對齊計分板 A/B'
              : '依起始左/近＝A、右/遠＝B 錨定';
          const jA = idt.playerJerseys?.A || {};
          const jB = idt.playerJerseys?.B || {};
          const swaps = idt.sideSwapEvents || [];
          const swapChips = swaps.length
            ? swaps.map((ev) => `
                <button type="button" class="btn-jump-time inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/12 hover:bg-emerald-500/22 border border-emerald-500/35 text-emerald-200 text-[11px] transition cursor-pointer" data-time="${ev.t}">
                  <span class="font-mono font-bold text-emerald-300">${formatTime(ev.t)}</span>
                  <span>${escapeHtml(ev.reason)}</span>
                </button>
              `).join('')
            : '<span class="text-slate-400">本片段未跨越換邊點（單局內保持原站位，已透過球衣 Re-ID 與 ITTF 規則持續鎖定 AB）</span>';
          el.biomechIdentityBar.innerHTML = `
            <div class="flex flex-wrap items-center justify-between gap-2">
              <div class="flex flex-wrap items-center gap-2 font-semibold text-emerald-300">
                <span>🧭 ITTF 換邊規則（${idt.bestOf === 7 ? '七戰四勝' : '五戰三勝'}・每局＋決勝局 5 分換邊）× 球衣外觀 Re-ID</span>
                <span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] font-normal">${escapeHtml(alignLabel)}</span>
              </div>
              <div class="flex items-center gap-3 text-[11px] text-slate-300">
                <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-full border border-white/50" style="background:${escapeHtml(jA.hex || '#22d3ee')}"></span>${escapeHtml(shortPlayerName(state.players.A))}：${escapeHtml(jA.colorLabel || '球衣')}</span>
                <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-full border border-white/50" style="background:${escapeHtml(jB.hex || '#fb923c')}"></span>${escapeHtml(shortPlayerName(state.players.B))}：${escapeHtml(jB.colorLabel || '球衣')}</span>
              </div>
            </div>
            <div class="flex flex-wrap items-center gap-1.5 pt-0.5">${swapChips}</div>
          `;
        } else {
          el.biomechIdentityBar.classList.add('hidden');
        }
      }

      const renderPlayerCard = (side, name, bio, accent) => {
        if (!bio) return '';
        const depth = bio.stanceDepth || {};
        const nearP = depth.nearPct ?? 0, midP = depth.midPct ?? 0, farP = depth.farPct ?? 0;
        const fhP = bio.forehandPct, bhP = bio.backhandPct;
        const kneeTone = bio.avgKneeFlexionDeg == null ? 'text-slate-400' : (bio.avgKneeFlexionDeg <= 150 ? 'text-emerald-300' : 'text-amber-300');
        const handConfStr = bio.dominantHandConfidence != null ? ` (${Math.round(bio.dominantHandConfidence * 100)}%)` : '';
        const jerseyTag = bio.jerseyColorLabel
          ? `<span class="inline-flex items-center gap-1 px-1.5 py-0.2 rounded bg-slate-900 border border-slate-700 text-[10px] text-slate-300"><span class="w-2 h-2 rounded-full border border-white/40" style="background:${escapeHtml(bio.jerseyColorHex || '#64748b')}"></span>${escapeHtml(bio.jerseyColorLabel)}</span>`
          : '';
        return `
          <div class="studio-subcard rounded-xl p-4 border ${accent.border} space-y-3">
            <div class="flex items-center justify-between flex-wrap gap-2">
              <div>
                <div class="flex items-center gap-2 flex-wrap">
                  <h3 class="text-sm font-bold ${accent.title}">${escapeHtml(name)}</h3>
                  ${jerseyTag}
                </div>
                <p class="text-[11px] text-slate-400">骨架覆蓋 ${bio.poseCoveragePct ?? 0}% · 手部偵測 ${bio.handDetectionPct ?? 0}% · 球拍膠皮辨識 ${bio.racketBladeDetectPct ?? 0}%</p>
                ${bio.dominantHandEvidence ? `<p class="text-[10px] text-cyan-300/90 mt-0.5">AI 慣用手依據：${escapeHtml(bio.dominantHandEvidence)}</p>` : ''}
              </div>
              <span class="px-2.5 py-1 rounded-md text-[11px] font-bold ${accent.pill}" title="${escapeHtml(bio.dominantHandEvidence || '由骨架與球拍自動判別')}">${escapeHtml(bio.dominantHandLabel || '自動判定')}${handConfStr}</span>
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
          ? 'YouTube 時間軸模式 — 點擊「下載 HD 影片補齊骨架與球軌」解鎖 25fps 實測'
          : '已完成實戰分析 — 可標記得失分檢視三段勝率',
        desc: `已識別 ${m.total} 個實戰回合並排除 ${m.replaysCount} 段重播。為確保數據真實，時間軸模式不虛構球速與短長球；如需完整 25fps 彈跳與骨架實測，可重試 HD 下載或上傳本機 MP4。`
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
      el.scoreEventsStrip.innerHTML = '<div class="text-slate-500 text-center py-3">此影片無轉播計分板或尚未執行完整分析（分析含計分板的轉播賽事即自動顯示逐分走勢）</div>';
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
        el.heatmapBounceSummary.innerHTML = '<span class="text-slate-400">尚未有 25fps 著台實測落點（執行完整實測後自動繪製 6 區短/長球熱區）</span>';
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
      ctx.fillText('時間軸模式不虛構落點', w / 2, h / 2 - 8);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 11px Inter, Noto Sans TC, sans-serif';
      ctx.fillText('請重試 HD 下載或上傳本機 MP4 實測', w / 2, h / 2 + 14);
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
    const bs = state.bounceSummary || { total: 0, short: 0, long: 0 };
    const pose = state.poseTracking || {};
    const bioA = pose.playerBiomechanics?.A;
    const bioB = pose.playerBiomechanics?.B;
    const idt = pose.identityTracking || null;
    const cb = state.coachingPlaybook;
    const autoHandText = (pose.enabled && (bioA || bioB))
      ? `${shortPlayerName(state.players.A)}：${bioA?.dominantHandLabel || '自動'}${bioA?.dominantHandConfidence ? ` (${Math.round(bioA.dominantHandConfidence * 100)}%)` : ''}${bioA?.jerseyColorLabel ? `・${bioA.jerseyColorLabel}` : ''}｜${shortPlayerName(state.players.B)}：${bioB?.dominantHandLabel || '自動'}${bioB?.dominantHandConfidence ? ` (${Math.round(bioB.dominantHandConfidence * 100)}%)` : ''}${bioB?.jerseyColorLabel ? `・${bioB.jerseyColorLabel}` : ''}${idt ? `｜ITTF 換邊偵測 ${idt.swapCount || 0} 次` : ''}`
      : '由 RTMO-s 骨架與球拍自動識別（尚未執行骨架追蹤）';
    const provLabel = (state.dataProvenance === 'hd_25fps_pose_racket_measured' || state.dataProvenance === 'hd_25fps_ball_tracking')
      ? `SpinLab Pro 4.0 完整實測（25fps 動態球桌著台 ${bs.total} 次：${bs.short} 短 / ${bs.long} 長${pose.enabled ? `；RTMO-s 骨架覆蓋 ${bioA?.poseCoveragePct ?? 0}% / ${bioB?.poseCoveragePct ?? 0}%` : ''}）`
      : state.dataProvenance === 'prescan_camera_only'
        ? 'YouTube 時間軸模式（已辨識實戰與重播時間點；球速/短長球/骨架需下載 HD MP4）'
        : 'HD 視覺實測分析';
    const strokesSummary = m.avgStrokes != null ? `平均 ${m.avgStrokes.toFixed(1)} 板/回合` : '板數未實測';
    const speedSummary = m.peakSpeed != null ? `最高球速 ${m.peakSpeed} km/h` : '球速未實測';
    const lines = [
      `# SpinLab Pro 4.0 — 動態四點球桌・9 技動作・ITTF 換邊追蹤與戰略檢討報告`,
      `- **賽事影片**：${state.videoName}${state.youtubeUrl ? ` (${state.youtubeUrl})` : ''}`,
      `- **數據來源透明度**：${provLabel}`,
      `- **對陣選手 (OCR / 賽事識別)**：${state.players.A} vs ${state.players.B}`,
      `- **統計分析視角**：**${activePlayer}**（對手：${oppPlayer}）`,
      `- **AI 自動辨識慣用手與球衣換邊**：${autoHandText}`,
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
  // 13. ALL-WEB MULTI-TIER MATCH RADAR & LIVE YOUTUBE SEARCH MODAL (SpinLab Pro 5.0)
  // ==========================================
  async function loadWttCatalog() {
    try {
      const resp = await fetch('/api/wtt/catalog');
      const data = await resp.json();
      state.wttCatalog = data.matches || [];
      state.matchPresets = data.presets || [];
      renderQuickWttChips();
      renderMatchPresetChips();
      renderWttModalGrid(state.wttCatalog);
    } catch (_) {}
  }

  function renderMatchPresetChips() {
    if (!el.matchPresetChips) return;
    const presets = state.matchPresets || [];
    if (!presets.length) return;
    el.matchPresetChips.innerHTML = presets.map((p) => `
      <button type="button" class="btn-match-preset inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-bold bg-amber-500/15 hover:bg-amber-500/30 text-amber-200 border border-amber-400/40 transition cursor-pointer" data-tier="${escapeHtml(p.tier || p.id)}" data-query="${escapeHtml(p.query || '')}" title="${escapeHtml(p.description || '')}">
        <span>${escapeHtml(p.label)}</span>
      </button>
    `).join('');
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
        🌐 台灣國小／全中運／球館／雙打／團體與 WTT 全網搜尋
      </button>
    `;
    const moreBtn = $('btn-more-wtt-inline');
    if (moreBtn) moreBtn.addEventListener('click', openWttModal);
  }

  function renderWttModalGrid(matches) {
    if (!matches.length) {
      el.wttMatchGrid.innerHTML = '<div class="col-span-full py-12 text-center text-sm text-slate-400">找不到符合條件的桌球賽事，請點上方「⚡ 一鍵雷達快搜」或輸入關鍵字搜尋全網 YouTube</div>';
      return;
    }
    el.wttMatchGrid.innerHTML = matches.map((m) => `
      <div class="match-card studio-subcard rounded-xl overflow-hidden flex flex-col cursor-pointer btn-select-wtt-card" data-id="${m.id}">
        <div class="relative h-36 shrink-0 bg-gradient-to-br from-slate-900 via-slate-950 to-indigo-950/60 overflow-hidden">
          <img src="${m.thumbnail}" alt="${escapeHtml(m.title)}" loading="lazy" class="w-full h-full object-cover" onerror="this.style.opacity='0'" />
          <div class="absolute top-2 left-2 flex items-center gap-1 flex-wrap">
            <span class="px-1.5 py-0.5 rounded bg-slate-950/85 text-[10px] font-bold text-cyan-300 border border-cyan-500/30">${escapeHtml(m.category)} · ${escapeHtml(m.round || 'Match')}</span>
            ${m.matchFormat === 'doubles' ? '<span class="px-1.5 py-0.5 rounded bg-fuchsia-500/90 text-[10px] font-bold text-white">👥 雙打</span>' : ''}
            ${m.taiwan_player ? '<span class="px-1.5 py-0.5 rounded bg-emerald-500/90 text-[10px] font-bold text-slate-950">台灣</span>' : ''}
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
              ${(m.tags || []).slice(0, 3).map((tg) => `<span class="px-1.5 py-0.5 rounded bg-slate-900 text-[10px] text-slate-300 border border-slate-800">${escapeHtml(tg)}</span>`).join('')}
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

  async function runWttLiveSearch(tierOverride = 'all', queryOverride = null) {
    const q = (queryOverride != null ? String(queryOverride) : el.wttSearchInput.value).trim();
    if (queryOverride != null && el.wttSearchInput) el.wttSearchInput.value = q;
    if (!q && tierOverride === 'all') { applyWttFilter('all'); return; }
    el.wttMatchGrid.innerHTML = `<div class="col-span-full py-12 text-center text-xs text-cyan-300">🔍 正在即時搜尋全網 YouTube 桌球賽事「${escapeHtml(q || tierOverride)}」...</div>`;
    try {
      const resp = await fetch(`/api/matches/search?q=${encodeURIComponent(q)}&tier=${encodeURIComponent(tierOverride)}&limit=12`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '搜尋失敗');
      renderWttModalGrid(data.matches || []);
    } catch (err) {
      el.wttMatchGrid.innerHTML = `<div class="col-span-full py-12 text-center text-xs text-rose-400">搜尋失敗：${escapeHtml(err.message)}</div>`;
    }
  }

  function openWttModal() {
    el.wttModal.classList.remove('hidden');
    renderMatchPresetChips();
    if (window.lucide) lucide.createIcons();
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
    const headers = ['回合編號', '開始(s)', '結束(s)', '局數比數', '發球方', '發球輪轉', '板數', '最高球速(km/h)', '三段分類', '落點', '短球次數', '長球次數', '技術', '得失分', '數據來源', '主要旋轉', '備註'];
    const rows = state.rallies.map((r) => [
      r.id, r.start, r.end, `"${r.scoreLabel || ''}"`,
      r.server === 'A' ? state.players.A : r.server === 'B' ? state.players.B : '',
      `"${r.serveRuleReason || ''}"`,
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
    downloadFile('spinlab_pro_v50_analysis.csv', csv, 'text/csv;charset=utf-8;');
    showToast('已下載 SpinLab Pro 5.0 CSV 數據表（含發球輪轉、短/長球與物理旋轉）', 'success');
  }

  function exportMarkdown() {
    downloadFile('spinlab_pro_v50_report.md', el.reportTextarea.value, 'text/markdown;charset=utf-8;');
    showToast('已下載 SpinLab Pro 5.0 Markdown 賽後檢討與戰略報告', 'success');
  }

  function switchTab(tabName) {
    state.training.activeTab = (tabName === 'training');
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
    } else if (tabName === 'training') {
      loadTrainingFactory();
      requestAnimationFrame(drawTrainingReviewCanvas);
    }
  }

  // ==========================================
  // 15. EVENT BINDING (SpinLab Pro 3.1)
  // ==========================================
  function bindEvents() {
    el.btnOpenWtt.addEventListener('click', openWttModal);
    if (el.btnWelcomeWtt) el.btnWelcomeWtt.addEventListener('click', openWttModal);
    el.btnCloseWttModal.addEventListener('click', closeWttModal);
    el.wttModal.addEventListener('click', (e) => { if (e.target === el.wttModal) closeWttModal(); });

    // Multi-Angle Categorized Video Source Switcher (Player Bar + 6-Category Vault)
    const onSwitchCatClick = (e) => {
      const btn = e.target.closest('.btn-switch-cat');
      if (btn && btn.dataset.cat) switchVideoSource(btn.dataset.cat);
    };
    if (el.categoryCutPills) el.categoryCutPills.addEventListener('click', onSwitchCatClick);
    if (el.categoryVaultGrid) el.categoryVaultGrid.addEventListener('click', onSwitchCatClick);

    // Unified 1-Click Full Analysis + Live YouTube-URL Auto-Memory Lookup
    el.btnOneclickAnalyze.addEventListener('click', () => startOneClickAnalysis(false));
    if (el.btnForceReanalyze) {
      el.btnForceReanalyze.addEventListener('click', () => startOneClickAnalysis(true));
    }
    el.ytUrlInput.addEventListener('input', () => {
      if (state.ytLookupTimer) clearTimeout(state.ytLookupTimer);
      state.ytLookupTimer = setTimeout(() => checkYouTubeUrlMemory(el.ytUrlInput.value), 220);
    });
    el.ytUrlInput.addEventListener('paste', () => {
      setTimeout(() => checkYouTubeUrlMemory(el.ytUrlInput.value), 30);
    });
    el.ytUrlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') startOneClickAnalysis(false);
    });
    if (el.btnYtMemoryLoad) {
      el.btnYtMemoryLoad.addEventListener('click', () => {
        if (state.ytLookupMatch) {
          const matched = state.ytLookupMatch;
          hydrateLoadedProject(matched.project, matched.result, { fromImport: false, recalled: true });
          showToast(`已秒載記憶庫紀錄「${matched.project?.title || ''}」！`, 'success');
        }
      });
    }
    if (el.btnYtMemoryRerun) {
      el.btnYtMemoryRerun.addEventListener('click', () => {
        const val = el.ytUrlInput.value.trim();
        if (val) downloadAndAnalyzeYouTubeMatch(val, true);
      });
    }

    // Completion Notification Banner Actions
    if (el.btnCompletePureDuel) el.btnCompletePureDuel.addEventListener('click', enterPureDuelPlayback);
    if (el.btnCompleteExport) el.btnCompleteExport.addEventListener('click', exportProjectJson);
    if (el.btnCompleteDismiss) el.btnCompleteDismiss.addEventListener('click', () => el.completeBanner.classList.add('hidden'));

    // 1-Click Project Export / Import (.spinlab.json) & Local Video Link
    if (el.btnExportProject) el.btnExportProject.addEventListener('click', exportProjectJson);
    if (el.btnImportProject) el.btnImportProject.addEventListener('click', () => el.projectImportInput.click());
    if (el.btnWelcomeImport) el.btnWelcomeImport.addEventListener('click', () => el.projectImportInput.click());
    if (el.projectImportInput) {
      el.projectImportInput.addEventListener('change', (e) => {
        if (e.target.files?.[0]) importProjectFile(e.target.files[0]);
        e.target.value = '';
      });
    }
    if (el.btnLinkLocalVideo) el.btnLinkLocalVideo.addEventListener('click', () => el.linkVideoInput.click());
    if (el.btnStageLinkVideo) el.btnStageLinkVideo.addEventListener('click', () => el.linkVideoInput.click());
    if (el.linkVideoInput) {
      el.linkVideoInput.addEventListener('change', (e) => {
        if (e.target.files?.[0]) linkLocalVideoToCurrentProject(e.target.files[0]);
        e.target.value = '';
      });
    }

    // WTT Featured Chips & Modal Cards -> 1-Click Auto-Memory or Full Real Analysis
    el.quickWttChips.addEventListener('click', (e) => {
      const btn = e.target.closest('.btn-quick-wtt');
      if (btn) downloadAndAnalyzeYouTubeMatch(btn.dataset.id, false);
    });
    el.wttMatchGrid.addEventListener('click', (e) => {
      const card = e.target.closest('.btn-select-wtt-card');
      if (card) downloadAndAnalyzeYouTubeMatch(card.dataset.id, false);
    });

    // Keep overlay canvas 100% locked to HTML5 video frames across loads, seeks, and playback!
    ['loadedmetadata', 'loadeddata', 'seeked', 'timeupdate'].forEach((evt) => {
      el.video.addEventListener(evt, () => {
        if (state.mode === 'video') {
          syncStageCanvasSizes();
          renderCurrentFrame();
        }
      });
    });
    el.video.addEventListener('play', () => {
      if (state.mode === 'video' && !state.isPlaying) {
        state.isPlaying = true;
        updatePlayButtonUI();
        startPlaybackLoop();
      }
    });
    el.video.addEventListener('pause', () => {
      if (state.mode === 'video' && state.isPlaying && !el.video.ended) {
        state.isPlaying = false;
        if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = null; }
        updatePlayButtonUI();
        renderCurrentFrame();
      }
    });

    document.querySelectorAll('.wtt-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyWttFilter(btn.dataset.filter));
    });
    el.btnWttLiveSearch.addEventListener('click', runWttLiveSearch);
    el.wttSearchInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') runWttLiveSearch(); });

    // Perspective switcher
    el.btnPerspA.addEventListener('click', () => { state.perspective = 'A'; updatePerspectiveUI(); renderAllAnalytics(); });
    el.btnPerspB.addEventListener('click', () => { state.perspective = 'B'; updatePerspectiveUI(); renderAllAnalytics(); });

    // Upload & Drag-Drop (auto-starts 1-click full analysis for video, or imports .spinlab.json!)
    el.btnUpload.addEventListener('click', () => el.videoInput.click());
    if (el.btnWelcomeUpload) el.btnWelcomeUpload.addEventListener('click', () => el.videoInput.click());
    el.videoInput.addEventListener('change', (e) => {
      if (e.target.files?.[0]) handleLocalVideoFile(e.target.files[0], { autoAnalyze: true });
      e.target.value = '';
    });
    ['dragenter', 'dragover'].forEach((evt) => el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.add('drop-active'); }));
    ['dragleave', 'drop'].forEach((evt) => el.dropzone.addEventListener(evt, (e) => { e.preventDefault(); el.dropzone.classList.remove('drop-active'); }));
    el.dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      if (e.dataTransfer?.files?.[0]) handleLocalVideoFile(e.dataTransfer.files[0], { autoAnalyze: true });
    });

    el.btnCancelAnalysis.addEventListener('click', () => {
      state.cancelAnalysis = true;
      state.activeJobId = null;
      state.isAnalyzing = false;
      setProgressUI(false);
      if (el.btnOneclickAnalyze) el.btnOneclickAnalyze.disabled = false;
      updateOneClickButtonsUI();
    });

    // Playback & Ultra-Fast Pure-Duel Controls
    el.btnPlayPause.addEventListener('click', () => state.isPlaying ? stopPlayback() : startPlayback());
    if (el.btnPrevRally) el.btnPrevRally.addEventListener('click', jumpPrevRally);
    if (el.btnNextRally) el.btnNextRally.addEventListener('click', jumpNextRally);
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

    if (el.btnPureDuelToggle) {
      el.btnPureDuelToggle.addEventListener('click', () => {
        state.pureDuelOnly = !state.pureDuelOnly;
        updatePureDuelUI();
        if (state.pureDuelOnly) {
          if (hasFixedTableCutAvailable() && state.videoSourceMode !== 'fixed_table') {
            switchVideoSource('fixed_table');
          } else {
            showToast('⚡ 已開啟「只看正中球桌對決」：播放時自動跳過重播、特寫、慢動作與回合間隙！', 'success');
          }
        } else {
          if (state.videoSourceMode === 'fixed_table') {
            switchVideoSource('raw');
          } else {
            showToast('已切回完整播放模式（保留重播與特寫片段）', 'info');
          }
        }
      });
    }

    document.querySelectorAll('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spd = parseFloat(btn.dataset.speed);
        state.playbackRate = spd;
        if (state.mode === 'video') el.video.playbackRate = spd;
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

    // Manual Rally Tag (persists automatically!)
    el.btnQuickTag.addEventListener('click', () => {
      const t = +state.currentTime.toFixed(1);
      const nextId = state.rallies.length ? Math.max(...state.rallies.map((r) => r.id)) + 1 : 1;
      state.rallies.push({
        id: nextId, start: t, end: +Math.min(state.duration || t + 2.5, t + 2.5).toFixed(1),
        strokes: 3, peakSpeed: 68, avgSpeed: 54, phase: 'serve', zone: '正手長',
        skill: '正手拉弧圈', outcome: 'win', winner: state.perspective, server: state.perspective,
        scoreLabel: '手動標記', cameraAngle: '固定球桌主視角', liveConfidence: 1.0,
        aiReasons: ['使用者手動標記'], note: '手動標記關鍵回合'
      });
      state.rallies.sort((a, b) => a.start - b.start);
      renderAllAnalytics();
      scheduleAutoSaveProject();
      showToast(`已在 ${formatTime(t)} 新增回合 #${nextId}（已自動保存）`, 'success');
    });

    // Interactive 4-Corner Table Quad Teaching Editor & Scoreboard Box Calibration (SpinLab Pro 4.0!)
    const finishCalibUi = () => {
      state.editTarget = null;
      state.editingQuad = null;
      state.dragCornerIdx = -1;
      state.roiDragStart = null;
      el.roiEditBanner.classList.add('hidden');
      el.overlayCanvas.classList.add('pointer-events-none');
      el.overlayCanvas.classList.remove('cursor-crosshair', 'cursor-grab');
      renderCurrentFrame();
    };

    const startCalib = (target) => {
      if (state.mode === 'empty') {
        showToast('請先載入比賽影片後再校正球桌四點或計分板框', 'warn');
        return;
      }
      stopPlayback();
      state.editTarget = target;
      state.dragCornerIdx = -1;
      if (target === 'table') {
        const curTs = getTableStateAt(state.currentTime);
        state.editingQuad = curTs.quad.map((p) => [p[0], p[1]]);
        el.roiEditText.textContent = '拖曳 ①左上 ②右上 ③右下 ④左下 四個紫色角點對準球桌四邊角，點「✅ 套用並教 AI 記住」';
      } else {
        el.roiEditText.textContent = '在畫面上拖曳框選「轉播計分板區域」，完成後點「套用」';
      }
      el.roiEditBanner.classList.remove('hidden');
      el.overlayCanvas.classList.remove('pointer-events-none');
      el.overlayCanvas.classList.add(target === 'table' ? 'cursor-grab' : 'cursor-crosshair');
      renderCurrentFrame();
    };

    el.btnCalibrateRoi.addEventListener('click', () => startCalib('table'));
    el.btnCalibrateSb.addEventListener('click', () => startCalib('scoreboard'));
    if (el.btnRoiCancel) {
      el.btnRoiCancel.addEventListener('click', () => {
        finishCalibUi();
        showToast('已取消編輯', 'info');
      });
    }
    el.btnRoiDone.addEventListener('click', async () => {
      const doneTarget = state.editTarget;
      const savedQuad = state.editingQuad ? state.editingQuad.map((p) => [+p[0].toFixed(4), +p[1].toFixed(4)]) : null;
      if (doneTarget === 'table' && savedQuad && savedQuad.length === 4) {
        state.tableQuad = savedQuad;
        state.tableNetLine = defaultNetFromQuad(savedQuad, getResolvedOrientation());
        state.roi = quadToRoi(savedQuad);
        state.userCalibratedTable = true;
        finishCalibUi();
        if (state.projectId) {
          await sendTeachAction({
            action: 'set_table_quad',
            quad: savedQuad,
            t: +state.currentTime.toFixed(2),
            remember: true
          });
        } else {
          showToast('📐 已更新球桌四點位置（重新分析時將套用此四點與色譜）', 'success');
        }
        return;
      }
      finishCalibUi();
      scheduleAutoSaveProject();
      showToast('計分板 OCR 框已更新，點擊「強制重跑」套用', 'success');
    });

    // Interactive '🎓 教 AI 修正' Quick-Teach Controls
    if (el.btnTeachTableQuad) {
      el.btnTeachTableQuad.addEventListener('click', () => startCalib('table'));
    }
    if (el.btnTeachFirstServer) {
      el.btnTeachFirstServer.addEventListener('click', async () => {
        const rCur = state.rallies.find((r) => state.currentTime >= r.start - 1.5 && state.currentTime <= r.end + 1.5) || state.rallies[0];
        const gNum = rCur?.gameNum || 1;
        const curFirst = state.serveRotation?.firstServerByGame?.[String(gNum)] || rCur?.server || 'A';
        const nextFirst = curFirst === 'A' ? 'B' : 'A';
        await sendTeachAction({ action: 'set_first_server', gameNum: gNum, firstServer: nextFirst });
      });
    }
    if (el.btnTeachMatchFormat) {
      el.btnTeachMatchFormat.addEventListener('click', async () => {
        const nextFmt = state.matchFormat === 'doubles' ? 'singles' : 'doubles';
        await sendTeachAction({ action: 'set_match_format', matchFormat: nextFmt });
      });
    }
    if (el.matchPresetChips) {
      el.matchPresetChips.addEventListener('click', (e) => {
        const btn = e.target.closest('.btn-match-preset');
        if (!btn) return;
        runWttLiveSearch(btn.dataset.tier || 'all', btn.dataset.query || '');
      });
    }
    if (el.btnTeachFlipA) {
      el.btnTeachFlipA.addEventListener('click', async () => {
        const curH = state.poseTracking?.playerBiomechanics?.A?.dominantHand || 'right';
        const nextH = curH === 'left' ? 'right' : 'left';
        await sendTeachAction({ action: 'set_handedness', player: 'A', hand: nextH, remember: true });
      });
    }
    if (el.btnTeachFlipB) {
      el.btnTeachFlipB.addEventListener('click', async () => {
        const curH = state.poseTracking?.playerBiomechanics?.B?.dominantHand || 'right';
        const nextH = curH === 'left' ? 'right' : 'left';
        await sendTeachAction({ action: 'set_handedness', player: 'B', hand: nextH, remember: true });
      });
    }
    if (el.btnTeachSwapSides) {
      el.btnTeachSwapSides.addEventListener('click', async () => {
        const rCur = state.rallies.find((r) => state.currentTime >= r.start - 1.5 && state.currentTime <= r.end + 1.5) || state.rallies[0];
        if (!rCur) { showToast('目前沒有可修正換邊的回合', 'warn'); return; }
        await sendTeachAction({ action: 'swap_sides', scope: 'game', rallyId: rCur.id, gameNum: rCur.gameNum || 1 });
      });
    }
    if (el.btnTeachNonTable) {
      el.btnTeachNonTable.addEventListener('click', async () => {
        const rCur = state.rallies.find((r) => state.currentTime >= r.start - 1.0 && state.currentTime <= r.end + 1.0);
        if (!rCur) { showToast('請先將影片停在要排除的誤判回合上', 'warn'); return; }
        await sendTeachAction({ action: 'mark_non_table', rallyId: rCur.id });
      });
    }

    const clientToVideoNorm = (e) => {
      const rect = el.overlayCanvas.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (el.overlayCanvas.width / Math.max(1, rect.width));
      const py = (e.clientY - rect.top) * (el.overlayCanvas.height / Math.max(1, rect.height));
      const vr = getVideoRenderRect(el.overlayCanvas.width, el.overlayCanvas.height);
      return {
        x: Math.max(0, Math.min(1, (px - vr.ox) / Math.max(1, vr.rw))),
        y: Math.max(0, Math.min(1, (py - vr.oy) / Math.max(1, vr.rh)))
      };
    };
    el.overlayCanvas.addEventListener('pointerdown', (e) => {
      if (!state.editTarget) return;
      const pt = clientToVideoNorm(e);
      if (state.editTarget === 'table' && state.editingQuad && state.editingQuad.length === 4) {
        // Grab nearest of the 4 corners!
        let bestIdx = 0, bestD = 99;
        state.editingQuad.forEach((c, idx) => {
          const d = Math.hypot(c[0] - pt.x, c[1] - pt.y);
          if (d < bestD) { bestD = d; bestIdx = idx; }
        });
        state.dragCornerIdx = bestIdx;
        state.editingQuad[bestIdx] = [pt.x, pt.y];
        renderCurrentFrame();
        return;
      }
      state.roiDragStart = pt;
    });
    el.overlayCanvas.addEventListener('pointermove', (e) => {
      if (!state.editTarget) return;
      const pt = clientToVideoNorm(e);
      if (state.editTarget === 'table' && state.dragCornerIdx >= 0 && state.editingQuad) {
        state.editingQuad[state.dragCornerIdx] = [pt.x, pt.y];
        renderCurrentFrame();
        return;
      }
      if (!state.roiDragStart) return;
      const box = {
        x: Math.min(state.roiDragStart.x, pt.x),
        y: Math.min(state.roiDragStart.y, pt.y),
        w: Math.max(0.08, Math.abs(pt.x - state.roiDragStart.x)),
        h: Math.max(0.05, Math.abs(pt.y - state.roiDragStart.y))
      };
      if (state.editTarget === 'scoreboard') {
        state.scoreboardRoi = box;
        state.userCalibratedScoreboard = true;
      }
      renderCurrentFrame();
    });
    window.addEventListener('pointerup', () => {
      state.roiDragStart = null;
      if (state.dragCornerIdx >= 0) {
        state.dragCornerIdx = -1;
        renderCurrentFrame();
      }
    });

    // Settings Controls
    if (el.selectTableOrientation) {
      el.selectTableOrientation.addEventListener('change', () => {
        state.settings.tableOrientation = el.selectTableOrientation.value;
        renderProvenanceBanner();
        renderCurrentFrame();
        showToast('已更新球桌拍攝視角座標，點擊「強制重跑」套用至實測落點', 'info');
      });
    }
    if (el.btnProvenanceUpgradeHd) {
      el.btnProvenanceUpgradeHd.addEventListener('click', () => {
        if (state.youtubeUrl) downloadAndAnalyzeYouTubeMatch(state.youtubeUrl, true);
      });
    }
    if (el.chkEnablePose) el.chkEnablePose.addEventListener('change', () => { state.settings.enablePose = el.chkEnablePose.checked; });
    if (el.chkAutoCut) el.chkAutoCut.addEventListener('change', () => { state.settings.autoCutFixedTable = el.chkAutoCut.checked; });
    if (el.toggleSkeleton) el.toggleSkeleton.addEventListener('change', () => { state.settings.showSkeleton = el.toggleSkeleton.checked; renderCurrentFrame(); });
    if (el.toggleRacket) el.toggleRacket.addEventListener('change', () => { state.settings.showRacket = el.toggleRacket.checked; renderCurrentFrame(); });
    if (el.selectMaxDuration) {
      el.selectMaxDuration.addEventListener('change', () => {
        state.settings.maxDuration = Number(el.selectMaxDuration.value) || 0;
        const msg = state.settings.maxDuration === 0
          ? '已切換為「整場完整分析（不限時長）」— 支援 30–90+ 分鐘全場分析！'
          : `已設為僅分析前 ${Math.round(state.settings.maxDuration / 60)} 分鐘（重新分析時套用）`;
        showToast(msg, 'info');
      });
    }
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

    // Delegated Document Clicks: Saved Memory Library, Timestamp Jumps & AI Audit Override
    document.addEventListener('click', (e) => {
      const loadProj = e.target.closest('.btn-load-saved-proj');
      if (loadProj && loadProj.dataset.pid) {
        loadSavedProjectById(loadProj.dataset.pid);
        return;
      }
      const delProj = e.target.closest('.btn-del-saved-proj');
      if (delProj && delProj.dataset.pid) {
        e.stopPropagation();
        deleteSavedProject(delProj.dataset.pid);
        return;
      }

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
            scheduleAutoSaveProject();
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
            scheduleAutoSaveProject();
            showToast(`已將回合 #${id} 移至重播清單並排除統計`, 'info');
          }
        }
      }
    });

    // Rally Table Delegated Events (auto-saves edits back to project memory!)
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
          scheduleAutoSaveProject();
        }
        return;
      }
      const delBtn = e.target.closest('.btn-delete-rally');
      if (delBtn) {
        const id = Number(delBtn.dataset.id);
        state.rallies = state.rallies.filter((x) => x.id !== id);
        renderAllAnalytics();
        scheduleAutoSaveProject();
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
      scheduleAutoSaveProject();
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

    // Keyboard Shortcuts & Window Focus
    window.addEventListener('focus', stopTitleFlash);
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); state.isPlaying ? stopPlayback() : startPlayback(); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); stopPlayback(); jumpToTime(state.currentTime - 1 / 24); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); stopPlayback(); jumpToTime(state.currentTime + 1 / 24); }
      else if (e.key === '[') { e.preventDefault(); jumpPrevRally(); }
      else if (e.key === ']') { e.preventDefault(); jumpNextRally(); }
      else if (e.code === 'Escape') {
        if (state.editTarget) finishCalibUi();
        closeWttModal();
        closeLLMModal();
      }
    });
    window.addEventListener('resize', () => { syncStageCanvasSizes(); renderCurrentFrame(); });

    // Optional Ultra-Low-Token Cloud / Local LLM Co-Pilot Bindings (SpinLab Pro 4.1)
    el.btnOpenLlmModal?.addEventListener('click', openLLMModal);
    el.btnOpenLlmFromCoach?.addEventListener('click', openLLMModal);
    el.btnCloseLlmModal?.addEventListener('click', closeLLMModal);
    el.btnLlmCancel?.addEventListener('click', closeLLMModal);
    el.llmModal?.addEventListener('click', (e) => { if (e.target === el.llmModal) closeLLMModal(); });
    el.llmProviderSelect?.addEventListener('change', () => populateLLMModelsForProvider(el.llmProviderSelect.value, null));
    el.llmModelSelect?.addEventListener('change', () => {
      if (el.llmModelCustom && el.llmModelSelect.value) el.llmModelCustom.value = el.llmModelSelect.value;
    });
    el.btnLlmSave?.addEventListener('click', saveLLMConfigFromModal);
    el.btnLlmTest?.addEventListener('click', testLLMConnectionFromModal);
    el.btnLlmClearKey?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/llm/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ clearApiKey: true })
        });
        const data = await res.json();
        if (data.config) {
          state.llmConfig = data.config;
          if (el.llmApiKeyInput) el.llmApiKeyInput.value = '';
          renderLLMHeaderAndModal();
          showToast('已清除本機儲存的 API Key', 'info');
        }
      } catch (err) {
        showToast(`清除 API Key 失敗：${err.message}`, 'warn');
      }
    });
    el.btnLlmResetUsage?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/llm/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ resetUsage: true })
        });
        const data = await res.json();
        if (data.config) {
          state.llmConfig = data.config;
          renderLLMHeaderAndModal();
          showToast('已歸零 Token 累計計數', 'info');
        }
      } catch (err) {
        showToast(`歸零失敗：${err.message}`, 'warn');
      }
    });
    el.btnLlmCalibrateOpening?.addEventListener('click', runLLMOpeningCalibration);
    el.btnLlmReviewRally?.addEventListener('click', runLLMRallyReview);
    el.btnLlmGenerateDossier?.addEventListener('click', runLLMTacticalDossier);
    el.llmDossierBody?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-jump-rally-id]');
      if (!btn) return;
      const rid = Number(btn.dataset.jumpRallyId);
      const r = state.rallies.find((x) => Number(x.id) === rid);
      if (r) jumpToTime(r.start);
    });
  }

  // ==========================================
  // 15B. OPTIONAL ULTRA-LOW-TOKEN LLM CO-PILOT (SpinLab Pro 4.1)
  // ==========================================
  async function loadLLMConfig() {
    try {
      const r = await fetch('/api/llm/config');
      if (!r.ok) return;
      state.llmConfig = await r.json();
      renderLLMHeaderAndModal();
    } catch (_) {}
  }

  function populateLLMModelsForProvider(providerId, currentModel) {
    const presets = state.llmConfig?.presets || [];
    const p = presets.find((x) => x.id === providerId) || presets[0];
    if (!p || !el.llmModelSelect) return;
    el.llmModelSelect.innerHTML = (p.models || []).map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`).join('');
    const pick = currentModel || p.defaultModel || '';
    const hasOpt = (p.models || []).some((m) => m.id === pick);
    if (hasOpt) el.llmModelSelect.value = pick;
    if (el.llmModelCustom) el.llmModelCustom.value = pick;
    if (el.llmBaseUrlInput && providerId === 'custom' && !el.llmBaseUrlInput.value) {
      el.llmBaseUrlInput.value = p.defaultBaseUrl || 'http://localhost:11434/v1';
    }
  }

  function renderLLMHeaderAndModal(skipFormInputs = false) {
    const cfg = state.llmConfig;
    if (!cfg) return;
    if (el.btnOpenLlmModal && el.llmHeaderDot && el.llmHeaderLabel) {
      if (cfg.enabled) {
        const provShort = cfg.provider === 'gemini' ? 'Gemini' : cfg.provider === 'openai' ? 'OpenAI' : '本機/自訂';
        const mShort = (cfg.model || '').replace('gemini-', '').replace('gpt-', '').slice(0, 14);
        el.btnOpenLlmModal.className = 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-violet-600/25 hover:bg-violet-500/35 text-violet-200 border border-violet-400/60 transition cursor-pointer shadow-md shadow-violet-600/15';
        el.llmHeaderDot.className = 'w-2 h-2 rounded-full bg-emerald-400 animate-pulse shrink-0';
        el.llmHeaderLabel.textContent = `🧠 大模型：${provShort} ${mShort}`;
      } else {
        el.btnOpenLlmModal.className = 'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-800/90 hover:bg-violet-500/20 text-slate-200 border border-slate-700 hover:border-violet-400/50 transition cursor-pointer';
        el.llmHeaderDot.className = 'w-2 h-2 rounded-full bg-slate-500 shrink-0';
        el.llmHeaderLabel.textContent = '🧠 大模型：關閉 (0 Token)';
      }
    }

    if (!skipFormInputs) {
      if (el.llmToggleEnabled) el.llmToggleEnabled.checked = !!cfg.enabled;
      if (el.llmProviderSelect) el.llmProviderSelect.value = cfg.provider || 'gemini';
      populateLLMModelsForProvider(cfg.provider || 'gemini', cfg.model);
      if (el.llmBaseUrlInput) el.llmBaseUrlInput.value = cfg.baseUrl || (cfg.provider === 'custom' ? 'http://localhost:11434/v1' : '');
      if (el.llmAutoCalibrate) el.llmAutoCalibrate.checked = !!cfg.autoCalibrate;
    }
    if (el.llmKeyStatus) {
      el.llmKeyStatus.textContent = cfg.hasApiKey
        ? `已儲存：${cfg.apiKeyMasked}`
        : (cfg.provider === 'custom' ? '本機 Ollama 免 Key' : '尚未設定');
      el.llmKeyStatus.className = cfg.hasApiKey ? 'text-[10px] font-mono text-emerald-300' : 'text-[10px] font-mono text-slate-400';
    }
    const u = cfg.usage || {};
    const totalToks = Number(u.totalTokens || 0);
    if (el.llmUsageTokens) el.llmUsageTokens.textContent = `${u.totalCalls || 0} 次 · ${totalToks.toLocaleString()} tok`;
    if (el.llmUsageCost) {
      el.llmUsageCost.textContent = cfg.isLocalFree
        ? 'NT$0.00（本機免費）'
        : `NT$${Number(u.estimatedNtd || 0).toFixed(2)} ($${Number(u.estimatedUsd || 0).toFixed(4)})`;
    }
    if (el.llmUsageSaved) {
      const avgPerCall = (u.totalCalls || 0) > 0 ? totalToks / u.totalCalls : 2500;
      const pct = Math.max(0, Math.min(99.9, (1 - avgPerCall / 972000) * 100));
      el.llmUsageSaved.textContent = `單次省 ${pct.toFixed(1)}% Token`;
    }
  }

  function openLLMModal() {
    if (!el.llmModal) return;
    if (el.llmTestStatus) el.llmTestStatus.classList.add('hidden');
    if (el.llmApiKeyInput) el.llmApiKeyInput.value = '';
    renderLLMHeaderAndModal(false);
    el.llmModal.classList.remove('hidden');
    if (!state.llmConfig) loadLLMConfig();
  }

  function closeLLMModal() {
    el.llmModal?.classList.add('hidden');
  }

  function collectLLMFormPayload() {
    return {
      enabled: !!el.llmToggleEnabled?.checked,
      provider: el.llmProviderSelect?.value || 'gemini',
      model: (el.llmModelCustom?.value || el.llmModelSelect?.value || '').trim(),
      baseUrl: (el.llmBaseUrlInput?.value || '').trim(),
      apiKey: (el.llmApiKeyInput?.value || '').trim() || undefined,
      autoCalibrate: !!el.llmAutoCalibrate?.checked
    };
  }

  async function saveLLMConfigFromModal() {
    const payload = collectLLMFormPayload();
    try {
      const resp = await fetch('/api/llm/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '儲存設定失敗');
      state.llmConfig = data.config;
      if (el.llmApiKeyInput) el.llmApiKeyInput.value = '';
      renderLLMHeaderAndModal(false);
      closeLLMModal();
      showToast(
        data.config.enabled
          ? `🧠 已啟用選配大模型（${data.config.provider} / ${data.config.model}）`
          : '已關閉雲端大模型（回到 0 Token 純本機離線模式）',
        'success'
      );
    } catch (err) {
      showToast(`設定儲存失敗：${err.message}`, 'warn');
    }
  }

  async function testLLMConnectionFromModal() {
    if (!el.llmTestStatus) return;
    const payload = collectLLMFormPayload();
    el.llmTestStatus.className = 'rounded-lg px-3 py-2 text-xs font-medium bg-cyan-500/15 border border-cyan-500/40 text-cyan-200';
    el.llmTestStatus.textContent = '🔌 正在發送 ~20 Token 測試連線...';
    el.llmTestStatus.classList.remove('hidden');
    try {
      const resp = await fetch('/api/llm/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '連線測試失敗');
      el.llmTestStatus.className = 'rounded-lg px-3 py-2 text-xs font-medium bg-emerald-500/15 border border-emerald-500/45 text-emerald-200';
      el.llmTestStatus.textContent = `✅ 連線成功！延遲 ${data.latencyMs}ms · 消耗 ${data.usage?.totalTokens || 0} Token（約 NT$${Number(data.usage?.estimatedNtd || 0).toFixed(4)}）`;
      // Refresh usage counters ONLY without resetting unsaved form fields!
      try {
        const r = await fetch('/api/llm/config');
        if (r.ok) {
          state.llmConfig = await r.json();
          renderLLMHeaderAndModal(true);
        }
      } catch (_) {}
    } catch (err) {
      el.llmTestStatus.className = 'rounded-lg px-3 py-2 text-xs font-medium bg-rose-500/15 border border-rose-500/45 text-rose-200';
      el.llmTestStatus.textContent = `❌ 連線失敗：${err.message}`;
    }
  }

  function ensureLLMReadyOrPrompt() {
    if (!state.llmConfig?.enabled) {
      showToast('大模型目前為關閉（0 Token 離線模式）。已為您開啟設定視窗，開啟開關並填入 API Key（或本機 Ollama）即可使用！', 'info');
      openLLMModal();
      return false;
    }
    if (!state.projectId) {
      showToast('請先分析或載入一場比賽專案，再使用大模型複核。', 'warn');
      return false;
    }
    return true;
  }

  async function runLLMOpeningCalibration() {
    if (!ensureLLMReadyOrPrompt()) return;
    const btn = el.btnLlmCalibrateOpening;
    const orig = btn ? btn.innerHTML : '';
    if (btn) { btn.disabled = true; btn.textContent = '🧠 1圖校準中...'; }
    try {
      const rawT = Number(state.currentTime || 0);
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.projectId)}/llm/calibrate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ timestampSec: rawT > 0.5 ? rawT : null, applyToProject: true, rememberHandedness: true })
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '1 圖開局校準失敗');
      if (data.llmConfig) { state.llmConfig = data.llmConfig; renderLLMHeaderAndModal(true); }
      if (data.teachingMemory) { state.teachingMemory = data.teachingMemory; updateTeachingMemorySummaryUI(); }
      if (data.result) {
        const keepTime = state.currentTime;
        applyAnalysisResult(data.result, { autoPureDuel: false, preserveTime: true });
        state.currentTime = keepTime;
        renderCurrentFrame();
      }
      const cal = data.calibration || {};
      const u = data.usage || {};
      showToast(
        `🧠 1 圖校準完成！${cal.playerAName || 'A'}(${cal.playerAHand === 'left' ? '左手' : '右手'}) vs ${cal.playerBName || 'B'}(${cal.playerBHand === 'left' ? '左手' : '右手'}) · 僅耗 ${u.totalTokens || 0} Token (NT$${Number(u.estimatedNtd || 0).toFixed(3)}，省 ${u.savedPctVsRawVideo || 99.8}%)`,
        'success'
      );
    } catch (err) {
      showToast(`1 圖校準失敗：${err.message}`, 'warn');
    } finally {
      if (btn) { btn.disabled = false; btn.innerHTML = orig; }
    }
  }

  function renderLiveRallyVLMReview(rally) {
    if (!el.liveVlmRallyReview) return;
    const rev = rally?.vlmReview;
    if (!rev) {
      el.liveVlmRallyReview.classList.add('hidden');
      el.liveVlmRallyReview.innerHTML = '';
      return;
    }
    const collageUrl = state.rallyCollageCache[rally.id] || '';
    const u = rev.usage || {};
    const strokesHtml = (rev.strokes || []).map((s, idx) => (
      `${idx > 0 ? '<span class="text-slate-500">→</span>' : ''}<span class="px-1.5 py-0.5 rounded bg-slate-900/90 border border-violet-500/35 text-violet-100 text-[10px]"><b>${escapeHtml(s.player || '')}</b> ${escapeHtml(s.techniqueLabel || s.categoryZh || '')}</span>`
    )).join(' ');
    const winLabel = rev.winner === 'A'
      ? `${shortPlayerName(state.players.A)} 得分`
      : rev.winner === 'B'
        ? `${shortPlayerName(state.players.B)} 得分`
        : '勝方待確認';
    el.liveVlmRallyReview.innerHTML = `
      <div class="flex items-center justify-between gap-2 flex-wrap">
        <span class="font-bold text-violet-200">🎬 大模型 6 格複核 · 發球：${escapeHtml(rev.serveType || '--')} · 結果：${escapeHtml(winLabel)}</span>
        <span class="text-[10px] font-mono text-emerald-300">${u.totalTokens || 0} tok · NT$${Number(u.estimatedNtd || 0).toFixed(3)}</span>
      </div>
      ${collageUrl ? `<img src="${collageUrl}" alt="6格回合拼圖" class="w-full rounded border border-violet-500/35 mt-1" />` : ''}
      ${strokesHtml ? `<div class="flex flex-wrap items-center gap-1 pt-0.5">${strokesHtml}</div>` : ''}
      ${rev.pointReason ? `<div class="text-slate-200"><b>判讀：</b>${escapeHtml(rev.pointReason)}</div>` : ''}
      ${rev.rallySummaryZh ? `<div class="text-slate-300">${escapeHtml(rev.rallySummaryZh)}</div>` : ''}
      ${rev.tacticalTip ? `<div class="text-amber-300"><b>💡 教練建議：</b>${escapeHtml(rev.tacticalTip)}</div>` : ''}
    `;
    el.liveVlmRallyReview.classList.remove('hidden');
  }

  async function runLLMRallyReview() {
    if (!ensureLLMReadyOrPrompt()) return;
    const rawT = Number(state.currentTime || 0);
    const active = state.rallies.find((r) => rawT >= r.start - 0.8 && rawT <= r.end + 0.8) || state.rallies[0];
    if (!active) {
      showToast('找不到可複核的回合，請先點選任一實戰回合。', 'warn');
      return;
    }
    const btn = el.btnLlmReviewRally;
    const orig = btn ? btn.innerHTML : '';
    if (btn) { btn.disabled = true; btn.textContent = '🎬 拼圖複核中...'; }
    try {
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.projectId)}/llm/review-rally`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rallyId: active.id, applyCorrection: true })
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '6 格回合複核失敗');
      if (data.llmConfig) { state.llmConfig = data.llmConfig; renderLLMHeaderAndModal(true); }
      if (data.collageDataUrl) state.rallyCollageCache[active.id] = data.collageDataUrl;
      if (data.result) {
        const keepTime = state.currentTime;
        applyAnalysisResult(data.result, { autoPureDuel: false, preserveTime: true });
        state.currentTime = keepTime;
        renderCurrentFrame();
      }
      const updatedRally = state.rallies.find((r) => Number(r.id) === Number(active.id)) || active;
      state.lastVlmReviewRallyKey = '';
      renderLiveRallyVLMReview(updatedRally);
      const u = data.usage || {};
      showToast(
        `🎬 回合 #${active.id} 6 格拼圖複核完成！僅耗 ${u.totalTokens || 0} Token (NT$${Number(u.estimatedNtd || 0).toFixed(3)})`,
        'success'
      );
    } catch (err) {
      showToast(`6 格複核失敗：${err.message}`, 'warn');
    } finally {
      if (btn) { btn.disabled = false; btn.innerHTML = orig; }
    }
  }

  function renderLLMDossier() {
    if (!el.llmDossierBody) return;
    const d = state.llmDossier;
    if (!d) {
      if (el.llmDossierUsageBadge) el.llmDossierUsageBadge.classList.add('hidden');
      el.llmDossierBody.innerHTML = '<div class="text-xs text-slate-400">點擊「✨ 產生大模型深度總評」，即可根據本場 SpinLab Pro 實測三段數據、短長球、9 大技術動作與關鍵回合，產出專屬賽後總評、對手弱點與下一場致勝劇本（0 影片上傳，僅 ~3K 純文字 Token）。</div>';
      return;
    }
    const u = d.usage || {};
    if (el.llmDossierUsageBadge) {
      el.llmDossierUsageBadge.textContent = `${d.model || d.provider || 'LLM'} · ${u.totalTokens || 0} tok · NT$${Number(u.estimatedNtd || 0).toFixed(3)} (省 ${u.savedPctVsRawVideo || 99.6}%)`;
      el.llmDossierUsageBadge.classList.remove('hidden');
    }
    const renderProfile = (prof, accentCls) => {
      if (!prof || (!prof.strengths?.length && !prof.vulnerabilities?.length)) return '';
      const sList = (prof.strengths || []).map((x) => `<li class="text-emerald-200">+ ${escapeHtml(x)}</li>`).join('');
      const vList = (prof.vulnerabilities || []).map((x) => `<li class="text-rose-200">− ${escapeHtml(x)}</li>`).join('');
      return `
        <div class="rounded-lg bg-slate-950/85 border ${accentCls} p-3 space-y-1.5">
          <div class="font-bold text-white text-xs">${escapeHtml(prof.name || '')}</div>
          ${sList ? `<ul class="space-y-0.5 text-[11px]">${sList}</ul>` : ''}
          ${vList ? `<ul class="space-y-0.5 text-[11px] pt-1 border-t border-slate-800">${vList}</ul>` : ''}
        </div>`;
    };
    const tpHtml = (d.keyTurningPoints || []).map((tp) => {
      const chips = (tp.rallyIds || []).map((rid) => `<button type="button" data-jump-rally-id="${rid}" class="px-1.5 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/35 text-cyan-200 border border-cyan-500/40 text-[10px] font-mono cursor-pointer">#${rid}</button>`).join(' ');
      return `<div class="rounded-lg bg-slate-950/75 border border-slate-800 p-2.5 text-[11px] space-y-1"><div class="flex items-center justify-between gap-2"><span class="font-bold text-amber-300">${escapeHtml(tp.title || '')}</span><span class="flex gap-1">${chips}</span></div><p class="text-slate-300">${escapeHtml(tp.analysis || '')}</p></div>`;
    }).join('');
    const planHtml = (d.nextMatchGameplan || []).map((g) => (
      `<div class="rounded-lg bg-emerald-950/25 border border-emerald-500/30 p-2.5 text-[11px] space-y-1"><div class="font-bold text-emerald-300">${escapeHtml(g.phase || '')}</div><div class="text-white font-medium">${escapeHtml(g.action || '')}</div><div class="text-slate-400">${escapeHtml(g.why || '')}</div></div>`
    )).join('');
    const drillsHtml = (d.trainingDrills || []).map((dr) => (
      `<div class="rounded-lg bg-cyan-950/25 border border-cyan-500/30 p-2.5 text-[11px] space-y-0.5"><div class="font-bold text-cyan-300">${escapeHtml(dr.name || '')}</div><div class="text-slate-200">${escapeHtml(dr.setup || '')}</div><div class="text-slate-400">目標：${escapeHtml(dr.goal || '')}</div></div>`
    )).join('');

    el.llmDossierBody.innerHTML = `
      <div class="space-y-3">
        <div class="rounded-lg bg-violet-500/15 border border-violet-400/40 p-3 space-y-1">
          <div class="text-sm font-extrabold text-violet-100">「${escapeHtml(d.headline || '國家隊總教練深度總評')}」</div>
          <p class="text-xs text-slate-200 leading-relaxed">${escapeHtml(d.executiveSummary || '')}</p>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-2.5">
          ${renderProfile(d.playerAProfile, 'border-cyan-500/35')}
          ${renderProfile(d.playerBProfile, 'border-amber-500/35')}
        </div>
        ${tpHtml ? `<div class="space-y-1.5"><div class="text-[11px] font-bold text-amber-300">⚡ 關鍵轉折點（點擊編號跳轉回放）</div><div class="grid grid-cols-1 md:grid-cols-2 gap-2">${tpHtml}</div></div>` : ''}
        ${planHtml ? `<div class="space-y-1.5"><div class="text-[11px] font-bold text-emerald-300">🎯 下一場必勝戰術劇本（${escapeHtml(d.focusName || '')}視角）</div><div class="grid grid-cols-1 md:grid-cols-3 gap-2">${planHtml}</div></div>` : ''}
        ${drillsHtml ? `<div class="space-y-1.5"><div class="text-[11px] font-bold text-cyan-300">🏋️ 針對性多球訓練課表</div><div class="grid grid-cols-1 md:grid-cols-2 gap-2">${drillsHtml}</div></div>` : ''}
      </div>
    `;
  }

  async function runLLMTacticalDossier() {
    if (!ensureLLMReadyOrPrompt()) return;
    const btn = el.btnLlmGenerateDossier;
    const orig = btn ? btn.innerHTML : '';
    if (btn) { btn.disabled = true; btn.textContent = '✨ 總教練深度撰寫中...'; }
    try {
      const resp = await fetch(`/api/projects/${encodeURIComponent(state.projectId)}/llm/coach-dossier`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ focusPlayer: state.perspective || 'A' })
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || '總教練深度總評失敗');
      if (data.llmConfig) { state.llmConfig = data.llmConfig; renderLLMHeaderAndModal(); }
      state.llmDossier = data.dossier || null;
      renderLLMDossier();
      const u = data.usage || {};
      showToast(
        `🧠 國家隊總教練深度總評完成！純文字僅耗 ${u.totalTokens || 0} Token (NT$${Number(u.estimatedNtd || 0).toFixed(3)}，省 ${u.savedPctVsRawVideo || 99.6}%)`,
        'success'
      );
    } catch (err) {
      showToast(`總教練深度總評失敗：${err.message}`, 'warn');
    } finally {
      if (btn) { btn.disabled = false; btn.innerHTML = orig; }
    }
  }

  // ==========================================
  // 15B. SPINLAB PRO 5.0: "AI TRAINS AI" TRAINING FACTORY & 1-SECOND HUMAN GATEKEEPER
  // ==========================================
  const TRAIN_CAT_META = {
    main_table_play: { label: '🏓 正中球桌', badgeCls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' },
    closeup_player: { label: '👤 純拍人特寫', badgeCls: 'bg-rose-500/20 text-rose-300 border-rose-500/40' },
    replay_slowmo: { label: '🎬 斜拍／重播', badgeCls: 'bg-amber-500/20 text-amber-300 border-amber-500/40' },
    crowd_other: { label: '🏟️ 觀眾／過場', badgeCls: 'bg-slate-700/60 text-slate-300 border-slate-600' }
  };

  function getSelectedTrainingSample() {
    if (!state.training.selectedId) return null;
    return (state.training.samples || []).find((s) => s.id === state.training.selectedId) || null;
  }

  function renderTrainingSummaryUI() {
    const sum = state.training.summary;
    const cm = state.training.customModels;
    if (sum) {
      if (el.badgeTrainingPending) {
        el.badgeTrainingPending.textContent = String(sum.pending || 0);
      }
      if (el.trainSummaryPill) {
        el.trainSummaryPill.textContent = `總計 ${sum.total || 0} · 待把關 ${sum.pending || 0} · 已核准 ${sum.approved || 0}`;
      }
      const rPct = sum.readinessPct || {};
      const tg = sum.targets || { cameraCls: 200, tablePose: 120, ballDet: 150 };
      if (el.trainReadyCameraLbl) el.trainReadyCameraLbl.textContent = `${sum.approved || 0} / ${tg.cameraCls || 200}`;
      if (el.trainReadyCameraBar) el.trainReadyCameraBar.style.width = `${rPct.cameraCls || 0}%`;
      const tblDone = (sum.approvedTableQuads || 0) + Math.min(40, sum.approvedNegativeFrames || 0);
      if (el.trainReadyTableLbl) el.trainReadyTableLbl.textContent = `${tblDone} / ${tg.tablePose || 120}`;
      if (el.trainReadyTableBar) el.trainReadyTableBar.style.width = `${rPct.tablePose || 0}%`;
      if (el.trainReadyBallLbl) el.trainReadyBallLbl.textContent = `${sum.approvedBallPoints || 0} / ${tg.ballDet || 150}`;
      if (el.trainReadyBallBar) el.trainReadyBallBar.style.width = `${rPct.ballDet || 0}%`;
    }
    if (cm) {
      const paintCard = (node, info, fallbackTxt) => {
        if (!node || !info) return;
        if (info.ready) {
          node.textContent = `✅ 已接管 (${info.sizeMb}MB)`;
          node.className = 'px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-500/20 text-emerald-300 border border-emerald-400/50';
        } else {
          node.textContent = fallbackTxt;
          node.className = 'px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300 border border-slate-700';
        }
      };
      paintCard(el.onnxStatusCameraCls, cm.cameraCls, '內建硬閘門');
      paintCard(el.onnxStatusTablePose, cm.tablePose, '內建色彩+幾何');
      paintCard(el.onnxStatusBallTrack, cm.ballTrack, '內建物理球軌');
    }
  }

  function renderTrainingSampleList() {
    if (!el.trainSampleList) return;
    const list = state.training.samples || [];
    if (!list.length) {
      el.trainSampleList.innerHTML = `<div class="text-slate-400 text-center py-8 leading-relaxed">目前「${state.training.statusFilter === 'pending' ? '待把關' : state.training.statusFilter === 'approved' ? '已核准' : '全部'}」清單無樣本。<br/>點上方「⚡ 從本場自動收割預分類」立即開始！</div>`;
      return;
    }
    el.trainSampleList.innerHTML = list.map((s) => {
      const active = s.id === state.training.selectedId;
      const cm = TRAIN_CAT_META[s.category] || TRAIN_CAT_META.main_table_play;
      const stDot = s.status === 'approved' ? '✅' : (s.status === 'rejected' ? '❌' : '⏳');
      return `
        <button type="button" class="train-sample-item w-full text-left flex items-center gap-2 p-1.5 rounded-lg border transition cursor-pointer ${active ? 'bg-fuchsia-500/20 border-fuchsia-400' : 'bg-slate-950/75 border-slate-800 hover:border-slate-600'}" data-sid="${escapeHtml(s.id)}">
          <img src="${escapeHtml(s.imageUrl)}" alt="" loading="lazy" class="w-16 h-10 object-cover rounded bg-black shrink-0" />
          <div class="min-w-0 flex-1">
            <div class="flex items-center justify-between gap-1">
              <span class="px-1.5 py-0.2 rounded border text-[10px] font-bold ${cm.badgeCls}">${cm.label}</span>
              <span class="text-[10px] font-mono text-slate-400">${stDot} ${Math.round((s.aiConfidence || 0) * 100)}%</span>
            </div>
            <div class="text-[10px] text-slate-300 truncate mt-0.5">${escapeHtml(s.sourceTitle || s.sourceProjectId || '比賽樣本')} · ${formatTime(s.timestampSec || 0)}</div>
          </div>
        </button>
      `;
    }).join('');
  }

  function selectTrainingSample(sampleId) {
    state.training.selectedId = sampleId;
    renderTrainingSampleList();
    const s = getSelectedTrainingSample();
    if (!s) {
      if (el.trainCurTitle) el.trainCurTitle.textContent = '尚未選取待把關樣本';
      if (el.trainCurStatusBadge) el.trainCurStatusBadge.textContent = '--';
      if (el.trainCanvasEmpty) el.trainCanvasEmpty.classList.remove('hidden');
      drawTrainingReviewCanvas();
      return;
    }
    if (el.trainCanvasEmpty) el.trainCanvasEmpty.classList.add('hidden');
    if (el.trainCurTitle) {
      const cm = TRAIN_CAT_META[s.category] || TRAIN_CAT_META.main_table_play;
      el.trainCurTitle.textContent = `${cm.label} ｜ ${s.sourceTitle || s.sourceProjectId || ''} (${formatTime(s.timestampSec || 0)})`;
    }
    if (el.trainCurNote) {
      el.trainCurNote.textContent = s.aiNote || '拖曳紫色 4 角修正球桌、單擊畫面標記白球，按 Enter 核准跳下一張！';
    }
    if (el.trainCurStatusBadge) {
      el.trainCurStatusBadge.textContent = s.status === 'approved' ? '✅ 已核准' : (s.status === 'rejected' ? '❌ 已排除' : '⏳ 待把關');
      el.trainCurStatusBadge.className = s.status === 'approved'
        ? 'px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
        : 'px-2 py-0.5 rounded text-[10px] font-mono bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-500/40';
    }
    // Highlight current category button
    document.querySelectorAll('.train-cat-set-btn').forEach((btn) => {
      const act = btn.dataset.cat === s.category;
      btn.classList.toggle('ring-2', act);
      btn.classList.toggle('ring-white', act);
    });
    if (state.training.imgUrlLoaded !== s.imageUrl) {
      const img = new Image();
      img.onload = () => {
        state.training.imgObj = img;
        state.training.imgUrlLoaded = s.imageUrl;
        drawTrainingReviewCanvas();
      };
      img.src = s.imageUrl;
    } else {
      drawTrainingReviewCanvas();
    }
  }

  function getTrainingCanvasRenderRect(cw, ch) {
    const img = state.training.imgObj;
    if (!img || !img.naturalWidth || !img.naturalHeight) return { ox: 0, oy: 0, rw: cw, rh: ch };
    const ir = img.naturalWidth / img.naturalHeight;
    const cr = cw / Math.max(1, ch);
    if (cr > ir) {
      const rh = ch;
      const rw = ch * ir;
      return { ox: (cw - rw) * 0.5, oy: 0, rw, rh };
    }
    const rw = cw;
    const rh = cw / ir;
    return { ox: 0, oy: (ch - rh) * 0.5, rw, rh };
  }

  function drawTrainingReviewCanvas() {
    const cv = el.trainingReviewCanvas;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const cw = Math.max(320, Math.round(rect.width || 640));
    const ch = Math.max(180, Math.round(rect.height || 360));
    if (cv.width !== cw || cv.height !== ch) {
      cv.width = cw;
      cv.height = ch;
    }
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#020617';
    ctx.fillRect(0, 0, cw, ch);

    const s = getSelectedTrainingSample();
    if (!s || !state.training.imgObj) return;
    const vr = getTrainingCanvasRenderRect(cw, ch);
    ctx.drawImage(state.training.imgObj, vr.ox, vr.oy, vr.rw, vr.rh);

    // Draw 4-corner purple table quad + net line if main_table_play
    if (s.category === 'main_table_play' && Array.isArray(s.tableQuad) && s.tableQuad.length === 4) {
      const pts = s.tableQuad.map((p) => [vr.ox + p[0] * vr.rw, vr.oy + p[1] * vr.rh]);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = 'rgba(217, 70, 239, 0.16)';
      ctx.fill();
      ctx.strokeStyle = '#e879f9';
      ctx.lineWidth = 2.4;
      ctx.stroke();

      // Net line
      const nl = (Array.isArray(s.netLine) && s.netLine.length === 2)
        ? s.netLine
        : [[(s.tableQuad[0][0] + s.tableQuad[1][0]) * 0.5, (s.tableQuad[0][1] + s.tableQuad[1][1]) * 0.5], [(s.tableQuad[3][0] + s.tableQuad[2][0]) * 0.5, (s.tableQuad[3][1] + s.tableQuad[2][1]) * 0.5]];
      ctx.beginPath();
      ctx.moveTo(vr.ox + nl[0][0] * vr.rw, vr.oy + nl[0][1] * vr.rh);
      ctx.lineTo(vr.ox + nl[1][0] * vr.rw, vr.oy + nl[1][1] * vr.rh);
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2.4;
      ctx.stroke();

      const cLbls = ['①', '②', '③', '④'];
      pts.forEach((pt, idx) => {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], state.training.dragCornerIdx === idx ? 10 : 8, 0, Math.PI * 2);
        ctx.fillStyle = state.training.dragCornerIdx === idx ? '#34d399' : '#f0abfc';
        ctx.fill();
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.font = '700 10px sans-serif';
        ctx.fillStyle = '#0f172a';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(cLbls[idx], pt[0], pt[1]);
      });
      ctx.restore();
    }

    // Draw ball marker if present
    if (s.category === 'main_table_play' && Array.isArray(s.ballPoint) && s.ballPoint.length === 2) {
      const bx = vr.ox + s.ballPoint[0] * vr.rw;
      const by = vr.oy + s.ballPoint[1] * vr.rh;
      ctx.save();
      ctx.beginPath();
      ctx.arc(bx, by, 10, 0, Math.PI * 2);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(bx, by, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.font = '700 10px sans-serif';
      ctx.fillStyle = '#22d3ee';
      ctx.fillText('🏓 球', bx + 13, by - 4);
      ctx.restore();
    }
  }

  async function loadTrainingFactory(preserveSelection = false) {
    try {
      const url = `/api/training/samples?status=${encodeURIComponent(state.training.statusFilter)}&category=${encodeURIComponent(state.training.categoryFilter)}&limit=100`;
      const resp = await fetch(url);
      if (!resp.ok) return;
      const data = await resp.json();
      state.training.summary = data.summary || null;
      state.training.customModels = data.customModels || null;
      state.training.samples = data.samples || [];
      renderTrainingSummaryUI();
      renderTrainingSampleList();
      if (preserveSelection && state.training.selectedId && state.training.samples.some((x) => x.id === state.training.selectedId)) {
        selectTrainingSample(state.training.selectedId);
      } else if (state.training.samples.length) {
        selectTrainingSample(state.training.samples[0].id);
      } else {
        selectTrainingSample(null);
      }
    } catch (_) {}
  }

  async function patchTrainingSample(sampleId, patch, { advanceNext = false } = {}) {
    try {
      const resp = await fetch(`/api/training/samples/${encodeURIComponent(sampleId)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch)
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '更新訓練樣本失敗');
      }
      const data = await resp.json();
      if (data.summary) state.training.summary = data.summary;
      const idx = state.training.samples.findIndex((x) => x.id === sampleId);
      if (idx >= 0 && data.sample) {
        state.training.samples[idx] = data.sample;
      }
      renderTrainingSummaryUI();
      if (advanceNext) {
        if (state.training.statusFilter === 'pending') {
          state.training.samples = state.training.samples.filter((x) => x.id !== sampleId);
          renderTrainingSampleList();
          selectTrainingSample(state.training.samples[0]?.id || null);
        } else {
          const nextItem = state.training.samples[idx + 1] || state.training.samples[0];
          renderTrainingSampleList();
          selectTrainingSample(nextItem?.id || null);
        }
      } else {
        renderTrainingSampleList();
        selectTrainingSample(sampleId);
      }
      return data.sample;
    } catch (err) {
      showToast(`樣本更新失敗：${err.message}`, 'error');
      return null;
    }
  }

  function bindTrainingFactoryEvents() {
    // Status filter pills
    document.querySelectorAll('.train-status-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.training.statusFilter = btn.dataset.status || 'pending';
        document.querySelectorAll('.train-status-btn').forEach((b) => {
          const act = b.dataset.status === state.training.statusFilter;
          b.className = act
            ? 'train-status-btn px-2 py-1 rounded-md bg-fuchsia-600 text-white font-bold cursor-pointer'
            : 'train-status-btn px-2 py-1 rounded-md text-slate-400 hover:text-white cursor-pointer';
        });
        loadTrainingFactory(false);
      });
    });
    if (el.trainCategoryFilter) {
      el.trainCategoryFilter.addEventListener('change', () => {
        state.training.categoryFilter = el.trainCategoryFilter.value || 'all';
        loadTrainingFactory(false);
      });
    }
    if (el.trainSampleList) {
      el.trainSampleList.addEventListener('click', (e) => {
        const item = e.target.closest('.train-sample-item');
        if (item && item.dataset.sid) selectTrainingSample(item.dataset.sid);
      });
    }

    // 1-Click 4-Category Re-Classification
    document.querySelectorAll('.train-cat-set-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const s = getSelectedTrainingSample();
        if (!s) return;
        const newCat = btn.dataset.cat;
        const patch = { category: newCat };
        if (newCat === 'main_table_play' && (!s.tableQuad || s.tableQuad.length !== 4)) {
          patch.tableQuad = [[0.28, 0.42], [0.72, 0.42], [0.76, 0.66], [0.24, 0.66]];
        }
        await patchTrainingSample(s.id, patch);
      });
    });

    if (el.btnTrainClearBall) {
      el.btnTrainClearBall.addEventListener('click', async () => {
        const s = getSelectedTrainingSample();
        if (!s) return;
        await patchTrainingSample(s.id, { clearBall: true });
        showToast('🚫 已標記此幀無球（有助於教模型不亂抓假球）', 'info');
      });
    }

    if (el.btnTrainApproveNext) {
      el.btnTrainApproveNext.addEventListener('click', async () => {
        const s = getSelectedTrainingSample();
        if (!s) { showToast('目前沒有可核准的樣本', 'warn'); return; }
        await patchTrainingSample(s.id, { status: 'approved' }, { advanceNext: true });
      });
    }

    if (el.btnTrainDeleteSample) {
      el.btnTrainDeleteSample.addEventListener('click', async () => {
        const s = getSelectedTrainingSample();
        if (!s) return;
        try {
          const resp = await fetch(`/api/training/samples/${encodeURIComponent(s.id)}`, { method: 'DELETE' });
          if (resp.ok) {
            const data = await resp.json();
            if (data.summary) state.training.summary = data.summary;
            state.training.samples = state.training.samples.filter((x) => x.id !== s.id);
            renderTrainingSummaryUI();
            renderTrainingSampleList();
            selectTrainingSample(state.training.samples[0]?.id || null);
            showToast('🗑️ 已刪除此樣本', 'info');
          }
        } catch (_) {}
      });
    }

    // Harvest 24 diverse pre-classified frames from current project
    if (el.btnTrainHarvest) {
      el.btnTrainHarvest.addEventListener('click', async () => {
        if (!state.projectId) {
          showToast('請先分析或載入一場含有本機影片的比賽，才能自動收割訓練樣本！', 'warn');
          return;
        }
        const orig = el.btnTrainHarvest.innerHTML;
        el.btnTrainHarvest.disabled = true;
        el.btnTrainHarvest.textContent = '⚡ AI 正在自動收割並預分類中...';
        try {
          const resp = await fetch(`/api/training/harvest/${encodeURIComponent(state.projectId)}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ maxSamples: 24 })
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '收割失敗');
          showToast(`⚡ 已自動收割並預分類 ${data.harvested || 0} 張訓練樣本（球桌＋特寫負樣本），請在下方快速把關！`, 'success');
          await loadTrainingFactory(false);
        } catch (err) {
          showToast(`收割失敗：${err.message}`, 'error');
        } finally {
          el.btnTrainHarvest.disabled = false;
          el.btnTrainHarvest.innerHTML = orig;
        }
      });
    }

    // Capture current playback frame directly into dataset
    if (el.btnTrainCaptureNow) {
      el.btnTrainCaptureNow.addEventListener('click', async () => {
        if (!state.projectId) {
          showToast('請先載入一場比賽影片再擷取畫面', 'warn');
          return;
        }
        try {
          const resp = await fetch(`/api/training/capture-frame/${encodeURIComponent(state.projectId)}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              t: +state.currentTime.toFixed(2),
              category: 'main_table_play',
              status: 'pending',
              tableQuad: state.tableQuad || null
            })
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '擷取失敗');
          showToast(`📸 已擷取 ${formatTime(state.currentTime)} 畫面進入待把關清單！`, 'success');
          await loadTrainingFactory(false);
        } catch (err) {
          showToast(`擷取失敗：${err.message}`, 'error');
        }
      });
    }

    // Optional VLM 6-frame collage batch pre-verification
    if (el.btnTrainVlmPreverify) {
      el.btnTrainVlmPreverify.addEventListener('click', async () => {
        const orig = el.btnTrainVlmPreverify.innerHTML;
        el.btnTrainVlmPreverify.disabled = true;
        el.btnTrainVlmPreverify.textContent = '🤖 大模型 6 合 1 預審中...';
        try {
          const resp = await fetch('/api/training/vlm-preverify', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ maxItems: 6 })
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '大模型預審失敗');
          if (data.llmConfig) { state.llmConfig = data.llmConfig; renderLLMHeaderAndModal(true); }
          showToast(`🤖 大模型已完成 ${data.verified || 0} 張樣本的分類預審！請點選快速放行。`, 'success');
          await loadTrainingFactory(true);
        } catch (err) {
          showToast(`大模型預審：${err.message}`, 'warn');
        } finally {
          el.btnTrainVlmPreverify.disabled = false;
          el.btnTrainVlmPreverify.innerHTML = orig;
        }
      });
    }

    // 1-Click Batch Approve High-Confidence Pending Samples
    if (el.btnTrainBatchApprove) {
      el.btnTrainBatchApprove.addEventListener('click', async () => {
        try {
          const resp = await fetch('/api/training/batch-approve', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ minConfidence: 0.80 })
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '批次核准失敗');
          showToast(`✅ 已一鍵批次核准 ${data.approvedCount || 0} 張高信心樣本！`, 'success');
          await loadTrainingFactory(false);
        } catch (err) {
          showToast(`批次核准失敗：${err.message}`, 'error');
        }
      });
    }

    // Export YOLO + Colab GPU Training ZIP
    if (el.btnTrainExportZip) {
      el.btnTrainExportZip.addEventListener('click', () => {
        const approved = state.training.summary?.approved || 0;
        const incPend = approved === 0 ? 'true' : 'false';
        window.location.href = `/api/training/export-zip?include_pending=${incPend}`;
        showToast(
          approved > 0
            ? `📦 正在下載含 ${approved} 張核准樣本＋免費 Colab GPU 一鍵腳本 (.ipynb) 的訓練包！`
            : '📦 正在下載訓練包＋Colab 一鍵訓練腳本（已暫時包含待把關樣本供測試）',
          'success'
        );
      });
    }

    // Upload User-Trained .onnx Directly into SpinLab Pro
    document.querySelectorAll('.btn-upload-onnx').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.training.uploadSlot = btn.dataset.slot || 'camera_cls';
        if (el.onnxUploadInput) el.onnxUploadInput.click();
      });
    });
    if (el.onnxUploadInput) {
      el.onnxUploadInput.addEventListener('change', async (e) => {
        const file = e.target.files?.[0];
        e.target.value = '';
        if (!file) return;
        const fd = new FormData();
        fd.append('file', file);
        try {
          const resp = await fetch(`/api/training/upload-onnx?slot=${encodeURIComponent(state.training.uploadSlot)}`, {
            method: 'POST',
            body: fd
          });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || '模型匯入失敗');
          if (data.customModels) {
            state.training.customModels = data.customModels;
            renderTrainingSummaryUI();
          }
          showToast(data.message || '✅ 自訓 ONNX 模型匯入成功！', 'success');
        } catch (err) {
          showToast(`匯入 ONNX 失敗：${err.message}`, 'error');
        }
      });
    }

    // Interactive Review Canvas: Drag 4 Purple Table Corners OR Click to Mark True Ball Point!
    if (el.trainingReviewCanvas) {
      const ptToNorm = (e) => {
        const rect = el.trainingReviewCanvas.getBoundingClientRect();
        const px = (e.clientX - rect.left) * (el.trainingReviewCanvas.width / Math.max(1, rect.width));
        const py = (e.clientY - rect.top) * (el.trainingReviewCanvas.height / Math.max(1, rect.height));
        const vr = getTrainingCanvasRenderRect(el.trainingReviewCanvas.width, el.trainingReviewCanvas.height);
        return {
          x: Math.max(0, Math.min(1, (px - vr.ox) / Math.max(1, vr.rw))),
          y: Math.max(0, Math.min(1, (py - vr.oy) / Math.max(1, vr.rh))),
          px, py, vr
        };
      };
      el.trainingReviewCanvas.addEventListener('pointerdown', async (e) => {
        const s = getSelectedTrainingSample();
        if (!s || s.category !== 'main_table_play') return;
        const pt = ptToNorm(e);
        if (Array.isArray(s.tableQuad) && s.tableQuad.length === 4) {
          let hit = -1, bestPx = 22;
          s.tableQuad.forEach((c, idx) => {
            const cx = pt.vr.ox + c[0] * pt.vr.rw;
            const cy = pt.vr.oy + c[1] * pt.vr.rh;
            const d = Math.hypot(cx - pt.px, cy - pt.py);
            if (d < bestPx) { bestPx = d; hit = idx; }
          });
          if (hit >= 0) {
            state.training.dragCornerIdx = hit;
            s.tableQuad[hit] = [+pt.x.toFixed(4), +pt.y.toFixed(4)];
            drawTrainingReviewCanvas();
            return;
          }
        }
        // Not grabbing a table corner -> Click marks true ball coordinate!
        s.ballPoint = [+pt.x.toFixed(4), +pt.y.toFixed(4)];
        drawTrainingReviewCanvas();
        await patchTrainingSample(s.id, { ballPoint: s.ballPoint });
      });
      el.trainingReviewCanvas.addEventListener('pointermove', (e) => {
        if (state.training.dragCornerIdx < 0) return;
        const s = getSelectedTrainingSample();
        if (!s || !Array.isArray(s.tableQuad)) return;
        const pt = ptToNorm(e);
        s.tableQuad[state.training.dragCornerIdx] = [+pt.x.toFixed(4), +pt.y.toFixed(4)];
        drawTrainingReviewCanvas();
      });
      window.addEventListener('pointerup', async () => {
        if (state.training.dragCornerIdx < 0) return;
        const s = getSelectedTrainingSample();
        state.training.dragCornerIdx = -1;
        drawTrainingReviewCanvas();
        if (s && Array.isArray(s.tableQuad) && s.tableQuad.length === 4) {
          await patchTrainingSample(s.id, { tableQuad: s.tableQuad });
        }
      });
    }

    // Fast Enter Shortcut when inside AI Training Factory tab: Approve & Jump Next!
    window.addEventListener('keydown', (e) => {
      if (!state.training.activeTab) return;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      if (e.key === 'Enter') {
        const s = getSelectedTrainingSample();
        if (s) {
          e.preventDefault();
          patchTrainingSample(s.id, { status: 'approved' }, { advanceNext: true });
        }
      }
    });
  }

  // ==========================================
  // 16. INIT (Clean Real-Analysis Launch — SpinLab Pro 5.0)
  // ==========================================
  window.addEventListener('DOMContentLoaded', async () => {
    if (window.lucide && typeof window.lucide.createIcons === 'function') {
      window.lucide.createIcons();
    }
    bindEvents();
    bindTrainingFactoryEvents();
    updatePureDuelUI();
    updatePerspectiveUI();
    switchStageVisibility('empty');
    updateOverlayTrackStatusPill();
    renderAllAnalytics();
    try { await loadLLMConfig(); } catch (_) {}
    try { await loadHealthAndTeachingMemory(); } catch (_) {}
    try { await loadWttCatalog(); } catch (_) {}
    try { await loadSavedProjects(); } catch (_) {}
    try { await loadTrainingFactory(); } catch (_) {}
  });
})();
