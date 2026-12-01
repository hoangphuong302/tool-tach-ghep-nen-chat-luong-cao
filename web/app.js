(() => {
  const API_BASE = window.location.pathname.startsWith('/matting') ? '/matting/api' : '/api';
  const CHUNK_SIZE = 4 * 1024 * 1024;
  const IS_EMBED = new URLSearchParams(window.location.search).get('embed') === '1';
  const SAVED_SESSION_KEY = 'agy_matting_saved_session_v1';
  const PERSIST_CONTROL_IDS = [
    'engineSelect', 'chkPyMatting', 'chkSmartRed',
    'slBgScale', 'slBgOffsetX', 'slBgOffsetY', 'slBgMatchSrc',
    'slBgBrightness', 'slBgContrast', 'slBgSaturation', 'slBgTemp', 'slBgTint',
    'slUnifiedHarm', 'slContourRelight', 'slContourRad', 'slSharpMatch',
    'slAmbient', 'slDirLight', 'slBlackPoint', 'slLwRad', 'slLwStr',
    'slGlare', 'slGrain', 'slBgDefocus',
    'chkProtectScreen', 'chkLinearComp', 'chkCleanGhost',
    'slEdgePreserve', 'slDecont', 'slTrimap', 'slGuided', 'slErode', 'slEdgeBlur',
    'selMatRes', 'chkDespill', 'chkPass2Legacy',
    'selTracking', 'selAudio', 'chkAutoQaHeal',
    'targetBgText', 'subjectDescText',
    'outCleanPrompt', 'outV2vPrompt', 'outStillPrompt',
  ];

  const state = {
    sid: null,
    srcMeta: null,
    bgMeta: null,
    currentStep: 'cut',
    cutView: 'overlay',
    cutFrame: 0,
    cutFrameReqId: 0,
    cutZoom: 1,
    cutPanX: 0,
    cutPanY: 0,
    brushMode: 'fg',
    brushSize: 22,
    isDrawing: false,
    isPanningCut: false,
    isApplyingStrokes: false,
    cursorCanvasPt: null,
    boxDraftImg: null,
    cutPanStart: { x: 0, y: 0, px: 0, py: 0 },
    hasPendingStrokes: false,
    cutImg: null,

    compFrame: 0,
    diagMode: 'split',
    compZoom: 1,
    compPanX: 0,
    compPanY: 0,
    wipeRatio: 0.5,
    isDraggingWipe: false,
    isPanningComp: false,
    dragBgMode: false,
    isDraggingBg: false,
    bgDragStart: { x: 0, y: 0, ox: 0, oy: 0 },
    compPanStart: { x: 0, y: 0, px: 0, py: 0 },
    compLeftImg: null,
    compRightImg: null,
    previewAbort: null,
    previewTimer: null,
    lastElapsedMs: 0,
    lastAutoTracked: false,
    lastTracked: true,
    keyframes: [],
    trackFlags: [],
    trackJobId: null,
    trackTimer: null,
    trackErrors: 0,
    spaceDown: false,
    renderTimer: null,
    activeJobId: null,
    isRendering: false,
    promptVarSeed: 0,
    hasAnalyzedPrompts: false,
  };

  // Offscreen stroke layer (at full source resolution once loaded)
  const strokeFgCanvas = document.createElement('canvas');
  const strokeBgCanvas = document.createElement('canvas');

  const $ = (id) => document.getElementById(id);

  function showToast(msg, kind = 'info', durationMs = 3400) {
    const el = $('toast');
    if (!el) return;
    el.textContent = msg;
    el.className = 'toast' + (kind === 'ok' ? ' ok' : kind === 'err' ? ' err' : '');
    el.hidden = false;
    clearTimeout(el._t);
    el._t = setTimeout(() => { el.hidden = true; }, durationMs);
  }

  function applyTheme(theme) {
    const isDark = theme === 'dark';
    document.body.classList.toggle('dark', isDark);
    const btn = $('themeBtn');
    if (btn) btn.textContent = isDark ? '☀️ Sáng' : '🌙 Tối';
  }

  function initTheme() {
    const qTheme = new URLSearchParams(window.location.search).get('theme');
    const saved = qTheme || localStorage.getItem('ui_theme') || 'light';
    applyTheme(saved);
    if (IS_EMBED && $('themeBtn')) $('themeBtn').style.display = 'none';
    window.addEventListener('message', (ev) => {
      if (ev.origin !== window.location.origin) return;
      if (ev.data && ev.data.type === 'nhasam-theme') {
        applyTheme(ev.data.theme);
      }
    });
  }

  async function apiJson(path, opts = {}) {
    const res = await fetch(`${API_BASE}${path}`, opts);
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch (_) {}
    if (!res.ok) {
      const err = new Error(data.detail || data.error || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function saveLocalState() {
    if (!state.sid) return;
    try {
      const controls = {};
      PERSIST_CONTROL_IDS.forEach((id) => {
        const el = $(id);
        if (!el) return;
        controls[id] = el.type === 'checkbox' ? Boolean(el.checked) : el.value;
      });
      localStorage.setItem(SAVED_SESSION_KEY, JSON.stringify({
        sid: state.sid,
        currentStep: state.currentStep,
        cutFrame: state.cutFrame,
        compFrame: state.compFrame,
        activeJobId: state.activeJobId,
        controls,
      }));
    } catch (_) {}
  }

  function clearLocalState() {
    try { localStorage.removeItem(SAVED_SESSION_KEY); } catch (_) {}
  }

  async function ensureSession() {
    if (state.sid) return state.sid;
    const data = await apiJson('/session', { method: 'POST' });
    state.sid = data.session_id;
    saveLocalState();
    return state.sid;
  }

  function updateDiskBadge(mb) {
    const el = $('diskBadge');
    if (el) el.textContent = `Phiên: ${Number(mb || 0).toFixed(1)} MB`;
  }

  function switchStep(step) {
    state.currentStep = step;
    saveLocalState();
    document.querySelectorAll('.step-tab').forEach((btn) => {
      const on = btn.dataset.step === step;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    const map = { cut: 'viewCut', prompt: 'viewPrompt', composite: 'viewComposite' };
    Object.entries(map).forEach(([k, id]) => {
      const panel = $(id);
      if (panel) {
        panel.classList.toggle('active', k === step);
        panel.hidden = k !== step;
      }
    });
    if (step === 'cut') {
      requestAnimationFrame(drawCutCanvas);
    } else if (step === 'composite') {
      requestAnimationFrame(() => {
        drawCompCanvas();
        if (state.sid && state.srcMeta) schedulePreview(true);
      });
    }
  }

  // ------------------------------------------------------------------
  // Chunked Remote Upload
  // ------------------------------------------------------------------
  async function uploadFileChunked(role, file) {
    if (!file) return;
    if (file.size <= 0) {
      showToast('File được chọn bị rỗng (0 byte). Hãy chọn file khác.', 'err');
      return;
    }
    let sid = await ensureSession();
    const wrap = $(role === 'source' ? 'srcProgressWrap' : 'bgProgressWrap');
    const fill = $(role === 'source' ? 'srcProgressFill' : 'bgProgressFill');
    const txt = $(role === 'source' ? 'srcProgressText' : 'bgProgressText');
    const tag = $(role === 'source' ? 'srcMetaTag' : 'bgMetaTag');
    wrap.hidden = false;
    fill.style.width = '2%';
    txt.textContent = 'Đang khởi tạo...';

    try {
      let initRes;
      try {
        initRes = await apiJson(`/session/${sid}/upload/init`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ role, filename: file.name, total_size: file.size }),
        });
      } catch (initErr) {
        if (initErr.status === 404) {
          state.sid = null;
          sid = await ensureSession();
          initRes = await apiJson(`/session/${sid}/upload/init`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ role, filename: file.name, total_size: file.size }),
          });
        } else {
          throw initErr;
        }
      }
      const uid = initRes.upload_id;
      const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
      for (let i = 0; i < totalChunks; i++) {
        const start = i * CHUNK_SIZE;
        const end = Math.min(file.size, start + CHUNK_SIZE);
        const blob = file.slice(start, end);
        let res = null;
        let lastErr = null;
        for (let attempt = 0; attempt < 2; attempt++) {
          try {
            res = await fetch(`${API_BASE}/session/${sid}/upload/${uid}/chunk?index=${i}`, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/octet-stream' },
              body: blob,
            });
            if (res.ok || res.status < 500) break;
          } catch (netErr) {
            lastErr = netErr;
          }
        }
        if (!res) throw lastErr || new Error(`Mất kết nối ở mảnh ${i}`);
        if (!res.ok) {
          const errText = await res.text().catch(() => '');
          let errJson = {};
          try { errJson = errText ? JSON.parse(errText) : {}; } catch (_) {}
          throw new Error(errJson.detail || errJson.error || `Chunk ${i} thất bại (${res.status})`);
        }
        const pct = Math.round(((i + 1) / totalChunks) * 88);
        fill.style.width = `${pct}%`;
        txt.textContent = `Tải lên ${pct}% (${(end / 1048576).toFixed(1)}/${(file.size / 1048576).toFixed(1)} MB)`;
      }
      txt.textContent = 'Đang tách khung hình trên máy chủ...';
      fill.style.width = '94%';
      const comp = await apiJson(`/session/${sid}/upload/${uid}/complete`, { method: 'POST' });
      fill.style.width = '100%';
      txt.textContent = 'Hoàn tất!';
      updateDiskBadge(comp.disk_mb);

      if (role === 'source') {
        state.srcMeta = comp;
        state.cutFrame = 0;
        state.compFrame = 0;
        const maxF = Math.max(0, comp.frame_count - 1);
        $('cutFrameSlider').max = maxF;
        $('cutFrameSlider').value = 0;
        $('compFrameSlider').max = maxF;
        $('compFrameSlider').value = 0;
        $('cutFrameText').textContent = `0 / ${maxF}`;
        $('compFrameText').textContent = `0 / ${maxF}`;
        tag.textContent = `${comp.width}×${comp.height} · ${comp.frame_count}f`;
        tag.classList.add('ok');
        $('cutEmptyOverlay').hidden = true;
        strokeFgCanvas.width = comp.width;
        strokeFgCanvas.height = comp.height;
        strokeBgCanvas.width = comp.width;
        strokeBgCanvas.height = comp.height;
        clearStrokeLayers();
        state.trackFlags = [];
    renderConfirmedPills([]);
        state.compLeftImg = null;
        state.compRightImg = null;
        $('compEmptyOverlay').hidden = false;
        $('downloadBox').hidden = true;
        $('renderJobBox').hidden = true;
        $('sampledThumbs').innerHTML = '';
        $('telemetryGrid').innerHTML = '';
        state.promptVarSeed = 0;
        state.hasAnalyzedPrompts = false;
        if ($('promptVarBadge')) $('promptVarBadge').textContent = 'Mẫu #1';
        drawCompCanvas();
        await loadCutFrame(0);
        saveLocalState();
        showToast(`Đã nạp ${comp.filename} (${comp.width}×${comp.height}, ${comp.frame_count} frames)`, 'ok');
      } else {
        state.bgMeta = comp;
        tag.textContent = `${comp.width}×${comp.height} · ${comp.frame_count}f`;
        tag.classList.add('ok');
        saveLocalState();
        showToast(`Đã nạp nền mới ${comp.filename}`, 'ok');
        if (state.currentStep === 'composite') schedulePreview(true);
      }
    } catch (err) {
      showToast(`Lỗi tải file: ${err.message}`, 'err', 5000);
    } finally {
      setTimeout(() => { wrap.hidden = true; }, 1400);
    }
  }

  function clearStrokeLayers() {
    [strokeFgCanvas, strokeBgCanvas].forEach((c) => {
      if (c.width > 0 && c.height > 0) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    });
    state.hasPendingStrokes = false;
  }

  const REASON_VI = {
    disagree: 'Hai chiều track lệch nhau',
    area_jump: 'Diện tích mask nhảy bất thường',
    new_object: 'Có vật thể mới vào khung',
    keyframe_gap: 'Keyframe còn ăn khe nền',
  };

  function renderConfirmedPills(frames) {
    state.keyframes = (frames || []).map((x) => (typeof x === 'number'
      ? { frame: x, source: 'manual' }
      : { frame: Number(x.frame), source: x.source || 'manual' }));
    const box = $('confirmedPills');
    if (box) {
      box.innerHTML = '';
      state.keyframes.forEach(({ frame: f, source }) => {
        const wrap = document.createElement('span');
        wrap.className = 'kf-pill-wrap';
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'kf-pill';
        b.textContent = `${source === 'auto' ? '🤖' : '🔒'} KF ${f}`;
        b.title = source === 'auto' ? 'Keyframe tự động' : 'Keyframe thủ công';
        b.onclick = () => gotoFrame(f);
        const x = document.createElement('button');
        x.type = 'button';
        x.className = 'kf-pill-x';
        x.textContent = '×';
        x.title = 'Xóa keyframe này';
        x.onclick = () => deleteKeyframe(f);
        wrap.append(b, x);
        box.appendChild(wrap);
      });
    }
    renderKfTimeline();
  }

  function gotoFrame(f) {
    state.cutFrame = f;
    $('cutFrameSlider').value = f;
    loadCutFrame(f);
  }

  function renderKfTimeline() {
    const box = $('kfTimeline');
    if (!box) return;
    const maxF = Math.max(1, (state.srcMeta?.frame_count || 1) - 1);
    const pct = (f) => Math.min(100, Math.max(0, (f / maxF) * 100));
    box.innerHTML = '';
    const frames = state.keyframes.map((k) => k.frame);
    if (frames.length) {
      const lo = pct(Math.min(...frames));
      const hi = pct(Math.max(...frames));
      const band = document.createElement('div');
      band.className = 'kf-band';
      band.style.left = `${lo}%`;
      band.style.width = `${hi - lo}%`;
      box.appendChild(band);
    }
    const addMark = (f, cls, title) => {
      const m = document.createElement('button');
      m.type = 'button';
      m.className = `kf-mark ${cls}`;
      m.style.left = `${pct(f)}%`;
      m.title = title;
      m.onclick = () => gotoFrame(f);
      box.appendChild(m);
    };
    state.keyframes.forEach((k) => addMark(k.frame,
      k.source === 'auto' ? 'kf-mark-auto' : 'kf-mark-manual',
      `Khung ${k.frame}: ${k.source === 'auto' ? 'keyframe tự động' : 'keyframe thủ công'}`));
    (state.trackFlags || []).forEach((fl) => addMark(fl.frame, 'kf-mark-flag',
      `Khung ${fl.frame} bị cờ: ${REASON_VI[fl.reason] || fl.reason}`));
  }

  function updateTrackUI(st) {
    state.trackFlags = st.track_flags || [];
    $('trackStaleLabel').hidden = !st.track_stale;
    renderConfirmedPills(st.keyframes || st.confirmed_frames || []);
    const job = st.track_job;
    if (job && job.status === 'running' && !state.trackJobId) pollTrackJob(job.job_id);
  }

  async function refreshTrackState() {
    if (!state.sid) return;
    try { updateTrackUI(await apiJson(`/session/${state.sid}/state`)); } catch (_) {}
  }

  async function deleteKeyframe(f) {
    if (!state.sid || !confirm(`Xóa keyframe ở khung ${f}?`)) return;
    try {
      const res = await apiJson(`/session/${state.sid}/reset-mask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame_idx: f }),
      });
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      if (res.disk_mb !== undefined) updateDiskBadge(res.disk_mb);
      if (f === state.cutFrame) {
        clearStrokeLayers();
        await loadCutFrame(f);
      }
      refreshTrackState();
      showToast(`Đã xóa keyframe khung ${f}.`, 'ok');
    } catch (err) {
      showToast(`Lỗi xóa keyframe: ${err.message}`, 'err');
    }
  }

  async function lockKeyframe() {
    if (!state.sid) return;
    try {
      const res = await apiJson(`/session/${state.sid}/keyframe/lock`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame_idx: state.cutFrame }),
      });
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      refreshTrackState();
      showToast(`Đã khoá keyframe khung ${state.cutFrame}.`, 'ok');
    } catch (err) {
      showToast(`Lỗi khoá keyframe: ${err.message}`, 'err');
    }
  }

  async function healKeyframeGaps() {
    if (!state.sid) return;
    const btn = $('btnHealGaps');
    const sid = state.sid;
    btn.disabled = true;
    showToast('Đang chữa khe nền keyframe...', 'info');
    try {
      const res = await apiJson(`/session/${sid}/keyframe/heal-gaps`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: null }),
      });
      if (state.sid !== sid) return;
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      if (res.healed.length === 0) {
        showToast('Chưa có keyframe để chữa khe nền.', 'info');
        return;
      }
      await refreshTrackState();
      if (state.sid !== sid) return;
      await loadCutFrame(state.cutFrame);
      const summary = res.healed.map(({ frame, removed_px }) => `Khung ${frame} bỏ ${removed_px.toLocaleString('vi-VN')} px`);
      showToast(`${summary.join(', ')}. Bấm Track lại.`, 'ok', 10000);
    } catch (err) {
      if (state.sid === sid) showToast(`Lỗi chữa khe nền: ${err.message}`, 'err');
    } finally {
      btn.disabled = false;
    }
  }

  async function startTrack(start, end) {
    if (!state.sid) return;
    try {
      const res = await apiJson(`/session/${state.sid}/track`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ start, end, auto_detect_new: $('chkAutoDetectNew').checked, sample_step: 1 }),
      });
      pollTrackJob(res.job_id);
    } catch (err) {
      showToast(err.status === 409 ? 'Đang có tiến trình render/track khác.' : `Lỗi track: ${err.message}`, 'err');
    }
  }

  function pollTrackJob(jobId) {
    clearTimeout(state.trackTimer);
    state.trackJobId = jobId;
    state.trackErrors = 0;
    $('trackBox').hidden = false;
    const tick = async () => {
      try {
        const job = await apiJson(`/session/${state.sid}/track/${jobId}`);
        state.trackErrors = 0;
        $('trackProgressFill').style.width = `${Math.round((job.progress || 0) * 100)}%`;
        const lf = (job.last_frame === null || job.last_frame === undefined) ? null : Number(job.last_frame);
        $('trackMsg').textContent = `${job.message || job.status}${lf !== null ? ` · frame ${lf}` : ''}`;
        if (job.status === 'running') {
          // Live view: show the frame the tracker just finished, with its green mask.
          if (lf !== null && lf !== state.trackLiveFrame && state.currentStep === 'cut') {
            state.trackLiveFrame = lf;
            const live = new Image();
            const reqId = ++state.cutFrameReqId;
            live.onload = () => {
              if (reqId !== state.cutFrameReqId) return;
              state.cutFrame = lf;
              state.cutImg = live;
              $('cutFrameSlider').value = lf;
              $('cutFrameText').textContent = `${lf} / ${Math.max(0, (state.srcMeta?.frame_count || 1) - 1)}`;
              drawCutCanvas();
            };
            live.src = `${API_BASE}/session/${state.sid}/track/${jobId}/live?max_dim=1440&_t=${Date.now()}`;
          }
          state.trackTimer = setTimeout(tick, 700);
          return;
        }
        state.trackLiveFrame = null;
        state.trackTimer = null;
        state.trackJobId = null;
        $('trackBox').hidden = true;
        const done = { done: 'Track xong.', cancelled: 'Đã dừng track.' }[job.status];
        showToast(done || `Track lỗi: ${job.message || job.status}`, job.status === 'done' ? 'ok' : (job.status === 'cancelled' ? 'info' : 'err'), 5000);
        await refreshTrackState();
        await loadCutFrame(state.cutFrame);
      } catch (err) {
        state.trackErrors += 1;
        if (state.trackErrors <= 5) {
          state.trackTimer = setTimeout(tick, 1500);
        } else {
          state.trackTimer = null;
          state.trackJobId = null;
          showToast(`Mất kết nối khi theo dõi track: ${err.message}`, 'err', 5000);
        }
      }
    };
    tick();
  }

  async function cancelTrack() {
    if (!state.sid || !state.trackJobId) return;
    try {
      await apiJson(`/session/${state.sid}/track/${state.trackJobId}/cancel`, { method: 'POST' });
      showToast('Đang dừng track...', 'info');
    } catch (err) {
      showToast(`Lỗi dừng track: ${err.message}`, 'err');
    }
  }

  function gotoNextFlag() {
    const next = (state.trackFlags || []).map((fl) => fl.frame)
      .filter((f) => f > state.cutFrame).sort((a, b) => a - b)[0];
    if (next === undefined) showToast('Không còn frame lỗi phía sau.', 'info');
    else gotoFrame(next);
  }

  function bindTrackControls() {
    $('btnLockKeyframe').addEventListener('click', lockKeyframe);
    $('btnHealGaps').addEventListener('click', healKeyframeGaps);
    $('btnTrackAll').addEventListener('click', () => startTrack(null, null));
    $('btnTrackRange').addEventListener('click', () => {
      const s = $('trackStart').value;
      const e = $('trackEnd').value;
      if (s === '' || e === '') { showToast('Nhập frame bắt đầu và kết thúc.', 'info'); return; }
      startTrack(Number(s), Number(e));
    });
    $('btnTrackStartCur').addEventListener('click', () => { $('trackStart').value = state.cutFrame; });
    $('btnTrackEndCur').addEventListener('click', () => { $('trackEnd').value = state.cutFrame; });
    $('btnNextFlag').addEventListener('click', gotoNextFlag);
    $('btnTrackStop').addEventListener('click', cancelTrack);
    window.addEventListener('keydown', (e) => {
      if (state.currentStep !== 'cut' || e.ctrlKey || e.metaKey || e.altKey) return;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      const maxF = Math.max(0, (state.srcMeta?.frame_count || 1) - 1);
      const k = e.key.toLowerCase();
      if (k === 'k') lockKeyframe();
      else if (k === 'n') gotoNextFlag();
      else if (e.key === ',') gotoFrame(Math.max(0, state.cutFrame - 1));
      else if (e.key === '.') gotoFrame(Math.min(maxF, state.cutFrame + 1));
    });
  }

  // ------------------------------------------------------------------
  // Step 1 Canvas: View, Zoom/Pan & Roto-Brush Drawing
  // ------------------------------------------------------------------
  async function loadCutFrame(idx) {
    if (!state.sid || !state.srcMeta) return;
    state.cutFrame = Number(idx);
    const reqId = ++state.cutFrameReqId;
    const maxF = Math.max(0, state.srcMeta.frame_count - 1);
    $('cutFrameText').textContent = `${state.cutFrame} / ${maxF}`;
    const url = `${API_BASE}/session/${state.sid}/frame/${state.cutFrame}?view=${state.cutView}&max_dim=1440&_t=${Date.now()}`;
    const img = new Image();
    img.onload = () => {
      if (reqId !== state.cutFrameReqId) return;
      state.cutImg = img;
      drawCutCanvas();
    };
    img.onerror = () => {
      if (reqId !== state.cutFrameReqId) return;
      showToast('Không tải được khung hình xem trước.', 'err');
    };
    img.src = url;
  }

  function getFitTransform(canvas, imgW, imgH, zoom, panX, panY) {
    const cw = canvas.width;
    const ch = canvas.height;
    const baseScale = Math.min((cw - 16) / Math.max(1, imgW), (ch - 16) / Math.max(1, imgH));
    const scale = baseScale * zoom;
    const drawW = imgW * scale;
    const drawH = imgH * scale;
    const ox = (cw - drawW) / 2 + panX;
    const oy = (ch - drawH) / 2 + panY;
    return { scale, ox, oy, drawW, drawH };
  }

  function syncCanvasSize(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(200, Math.round(rect.height));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }

  function drawCutCanvas() {
    const canvas = $('cutCanvas');
    if (!canvas) return;
    syncCanvasSize(canvas);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!state.cutImg) return;

    const iw = state.srcMeta ? state.srcMeta.width : state.cutImg.width;
    const ih = state.srcMeta ? state.srcMeta.height : state.cutImg.height;
    const tr = getFitTransform(canvas, iw, ih, state.cutZoom, state.cutPanX, state.cutPanY);

    ctx.drawImage(state.cutImg, tr.ox, tr.oy, tr.drawW, tr.drawH);
    if (strokeFgCanvas.width > 0) {
      ctx.save();
      ctx.globalAlpha = 0.72;
      ctx.drawImage(strokeFgCanvas, tr.ox, tr.oy, tr.drawW, tr.drawH);
      ctx.drawImage(strokeBgCanvas, tr.ox, tr.oy, tr.drawW, tr.drawH);
      ctx.restore();
    }
    if (state.boxDraftImg) {
      const x0 = Math.min(state.boxDraftImg.x0, state.boxDraftImg.x1);
      const y0 = Math.min(state.boxDraftImg.y0, state.boxDraftImg.y1);
      const bw = Math.abs(state.boxDraftImg.x1 - state.boxDraftImg.x0);
      const bh = Math.abs(state.boxDraftImg.y1 - state.boxDraftImg.y0);
      const rx = tr.ox + (x0 / Math.max(1, iw)) * tr.drawW;
      const ry = tr.oy + (y0 / Math.max(1, ih)) * tr.drawH;
      const rw = (bw / Math.max(1, iw)) * tr.drawW;
      const rh = (bh / Math.max(1, ih)) * tr.drawH;
      ctx.save();
      ctx.fillStyle = 'rgba(20, 184, 166, 0.14)';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#14b8a6';
      ctx.lineWidth = 2;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.restore();
    } else if (state.cursorCanvasPt && !state.isPanningCut && !state.spaceDown && state.brushMode !== 'box') {
      const r = Math.max(2, (state.brushSize * tr.scale) / 2);
      ctx.save();
      ctx.beginPath();
      ctx.arc(state.cursorCanvasPt.x, state.cursorCanvasPt.y, r, 0, Math.PI * 2);
      ctx.strokeStyle = state.brushMode === 'fg' ? 'rgba(34, 197, 94, 0.92)' : 'rgba(239, 68, 68, 0.92)';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
    const badge = $('cutZoomBadge');
    if (badge) badge.textContent = `${state.cutZoom.toFixed(2)}× · Lăn chuột Zoom · Space+Kéo Di chuyển · [ ] Cỡ cọ`;
  }

  function clientToImageXY(canvas, clientX, clientY, imgW, imgH, zoom, panX, panY) {
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const tr = getFitTransform(canvas, imgW, imgH, zoom, panX, panY);
    return {
      x: ((cx - tr.ox) / tr.drawW) * imgW,
      y: ((cy - tr.oy) / tr.drawH) * imgH,
      tr,
    };
  }

  function paintStrokeSegment(x0, y0, x1, y1) {
    const target = state.brushMode === 'fg' ? strokeFgCanvas : strokeBgCanvas;
    const color = state.brushMode === 'fg' ? '#22c55e' : '#ef4444';
    const ctx = target.getContext('2d');
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = state.brushSize;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    state.hasPendingStrokes = true;
  }

  function setupCutCanvasEvents() {
    const canvas = $('cutCanvas');
    let lastPt = null;

    canvas.addEventListener('wheel', (e) => {
      if (!state.cutImg) return;
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      const next = Math.min(8, Math.max(1, state.cutZoom * factor));
      if (next <= 1.02) {
        state.cutZoom = 1;
        state.cutPanX = 0;
        state.cutPanY = 0;
      } else {
        state.cutZoom = next;
      }
      drawCutCanvas();
    }, { passive: false });

    canvas.addEventListener('pointerdown', (e) => {
      if (!state.cutImg || !state.srcMeta) return;
      if (e.button === 1 || state.spaceDown || e.shiftKey) {
        state.isPanningCut = true;
        state.cutPanStart = { x: e.clientX, y: e.clientY, px: state.cutPanX, py: state.cutPanY };
        canvas.setPointerCapture(e.pointerId);
        return;
      }
      if (e.button !== 0) return;
      const pt = clientToImageXY(canvas, e.clientX, e.clientY, state.srcMeta.width, state.srcMeta.height, state.cutZoom, state.cutPanX, state.cutPanY);
      state.isDrawing = true;
      lastPt = pt;
      if (state.brushMode === 'box') {
        state.boxDraftImg = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
      } else {
        paintStrokeSegment(pt.x, pt.y, pt.x + 0.1, pt.y + 0.1);
      }
      drawCutCanvas();
      canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener('pointermove', (e) => {
      const rect = canvas.getBoundingClientRect();
      state.cursorCanvasPt = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      if (state.isPanningCut) {
        state.cutPanX = state.cutPanStart.px + (e.clientX - state.cutPanStart.x);
        state.cutPanY = state.cutPanStart.py + (e.clientY - state.cutPanStart.y);
        drawCutCanvas();
        return;
      }
      if (!state.isDrawing || !state.srcMeta) {
        drawCutCanvas();
        return;
      }
      const pt = clientToImageXY(canvas, e.clientX, e.clientY, state.srcMeta.width, state.srcMeta.height, state.cutZoom, state.cutPanX, state.cutPanY);
      if (state.brushMode === 'box' && state.boxDraftImg) {
        state.boxDraftImg.x1 = pt.x;
        state.boxDraftImg.y1 = pt.y;
      } else {
        paintStrokeSegment(lastPt.x, lastPt.y, pt.x, pt.y);
      }
      lastPt = pt;
      drawCutCanvas();
    });

    canvas.addEventListener('pointerleave', () => {
      state.cursorCanvasPt = null;
      drawCutCanvas();
    });

    const endCut = () => {
      const wasDrawing = state.isDrawing;
      const draftBox = state.boxDraftImg;
      state.isDrawing = false;
      state.isPanningCut = false;
      state.boxDraftImg = null;
      lastPt = null;
      drawCutCanvas();
      if (wasDrawing && state.brushMode === 'box' && draftBox && !state.isApplyingStrokes) {
        const bx0 = Math.round(Math.min(draftBox.x0, draftBox.x1));
        const by0 = Math.round(Math.min(draftBox.y0, draftBox.y1));
        const bx1 = Math.round(Math.max(draftBox.x0, draftBox.x1));
        const by1 = Math.round(Math.max(draftBox.y0, draftBox.y1));
        if (bx1 - bx0 >= 8 && by1 - by0 >= 8) {
          submitBoxSelect([bx0, by0, bx1, by1]);
        } else {
          showToast('Khung khoanh vùng quá nhỏ, hãy kéo rộng quanh chủ thể.', 'info');
        }
        return;
      }
      if (wasDrawing && state.hasPendingStrokes && $('chkAutoApplyBrush')?.checked && !state.isApplyingStrokes) {
        submitStrokes();
      }
    };
    canvas.addEventListener('pointerup', endCut);
    canvas.addEventListener('pointercancel', endCut);
    canvas.addEventListener('dblclick', () => {
      state.cutZoom = 1;
      state.cutPanX = 0;
      state.cutPanY = 0;
      drawCutCanvas();
    });
  }

  async function runAutoCut(mode) {
    if (!state.sid || !state.srcMeta) return showToast('Hãy tải Video hoặc Ảnh gốc lên trước.', 'err');
    const btnMap = { semantic: 'btnAutoBirefnet', chroma: 'btnAutoChroma' };
    const btn = $(btnMap[mode]);
    if (btn) btn.disabled = true;
    showToast('Đang chạy AI tách nền chi tiết...', 'info');
    try {
      const res = await apiJson(`/session/${state.sid}/auto-cut`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frame_idx: state.cutFrame,
          mode,
          engine: $('engineSelect').value,
          use_pymatting_fg: $('chkPyMatting').checked,
        }),
      });
      clearStrokeLayers();
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      updateDiskBadge(res.disk_mb);
      await loadCutFrame(state.cutFrame);
      showToast(`Tách nền xong khung ${res.frame_idx} (${res.fg_pct}% vùng chọn)!`, 'ok');
    } catch (err) {
      showToast(`Lỗi tách nền: ${err.message}`, 'err', 5000);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function submitBoxSelect(boxXyxy) {
    if (!state.sid || !state.srcMeta || state.isApplyingStrokes) return;
    state.isApplyingStrokes = true;
    $('btnApplyStrokes').disabled = true;
    showToast('AI đang tách chủ thể trong vùng bạn khoanh...', 'info');
    try {
      const res = await apiJson(`/session/${state.sid}/strokes`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frame_idx: state.cutFrame,
          box_xyxy: boxXyxy,
          smart_red_subtract: $('chkSmartRed').checked,
          engine: $('engineSelect').value,
          use_pymatting_fg: $('chkPyMatting').checked,
        }),
      });
      clearStrokeLayers();
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      updateDiskBadge(res.disk_mb);
      await loadCutFrame(state.cutFrame);
      showToast(`Đã tách chủ thể vùng khoanh khung ${res.frame_idx} (${res.fg_pct}%)`, 'ok');
    } catch (err) {
      showToast(`Lỗi tách vùng khoanh: ${err.message}`, 'err', 5000);
    } finally {
      state.isApplyingStrokes = false;
      $('btnApplyStrokes').disabled = false;
    }
  }

  async function submitStrokes() {
    if (!state.sid || !state.srcMeta) return showToast('Hãy tải Video hoặc Ảnh gốc lên trước.', 'err');
    if (!state.hasPendingStrokes || state.isApplyingStrokes) return showToast('Hãy tô nét Xanh hoặc Đỏ trên ảnh trước.', 'err');
    state.isApplyingStrokes = true;
    $('btnApplyStrokes').disabled = true;
    try {
      const res = await apiJson(`/session/${state.sid}/strokes`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frame_idx: state.cutFrame,
          fg_mask_b64: strokeFgCanvas.toDataURL('image/png'),
          bg_mask_b64: strokeBgCanvas.toDataURL('image/png'),
          smart_red_subtract: $('chkSmartRed').checked,
          engine: $('engineSelect').value,
          use_pymatting_fg: $('chkPyMatting').checked,
        }),
      });
      clearStrokeLayers();
      renderConfirmedPills(res.keyframes || res.confirmed_frames);
      updateDiskBadge(res.disk_mb);
      await loadCutFrame(state.cutFrame);
      showToast(`Đã bắt chi tiết & cập nhật khung ${res.frame_idx} (${res.fg_pct}%)`, 'ok');
    } catch (err) {
      showToast(`Lỗi áp dụng nét: ${err.message}`, 'err', 5000);
    } finally {
      state.isApplyingStrokes = false;
      $('btnApplyStrokes').disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // Step 2: Optical Multi-Frame Prompt Analyzer & Regenerator
  // ------------------------------------------------------------------
  async function analyzeAndGeneratePrompts(opts = {}) {
    if (!state.sid || !state.srcMeta) return showToast('Hãy tải Video hoặc Ảnh gốc ở Bước 1 trước.', 'err');
    const regenerate = Boolean(opts.regenerate);
    const forceReanalyze = Boolean(opts.forceReanalyze);
    const nextSeed = regenerate ? (state.promptVarSeed + 1) : 0;

    const btnMain = $('btnAnalyzePrompts');
    const btnRegen = $('btnRegeneratePrompts');
    if (btnMain) {
      btnMain.disabled = true;
      if (!regenerate) btnMain.textContent = '⏳ Đang phân tích quang học...';
    }
    if (btnRegen) {
      btnRegen.disabled = true;
      btnRegen.textContent = '⏳ Đang tạo mẫu mới...';
    }
    try {
      const res = await apiJson(`/session/${state.sid}/analyze-prompts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_background_vi: $('targetBgText').value,
          subject_description_vi: $('subjectDescText').value,
          use_local_llm: $('chkLocalLlm').checked,
          use_vision_ai: $('chkVisionAi').checked,
          variation_seed: nextSeed,
          force_reanalyze: forceReanalyze,
        }),
      });

      state.promptVarSeed = Number(res.variation_seed ?? nextSeed);
      state.hasAnalyzedPrompts = true;
      if ($('promptVarBadge')) $('promptVarBadge').textContent = `Mẫu #${state.promptVarSeed + 1}`;

      const strip = $('sampledThumbs');
      strip.innerHTML = '';
      (res.sampled_indices || []).forEach((idx) => {
        const div = document.createElement('div');
        div.className = 'sampled-thumb';
        const im = document.createElement('img');
        im.src = `${API_BASE}/session/${state.sid}/frame/${idx}?view=raw&max_dim=400`;
        im.alt = `Frame ${idx}`;
        const sp = document.createElement('span');
        sp.textContent = `Frame ${idx}`;
        div.append(im, sp);
        strip.appendChild(div);
      });

      const grid = $('telemetryGrid');
      grid.innerHTML = '';
      (res.telemetry_cards || []).forEach((c) => {
        const card = document.createElement('div');
        card.className = 'tele-card';
        card.innerHTML = `
          <div class="tele-top"><span>${c.icon || '📊'}</span><span></span></div>
          <div class="tele-val"></div>
          <div class="tele-det"></div>
        `;
        card.querySelector('.tele-top span:last-child').textContent = c.title || '';
        card.querySelector('.tele-val').textContent = c.value || '';
        card.querySelector('.tele-det').textContent = c.detail || '';
        grid.appendChild(card);
      });

      $('outCleanPrompt').value = res.clean_plate_prompt || '';
      $('outV2vPrompt').value = res.v2v_prompt || '';
      $('outStillPrompt').value = res.still_bg_prompt || '';
      saveLocalState();
      const modeTag = res.reused_profile ? ` (Mẫu #${state.promptVarSeed + 1} · giữ nguyên thông số quang học)` : '';
      showToast(`Đã tạo 3 Prompt khóa camera đứng im chuẩn phối cảnh${modeTag}!`, 'ok');
    } catch (err) {
      showToast(`Lỗi phân tích Prompt: ${err.message}`, 'err', 5000);
    } finally {
      if (btnMain) {
        btnMain.disabled = false;
        btnMain.textContent = '🔍 Phân tích Frame & Tạo Prompt';
      }
      if (btnRegen) {
        btnRegen.disabled = false;
        btnRegen.textContent = '🔄 Tạo lại Prompt';
      }
    }
  }

  // ------------------------------------------------------------------
  // Step 3: Live Split-Wipe Preview & Zoom/Pan Stage
  // ------------------------------------------------------------------
  function buildPreviewPayload(extra = {}) {
    return {
      frame_idx: Number($('compFrameSlider').value || 0),
      diag_mode: state.diagMode,
      max_preview_dim: 1080,
      matting_engine: $('engineSelect').value,
      use_pymatting_fg: $('chkPyMatting').checked,
      trimap_radius: Number($('slTrimap').value),
      guided_radius: Number($('slGuided').value),
      decont_strength: Number($('slDecont').value),
      despill_green: $('chkDespill').checked,
      erode_dilate: Number($('slErode').value),
      edge_preserve: Number($('slEdgePreserve').value),
      edge_blur_match: Number($('slEdgeBlur').value),
      ambient_color_strength: Number($('slAmbient').value),
      directional_light_strength: Number($('slDirLight').value),
      black_point_match: Number($('slBlackPoint').value),
      light_wrap_radius: Number($('slLwRad').value),
      light_wrap_strength: Number($('slLwStr').value),
      protect_screen: $('chkProtectScreen').checked,
      screen_glare: Number($('slGlare').value),
      grain_match: Number($('slGrain').value),
      bg_defocus: Number($('slBgDefocus').value),
      clean_ai_ghost: $('chkCleanGhost').checked,
      linear_compositing: $('chkLinearComp').checked,
      pass2_legacy: $('chkPass2Legacy').checked,
      unified_harmonize: Number($('slUnifiedHarm')?.value ?? 0.75),
      contour_relight: Number($('slContourRelight')?.value ?? 0.72),
      contour_relight_radius: Number($('slContourRad')?.value ?? 28),
      sharpness_match: Number($('slSharpMatch')?.value ?? 0.55),
      bg_scale: Number($('slBgScale')?.value ?? 1.0),
      bg_offset_x: Number($('slBgOffsetX')?.value ?? 0.0),
      bg_offset_y: Number($('slBgOffsetY')?.value ?? 0.0),
      bg_match_source: Number($('slBgMatchSrc')?.value ?? 0.0),
      bg_brightness: Number($('slBgBrightness')?.value ?? 0.0),
      bg_contrast: Number($('slBgContrast')?.value ?? 1.0),
      bg_saturation: Number($('slBgSaturation')?.value ?? 1.0),
      bg_temperature: Number($('slBgTemp')?.value ?? 0.0),
      bg_tint: Number($('slBgTint')?.value ?? 0.0),
      ...extra,
    };
  }

  function schedulePreview(immediate = false, delayMs = 60) {
    if (!state.sid || !state.srcMeta) return;
    if (!immediate && !$('chkLivePreview').checked) return;
    clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(fetchLivePreview, immediate ? 0 : delayMs);
  }

  async function fetchLivePreview() {
    if (!state.sid || !state.srcMeta) return;
    if (state.previewAbort) state.previewAbort.abort();
    const ctrl = new AbortController();
    state.previewAbort = ctrl;
    const badge = $('compZoomBadge');
    if (badge && state.compLeftImg) badge.textContent = '⏳ Đang cập nhật preview...';
    try {
      const res = await fetch(`${API_BASE}/session/${state.sid}/preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPreviewPayload()),
        signal: ctrl.signal,
      });
      const text = await res.text();
      let data = {};
      try { data = text ? JSON.parse(text) : {}; } catch (_) {}
      if (!res.ok) {
        drawCompCanvas();
        if (res.status === 400) showToast(data.detail || 'Chưa có mask', 'info');
        else showToast(data.detail || data.error || `Preview lỗi (HTTP ${res.status})`, 'err');
        return;
      }
      state.lastElapsedMs = data.elapsed_ms || 0;
      state.lastAutoTracked = Boolean(data.auto_tracked);
      state.lastTracked = data.tracked !== false;
      $('compEmptyOverlay').hidden = true;

      const lImg = new Image();
      const rImg = new Image();
      let loaded = 0;
      const onBoth = () => {
        loaded++;
        if (loaded === 2) {
          state.compLeftImg = lImg;
          state.compRightImg = rImg;
          drawCompCanvas();
        }
      };
      lImg.onload = onBoth;
      rImg.onload = onBoth;
      lImg.src = data.left_b64;
      rImg.src = data.right_b64;
    } catch (err) {
      if (err.name !== 'AbortError') {
        drawCompCanvas();
        showToast(`Preview: ${err.message}`, 'err');
      }
    }
  }

  function drawCompCanvas() {
    const canvas = $('compCanvas');
    if (!canvas) return;
    syncCanvasSize(canvas);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!state.compLeftImg || !state.compRightImg) return;

    const iw = state.compLeftImg.width;
    const ih = state.compLeftImg.height;
    const tr = getFitTransform(canvas, iw, ih, state.compZoom, state.compPanX, state.compPanY);
    const splitX = Math.max(0, Math.min(canvas.width, Math.round(canvas.width * state.wipeRatio)));

    // Left panel (clipped to [0, splitX])
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, canvas.height);
    ctx.clip();
    ctx.drawImage(state.compLeftImg, tr.ox, tr.oy, tr.drawW, tr.drawH);
    ctx.restore();

    // Right panel (clipped to [splitX, canvas.width])
    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, canvas.width - splitX, canvas.height);
    ctx.clip();
    ctx.drawImage(state.compRightImg, tr.ox, tr.oy, tr.drawW, tr.drawH);
    ctx.restore();

    // Crisp Wipe Divider & Handle
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, canvas.height);
    ctx.stroke();

    const hy = Math.round(canvas.height / 2);
    ctx.fillStyle = '#0f766e';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(splitX, hy, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 12px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('⇆', splitX, hy);
    ctx.restore();

    const badge = $('compZoomBadge');
    if (badge) {
      const untracked = state.lastTracked === false ? '⚠ Frame này chưa track – về Bước 1 bấm Track · ' : '';
      const autoPrefix = state.lastAutoTracked ? `⚡ Tự bắt khung ${state.compFrame} · ` : '';
      const modeHint = state.dragBgMode ? '✋ Đang kéo vị trí nền | Lăn chuột Zoom' : 'Kéo vạch chia | Lăn chuột Zoom';
      badge.textContent = `${untracked}${autoPrefix}${state.compZoom.toFixed(2)}× · ${state.lastElapsedMs}ms · ${modeHint}`;
    }
  }

  function applyCompZoomPreset(zoom, px, py) {
    const canvas = $('compCanvas');
    if (!canvas || !state.compLeftImg) {
      state.compZoom = zoom;
      state.compPanX = 0;
      state.compPanY = 0;
      drawCompCanvas();
      return;
    }
    syncCanvasSize(canvas);
    const iw = state.compLeftImg.width;
    const ih = state.compLeftImg.height;
    const baseScale = Math.min((canvas.width - 16) / iw, (canvas.height - 16) / ih);
    const drawW = iw * baseScale * zoom;
    const drawH = ih * baseScale * zoom;
    state.compZoom = zoom;
    state.compPanX = (0.5 - px) * Math.max(0, drawW - canvas.width * 0.6);
    state.compPanY = (0.5 - py) * Math.max(0, drawH - canvas.height * 0.6);
    drawCompCanvas();
  }

  function setupCompCanvasEvents() {
    const canvas = $('compCanvas');
    canvas.addEventListener('wheel', (e) => {
      if (!state.compLeftImg) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const ox = e.clientX - (rect.left + rect.width / 2);
      const oy = e.clientY - (rect.top + rect.height / 2);
      const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
      const next = Math.min(8, Math.max(1, state.compZoom * factor));
      if (next <= 1.02) {
        state.compZoom = 1;
        state.compPanX = 0;
        state.compPanY = 0;
      } else {
        const ratio = next / state.compZoom;
        state.compPanX = ox - (ox - state.compPanX) * ratio;
        state.compPanY = oy - (oy - state.compPanY) * ratio;
        state.compZoom = next;
      }
      drawCompCanvas();
    }, { passive: false });

    function formatParamLabel(el) {
      const v = Number(el.value);
      if (el.id === 'slBgScale') return `${v.toFixed(2)}×`;
      if (el.id === 'slBgOffsetX' || el.id === 'slBgOffsetY') {
        const pct = Math.round(v * 100);
        return `${pct > 0 ? '+' : ''}${pct}%`;
      }
      return el.value;
    }

    function syncParamDisplay(id) {
      const el = $(id);
      const sp = document.querySelector(`[data-val-for="${id}"]`);
      if (el && sp) sp.textContent = formatParamLabel(el);
    }

    function setDragBgMode(on) {
      state.dragBgMode = Boolean(on);
      ['btnDragBgMode', 'btnDragBgInTab'].forEach((id) => {
        const b = $(id);
        if (b) b.classList.toggle('active-toggle', state.dragBgMode);
      });
      const c = $('compCanvas');
      if (c) c.style.cursor = state.dragBgMode ? 'grab' : '';
      drawCompCanvas();
    }

    canvas.addEventListener('pointerdown', (e) => {
      if (!state.compLeftImg) return;
      if (e.button === 1 || state.spaceDown || e.shiftKey) {
        state.isPanningComp = true;
        state.compPanStart = { x: e.clientX, y: e.clientY, px: state.compPanX, py: state.compPanY };
      } else if (state.dragBgMode) {
        state.isDraggingBg = true;
        state.bgDragStart = {
          x: e.clientX,
          y: e.clientY,
          ox: Number($('slBgOffsetX')?.value ?? 0),
          oy: Number($('slBgOffsetY')?.value ?? 0),
        };
        canvas.style.cursor = 'grabbing';
      } else {
        state.isDraggingWipe = true;
        const rect = canvas.getBoundingClientRect();
        state.wipeRatio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / Math.max(1, rect.width)));
        drawCompCanvas();
      }
      canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener('pointermove', (e) => {
      if (state.isPanningComp) {
        state.compPanX = state.compPanStart.px + (e.clientX - state.compPanStart.x);
        state.compPanY = state.compPanStart.py + (e.clientY - state.compPanStart.y);
        drawCompCanvas();
      } else if (state.isDraggingBg) {
        const iw = state.compLeftImg ? state.compLeftImg.width : 1080;
        const ih = state.compLeftImg ? state.compLeftImg.height : 1920;
        const tr = getFitTransform(canvas, iw, ih, state.compZoom, state.compPanX, state.compPanY);
        const dxFrac = (e.clientX - state.bgDragStart.x) / Math.max(80, tr.drawW);
        const dyFrac = (e.clientY - state.bgDragStart.y) / Math.max(80, tr.drawH);
        const nx = Math.max(-0.5, Math.min(0.5, Math.round((state.bgDragStart.ox + dxFrac) * 100) / 100));
        const ny = Math.max(-0.5, Math.min(0.5, Math.round((state.bgDragStart.oy + dyFrac) * 100) / 100));
        if ($('slBgOffsetX')) { $('slBgOffsetX').value = String(nx); syncParamDisplay('slBgOffsetX'); }
        if ($('slBgOffsetY')) { $('slBgOffsetY').value = String(ny); syncParamDisplay('slBgOffsetY'); }
        schedulePreview(false, 90);
      } else if (state.isDraggingWipe) {
        const rect = canvas.getBoundingClientRect();
        state.wipeRatio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / Math.max(1, rect.width)));
        drawCompCanvas();
      }
    });

    const stopComp = () => {
      const wasDraggingBg = state.isDraggingBg;
      state.isDraggingWipe = false;
      state.isPanningComp = false;
      state.isDraggingBg = false;
      if (wasDraggingBg) {
        canvas.style.cursor = state.dragBgMode ? 'grab' : '';
        schedulePreview(true);
      }
    };
    canvas.addEventListener('pointerup', stopComp);
    canvas.addEventListener('pointercancel', stopComp);
    canvas.addEventListener('dblclick', () => {
      state.compZoom = 1;
      state.compPanX = 0;
      state.compPanY = 0;
      state.wipeRatio = 0.5;
      drawCompCanvas();
    });

    state._setDragBgMode = setDragBgMode;
    state._formatParamLabel = formatParamLabel;
  }

  // ------------------------------------------------------------------
  // Final Render & Auto-Cleanup Download
  // ------------------------------------------------------------------
  async function startFinalRender() {
    if (!state.sid || !state.srcMeta) return showToast('Hãy tải Video/Ảnh gốc ở Bước 1 trước.', 'err');
    const btn = $('btnRenderFinal');
    const jobBox = $('renderJobBox');
    const dlBox = $('downloadBox');
    const qaBox = $('qaReportBox');
    btn.disabled = true;
    jobBox.hidden = false;
    dlBox.hidden = true;
    if (qaBox) qaBox.hidden = true;
    $('renderProgressFill').style.width = '4%';
    $('renderStatusMsg').textContent = 'Đang gửi tác vụ render...';

    try {
      const payload = buildPreviewPayload({
        tracking_mode: $('selTracking').value,
        audio_choice: $('selAudio').value,
        matanyone_max_size: Number($('selMatRes').value),
        auto_qa_heal: Boolean($('chkAutoQaHeal')?.checked ?? true),
      });
      const res = await apiJson(`/session/${state.sid}/render`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      state.activeJobId = res.job_id;
      state.isRendering = true;
      saveLocalState();
      pollRenderJob(res.job_id);
    } catch (err) {
      btn.disabled = false;
      state.isRendering = false;
      showToast(`Lỗi bắt đầu render: ${err.message}`, 'err', 5000);
    }
  }

  async function pollRenderJob(jobId, failCount = 0) {
    clearTimeout(state.renderTimer);
    if (!state.sid || !jobId) return;
    state.activeJobId = jobId;
    try {
      const st = await apiJson(`/session/${state.sid}/render/${jobId}`);
      $('renderJobBox').hidden = false;
      $('renderProgressFill').style.width = `${Math.round((st.progress || 0) * 100)}%`;
      $('renderStatusMsg').textContent = st.message || '';
      if (st.disk_mb !== undefined) updateDiskBadge(st.disk_mb);

      if (st.qa_report) renderQaReport(st.qa_report);

      if (st.status === 'done') {
        state.isRendering = false;
        $('btnRenderFinal').disabled = false;
        $('downloadBox').hidden = false;
        $('downloadVideoLink').href = `${API_BASE}/session/${state.sid}/download?kind=video&job_id=${jobId}&cleanup=0`;
        saveLocalState();
        showToast('Xuất video hoàn tất! Phiên vẫn được lưu giữ cho tới khi bấm "Xóa phiên".', 'ok', 6000);
        return;
      }
      if (st.status === 'error') {
        state.isRendering = false;
        $('btnRenderFinal').disabled = false;
        saveLocalState();
        showToast(st.message || 'Render lỗi', 'err', 6000);
        return;
      }
      state.isRendering = true;
      $('btnRenderFinal').disabled = true;
      state.renderTimer = setTimeout(() => pollRenderJob(jobId, 0), 1200);
    } catch (err) {
      if (err.status !== 404 && failCount < 15) {
        const nextFail = failCount + 1;
        $('renderStatusMsg').textContent = `Mạng chập chờn — đang tự kết nối lại (${nextFail}/15), máy chủ vẫn đang render...`;
        state.renderTimer = setTimeout(() => pollRenderJob(jobId, nextFail), 2000);
        return;
      }
      state.isRendering = false;
      $('btnRenderFinal').disabled = false;
      showToast(`Lỗi kiểm tra tiến trình: ${err.message}`, 'err', 6000);
    }
  }

  function renderQaReport(qa) {
    const box = $('qaReportBox');
    const badge = $('qaScoreBadge');
    const summary = $('qaSummaryMsg');
    const grid = $('qaThumbGrid');
    if (!box || !qa || !qa.audited_count) return;
    box.hidden = false;
    badge.textContent = `${qa.integrity_score ?? 100}%`;
    badge.className = 'badge ' + ((qa.flagged_frames || 0) > 0 ? 'warn' : 'ok');
    summary.textContent = qa.summary || '';
    grid.innerHTML = '';
    (qa.samples || []).forEach((s) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'qa-sample-card' + (s.status === 'healed' ? ' healed' : '');
      card.title = 'Bấm để nhảy tới khung hình này ở Bước 1';
      if (s.diff_b64) {
        const im = document.createElement('img');
        im.src = s.diff_b64;
        im.alt = `Frame ${s.frame_idx}`;
        card.appendChild(im);
      }
      const cap = document.createElement('span');
      cap.textContent = s.status === 'healed' ? `F${s.frame_idx} · Đã vá` : `F${s.frame_idx} · OK`;
      card.appendChild(cap);
      card.addEventListener('click', () => {
        switchStep('cut');
        $('cutFrameSlider').value = s.frame_idx;
        loadCutFrame(s.frame_idx);
      });
      grid.appendChild(card);
    });
  }

  async function manualCleanup() {
    if (!state.sid) {
      clearLocalState();
      return showToast('Hiện chưa có phiên nào đang lưu trên máy chủ.', 'info', 2400);
    }
    if (state.isRendering && !window.confirm('Video đang trong quá trình xuất. Bạn có chắc muốn xóa phiên hiện tại không?')) {
      return;
    }
    clearTimeout(state.renderTimer);
    try {
      const res = await apiJson(`/session/${state.sid}/cleanup`, { method: 'POST' });
      state.sid = null;
      state.activeJobId = null;
      state.isRendering = false;
      clearLocalState();
      state.srcMeta = null;
      state.bgMeta = null;
      state.cutImg = null;
      state.compLeftImg = null;
      state.compRightImg = null;
      clearStrokeLayers();
      state.trackFlags = [];
    renderConfirmedPills([]);
      updateDiskBadge(0);
      $('srcMetaTag').textContent = 'Chưa có file';
      $('srcMetaTag').classList.remove('ok');
      $('bgMetaTag').textContent = 'Mặc định';
      $('bgMetaTag').classList.remove('ok');
      $('cutEmptyOverlay').hidden = false;
      $('compEmptyOverlay').hidden = false;
      $('downloadBox').hidden = true;
      $('renderJobBox').hidden = true;
      if ($('qaReportBox')) $('qaReportBox').hidden = true;
      if ($('outCleanPrompt')) $('outCleanPrompt').value = '';
      if ($('outV2vPrompt')) $('outV2vPrompt').value = '';
      if ($('outStillPrompt')) $('outStillPrompt').value = '';
      $('btnRenderFinal').disabled = false;
      drawCutCanvas();
      drawCompCanvas();
      showToast(`Đã xóa sạch phiên (${res.freed_mb} MB) trên máy chủ.`, 'ok');
    } catch (err) {
      showToast(`Lỗi xóa phiên: ${err.message}`, 'err');
    }
  }

  async function restoreSavedSession() {
    let saved = null;
    try {
      const raw = localStorage.getItem(SAVED_SESSION_KEY);
      if (raw) saved = JSON.parse(raw);
    } catch (_) {}
    if (!saved || !saved.sid) return;

    // Restore slider/checkbox/textarea settings first
    if (saved.controls && typeof saved.controls === 'object') {
      Object.entries(saved.controls).forEach(([id, val]) => {
        const el = $(id);
        if (!el) return;
        if (el.type === 'checkbox') {
          el.checked = Boolean(val);
        } else if (val !== undefined && val !== null) {
          el.value = String(val);
        }
        const sp = document.querySelector(`[data-val-for="${id}"]`);
        if (sp) sp.textContent = state._formatParamLabel ? state._formatParamLabel(el) : el.value;
      });
    }

    try {
      const st = await apiJson(`/session/${saved.sid}/state`);
      state.sid = st.session_id;
      updateDiskBadge(st.disk_mb);

      if (st.src_meta) {
        state.srcMeta = st.src_meta;
        const maxF = Math.max(0, st.src_meta.frame_count - 1);
        state.cutFrame = Math.min(maxF, Math.max(0, Number(saved.cutFrame || 0)));
        state.compFrame = Math.min(maxF, Math.max(0, Number(saved.compFrame || 0)));
        $('cutFrameSlider').max = maxF;
        $('cutFrameSlider').value = state.cutFrame;
        $('compFrameSlider').max = maxF;
        $('compFrameSlider').value = state.compFrame;
        $('cutFrameText').textContent = `${state.cutFrame} / ${maxF}`;
        $('compFrameText').textContent = `${state.compFrame} / ${maxF}`;
        $('srcMetaTag').textContent = `${st.src_meta.width}×${st.src_meta.height} · ${st.src_meta.frame_count}f`;
        $('srcMetaTag').classList.add('ok');
        $('cutEmptyOverlay').hidden = true;
        strokeFgCanvas.width = st.src_meta.width;
        strokeFgCanvas.height = st.src_meta.height;
        strokeBgCanvas.width = st.src_meta.width;
        strokeBgCanvas.height = st.src_meta.height;
        clearStrokeLayers();
      }
      if (st.bg_meta) {
        state.bgMeta = st.bg_meta;
        $('bgMetaTag').textContent = `${st.bg_meta.width}×${st.bg_meta.height} · ${st.bg_meta.frame_count}f`;
        $('bgMetaTag').classList.add('ok');
      }
      updateTrackUI(st);

      if (st.src_meta) {
        await loadCutFrame(state.cutFrame);
      }

      const targetStep = saved.currentStep && ['cut', 'prompt', 'composite'].includes(saved.currentStep)
        ? saved.currentStep
        : 'cut';
      switchStep(targetStep);

      const job = st.active_job;
      if (job && job.job_id) {
        state.activeJobId = job.job_id;
        $('renderJobBox').hidden = false;
        $('renderProgressFill').style.width = `${Math.round((job.progress || 0) * 100)}%`;
        $('renderStatusMsg').textContent = job.message || '';
        if (job.qa_report) renderQaReport(job.qa_report);
        if (job.status === 'running') {
          state.isRendering = true;
          $('btnRenderFinal').disabled = true;
          pollRenderJob(job.job_id);
        } else if (job.status === 'done') {
          state.isRendering = false;
          $('btnRenderFinal').disabled = false;
          $('downloadBox').hidden = false;
          $('downloadVideoLink').href = `${API_BASE}/session/${state.sid}/download?kind=video&job_id=${job.job_id}&cleanup=0`;
        } else if (job.status === 'error') {
          state.isRendering = false;
          $('btnRenderFinal').disabled = false;
        }
      }

      if (st.src_meta || st.bg_meta) {
        showToast(`♻️ Đã khôi phục phiên đang làm dở (${Number(st.disk_mb || 0).toFixed(1)} MB).`, 'ok', 4200);
      }
    } catch (err) {
      if (err.status === 404) {
        clearLocalState();
      }
    }
  }

  function wireDropZone(zoneId, inputId, role) {
    const zone = $(zoneId);
    const input = $(inputId);
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      zone.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadFileChunked(role, e.dataTransfer.files[0]);
    });
    input.addEventListener('change', () => {
      if (input.files && input.files[0]) uploadFileChunked(role, input.files[0]);
      input.value = '';
    });
  }

  // ------------------------------------------------------------------
  // Bind Events on Boot
  // ------------------------------------------------------------------
  function bindAll() {
    initTheme();
    wireDropZone('srcDropZone', 'srcFileInput', 'source');
    wireDropZone('bgDropZone', 'bgFileInput', 'background');
    setupCutCanvasEvents();
    setupCompCanvasEvents();

    $('btnPickSourceHero').addEventListener('click', () => $('srcFileInput').click());
    $('themeBtn').addEventListener('click', () => {
      const next = document.body.classList.contains('dark') ? 'light' : 'dark';
      localStorage.setItem('ui_theme', next);
      applyTheme(next);
    });
    $('cleanupBtn').addEventListener('click', manualCleanup);

    document.querySelectorAll('.step-tab').forEach((btn) => {
      btn.addEventListener('click', () => switchStep(btn.dataset.step));
    });

    $('btnAutoBirefnet').addEventListener('click', () => runAutoCut('semantic'));
    $('btnAutoChroma').addEventListener('click', () => runAutoCut('chroma'));
    $('btnApplyStrokes').addEventListener('click', submitStrokes);

    document.querySelectorAll('[data-brush]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.brushMode = btn.dataset.brush;
        document.querySelectorAll('[data-brush]').forEach((b) => b.classList.toggle('active', b === btn));
      });
    });

    $('brushSizeInput').addEventListener('input', (e) => {
      state.brushSize = Number(e.target.value);
      $('brushSizeVal').textContent = `${state.brushSize}px`;
    });

    $('btnUndoMask').addEventListener('click', async () => {
      if (!state.sid) return;
      try {
        const res = await apiJson(`/session/${state.sid}/undo`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frame_idx: state.cutFrame }),
        });
        renderConfirmedPills(res.keyframes || res.confirmed_frames);
        if (res.disk_mb !== undefined) updateDiskBadge(res.disk_mb);
        await loadCutFrame(state.cutFrame);
        showToast(res.ok ? 'Đã hoàn tác nét trước.' : (res.message || 'Không còn bước hoàn tác.'), res.ok ? 'ok' : 'info');
      } catch (err) {
        showToast(`Lỗi hoàn tác: ${err.message}`, 'err');
      }
    });

    $('btnResetMask').addEventListener('click', async () => {
      clearStrokeLayers();
      drawCutCanvas();
      if (!state.sid) return;
      try {
        const res = await apiJson(`/session/${state.sid}/reset-mask`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ frame_idx: state.cutFrame }),
        });
        renderConfirmedPills(res.keyframes || res.confirmed_frames);
        if (res.disk_mb !== undefined) updateDiskBadge(res.disk_mb);
        await loadCutFrame(state.cutFrame);
        showToast('Đã xóa vùng chọn khung hiện tại.', 'ok');
      } catch (err) {
        showToast(`Lỗi xóa vùng chọn: ${err.message}`, 'err');
      }
    });

    document.querySelectorAll('[data-cutview]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.cutView = btn.dataset.cutview;
        document.querySelectorAll('[data-cutview]').forEach((b) => b.classList.toggle('active', b === btn));
        loadCutFrame(state.cutFrame);
      });
    });

    $('cutZoomFitBtn').addEventListener('click', () => { state.cutZoom = 1; state.cutPanX = 0; state.cutPanY = 0; drawCutCanvas(); });
    $('cutZoom2xBtn').addEventListener('click', () => { state.cutZoom = 2; drawCutCanvas(); });

    $('cutFrameSlider').addEventListener('input', (e) => {
      const f = Number(e.target.value);
      state.cutFrame = f;
      state.compFrame = f;
      $('compFrameSlider').value = f;
      $('compFrameText').textContent = `${f} / ${$('compFrameSlider').max}`;
      saveLocalState();
      loadCutFrame(f);
    });

    $('btnDownloadCutout').addEventListener('click', async () => {
      if (!state.sid || !state.srcMeta) return showToast('Hãy tải ảnh/video lên trước.', 'err');
      try {
        const eng = encodeURIComponent($('engineSelect').value);
        const pymat = $('chkPyMatting').checked ? 1 : 0;
        const url = `${API_BASE}/session/${state.sid}/download?kind=cutout&frame_idx=${state.cutFrame}&cleanup=0&engine=${eng}&use_pymatting_fg=${pymat}`;
        const res = await fetch(url);
        if (!res.ok) {
          const text = await res.text().catch(() => '');
          let data = {};
          try { data = text ? JSON.parse(text) : {}; } catch (_) {}
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        const blob = await res.blob();
        const objUrl = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = objUrl;
        a.download = `tach_nen_f${String(state.cutFrame).padStart(5, '0')}.png`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
      } catch (err) {
        showToast(`Lỗi tải PNG tách nền: ${err.message}`, 'err', 4500);
      }
    });

    $('btnGoPrompt').addEventListener('click', () => switchStep('prompt'));
    $('btnGoComposite').addEventListener('click', () => switchStep('composite'));

    // Step 2
    $('btnAnalyzePrompts').addEventListener('click', () => analyzeAndGeneratePrompts({ regenerate: false, forceReanalyze: true }));
    $('btnRegeneratePrompts')?.addEventListener('click', () => analyzeAndGeneratePrompts({ regenerate: true, forceReanalyze: false }));
    document.querySelectorAll('#bgPresets .chip').forEach((c) => {
      c.addEventListener('click', () => {
        document.querySelectorAll('#bgPresets .chip').forEach((x) => x.classList.toggle('active', x === c));
        $('targetBgText').value = c.dataset.bg;
        saveLocalState();
        if (state.sid && state.srcMeta && state.hasAnalyzedPrompts) {
          analyzeAndGeneratePrompts({ regenerate: true, forceReanalyze: false });
        }
      });
    });
    document.querySelectorAll('.copy-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const target = $(btn.dataset.copy);
        if (!target || !target.value) return showToast('Chưa có Prompt để sao chép.', 'err');
        try {
          await navigator.clipboard.writeText(target.value);
          showToast('Đã copy Prompt vào Clipboard!', 'ok');
        } catch (_) {
          target.select();
          document.execCommand('copy');
          showToast('Đã copy Prompt!', 'ok');
        }
      });
    });

    // Step 3
    document.querySelectorAll('.itab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.itab').forEach((b) => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.itab-pane').forEach((p) => p.classList.toggle('active', p.dataset.pane === btn.dataset.itab));
      });
    });

    document.querySelectorAll('#diagModeGroup .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.diagMode = btn.dataset.diag;
        document.querySelectorAll('#diagModeGroup .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
        schedulePreview(true);
      });
    });

    document.querySelectorAll('.comp-zoom-preset').forEach((btn) => {
      btn.addEventListener('click', () => applyCompZoomPreset(Number(btn.dataset.zoom), Number(btn.dataset.px), Number(btn.dataset.py)));
    });

    $('compFrameSlider').addEventListener('input', (e) => {
      const f = Number(e.target.value);
      $('compFrameText').textContent = `${f} / ${$('compFrameSlider').max}`;
      state.compFrame = f;
      schedulePreview(false, 180);
    });
    $('compFrameSlider').addEventListener('change', (e) => {
      const f = Number(e.target.value);
      $('compFrameText').textContent = `${f} / ${$('compFrameSlider').max}`;
      state.compFrame = f;
      saveLocalState();
      schedulePreview(true);
    });

    $('btnRefreshPreview').addEventListener('click', () => schedulePreview(true));
    $('btnDragBgMode')?.addEventListener('click', () => state._setDragBgMode && state._setDragBgMode(!state.dragBgMode));
    $('btnDragBgInTab')?.addEventListener('click', () => state._setDragBgMode && state._setDragBgMode(!state.dragBgMode));
    $('btnResetBg')?.addEventListener('click', () => {
      const defaults = {
        slBgScale: '1.0',
        slBgOffsetX: '0',
        slBgOffsetY: '0',
        slBgMatchSrc: '0',
        slBgBrightness: '0',
        slBgContrast: '1.0',
        slBgSaturation: '1.0',
        slBgTemp: '0',
        slBgTint: '0',
      };
      Object.entries(defaults).forEach(([id, val]) => {
        const el = $(id);
        if (!el) return;
        el.value = val;
        const sp = document.querySelector(`[data-val-for="${id}"]`);
        if (sp) sp.textContent = state._formatParamLabel ? state._formatParamLabel(el) : val;
      });
      saveLocalState();
      schedulePreview(true);
      showToast('Đã đặt lại kích thước, vị trí và màu sắc nền về mặc định.', 'ok', 2200);
    });

    const HEAVY_EDGE_IDS = new Set(['slEdgePreserve', 'slDecont', 'slTrimap', 'slGuided', 'slErode', 'slEdgeBlur']);
    document.querySelectorAll('.live-param').forEach((el) => {
      const valSpan = document.querySelector(`[data-val-for="${el.id}"]`);
      const syncVal = () => {
        if (valSpan) valSpan.textContent = state._formatParamLabel ? state._formatParamLabel(el) : el.value;
      };
      syncVal();
      el.addEventListener('input', () => {
        syncVal();
        saveLocalState();
        schedulePreview(false, HEAVY_EDGE_IDS.has(el.id) ? 120 : 60);
      });
      el.addEventListener('change', () => {
        syncVal();
        saveLocalState();
        schedulePreview(true);
      });
    });

    ['engineSelect', 'chkPyMatting', 'chkSmartRed', 'selMatRes', 'selTracking', 'selAudio', 'chkAutoQaHeal', 'targetBgText', 'subjectDescText'].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener('change', saveLocalState);
    });

    $('btnRenderFinal').addEventListener('click', startFinalRender);
    $('downloadVideoLink').addEventListener('click', () => {
      showToast('Đang tải video về máy — phiên vẫn được lưu giữ cho tới khi bạn bấm "Xóa phiên".', 'ok', 4800);
    });

    window.addEventListener('keydown', (e) => {
      const tag = document.activeElement?.tagName;
      const inInput = tag === 'TEXTAREA' || tag === 'INPUT';
      if (e.code === 'Space' && !inInput) {
        state.spaceDown = true;
      } else if (!inInput && state.currentStep === 'cut') {
        if (e.key === '[') {
          state.brushSize = Math.max(4, state.brushSize - 4);
          $('brushSizeInput').value = state.brushSize;
          $('brushSizeVal').textContent = `${state.brushSize}px`;
          drawCutCanvas();
        } else if (e.key === ']') {
          state.brushSize = Math.min(72, state.brushSize + 4);
          $('brushSizeInput').value = state.brushSize;
          $('brushSizeVal').textContent = `${state.brushSize}px`;
          drawCutCanvas();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
          e.preventDefault();
          $('btnUndoMask').click();
        }
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space') state.spaceDown = false;
    });
    window.addEventListener('resize', () => {
      drawCutCanvas();
      drawCompCanvas();
    });

    // Session persists across F5 / tab reload — only deleted when user clicks "Xóa phiên".
    apiJson('/health').then((h) => {
      const gpuEl = $('gpuBadge');
      if (gpuEl) gpuEl.textContent = h.cuda_available ? 'RTX CUDA Ready' : 'CPU Mode';
    }).catch(() => {});

    bindTrackControls();
    restoreSavedSession();

    // Tab closed or navigated away: let the server free AI models & VRAM after a short grace
    // period (a reload or another open tab cancels it by simply sending requests again).
    window.addEventListener('pagehide', () => {
      try { navigator.sendBeacon(`${API_BASE}/release-memory`); } catch (_) {}
    });
  }

  bindAll();
})();
