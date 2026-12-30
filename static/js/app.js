/**
 * SignBridge - Phase 1 Frontend Controller
 *
 * Handles tab navigation, server health checks, camera preview, browser TTS,
 * settings modal, Chat UI preview interactions (explicitly labeled as preview
 * until Phase 3 Socket.IO + SQLite), and Video Call code/preview controls.
 *
 * No dummy gesture predictions or fake ML outputs are generated here.
 */

(function () {
    'use strict';

    const DEFAULT_SETTINGS = {
        displayName: 'Your Profile',
        mirrorVideo: true,
        confidenceThreshold: 70,
        speechRate: 1.0,
    };

    const STORAGE_KEY = 'signbridge_settings_v1';

    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4],
        [0, 5], [5, 6], [6, 7], [7, 8],
        [5, 9], [9, 10], [10, 11], [11, 12],
        [9, 13], [13, 14], [14, 15], [15, 16],
        [13, 17], [17, 18], [18, 19], [19, 20],
        [0, 17],
    ];

    const state = {
        activeTab: 'recognize',
        modelAvailable: document.body.dataset.modelAvailable === 'true',
        modelLoaded: document.body.dataset.modelLoaded === 'true',
        modelName: null,
        settings: loadSettings(),
        recognizeStream: null,
        callStream: null,
        chatSignStream: null,
        isRecognizing: false,
        isChatSigning: false,
        frameLoopTimer: null,
        frameInFlight: false,
        chatFrameTimer: null,
        chatFrameInFlight: false,
        chatLastToken: null,
        chatLastTokenAt: 0,
        captureCanvas: document.createElement('canvas'),
        isMicMuted: false,
        isCallCamOn: false,
        currentUser: null,
        authMode: 'login',
        socket: null,
        contacts: [],
        activePeerId: null,
        activeMessages: [],
        typingUsers: new Set(),
        typingTimer: null,
        searchTimer: null,
        pendingAttachment: null,
    };

    /* ------------------------------------------------------------------------
       Utilities
       ------------------------------------------------------------------------ */

    function loadSettings() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (!raw) return { ...DEFAULT_SETTINGS };
            return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
        } catch {
            return { ...DEFAULT_SETTINGS };
        }
    }

    function saveSettings() {
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(state.settings));
        } catch {
            // Ignore storage errors in restricted contexts.
        }
    }

    function showToast(message, variant = 'default') {
        const container = document.getElementById('toast-container');
        if (!container) return;

        const toast = document.createElement('div');
        toast.className = `toast${variant !== 'default' ? ` is-${variant}` : ''}`;
        toast.textContent = message;
        container.appendChild(toast);

        window.setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(8px)';
            toast.style.transition = 'all 0.2s ease';
            window.setTimeout(() => toast.remove(), 220);
        }, 3200);
    }

    function getInitials(name) {
        const parts = (name || 'U').trim().split(/\s+/);
        if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
        return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }

    function formatMessageTime(isoOrText) {
        if (!isoOrText) return '';
        const date = new Date(isoOrText);
        if (Number.isNaN(date.getTime())) return String(isoOrText);
        const now = new Date();
        const sameDay = date.toDateString() === now.toDateString();
        if (sameDay) {
            return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        }
        return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
    }

    function escapeHtml(value) {
        const div = document.createElement('div');
        div.textContent = value;
        return div.innerHTML;
    }

    /* ------------------------------------------------------------------------
       Navigation Tabs
       ------------------------------------------------------------------------ */

    function initTabs() {
        const tabs = document.querySelectorAll('.nav-tab[data-tab]');
        tabs.forEach((btn) => {
            btn.addEventListener('click', () => switchTab(btn.dataset.tab));
        });

        const hashTab = window.location.hash.replace('#', '');
        if (['recognize', 'chat', 'video-call'].includes(hashTab)) {
            switchTab(hashTab, false);
        }

        const quickCallBtn = document.getElementById('chat-quick-call-btn');
        if (quickCallBtn) {
            quickCallBtn.addEventListener('click', () => switchTab('video-call'));
        }
    }

    function switchTab(tabName, updateHash = true) {
        state.activeTab = tabName;

        document.querySelectorAll('.nav-tab[data-tab]').forEach((btn) => {
            const active = btn.dataset.tab === tabName;
            btn.classList.toggle('is-active', active);
            btn.setAttribute('aria-selected', String(active));
        });

        document.querySelectorAll('.tab-panel').forEach((panel) => {
            panel.classList.toggle('is-active', panel.id === `panel-${tabName}`);
        });

        if (tabName !== 'chat' && state.isChatSigning) {
            stopChatSignCamera();
        }
        if (updateHash) {
            history.replaceState(null, '', `#${tabName}`);
        }
    }

    /* ------------------------------------------------------------------------
       Server Health & Connection Indicator
       ------------------------------------------------------------------------ */

    async function checkServerHealth() {
        const pill = document.getElementById('connection-status-pill');
        const text = document.getElementById('connection-status-text');
        if (!pill || !text) return;

        try {
            const res = await fetch('/api/health', { cache: 'no-store' });
            if (!res.ok) throw new Error('Health endpoint returned non-OK');
            const data = await res.json();

            state.modelAvailable = Boolean(data.model_available);
            state.modelLoaded = Boolean(data.model_loaded);
            state.modelName = data.model_name || null;
            pill.classList.remove('is-offline');
            pill.classList.add('is-online');
            text.textContent = 'Online';

            updateModelStatusUI(data);
        } catch {
            pill.classList.remove('is-online');
            pill.classList.add('is-offline');
            text.textContent = 'Offline';
        }
    }

    /* ------------------------------------------------------------------------
       Settings Modal
       ------------------------------------------------------------------------ */

    function applySettingsToUI() {
        const displayName = state.settings.displayName || 'Your Profile';
        const profileNameEl = document.getElementById('profile-display-name');
        const profileAvatarEl = document.querySelector('#profile-avatar span:first-child');
        if (profileNameEl) profileNameEl.textContent = displayName;
        if (profileAvatarEl) profileAvatarEl.textContent = getInitials(displayName);

        document.querySelectorAll('#recognize-video, #call-local-video, #chat-sign-video').forEach((video) => {
            video.classList.toggle('is-mirrored', Boolean(state.settings.mirrorVideo));
        });

        const nameInput = document.getElementById('setting-display-name');
        const mirrorInput = document.getElementById('setting-mirror-video');
        const confInput = document.getElementById('setting-confidence');
        const confVal = document.getElementById('setting-confidence-val');
        const rateInput = document.getElementById('setting-speech-rate');
        const rateVal = document.getElementById('setting-speech-rate-val');

        if (nameInput) nameInput.value = displayName;
        if (mirrorInput) mirrorInput.checked = Boolean(state.settings.mirrorVideo);
        if (confInput) confInput.value = String(state.settings.confidenceThreshold);
        if (confVal) confVal.textContent = `${state.settings.confidenceThreshold}%`;
        if (rateInput) rateInput.value = String(state.settings.speechRate);
        if (rateVal) rateVal.textContent = `${Number(state.settings.speechRate).toFixed(1)}x`;
    }

    function initSettingsModal() {
        const modal = document.getElementById('settings-modal');
        const openBtn = document.getElementById('open-settings-btn');
        const closeBtn = document.getElementById('close-settings-btn');
        const saveBtn = document.getElementById('save-settings-btn');
        const resetBtn = document.getElementById('reset-settings-btn');
        const confInput = document.getElementById('setting-confidence');
        const rateInput = document.getElementById('setting-speech-rate');

        if (!modal || !openBtn) return;

        const openModal = () => {
            applySettingsToUI();
            modal.classList.add('is-open');
        };
        const closeModal = () => modal.classList.remove('is-open');

        openBtn.addEventListener('click', openModal);
        closeBtn?.addEventListener('click', closeModal);
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal();
        });
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && modal.classList.contains('is-open')) {
                closeModal();
            }
        });

        confInput?.addEventListener('input', () => {
            document.getElementById('setting-confidence-val').textContent = `${confInput.value}%`;
        });
        rateInput?.addEventListener('input', () => {
            document.getElementById('setting-speech-rate-val').textContent = `${Number(rateInput.value).toFixed(1)}x`;
        });

        saveBtn?.addEventListener('click', () => {
            const nameVal = document.getElementById('setting-display-name').value.trim();
            state.settings.displayName = nameVal || 'Your Profile';
            state.settings.mirrorVideo = document.getElementById('setting-mirror-video').checked;
            state.settings.confidenceThreshold = Number(confInput.value);
            state.settings.speechRate = Number(rateInput.value);
            saveSettings();
            applySettingsToUI();
            closeModal();
            showToast('Preferences saved.', 'success');
        });

        resetBtn?.addEventListener('click', () => {
            state.settings = { ...DEFAULT_SETTINGS };
            saveSettings();
            applySettingsToUI();
            showToast('Settings reset to defaults.');
        });
    }

    /* ------------------------------------------------------------------------
       TAB 1: Recognize Controls (Real Camera Preview + Real Browser TTS)
       ------------------------------------------------------------------------ */

    function updateSentenceWordCount() {
        const textarea = document.getElementById('sentence-output');
        const counter = document.getElementById('sentence-word-count');
        if (!textarea || !counter) return;

        const trimmed = textarea.value.trim();
        const count = trimmed ? trimmed.split(/\s+/).length : 0;
        counter.textContent = `${count} ${count === 1 ? 'word' : 'words'}`;
    }

    function updateModelStatusUI(data) {
        const modelChip = document.getElementById('model-status-chip');
        const noticeText = document.getElementById('model-notice-text');
        const loaded = Boolean(data.model_loaded);
        const available = Boolean(data.model_available);

        state.modelLoaded = loaded;
        state.modelAvailable = available;
        state.modelName = data.model_name || null;

        if (modelChip) {
            modelChip.classList.toggle('is-success', loaded);
            modelChip.classList.toggle('is-warning', !loaded);
            if (loaded) {
                modelChip.textContent = `Model Loaded: ${data.model_name}`;
            } else if (available) {
                modelChip.textContent = 'Model Found (Load Error)';
            } else {
                modelChip.textContent = 'No ML Model in models/';
            }
        }

        if (noticeText) {
            if (loaded) {
                noticeText.innerHTML = `<strong>ML model active:</strong> <code>${escapeHtml(data.model_name)}</code>. Real MediaPipe + model inference is enabled.`;
            } else if (available && data.load_error) {
                noticeText.innerHTML = `<strong>Model load issue:</strong> ${escapeHtml(data.load_error)}`;
            } else {
                noticeText.innerHTML = '<strong>Live tracking ready:</strong> Real MediaPipe single- and dual-hand landmarks work now. Drop a trained <code>.pkl</code> / <code>.joblib</code> model in <code>d:\\SignBridge\\models\\</code> and click Reload Model to enable gesture classification (zero dummy outputs).';
            }
        }
    }

    function clearCanvasElement(canvasId) {
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    function clearLandmarkCanvas() {
        clearCanvasElement('landmark-canvas');
    }

    function drawHandLandmarksOn(videoId, canvasId, hands) {
        const video = document.getElementById(videoId);
        const canvas = document.getElementById(canvasId);
        if (!video || !canvas) return;

        const rect = canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const targetW = Math.max(1, Math.round(rect.width * dpr));
        const targetH = Math.max(1, Math.round(rect.height * dpr));
        if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
        }

        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, targetW, targetH);
        if (!hands || !hands.length) return;

        const mirror = Boolean(state.settings.mirrorVideo);
        const videoW = video.videoWidth || targetW;
        const videoH = video.videoHeight || targetH;
        const scale = Math.max(targetW / videoW, targetH / videoH);
        const drawW = videoW * scale;
        const drawH = videoH * scale;
        const offsetX = (targetW - drawW) / 2;
        const offsetY = (targetH - drawH) / 2;

        const mapPoint = (lm) => {
            const normX = mirror ? 1 - lm[0] : lm[0];
            return [offsetX + normX * drawW, offsetY + lm[1] * drawH];
        };

        hands.forEach((hand) => {
            const pts = (hand.landmarks || []).map(mapPoint);
            if (pts.length !== 21) return;

            ctx.lineWidth = 2.4 * dpr;
            ctx.strokeStyle = 'rgba(104, 84, 217, 0.92)';
            ctx.lineCap = 'round';
            HAND_CONNECTIONS.forEach(([a, b]) => {
                ctx.beginPath();
                ctx.moveTo(pts[a][0], pts[a][1]);
                ctx.lineTo(pts[b][0], pts[b][1]);
                ctx.stroke();
            });

            pts.forEach(([x, y], idx) => {
                ctx.beginPath();
                ctx.arc(x, y, (idx === 0 ? 5.2 : 4.0) * dpr, 0, Math.PI * 2);
                ctx.fillStyle = '#8B7CF6';
                ctx.fill();
                ctx.lineWidth = 1.5 * dpr;
                ctx.strokeStyle = '#FFFFFF';
                ctx.stroke();
            });
        });
    }

    function drawHandLandmarks(hands) {
        drawHandLandmarksOn('recognize-video', 'landmark-canvas', hands);
    }

    function applyRecognitionResult(data) {
        drawHandLandmarks(data.hands || []);

        const singleChip = document.getElementById('single-hand-chip');
        const dualChip = document.getElementById('dual-hand-chip');
        const landmarkBadge = document.getElementById('landmark-overlay-badge');
        const recPill = document.getElementById('recognition-status-pill');
        const recText = document.getElementById('recognition-status-text');
        const gestureEl = document.getElementById('detected-gesture');
        const wordEl = document.getElementById('recognized-word');
        const confVal = document.getElementById('confidence-value');
        const confFill = document.getElementById('confidence-bar-fill');
        const confTrack = document.getElementById('confidence-bar-track');
        const stabilityEl = document.getElementById('stability-readout');
        const latencyEl = document.getElementById('latency-readout');
        const textarea = document.getElementById('sentence-output');

        const handCount = Number(data.hand_count || 0);
        const handMode = data.hand_mode || 'none';
        const firstLabel = handCount === 1 && data.hands[0]?.handedness ? ` (${data.hands[0].handedness})` : '';

        if (singleChip) {
            const active = handMode === 'single';
            singleChip.classList.toggle('is-active', active);
            singleChip.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-4 0v5"/><path d="M14 10V4a2 2 0 0 0-4 0v6"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>Single Hand: ${active ? `Active${escapeHtml(firstLabel)}` : 'Idle'}`;
        }
        if (dualChip) {
            const active = handMode === 'dual';
            dualChip.classList.toggle('is-active', active);
            dualChip.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>Dual Hand: ${active ? `Active (${handCount})` : 'Idle'}`;
        }

        if (landmarkBadge) {
            if (handCount === 0) {
                landmarkBadge.innerHTML = '<span>Hand Landmarks: Show Hand</span>';
            } else {
                landmarkBadge.innerHTML = `<span>Tracking ${handCount} ${handCount === 1 ? 'Hand' : 'Hands'} (21 pts)</span>`;
            }
        }

        const statusMap = {
            tracking_only_no_model: { cls: 'is-warning', text: 'Tracking (No Model)' },
            no_model: { cls: 'is-warning', text: 'Model Required' },
            no_hand: { cls: 'is-neutral', text: 'No Hand' },
            unknown_rejected: { cls: 'is-warning', text: 'Low Confidence' },
            stabilizing: { cls: 'is-neutral', text: 'Stabilizing...' },
            recognized: { cls: 'is-online', text: 'Recognized' },
        };
        const mapped = statusMap[data.status] || { cls: 'is-neutral', text: 'Active' };
        if (recPill && recText) {
            recPill.className = `status-pill ${mapped.cls}`;
            recText.textContent = mapped.text;
        }

        if (gestureEl) {
            if (data.gesture) {
                gestureEl.textContent = data.gesture;
                gestureEl.classList.remove('is-placeholder');
            } else {
                gestureEl.textContent = '\u2014';
                gestureEl.classList.add('is-placeholder');
            }
        }
        if (wordEl) {
            if (data.word) {
                wordEl.textContent = data.word;
                wordEl.classList.remove('is-placeholder');
            } else if (!data.model_loaded) {
                wordEl.textContent = '\u2014';
                wordEl.classList.add('is-placeholder');
            }
        }

        const pct = Math.round(Number(data.confidence || 0) * 100);
        if (confVal) confVal.textContent = `${pct}%`;
        if (confFill) confFill.style.width = `${pct}%`;
        if (confTrack) confTrack.setAttribute('aria-valuenow', String(pct));

        if (stabilityEl) {
            if (!data.model_loaded) {
                stabilityEl.textContent = 'Stability: Awaiting Model';
            } else {
                stabilityEl.textContent = `Stability: ${Math.round(Number(data.stability_progress || 0) * 100)}%`;
            }
        }
        if (latencyEl) {
            latencyEl.textContent = `Latency: ${data.latency_ms ?? '\u2014'} ms`;
        }

        if (data.accepted && textarea && typeof data.sentence === 'string') {
            textarea.value = data.sentence;
            updateSentenceWordCount();
        }
    }

    async function sendRecognitionFrame() {
        if (!state.isRecognizing || state.frameInFlight) return;
        const video = document.getElementById('recognize-video');
        if (!video || !video.videoWidth || !video.videoHeight) {
            scheduleNextFrame(150);
            return;
        }

        const maxW = 480;
        const ratio = Math.min(1, maxW / video.videoWidth);
        const capW = Math.round(video.videoWidth * ratio);
        const capH = Math.round(video.videoHeight * ratio);
        state.captureCanvas.width = capW;
        state.captureCanvas.height = capH;

        const ctx = state.captureCanvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, capW, capH);
        const dataUrl = state.captureCanvas.toDataURL('image/jpeg', 0.72);

        state.frameInFlight = true;
        try {
            const res = await fetch('/api/recognize/frame', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: dataUrl,
                    threshold: Number(state.settings.confidenceThreshold || 70) / 100,
                }),
            });
            if (res.ok && state.isRecognizing) {
                const result = await res.json();
                if (result.ok) applyRecognitionResult(result);
            }
        } catch {
            // Keep UI responsive on transient frame failures.
        } finally {
            state.frameInFlight = false;
            scheduleNextFrame(110);
        }
    }

    function scheduleNextFrame(delayMs) {
        if (!state.isRecognizing) return;
        window.clearTimeout(state.frameLoopTimer);
        state.frameLoopTimer = window.setTimeout(sendRecognitionFrame, delayMs);
    }

    async function syncSentenceAction(action, text = '') {
        try {
            await fetch('/api/recognize/sentence', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ action, text }),
            });
        } catch {
            // Local textarea state remains intact even if server is briefly unreachable.
        }
    }

    async function reloadModelFromServer() {
        const btn = document.getElementById('reload-model-btn');
        if (btn) btn.disabled = true;
        try {
            const res = await fetch('/api/model/reload', { method: 'POST' });
            const data = await res.json();
            updateModelStatusUI(data);
            if (data.model_loaded) {
                showToast(`Loaded model: ${data.model_name}`, 'success');
            } else if (data.load_error) {
                showToast(data.load_error, 'warning');
            } else {
                showToast('No trained model found in models/. Live hand tracking remains active.', 'warning');
            }
        } catch {
            showToast('Could not contact /api/model/reload.', 'warning');
        } finally {
            if (btn) btn.disabled = false;
        }
    }

    async function startRecognizeCamera() {
        const video = document.getElementById('recognize-video');
        const placeholder = document.getElementById('recognize-placeholder');
        const badge = document.getElementById('camera-overlay-badge');
        const badgeText = document.getElementById('camera-overlay-text');
        const landmarkBadge = document.getElementById('landmark-overlay-badge');
        const recPill = document.getElementById('recognition-status-pill');
        const recText = document.getElementById('recognition-status-text');
        const startBtn = document.getElementById('start-recognition-btn');
        const stopBtn = document.getElementById('stop-recognition-btn');

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showToast('Webcam API is unavailable in this browser context.', 'warning');
            return;
        }
        if (state.isChatSigning) stopChatSignCamera();

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            state.recognizeStream = stream;
            state.isRecognizing = true;

            video.srcObject = stream;
            video.classList.add('is-visible');
            video.classList.toggle('is-mirrored', Boolean(state.settings.mirrorVideo));
            if (placeholder) placeholder.style.display = 'none';

            badge.classList.add('is-live');
            badgeText.textContent = 'Camera Active';
            landmarkBadge.innerHTML = '<span>Hand Landmarks: Starting...</span>';

            recPill.className = `status-pill ${state.modelLoaded ? 'is-online' : 'is-warning'}`;
            recText.textContent = state.modelLoaded ? 'Active' : 'Tracking (No Model)';

            startBtn.disabled = true;
            stopBtn.disabled = false;

            if (!state.modelLoaded) {
                showToast('MediaPipe hand tracking active. Add a trained model to models/ for gesture classification.', 'warning');
            } else {
                showToast(`Recognition active with ${state.modelName}.`, 'success');
            }

            scheduleNextFrame(160);
        } catch (err) {
            badge.classList.remove('is-live');
            badgeText.textContent = 'Camera Unavailable';
            showToast(`Could not access webcam: ${err.message || 'Permission denied'}`, 'warning');
        }
    }

    function stopRecognizeCamera() {
        const video = document.getElementById('recognize-video');
        const placeholder = document.getElementById('recognize-placeholder');
        const badge = document.getElementById('camera-overlay-badge');
        const badgeText = document.getElementById('camera-overlay-text');
        const landmarkBadge = document.getElementById('landmark-overlay-badge');
        const recPill = document.getElementById('recognition-status-pill');
        const recText = document.getElementById('recognition-status-text');
        const startBtn = document.getElementById('start-recognition-btn');
        const stopBtn = document.getElementById('stop-recognition-btn');
        const singleChip = document.getElementById('single-hand-chip');
        const dualChip = document.getElementById('dual-hand-chip');
        const stabilityEl = document.getElementById('stability-readout');
        const latencyEl = document.getElementById('latency-readout');

        window.clearTimeout(state.frameLoopTimer);
        state.frameLoopTimer = null;
        state.isRecognizing = false;

        if (state.recognizeStream) {
            state.recognizeStream.getTracks().forEach((track) => track.stop());
            state.recognizeStream = null;
        }

        clearLandmarkCanvas();

        if (video) {
            video.srcObject = null;
            video.classList.remove('is-visible');
        }
        if (placeholder) placeholder.style.display = 'flex';

        badge.classList.remove('is-live');
        badgeText.textContent = 'Camera Off';
        landmarkBadge.innerHTML = '<span>Hand Landmarks: Standby</span>';
        recPill.className = 'status-pill is-neutral';
        recText.textContent = 'Idle';
        if (singleChip) {
            singleChip.classList.remove('is-active');
            singleChip.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-4 0v5"/><path d="M14 10V4a2 2 0 0 0-4 0v6"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>Single Hand: Idle';
        }
        if (dualChip) {
            dualChip.classList.remove('is-active');
            dualChip.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>Dual Hand: Idle';
        }
        if (stabilityEl) stabilityEl.textContent = 'Stability: Standby';
        if (latencyEl) latencyEl.textContent = 'Latency: \u2014';

        fetch('/api/recognize/reset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ clear_sentence: false }),
        }).catch(() => {});

        startBtn.disabled = false;
        stopBtn.disabled = true;
    }

    async function speakSentence() {
        const textarea = document.getElementById('sentence-output');
        const text = textarea ? textarea.value.trim() : '';
        const rate = Number(state.settings.speechRate) || 1.0;

        if (!text) {
            showToast('Enter or recognize a sentence before using Speak.', 'warning');
            return;
        }

        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = rate;
            window.speechSynthesis.speak(utterance);
            showToast('Speaking sentence...', 'success');
            return;
        }

        try {
            const res = await fetch('/api/tts/speak', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text, rate }),
            });
            if (res.ok) {
                showToast('Speaking via pyttsx3...', 'success');
            } else {
                showToast('Text-to-speech is unavailable.', 'warning');
            }
        } catch {
            showToast('Text-to-speech request failed.', 'warning');
        }
    }

    function initRecognizeTab() {
        const startBtn = document.getElementById('start-recognition-btn');
        const stopBtn = document.getElementById('stop-recognition-btn');
        const reloadBtn = document.getElementById('reload-model-btn');
        const backspaceBtn = document.getElementById('backspace-btn');
        const clearBtn = document.getElementById('clear-all-btn');
        const speakBtn = document.getElementById('speak-btn');
        const textarea = document.getElementById('sentence-output');

        startBtn?.addEventListener('click', startRecognizeCamera);
        stopBtn?.addEventListener('click', stopRecognizeCamera);
        reloadBtn?.addEventListener('click', reloadModelFromServer);

        backspaceBtn?.addEventListener('click', () => {
            if (!textarea) return;
            const trimmed = textarea.value.trimEnd();
            if (!trimmed) return;
            const lastSpace = trimmed.lastIndexOf(' ');
            textarea.value = lastSpace === -1 ? '' : trimmed.slice(0, lastSpace);
            updateSentenceWordCount();
            syncSentenceAction('set', textarea.value);
            textarea.focus();
        });

        clearBtn?.addEventListener('click', () => {
            if (textarea) textarea.value = '';
            updateSentenceWordCount();
            syncSentenceAction('clear');
            const gestureEl = document.getElementById('detected-gesture');
            const wordEl = document.getElementById('recognized-word');
            const confVal = document.getElementById('confidence-value');
            const confFill = document.getElementById('confidence-bar-fill');
            const confTrack = document.getElementById('confidence-bar-track');

            if (gestureEl) {
                gestureEl.textContent = '\u2014';
                gestureEl.classList.add('is-placeholder');
            }
            if (wordEl) {
                wordEl.textContent = '\u2014';
                wordEl.classList.add('is-placeholder');
            }
            if (confVal) confVal.textContent = '0%';
            if (confFill) confFill.style.width = '0%';
            if (confTrack) confTrack.setAttribute('aria-valuenow', '0');
        });

        speakBtn?.addEventListener('click', speakSentence);
        textarea?.addEventListener('input', () => {
            updateSentenceWordCount();
            syncSentenceAction('set', textarea.value);
        });
        updateSentenceWordCount();
    }

    /* ------------------------------------------------------------------------
       TAB 2: Real-Time Socket.IO + SQLite Chat
       ------------------------------------------------------------------------ */

    function setSocketBadge(label, active = false) {
        const badge = document.getElementById('socket-status-badge');
        if (!badge) return;
        badge.textContent = label;
        badge.style.background = active ? 'var(--success-bg)' : 'var(--light-lavender)';
        badge.style.color = active ? 'var(--success-text)' : 'var(--primary-purple)';
    }

    function updateAuthUI() {
        const gate = document.getElementById('chat-auth-gate');
        const workspace = document.getElementById('chat-workspace');
        const loggedIn = Boolean(state.currentUser);

        if (gate) gate.style.display = loggedIn ? 'none' : 'flex';
        if (workspace) workspace.style.display = loggedIn ? 'grid' : 'none';

        if (loggedIn) {
            const nameEl = document.getElementById('profile-display-name');
            const userEl = document.getElementById('profile-username-text');
            const avatarEl = document.querySelector('#profile-avatar span:first-child');
            if (nameEl) nameEl.textContent = state.currentUser.display_name;
            if (userEl) userEl.textContent = `@${state.currentUser.username}`;
            if (avatarEl) avatarEl.textContent = getInitials(state.currentUser.display_name);
        }
    }

    function disconnectSocket() {
        if (state.socket) {
            state.socket.disconnect();
            state.socket = null;
        }
        setSocketBadge('Offline', false);
    }

    function connectSocket() {
        if (typeof window.io !== 'function') {
            setSocketBadge('REST Mode', false);
            return;
        }
        disconnectSocket();

        const socket = window.io({ withCredentials: true });
        state.socket = socket;

        socket.on('connect', () => setSocketBadge('Live', true));
        socket.on('disconnect', () => setSocketBadge('Reconnecting...', false));
        socket.on('connect_error', () => setSocketBadge('Offline', false));

        socket.on('chat:connected', (data) => {
            const onlineIds = new Set(data?.online_user_ids || []);
            state.contacts.forEach((c) => {
                c.online = onlineIds.has(c.id);
            });
            renderConversationList();
            updateActivePeerHeader();
        });

        socket.on('chat:directory_changed', () => {
            if (state.currentUser) loadContacts();
        });

        socket.on('chat:presence', (data) => {
            const uid = Number(data?.user_id);
            const online = Boolean(data?.online);
            const peer = state.contacts.find((c) => c.id === uid);
            if (peer) {
                peer.online = online;
                renderConversationList();
                if (state.activePeerId === uid) updateActivePeerHeader();
            } else if (state.currentUser && uid !== state.currentUser.id) {
                loadContacts();
            }
        });

        socket.on('chat:message', (msg) => {
            if (!state.currentUser || !msg) return;
            const myId = state.currentUser.id;
            const peerId = msg.sender_id === myId ? msg.recipient_id : msg.sender_id;

            let contact = state.contacts.find((c) => c.id === peerId);
            if (!contact) {
                loadContacts();
            } else {
                contact.last_message = msg;
                if (state.activePeerId !== peerId && msg.recipient_id === myId) {
                    contact.unread_count = (contact.unread_count || 0) + 1;
                }
            }

            if (state.activePeerId === peerId) {
                if (!state.activeMessages.some((m) => m.id === msg.id)) {
                    state.activeMessages.push(msg);
                    renderActiveMessages();
                }
                if (msg.recipient_id === myId) {
                    socket.emit('chat:read', { peer_id: peerId });
                }
            } else if (msg.recipient_id === myId) {
                const senderName = contact ? contact.display_name : 'New message';
                showToast(`${senderName}: ${msg.body || msg.attachment_name || 'Sent an attachment'}`);
            }

            sortContacts();
            renderConversationList();
        });

        socket.on('chat:delivered_receipt', (data) => {
            const ids = new Set(data?.message_ids || []);
            state.activeMessages.forEach((m) => {
                if (ids.has(m.id) && m.status === 'sent') m.status = 'delivered';
            });
            renderActiveMessages();
        });

        socket.on('chat:read_receipt', (data) => {
            const ids = new Set(data?.message_ids || []);
            state.activeMessages.forEach((m) => {
                if (ids.has(m.id)) m.status = 'read';
            });
            renderActiveMessages();
        });

        socket.on('chat:typing', (data) => {
            const fromId = Number(data?.from_user_id);
            if (data?.is_typing) state.typingUsers.add(fromId);
            else state.typingUsers.delete(fromId);
            updateTypingIndicator();
        });

        socket.on('chat:error', (data) => {
            if (data?.error) showToast(data.error, 'warning');
        });
    }

    function sortContacts() {
        state.contacts.sort((a, b) => {
            const aHas = a.last_message ? 0 : 1;
            const bHas = b.last_message ? 0 : 1;
            if (aHas !== bHas) return aHas - bHas;
            if (a.last_message && b.last_message) return b.last_message.id - a.last_message.id;
            const aOn = a.online ? 0 : 1;
            const bOn = b.online ? 0 : 1;
            if (aOn !== bOn) return aOn - bOn;
            return a.display_name.localeCompare(b.display_name);
        });
    }

    async function loadContacts(query = null) {
        if (!state.currentUser) return;
        const searchInput = document.getElementById('chat-search-input');
        const q = query !== null ? query : (searchInput ? searchInput.value : '');
        try {
            const res = await fetch(`/api/chat/users?q=${encodeURIComponent(q)}`);
            if (!res.ok) return;
            const data = await res.json();
            state.contacts = data.users || [];
            renderConversationList();
            updateActivePeerHeader();
        } catch {
            // Keep existing list on transient error.
        }
    }

    function renderConversationList() {
        const listEl = document.getElementById('conversation-list');
        const countEl = document.getElementById('conversation-count');
        if (!listEl) return;

        if (countEl) countEl.textContent = String(state.contacts.length);

        if (state.contacts.length === 0) {
            listEl.innerHTML = '<div class="chat-empty-state">No other users found yet. Open an incognito window to create a second account and start chatting!</div>';
            return;
        }

        listEl.innerHTML = state.contacts
            .map((contact) => {
                const last = contact.last_message;
                let preview = `@${contact.username}`;
                if (last) {
                    preview = last.body || (last.attachment_name ? `📎 ${last.attachment_name}` : 'New message');
                }
                const lastTime = last ? formatMessageTime(last.created_at) : '';
                const activeClass = contact.id === state.activePeerId ? ' is-active' : '';
                const unreadHtml = contact.unread_count > 0 ? `<span class="unread-badge">${contact.unread_count}</span>` : '';
                const offlineClass = contact.online ? '' : ' is-offline';

                return `
                    <button type="button" class="conversation-item${activeClass}" role="option" aria-selected="${contact.id === state.activePeerId}" data-peer-id="${contact.id}">
                        <div class="avatar ${escapeHtml(contact.avatar_color || 'is-teal')}">
                            <span>${escapeHtml(getInitials(contact.display_name))}</span>
                            <span class="presence-dot${offlineClass}"></span>
                        </div>
                        <div class="conversation-body">
                            <div class="conversation-top">
                                <span class="conversation-name">${escapeHtml(contact.display_name)}</span>
                                <span class="conversation-time">${escapeHtml(lastTime)}</span>
                            </div>
                            <div class="conversation-bottom">
                                <span class="conversation-preview">${escapeHtml(preview)}</span>
                                ${unreadHtml}
                            </div>
                        </div>
                    </button>
                `;
            })
            .join('');

        listEl.querySelectorAll('.conversation-item').forEach((item) => {
            item.addEventListener('click', () => {
                const peerId = Number(item.dataset.peerId);
                openConversation(peerId);
            });
        });
    }

    function updateActivePeerHeader() {
        const header = document.getElementById('chat-active-header');
        const emptyPane = document.getElementById('chat-no-selection');
        const messagesEl = document.getElementById('chat-messages');
        const composer = document.getElementById('chat-composer');

        const peer = state.contacts.find((c) => c.id === state.activePeerId);
        if (!peer) {
            if (header) header.style.display = 'none';
            if (messagesEl) messagesEl.style.display = 'none';
            if (composer) composer.style.display = 'none';
            if (emptyPane) emptyPane.style.display = 'flex';
            return;
        }

        if (header) header.style.display = 'flex';
        if (messagesEl) messagesEl.style.display = 'flex';
        if (composer) composer.style.display = 'flex';
        if (emptyPane) emptyPane.style.display = 'none';

        const avatarEl = document.getElementById('active-chat-avatar');
        const nameEl = document.getElementById('active-chat-name');
        const statusEl = document.getElementById('active-chat-status');

        if (avatarEl) {
            avatarEl.className = `avatar ${peer.avatar_color || 'is-teal'}`;
            avatarEl.innerHTML = `<span>${escapeHtml(getInitials(peer.display_name))}</span><span class="presence-dot${peer.online ? '' : ' is-offline'}"></span>`;
        }
        if (nameEl) nameEl.textContent = peer.display_name;
        if (statusEl) statusEl.textContent = peer.online ? 'Online' : `Offline · @${peer.username}`;
    }

    function updateTypingIndicator() {
        const row = document.getElementById('typing-indicator');
        const text = document.getElementById('typing-text');
        if (!row || !text) return;

        const isTyping = state.activePeerId !== null && state.typingUsers.has(state.activePeerId);
        row.classList.toggle('is-visible', isTyping);
        if (isTyping) {
            const peer = state.contacts.find((c) => c.id === state.activePeerId);
            text.textContent = `${peer ? peer.display_name : 'Contact'} is typing...`;
        }
    }

    async function openConversation(peerId) {
        state.activePeerId = peerId;
        const contact = state.contacts.find((c) => c.id === peerId);
        if (contact) contact.unread_count = 0;

        renderConversationList();
        updateActivePeerHeader();
        updateTypingIndicator();

        const messagesEl = document.getElementById('chat-messages');
        if (messagesEl) {
            messagesEl.innerHTML = '<div class="chat-empty-state">Loading conversation...</div>';
        }

        try {
            const res = await fetch(`/api/chat/messages/${peerId}`);
            if (!res.ok) throw new Error('Failed to load messages');
            const data = await res.json();
            state.activeMessages = data.messages || [];
            renderActiveMessages();
        } catch {
            if (messagesEl) {
                messagesEl.innerHTML = '<div class="chat-empty-state">Could not load conversation history.</div>';
            }
        }
    }

    function renderStatusTick(status) {
        if (status === 'read') {
            return '<svg class="is-read" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" title="Read"><polyline points="18 6 9 17 4 12"/><polyline points="22 10 13 21 11 19"/></svg>';
        }
        if (status === 'delivered') {
            return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" title="Delivered"><polyline points="18 6 9 17 4 12"/><polyline points="22 10 13 21 11 19"/></svg>';
        }
        return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" title="Sent"><polyline points="20 6 9 17 4 12"/></svg>';
    }

    function renderActiveMessages() {
        const messagesEl = document.getElementById('chat-messages');
        if (!messagesEl || !state.currentUser) return;

        if (state.activeMessages.length === 0) {
            messagesEl.innerHTML = '<div class="chat-empty-state">No messages yet. Say hello or use <strong>Sign Input</strong> to send a translated sign message!</div>';
            return;
        }

        const myId = state.currentUser.id;
        const rows = state.activeMessages
            .map((msg) => {
                const isSent = msg.sender_id === myId;
                const dirClass = isSent ? 'is-sent' : 'is-received';
                const signBadge = msg.from_sign
                    ? '<span class="sign-tag"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-4 0v5"/><path d="M14 10V4a2 2 0 0 0-4 0v6"/><path d="M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>Translated from Sign Language</span>'
                    : '';

                let attachmentHtml = '';
                if (msg.attachment_url) {
                    const isImage = (msg.attachment_mime || '').startsWith('image/');
                    if (isImage) {
                        attachmentHtml = `<a href="${escapeHtml(msg.attachment_url)}" target="_blank" rel="noopener"><img class="message-image-preview" src="${escapeHtml(msg.attachment_url)}" alt="${escapeHtml(msg.attachment_name || 'Image')}"></a>`;
                    } else {
                        attachmentHtml = `<a class="message-file-link" href="${escapeHtml(msg.attachment_url)}" target="_blank" rel="noopener">📎 ${escapeHtml(msg.attachment_name || 'Download file')}</a>`;
                    }
                }

                const bodyHtml = msg.body ? `<div>${escapeHtml(msg.body)}</div>` : '';
                const ticks = isSent ? renderStatusTick(msg.status) : '';

                return `
                    <div class="message-row ${dirClass}">
                        ${signBadge}
                        <div class="message-bubble">
                            ${bodyHtml}
                            ${attachmentHtml}
                        </div>
                        <div class="message-meta">
                            <span>${escapeHtml(formatMessageTime(msg.created_at))}</span>
                            ${ticks}
                        </div>
                    </div>
                `;
            })
            .join('');

        messagesEl.innerHTML = rows;
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function renderAttachmentChips() {
        const row = document.getElementById('attachment-chip-row');
        if (!row) return;

        if (!state.pendingAttachment) {
            row.classList.remove('is-visible');
            row.innerHTML = '';
            return;
        }

        row.classList.add('is-visible');
        row.innerHTML = `
            <span class="attachment-chip">
                <span>📎 ${escapeHtml(state.pendingAttachment.attachment_name)}</span>
                <button type="button" id="remove-attachment-btn" aria-label="Remove attachment">&times;</button>
            </span>
        `;
        document.getElementById('remove-attachment-btn')?.addEventListener('click', () => {
            state.pendingAttachment = null;
            renderAttachmentChips();
        });
    }

    async function sendChatMessage(text, fromSign = false) {
        if (!state.currentUser || !state.activePeerId) {
            showToast('Select a conversation first.', 'warning');
            return;
        }
        const trimmed = (text || '').trim();
        const att = state.pendingAttachment;
        if (!trimmed && !att) return;

        const payload = {
            recipient_id: state.activePeerId,
            body: trimmed,
            from_sign: Boolean(fromSign),
            attachment_name: att?.attachment_name || null,
            attachment_url: att?.attachment_url || null,
            attachment_mime: att?.attachment_mime || null,
        };

        state.pendingAttachment = null;
        renderAttachmentChips();

        if (state.socket && state.socket.connected) {
            state.socket.emit('chat:send', payload);
            state.socket.emit('chat:typing', { recipient_id: state.activePeerId, is_typing: false });
            return;
        }

        try {
            const res = await fetch('/api/chat/messages', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (!res.ok) {
                showToast(data.error || 'Could not send message.', 'warning');
                return;
            }
            state.activeMessages.push(data.message);
            renderActiveMessages();
            loadContacts();
        } catch {
            showToast('Message could not be sent.', 'warning');
        }
    }

    async function handleAuthSuccess(user) {
        state.currentUser = user;
        state.settings.displayName = user.display_name;
        saveSettings();
        updateAuthUI();
        connectSocket();
        await loadContacts();
        showToast(`Signed in as ${user.display_name}`, 'success');
    }

    /* ------------------------------------------------------------------------
       Phase 4: Embedded Sign-to-Text Camera Studio inside Chat Drawer
       ------------------------------------------------------------------------ */

    function appendSignTokenToDraft(token) {
        const draftInput = document.getElementById('sign-draft-input');
        if (!draftInput || !token) return;

        const clean = String(token).trim();
        if (!clean) return;

        const now = Date.now();
        if (state.chatLastToken === clean && now - state.chatLastTokenAt < 1400) {
            return;
        }
        state.chatLastToken = clean;
        state.chatLastTokenAt = now;

        const current = draftInput.value;
        if (clean.length === 1) {
            // Single letter/digit signs concatenate cleanly into words (e.g. H-E-L-L-O).
            draftInput.value = current + clean;
        } else {
            // Multi-character word signs separate with spaces.
            draftInput.value = current && !current.endsWith(' ') ? `${current} ${clean}` : current + clean;
        }
    }

    function applyChatSignResult(data) {
        drawHandLandmarksOn('chat-sign-video', 'chat-landmark-canvas', data.hands || []);

        const handChip = document.getElementById('chat-sign-hand-chip');
        const gestureEl = document.getElementById('chat-sign-gesture');
        const confEl = document.getElementById('chat-sign-confidence');
        const statusEl = document.getElementById('chat-sign-status');

        const handCount = Number(data.hand_count || 0);
        const handMode = data.hand_mode || 'none';
        if (handChip) {
            if (handCount === 0) handChip.textContent = 'Hands: None';
            else if (handMode === 'dual') handChip.textContent = `Hands: Dual (${handCount})`;
            else handChip.textContent = `Hands: Single (${data.hands[0]?.handedness || '1'})`;
        }

        if (gestureEl) gestureEl.textContent = data.gesture || '\u2014';
        if (confEl) confEl.textContent = `${Math.round(Number(data.confidence || 0) * 100)}%`;

        if (statusEl) {
            const labelMap = {
                tracking_only_no_model: 'Tracking (No Model)',
                no_model: 'Model Required',
                no_hand: 'Show Hand',
                unknown_rejected: 'Low Confidence',
                stabilizing: 'Stabilizing...',
                recognized: 'Added to Draft',
            };
            statusEl.textContent = labelMap[data.status] || 'Active';
        }

        // Append ONLY temporally stabilized, high-confidence words/letters to the review draft.
        // Never auto-send!
        if (data.status === 'recognized' && data.word) {
            appendSignTokenToDraft(data.word);
        }
    }

    async function sendChatSignFrame() {
        if (!state.isChatSigning || state.chatFrameInFlight) return;
        const video = document.getElementById('chat-sign-video');
        if (!video || !video.videoWidth || !video.videoHeight) {
            scheduleNextChatFrame(150);
            return;
        }

        const maxW = 420;
        const ratio = Math.min(1, maxW / video.videoWidth);
        const capW = Math.round(video.videoWidth * ratio);
        const capH = Math.round(video.videoHeight * ratio);
        state.captureCanvas.width = capW;
        state.captureCanvas.height = capH;

        const ctx = state.captureCanvas.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, 0, 0, capW, capH);
        const dataUrl = state.captureCanvas.toDataURL('image/jpeg', 0.72);

        state.chatFrameInFlight = true;
        try {
            const res = await fetch('/api/recognize/frame', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: dataUrl,
                    threshold: Number(state.settings.confidenceThreshold || 70) / 100,
                    append_to_sentence: false,
                }),
            });
            if (res.ok && state.isChatSigning) {
                const result = await res.json();
                if (result.ok) applyChatSignResult(result);
            }
        } catch {
            // Keep studio responsive on transient frame hiccups.
        } finally {
            state.chatFrameInFlight = false;
            scheduleNextChatFrame(130);
        }
    }

    function scheduleNextChatFrame(delayMs) {
        if (!state.isChatSigning) return;
        window.clearTimeout(state.chatFrameTimer);
        state.chatFrameTimer = window.setTimeout(sendChatSignFrame, delayMs);
    }

    async function startChatSignCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showToast('Webcam API is unavailable in this browser context.', 'warning');
            return;
        }
        // Release Recognize tab camera first to prevent Windows device lock conflicts.
        if (state.isRecognizing) stopRecognizeCamera();

        const video = document.getElementById('chat-sign-video');
        const placeholder = document.getElementById('chat-sign-placeholder');
        const badge = document.getElementById('chat-sign-live-badge');
        const badgeText = document.getElementById('chat-sign-live-text');
        const camBtn = document.getElementById('chat-sign-cam-btn');

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            state.chatSignStream = stream;
            state.isChatSigning = true;
            state.chatLastToken = null;
            state.chatLastTokenAt = 0;

            if (video) {
                video.srcObject = stream;
                video.classList.add('is-visible');
                video.classList.toggle('is-mirrored', Boolean(state.settings.mirrorVideo));
            }
            if (placeholder) placeholder.style.display = 'none';
            badge?.classList.add('is-live');
            if (badgeText) badgeText.textContent = 'Camera Active';
            if (camBtn) camBtn.textContent = 'Stop Camera';

            scheduleNextChatFrame(180);
        } catch (err) {
            showToast(`Could not access webcam: ${err.message || 'Permission denied'}`, 'warning');
        }
    }

    function stopChatSignCamera() {
        window.clearTimeout(state.chatFrameTimer);
        state.chatFrameTimer = null;
        state.isChatSigning = false;

        if (state.chatSignStream) {
            state.chatSignStream.getTracks().forEach((track) => track.stop());
            state.chatSignStream = null;
        }

        clearCanvasElement('chat-landmark-canvas');

        const video = document.getElementById('chat-sign-video');
        const placeholder = document.getElementById('chat-sign-placeholder');
        const badge = document.getElementById('chat-sign-live-badge');
        const badgeText = document.getElementById('chat-sign-live-text');
        const camBtn = document.getElementById('chat-sign-cam-btn');
        const handChip = document.getElementById('chat-sign-hand-chip');
        const statusEl = document.getElementById('chat-sign-status');

        if (video) {
            video.srcObject = null;
            video.classList.remove('is-visible');
        }
        if (placeholder) placeholder.style.display = 'flex';
        badge?.classList.remove('is-live');
        if (badgeText) badgeText.textContent = 'Camera Off';
        if (camBtn) camBtn.textContent = 'Start Camera';
        if (handChip) handChip.textContent = 'Hands: Idle';
        if (statusEl) statusEl.textContent = 'Standby';
    }

    async function initChatTab() {
        // Auth mode tabs
        const loginTab = document.getElementById('auth-tab-login');
        const registerTab = document.getElementById('auth-tab-register');
        const displayField = document.getElementById('auth-display-name-field');
        const submitBtn = document.getElementById('auth-submit-btn');
        const authError = document.getElementById('auth-error');
        const authForm = document.getElementById('chat-auth-form');

        const setAuthMode = (mode) => {
            state.authMode = mode;
            const isReg = mode === 'register';
            loginTab?.classList.toggle('is-active', !isReg);
            registerTab?.classList.toggle('is-active', isReg);
            if (displayField) displayField.style.display = isReg ? 'flex' : 'none';
            if (submitBtn) submitBtn.textContent = isReg ? 'Create Account' : 'Sign In';
            if (authError) {
                authError.textContent = '';
                authError.classList.remove('is-visible');
            }
        };

        loginTab?.addEventListener('click', () => setAuthMode('login'));
        registerTab?.addEventListener('click', () => setAuthMode('register'));

        authForm?.addEventListener('submit', async (e) => {
            e.preventDefault();
            const username = document.getElementById('auth-username').value.trim();
            const displayName = document.getElementById('auth-display-name').value.trim();
            const password = document.getElementById('auth-password').value;
            const endpoint = state.authMode === 'register' ? '/api/auth/register' : '/api/auth/login';

            if (submitBtn) submitBtn.disabled = true;
            if (authError) authError.classList.remove('is-visible');

            try {
                const res = await fetch(endpoint, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username, display_name: displayName, password }),
                });
                const data = await res.json();
                if (!res.ok) {
                    if (authError) {
                        authError.textContent = data.error || 'Authentication failed.';
                        authError.classList.add('is-visible');
                    }
                    return;
                }
                authForm.reset();
                await handleAuthSuccess(data.user);
            } catch {
                if (authError) {
                    authError.textContent = 'Could not reach server.';
                    authError.classList.add('is-visible');
                }
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        });

        document.getElementById('chat-logout-btn')?.addEventListener('click', async () => {
            if (state.isChatSigning) stopChatSignCamera();
            disconnectSocket();
            await fetch('/api/auth/logout', { method: 'POST' }).catch(() => {});
            state.currentUser = null;
            state.contacts = [];
            state.activePeerId = null;
            state.activeMessages = [];
            state.typingUsers.clear();
            updateAuthUI();
            showToast('Signed out.');
        });

        // Search users & message previews
        const searchInput = document.getElementById('chat-search-input');
        searchInput?.addEventListener('input', () => {
            window.clearTimeout(state.searchTimer);
            state.searchTimer = window.setTimeout(() => loadContacts(searchInput.value), 180);
        });

        // Composer submit & typing events
        const form = document.getElementById('chat-composer-form');
        const msgInput = document.getElementById('chat-message-input');
        form?.addEventListener('submit', async (e) => {
            e.preventDefault();
            if (!msgInput) return;
            const text = msgInput.value;
            msgInput.value = '';
            document.getElementById('emoji-popover')?.classList.remove('is-open');
            await sendChatMessage(text, false);
        });

        msgInput?.addEventListener('input', () => {
            if (!state.socket || !state.socket.connected || !state.activePeerId) return;
            state.socket.emit('chat:typing', { recipient_id: state.activePeerId, is_typing: true });
            window.clearTimeout(state.typingTimer);
            state.typingTimer = window.setTimeout(() => {
                if (state.socket && state.socket.connected && state.activePeerId) {
                    state.socket.emit('chat:typing', { recipient_id: state.activePeerId, is_typing: false });
                }
            }, 1400);
        });

        // Emoji picker
        const emojiToggle = document.getElementById('emoji-toggle-btn');
        const emojiPopover = document.getElementById('emoji-popover');
        emojiToggle?.addEventListener('click', (e) => {
            e.stopPropagation();
            emojiPopover?.classList.toggle('is-open');
        });
        emojiPopover?.querySelectorAll('.emoji-btn').forEach((btn) => {
            btn.addEventListener('click', () => {
                if (msgInput) {
                    msgInput.value += btn.textContent;
                    msgInput.focus();
                }
            });
        });
        document.addEventListener('click', (e) => {
            if (emojiPopover && !emojiPopover.contains(e.target) && e.target !== emojiToggle) {
                emojiPopover.classList.remove('is-open');
            }
        });

        // Real file/image upload
        const attachBtn = document.getElementById('attach-file-btn');
        const attachInput = document.getElementById('attach-file-input');
        attachBtn?.addEventListener('click', () => attachInput?.click());
        attachInput?.addEventListener('change', async () => {
            const file = attachInput.files && attachInput.files[0];
            attachInput.value = '';
            if (!file) return;

            const fd = new FormData();
            fd.append('file', file);
            try {
                const res = await fetch('/api/chat/upload', { method: 'POST', body: fd });
                const data = await res.json();
                if (!res.ok) {
                    showToast(data.error || 'Upload failed.', 'warning');
                    return;
                }
                state.pendingAttachment = data;
                renderAttachmentChips();
                showToast(`Attached ${data.attachment_name}`, 'success');
            } catch {
                showToast('Could not upload attachment.', 'warning');
            }
        });

        // Embedded Sign-to-Text Studio (Phase 4 — review before sending, never auto-sends)
        const signDrawer = document.getElementById('sign-drawer');
        const toggleDrawerBtn = document.getElementById('toggle-sign-drawer-btn');
        const closeDrawerBtn = document.getElementById('close-sign-drawer-btn');
        const camBtn = document.getElementById('chat-sign-cam-btn');
        const spaceBtn = document.getElementById('chat-sign-space-btn');
        const backspaceBtn = document.getElementById('chat-sign-backspace-btn');
        const clearBtn = document.getElementById('chat-sign-clear-btn');
        const pullSentenceBtn = document.getElementById('pull-sentence-btn');
        const sendSignBtn = document.getElementById('send-sign-draft-btn');
        const signDraftInput = document.getElementById('sign-draft-input');

        toggleDrawerBtn?.addEventListener('click', () => {
            const willOpen = !signDrawer?.classList.contains('is-open');
            signDrawer?.classList.toggle('is-open', willOpen);
            if (!willOpen && state.isChatSigning) stopChatSignCamera();
        });

        closeDrawerBtn?.addEventListener('click', () => {
            if (state.isChatSigning) stopChatSignCamera();
            signDrawer?.classList.remove('is-open');
        });

        camBtn?.addEventListener('click', () => {
            if (state.isChatSigning) stopChatSignCamera();
            else startChatSignCamera();
        });

        spaceBtn?.addEventListener('click', () => {
            if (!signDraftInput) return;
            if (signDraftInput.value && !signDraftInput.value.endsWith(' ')) {
                signDraftInput.value += ' ';
            }
            signDraftInput.focus();
        });

        backspaceBtn?.addEventListener('click', () => {
            if (!signDraftInput) return;
            signDraftInput.value = signDraftInput.value.slice(0, -1);
            signDraftInput.focus();
        });

        clearBtn?.addEventListener('click', () => {
            if (!signDraftInput) return;
            signDraftInput.value = '';
            state.chatLastToken = null;
            state.chatLastTokenAt = 0;
            signDraftInput.focus();
        });

        pullSentenceBtn?.addEventListener('click', () => {
            const recognized = document.getElementById('sentence-output')?.value.trim() || '';
            if (!recognized) {
                showToast('No sentence text available in the Recognize tab yet.', 'warning');
                return;
            }
            if (signDraftInput) signDraftInput.value = recognized;
            showToast('Copied sentence for your review before sending.');
        });

        sendSignBtn?.addEventListener('click', async () => {
            if (!signDraftInput) return;
            const draft = signDraftInput.value.trim();
            if (!draft) {
                showToast('Sign or enter a translated message to send.', 'warning');
                return;
            }
            await sendChatMessage(draft, true);
            signDraftInput.value = '';
            state.chatLastToken = null;
            state.chatLastTokenAt = 0;
            if (state.isChatSigning) stopChatSignCamera();
            signDrawer?.classList.remove('is-open');
            showToast('Sent with "Translated from Sign Language" label.', 'success');
        });

        // Restore existing session on page load
        updateAuthUI();
        try {
            const res = await fetch('/api/auth/me');
            if (res.ok) {
                const data = await res.json();
                if (data.authenticated && data.user) {
                    state.currentUser = data.user;
                    updateAuthUI();
                    connectSocket();
                    await loadContacts();
                }
            }
        } catch {
            // Leave auth gate visible.
        }
    }

    /* ------------------------------------------------------------------------
       TAB 3: Video Call Controls
       ------------------------------------------------------------------------ */

    async function toggleCallCamera() {
        const video = document.getElementById('call-local-video');
        const empty = document.getElementById('call-local-empty');
        const btn = document.getElementById('toggle-call-cam-btn');
        const label = document.getElementById('toggle-call-cam-label');

        if (state.isCallCamOn) {
            if (state.callStream) {
                state.callStream.getTracks().forEach((track) => track.stop());
                state.callStream = null;
            }
            state.isCallCamOn = false;
            if (video) {
                video.srcObject = null;
                video.classList.remove('is-visible');
            }
            if (empty) empty.style.display = 'flex';
            if (label) label.textContent = 'Camera On';
            btn?.setAttribute('aria-pressed', 'false');
            return;
        }

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showToast('Webcam API is unavailable in this browser context.', 'warning');
            return;
        }
        if (state.isChatSigning) stopChatSignCamera();

        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            state.callStream = stream;
            state.isCallCamOn = true;
            if (video) {
                video.srcObject = stream;
                video.classList.add('is-visible');
                video.classList.toggle('is-mirrored', Boolean(state.settings.mirrorVideo));
            }
            if (empty) empty.style.display = 'none';
            if (label) label.textContent = 'Camera Off';
            btn?.setAttribute('aria-pressed', 'true');
        } catch (err) {
            showToast(`Could not enable camera: ${err.message || 'Permission denied'}`, 'warning');
        }
    }

    function initVideoCallTab() {
        const copyBtn = document.getElementById('copy-code-btn');
        const refreshBtn = document.getElementById('refresh-code-btn');
        const codeEl = document.getElementById('my-call-code');
        const joinForm = document.getElementById('join-call-form');
        const joinInput = document.getElementById('join-code-input');
        const micBtn = document.getElementById('toggle-mic-btn');
        const micLabel = document.getElementById('toggle-mic-label');
        const camBtn = document.getElementById('toggle-call-cam-btn');
        const endBtn = document.getElementById('end-call-btn');
        const callPill = document.getElementById('call-status-pill');
        const callStatusText = document.getElementById('call-status-text');
        const peerText = document.getElementById('call-peer-text');

        copyBtn?.addEventListener('click', async () => {
            const code = codeEl?.textContent.trim() || '';
            if (!code) return;
            try {
                await navigator.clipboard.writeText(code);
                showToast(`Copied call code ${code}`, 'success');
            } catch {
                showToast(`Call code: ${code}`);
            }
        });

        refreshBtn?.addEventListener('click', async () => {
            try {
                const res = await fetch('/api/call-code', { method: 'POST' });
                if (!res.ok) throw new Error('Request failed');
                const data = await res.json();
                if (codeEl && data.call_code) {
                    codeEl.textContent = data.call_code;
                    showToast(`Generated new code: ${data.call_code}`, 'success');
                }
            } catch {
                showToast('Could not generate a new call code.', 'warning');
            }
        });

        joinForm?.addEventListener('submit', (e) => {
            e.preventDefault();
            const code = (joinInput?.value || '').trim().toUpperCase();
            if (!code) {
                showToast('Enter another user\'s call code first.', 'warning');
                return;
            }
            callPill.className = 'status-pill is-warning';
            callStatusText.textContent = 'Phase 5 Required';
            peerText.textContent = `Target: ${code} (WebRTC connects in Phase 5)`;
            showToast(`Call code ${code} validated. Peer-to-peer WebRTC signaling will be added in Phase 5.`);
        });

        micBtn?.addEventListener('click', () => {
            state.isMicMuted = !state.isMicMuted;
            micBtn.classList.toggle('is-muted', state.isMicMuted);
            micBtn.setAttribute('aria-pressed', String(state.isMicMuted));
            if (micLabel) micLabel.textContent = state.isMicMuted ? 'Unmute' : 'Mute';
        });

        camBtn?.addEventListener('click', toggleCallCamera);

        endBtn?.addEventListener('click', () => {
            if (state.isCallCamOn) toggleCallCamera();
            callPill.className = 'status-pill is-neutral';
            callStatusText.textContent = 'Ready';
            peerText.textContent = 'Waiting for participant';
            showToast('Call session reset.');
        });
    }

    /* ------------------------------------------------------------------------
       Bootstrap
       ------------------------------------------------------------------------ */

    document.addEventListener('DOMContentLoaded', () => {
        applySettingsToUI();
        initTabs();
        initSettingsModal();
        initRecognizeTab();
        initChatTab();
        initVideoCallTab();
        checkServerHealth();

        window.addEventListener('online', checkServerHealth);
        window.addEventListener('offline', () => {
            const pill = document.getElementById('connection-status-pill');
            const text = document.getElementById('connection-status-text');
            if (pill && text) {
                pill.classList.remove('is-online');
                pill.classList.add('is-offline');
                text.textContent = 'Offline';
            }
        });
    });
})();
