(() => {
  const API_BASE = window.location.port === "5000" ? "" : "http://127.0.0.1:5000";

  const state = {
    docs: [],
    activeId: null,
    conf: 0.35,
    showBoxes: true,
    cropMode: false,
    editorTab: "lines", // 'lines' | 'plain'
    activeLineIdx: -1,
    zoom: 1,
    panX: 0,
    panY: 0,
    batchRunning: false,
    lastCropText: "",
    lastCropBbox: null,
  };

  // DOM refs
  const el = {
    sidebar: document.getElementById("sidebar"),
    docList: document.getElementById("doc-list"),
    docCount: document.getElementById("doc-count-badge"),
    btnAddFiles: document.getElementById("btn-add-files"),
    btnEmptyPick: document.getElementById("btn-empty-pick"),
    btnRunBatch: document.getElementById("btn-run-batch"),
    batchLabel: document.getElementById("batch-label"),
    btnExportAll: document.getElementById("btn-export-all"),
    btnClearAll: document.getElementById("btn-clear-all"),
    btnToggleSidebar: document.getElementById("btn-toggle-sidebar"),
    btnHealth: document.getElementById("btn-health"),
    healthLabel: document.getElementById("health-label"),
    btnTheme: document.getElementById("btn-theme"),
    iconSun: document.getElementById("icon-sun"),
    iconMoon: document.getElementById("icon-moon"),
    btnShortcuts: document.getElementById("btn-shortcuts"),
    shortcutsModal: document.getElementById("shortcuts-modal"),
    btnCloseShortcuts: document.getElementById("btn-close-shortcuts"),
    activeDocMeta: document.getElementById("active-doc-meta"),
    activeDocName: document.getElementById("active-doc-name"),
    badgeQuality: document.getElementById("badge-quality"),
    badgeOrient: document.getElementById("badge-orient"),
    badgeTiming: document.getElementById("badge-timing"),
    emptyState: document.getElementById("empty-state"),
    dropCard: document.getElementById("drop-card"),
    workbench: document.getElementById("workbench"),
    viewerPane: document.getElementById("viewer-pane"),
    editorPane: document.getElementById("editor-pane"),
    paneResizer: document.getElementById("pane-resizer"),
    btnRecognize: document.getElementById("btn-recognize"),
    btnRecognizeText: document.getElementById("btn-recognize-text"),
    iconRun: document.getElementById("icon-run"),
    runSpinner: document.getElementById("run-spinner"),
    btnRotate: document.getElementById("btn-rotate"),
    btnToggleBoxes: document.getElementById("btn-toggle-boxes"),
    btnCropMode: document.getElementById("btn-crop-mode"),
    btnExitCrop: document.getElementById("btn-exit-crop"),
    cropBanner: document.getElementById("crop-banner"),
    btnZoomOut: document.getElementById("btn-zoom-out"),
    btnZoomFit: document.getElementById("btn-zoom-fit"),
    btnZoomIn: document.getElementById("btn-zoom-in"),
    btnSettings: document.getElementById("btn-settings"),
    settingsPopover: document.getElementById("settings-popover"),
    confSlider: document.getElementById("conf-slider"),
    confValue: document.getElementById("conf-value"),
    canvasViewport: document.getElementById("canvas-viewport"),
    canvasStage: document.getElementById("canvas-stage"),
    scanImg: document.getElementById("scan-img"),
    boxesLayer: document.getElementById("boxes-layer"),
    cropSelection: document.getElementById("crop-selection"),
    viewerLoading: document.getElementById("viewer-loading"),
    loadingSub: document.getElementById("loading-sub"),
    tabLines: document.getElementById("tab-lines"),
    tabPlain: document.getElementById("tab-plain"),
    btnCopy: document.getElementById("btn-copy"),
    btnDownload: document.getElementById("btn-download"),
    cropResultCard: document.getElementById("crop-result-card"),
    cropResultText: document.getElementById("crop-result-text"),
    btnCropCopy: document.getElementById("btn-crop-copy"),
    btnCropAppend: document.getElementById("btn-crop-append"),
    btnCropClose: document.getElementById("btn-crop-close"),
    editorPlaceholder: document.getElementById("editor-placeholder"),
    linesEditor: document.getElementById("lines-editor"),
    plainEditor: document.getElementById("plain-editor"),
    statsText: document.getElementById("stats-text"),
    fileInput: document.getElementById("file-input"),
    dragOverlay: document.getElementById("drag-overlay"),
    toastContainer: document.getElementById("toast-container"),
  };

  const DB_NAME = "TextDetectorDB";
  const DB_STORE = "docs";
  let dbPromise = null;

  function openDB() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(DB_STORE)) {
          db.createObjectStore(DB_STORE, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    return dbPromise;
  }

  function savePrefs() {
    try {
      localStorage.setItem("td_active_id", state.activeId || "");
      localStorage.setItem("td_conf", String(state.conf));
      localStorage.setItem("td_show_boxes", state.showBoxes ? "1" : "0");
      localStorage.setItem("td_editor_tab", state.editorTab);
    } catch (_) {}
  }

  async function saveDocToDB(doc) {
    if (!doc) return;
    try {
      const db = await openDB();
      const order = state.docs.findIndex((d) => d.id === doc.id);
      const record = {
        id: doc.id,
        name: doc.name,
        order: order >= 0 ? order : state.docs.length,
        fileBlob: doc.file,
        resultBlob: doc.resultBlob || null,
        manuallyRotated: Boolean(doc.manuallyRotated),
        status: doc.status === "running" ? "idle" : doc.status,
        error: doc.error || "",
        lines: doc.lines || [],
        text: doc.text || "",
        quality: doc.quality || null,
        enhanced: Boolean(doc.enhanced),
        orientationDeg: doc.orientationDeg || 0,
        timings: doc.timings || null,
      };
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).put(record);
    } catch (_) {}
  }

  let saveTimer = null;
  function scheduleSaveDoc(doc) {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => saveDocToDB(doc), 250);
  }

  async function deleteDocFromDB(id) {
    try {
      const db = await openDB();
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).delete(id);
    } catch (_) {}
  }

  async function clearDB() {
    try {
      const db = await openDB();
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).clear();
    } catch (_) {}
  }

  async function restoreSession() {
    try {
      const savedConf = parseFloat(localStorage.getItem("td_conf"));
      if (!Number.isNaN(savedConf) && savedConf >= 0.15 && savedConf <= 0.6) {
        setConf(savedConf);
      }
      const savedBoxes = localStorage.getItem("td_show_boxes");
      if (savedBoxes === "0") {
        state.showBoxes = false;
        el.btnToggleBoxes.classList.remove("active");
      }
      const savedTab = localStorage.getItem("td_editor_tab");
      if (savedTab === "lines" || savedTab === "plain") {
        state.editorTab = savedTab;
      }

      const db = await openDB();
      const records = await new Promise((resolve, reject) => {
        const tx = db.transaction(DB_STORE, "readonly");
        const req = tx.objectStore(DB_STORE).getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });

      records.sort((a, b) => (a.order ?? 0) - (b.order ?? 0));
      state.docs = records
        .filter((r) => r && r.fileBlob)
        .map((r) => {
          const fileObj =
            r.fileBlob instanceof File
              ? r.fileBlob
              : new File([r.fileBlob], r.name || "scan.png", { type: r.fileBlob.type || "image/png" });
          const sourceUrl = URL.createObjectURL(fileObj);
          const displayUrl = r.resultBlob ? URL.createObjectURL(r.resultBlob) : sourceUrl;
          return {
            id: r.id,
            name: r.name,
            file: fileObj,
            sourceUrl,
            displayUrl,
            resultBlob: r.resultBlob || null,
            manuallyRotated: Boolean(r.manuallyRotated),
            status: r.status === "running" ? "idle" : r.status || "idle",
            error: r.error || "",
            lines: Array.isArray(r.lines) ? r.lines : [],
            text: r.text || "",
            quality: r.quality || null,
            enhanced: Boolean(r.enhanced),
            orientationDeg: r.orientationDeg || 0,
            timings: r.timings || null,
          };
        });

      const savedActive = localStorage.getItem("td_active_id");
      if (savedActive && state.docs.some((d) => d.id === savedActive)) {
        state.activeId = savedActive;
      } else if (state.docs.length) {
        state.activeId = state.docs[0].id;
      }
    } catch (_) {}
    renderAll();
  }

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function getActiveDoc() {
    return state.docs.find((d) => d.id === state.activeId) || null;
  }

  function toast(msg, type = "info") {
    const node = document.createElement("div");
    node.className = `toast ${type === "success" ? "toast-success" : type === "error" ? "toast-error" : ""}`;
    node.textContent = msg;
    el.toastContainer.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      node.style.transition = "opacity 0.2s";
      setTimeout(() => node.remove(), 220);
    }, 2600);
  }

  // Theme
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("td_theme", theme);
    const isDark = theme === "dark";
    el.iconSun.classList.toggle("hidden", !isDark);
    el.iconMoon.classList.toggle("hidden", isDark);
  }
  applyTheme(localStorage.getItem("td_theme") || "light");

  el.btnTheme.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // Health check
  async function checkHealth() {
    el.btnHealth.className = "status-pill status-checking";
    el.healthLabel.textContent = "Проверка...";
    try {
      const resp = await fetch(`${API_BASE}/health`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const gpu = data.gpu && data.gpu.gpu_name ? data.gpu.gpu_name.replace("NVIDIA GeForce ", "") : "CPU";
      el.btnHealth.className = "status-pill status-ok";
      el.healthLabel.textContent = `Готов · ${gpu}`;
    } catch (_) {
      el.btnHealth.className = "status-pill status-err";
      el.healthLabel.textContent = "Сервер :5000 недоступен";
    }
  }
  el.btnHealth.addEventListener("click", checkHealth);
  checkHealth();

  // File handling
  function addFiles(fileList) {
    const valid = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
    if (!valid.length) {
      toast("Поддерживаются только изображения (JPG, PNG, WEBP, BMP)", "error");
      return;
    }
    let firstAdded = null;
    for (const file of valid) {
      const url = URL.createObjectURL(file);
      const doc = {
        id: uid(),
        name: file.name || `scan_${state.docs.length + 1}.png`,
        file,
        sourceUrl: url,
        displayUrl: url,
        resultBlob: null,
        manuallyRotated: false,
        status: "idle", // idle | running | done | error
        error: "",
        lines: [],
        text: "",
        quality: null,
        enhanced: false,
        orientationDeg: 0,
        timings: null,
      };
      state.docs.push(doc);
      saveDocToDB(doc);
      if (!firstAdded) firstAdded = doc.id;
    }
    if (!state.activeId || valid.length === 1) {
      selectDoc(firstAdded);
    } else {
      renderSidebar();
    }
    toast(valid.length === 1 ? `Загружен: ${valid[0].name}` : `Добавлено сканов: ${valid.length}`);
  }

  function selectDoc(id) {
    state.activeId = id;
    state.activeLineIdx = -1;
    setCropMode(false);
    el.cropResultCard.classList.add("hidden");
    savePrefs();
    renderAll();
  }

  function removeDoc(id, e) {
    if (e) e.stopPropagation();
    const idx = state.docs.findIndex((d) => d.id === id);
    if (idx === -1) return;
    const [removed] = state.docs.splice(idx, 1);
    if (removed.sourceUrl && removed.sourceUrl.startsWith("blob:")) URL.revokeObjectURL(removed.sourceUrl);
    if (removed.displayUrl && removed.displayUrl !== removed.sourceUrl && removed.displayUrl.startsWith("blob:")) {
      URL.revokeObjectURL(removed.displayUrl);
    }
    deleteDocFromDB(id);
    if (state.activeId === id) {
      state.activeId = state.docs[Math.min(idx, state.docs.length - 1)]?.id || null;
      state.activeLineIdx = -1;
    }
    savePrefs();
    renderAll();
  }

  // Rotate currently displayed image 90 deg CW on client canvas
  async function rotateActiveDoc() {
    const doc = getActiveDoc();
    if (!doc || doc.status === "running") return;
    try {
      const img = await loadImage(doc.displayUrl);
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalHeight;
      canvas.height = img.naturalWidth;
      const ctx = canvas.getContext("2d");
      ctx.translate(canvas.width / 2, canvas.height / 2);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);

      const blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
      if (!blob) throw new Error("Canvas export failed");
      const newUrl = URL.createObjectURL(blob);
      if (doc.displayUrl.startsWith("blob:") && doc.displayUrl !== doc.sourceUrl) {
        URL.revokeObjectURL(doc.displayUrl);
      }
      doc.file = new File([blob], doc.name.replace(/\.[^.]+$/, "") + ".png", { type: "image/png" });
      doc.displayUrl = newUrl;
      doc.resultBlob = blob;
      doc.manuallyRotated = true;
      doc.lines = [];
      doc.status = "idle";
      state.activeLineIdx = -1;
      saveDocToDB(doc);
      renderAll();
      toast("Изображение повёрнуто на 90°");
    } catch (err) {
      toast("Не удалось повернуть изображение", "error");
    }
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = src;
    });
  }

  async function dataUrlToBlob(dataUrl) {
    const res = await fetch(dataUrl);
    return await res.blob();
  }

  // OCR single document
  async function recognizeDoc(doc) {
    if (!doc || doc.status === "running") return;
    doc.status = "running";
    doc.error = "";
    renderSidebar();
    if (doc.id === state.activeId) renderWorkbenchHeaderAndToolbar();

    const started = performance.now();
    const timer = setInterval(() => {
      if (doc.id === state.activeId) {
        const sec = ((performance.now() - started) / 1000).toFixed(1);
        el.loadingSub.textContent = `Обработка страницы... ${sec} с`;
      }
    }, 250);

    try {
      const fd = new FormData();
      fd.append("file", doc.file, doc.name);
      fd.append("conf", String(state.conf));
      fd.append("seg_mode", "kansallisarkisto");
      fd.append("mode", "trocr_only");
      fd.append("rotate", doc.manuallyRotated ? "0" : "auto");

      const resp = await fetch(`${API_BASE}/upload`, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.success) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }

      doc.lines = (data.lines || []).map((ln) => ({
        text: ln.text || "",
        boundingBox: ln.boundingBox || [0, 0, 0, 0],
        wordsCount: ln.words_count || 1,
      }));
      doc.text = doc.lines.length
        ? doc.lines.map((l) => l.text).join("\n")
        : data.text || "";
      doc.quality = data.quality || null;
      doc.enhanced = Boolean(data.enhanced);
      doc.orientationDeg = data.orientation_deg || 0;
      doc.timings = data.timings || null;
      if (data.image) {
        doc.displayUrl = data.image;
        doc.resultBlob = await dataUrlToBlob(data.image);
      }
      doc.status = "done";
      saveDocToDB(doc);
      if (doc.id === state.activeId) {
        state.activeLineIdx = -1;
        renderAll();
      } else {
        renderSidebar();
      }
      toast(`Распознано: ${doc.name} (${doc.lines.length} стр.)`, "success");
    } catch (err) {
      doc.status = "error";
      doc.error = err.message || "Ошибка сети";
      renderAll();
      toast(`Ошибка: ${doc.error}`, "error");
    } finally {
      clearInterval(timer);
    }
  }

  async function runBatchRecognition() {
    if (state.batchRunning) return;
    const pending = state.docs.filter((d) => d.status === "idle" || d.status === "error");
    if (!pending.length) return;
    state.batchRunning = true;
    renderSidebar();
    for (let i = 0; i < pending.length; i++) {
      el.batchLabel.textContent = `Обработка ${i + 1}/${pending.length}...`;
      selectDoc(pending[i].id);
      await recognizeDoc(pending[i]);
    }
    state.batchRunning = false;
    renderSidebar();
    toast("Пакетное распознавание завершено", "success");
  }

  // Crop OCR (/recognize_crop)
  async function recognizeCropBox(bboxNorm) {
    const doc = getActiveDoc();
    if (!doc) return;
    state.lastCropBbox = bboxNorm;
    el.cropResultCard.classList.remove("hidden");
    el.cropResultText.textContent = "Распознаю выделенный фрагмент...";
    try {
      const blobToSend = doc.resultBlob || doc.file;
      const fd = new FormData();
      fd.append("file", blobToSend, doc.name);
      fd.append("boundingBox", JSON.stringify(bboxNorm));
      fd.append("seg_mode", "kansallisarkisto");
      fd.append("mode", "trocr_only");

      const resp = await fetch(`${API_BASE}/recognize_crop`, { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || !data.success) throw new Error(data.error || `HTTP ${resp.status}`);
      state.lastCropText = (data.text || "").trim();
      el.cropResultText.textContent = state.lastCropText || "(текст не обнаружен)";
      if (state.lastCropText) toast("Фрагмент распознан", "success");
    } catch (err) {
      state.lastCropText = "";
      el.cropResultText.textContent = `Ошибка: ${err.message}`;
      toast(`Ошибка фрагмента: ${err.message}`, "error");
    }
  }

  // Rendering
  function renderAll() {
    renderSidebar();
    const doc = getActiveDoc();
    el.emptyState.classList.toggle("hidden", Boolean(doc));
    el.workbench.classList.toggle("hidden", !doc);
    el.activeDocMeta.classList.toggle("hidden", !doc);
    if (!doc) return;

    renderWorkbenchHeaderAndToolbar();
    renderViewer(doc);
    renderEditor(doc);
  }

  function renderSidebar() {
    el.docCount.textContent = String(state.docs.length);
    const pendingCount = state.docs.filter((d) => d.status === "idle" || d.status === "error").length;
    const doneCount = state.docs.filter((d) => d.status === "done" && d.text.trim()).length;

    el.btnRunBatch.classList.toggle("hidden", pendingCount < 2 && !state.batchRunning);
    el.btnRunBatch.disabled = state.batchRunning;
    if (!state.batchRunning) el.batchLabel.textContent = `Распознать все (${pendingCount})`;
    el.btnExportAll.classList.toggle("hidden", doneCount < 2);
    el.btnClearAll.classList.toggle("hidden", state.docs.length === 0);

    if (!state.docs.length) {
      el.docList.innerHTML = `<div class="doc-list-empty"><span>Перетащите сканы сюда или нажмите «Добавить сканы»</span></div>`;
      return;
    }

    el.docList.innerHTML = "";
    for (const doc of state.docs) {
      const item = document.createElement("div");
      item.className = `doc-item ${doc.id === state.activeId ? "active" : ""}`;
      item.addEventListener("click", () => selectDoc(doc.id));

      const statusText =
        doc.status === "running"
          ? "Распознаётся..."
          : doc.status === "done"
          ? `Готово · ${doc.lines.length} стр.`
          : doc.status === "error"
          ? "Ошибка"
          : "Ожидает";
      const dotClass =
        doc.status === "running"
          ? "st-running"
          : doc.status === "done"
          ? "st-done"
          : doc.status === "error"
          ? "st-error"
          : "st-idle";

      item.innerHTML = `
        <img class="doc-thumb" src="${doc.displayUrl}" alt="" />
        <div class="doc-item-info">
          <div class="doc-item-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</div>
          <div class="doc-item-sub"><span class="doc-status-dot ${dotClass}"></span><span>${statusText}</span></div>
        </div>
        <button class="doc-del-btn" title="Удалить">×</button>
      `;
      item.querySelector(".doc-del-btn").addEventListener("click", (e) => removeDoc(doc.id, e));
      el.docList.appendChild(item);
    }
  }

  function renderWorkbenchHeaderAndToolbar() {
    const doc = getActiveDoc();
    if (!doc) return;
    el.activeDocName.textContent = doc.name;

    // Quality badge
    if (doc.quality && doc.quality.tier) {
      el.badgeQuality.classList.remove("hidden", "pill-good", "pill-warn", "pill-bad");
      if (doc.quality.tier === "good") {
        el.badgeQuality.textContent = "Чёткий скан";
        el.badgeQuality.classList.add("pill-good");
      } else if (doc.quality.tier === "degraded") {
        el.badgeQuality.textContent = doc.enhanced ? "Выцветший · усилен" : "Сложный скан";
        el.badgeQuality.classList.add("pill-warn");
      } else {
        el.badgeQuality.textContent = doc.enhanced ? "Очень бледный · усилен" : "Низкое качество";
        el.badgeQuality.classList.add("pill-bad");
      }
    } else {
      el.badgeQuality.classList.add("hidden");
    }

    // Orientation badge
    if (doc.status === "done") {
      el.badgeOrient.textContent = doc.orientationDeg ? `Поворот ${doc.orientationDeg}°` : "0°";
      el.badgeOrient.classList.remove("hidden");
    } else {
      el.badgeOrient.classList.add("hidden");
    }

    // Timing badge
    if (doc.timings && doc.timings.total_sec !== undefined) {
      el.badgeTiming.textContent = `${doc.timings.total_sec} с`;
      el.badgeTiming.classList.remove("hidden");
    } else {
      el.badgeTiming.classList.add("hidden");
    }

    const busy = doc.status === "running";
    el.btnRecognize.disabled = busy;
    el.btnRotate.disabled = busy;
    el.iconRun.classList.toggle("hidden", busy);
    el.runSpinner.classList.toggle("hidden", !busy);
    el.btnRecognizeText.textContent = busy
      ? "Распознаём..."
      : doc.status === "done"
      ? "Повторить"
      : "Распознать";
    el.viewerLoading.classList.toggle("hidden", !busy);
  }

  function renderViewer(doc) {
    const prevSrc = el.scanImg.getAttribute("data-src");
    if (prevSrc !== doc.displayUrl) {
      el.scanImg.setAttribute("data-src", doc.displayUrl);
      el.scanImg.onload = () => {
        fitToViewport();
        renderBoxes(doc);
      };
      el.scanImg.src = doc.displayUrl;
    } else {
      renderBoxes(doc);
    }
  }

  function renderBoxes(doc) {
    el.boxesLayer.innerHTML = "";
    if (!state.showBoxes || !doc.lines.length || state.cropMode) return;
    doc.lines.forEach((ln, idx) => {
      const [ymin, xmin, ymax, xmax] = ln.boundingBox;
      const div = document.createElement("div");
      div.className = `line-box ${idx === state.activeLineIdx ? "active" : ""}`;
      div.dataset.idx = String(idx);
      div.style.top = `${ymin / 10}%`;
      div.style.left = `${xmin / 10}%`;
      div.style.height = `${Math.max(4, ymax - ymin) / 10}%`;
      div.style.width = `${Math.max(4, xmax - xmin) / 10}%`;
      div.innerHTML = `<span class="line-box-idx">${idx + 1}</span>`;
      div.addEventListener("mouseenter", () => setHoverLine(idx, true));
      div.addEventListener("mouseleave", () => setHoverLine(idx, false));
      div.addEventListener("click", (e) => {
        e.stopPropagation();
        focusLine(idx, true);
      });
      el.boxesLayer.appendChild(div);
    });
  }

  function moveLine(fromIdx, toIdx) {
    const doc = getActiveDoc();
    if (!doc || !doc.lines.length) return;
    if (fromIdx < 0 || fromIdx >= doc.lines.length) return;
    const clampedTo = Math.max(0, Math.min(doc.lines.length - 1, toIdx));
    if (fromIdx === clampedTo) return;
    const [moved] = doc.lines.splice(fromIdx, 1);
    doc.lines.splice(clampedTo, 0, moved);
    doc.text = doc.lines.map((x) => x.text).join("\n");
    state.activeLineIdx = clampedTo;
    saveDocToDB(doc);
    renderBoxes(doc);
    renderEditor(doc);
    focusLine(clampedTo, true);
  }

  function deleteLine(idx) {
    const doc = getActiveDoc();
    if (!doc || idx < 0 || idx >= doc.lines.length) return;
    doc.lines.splice(idx, 1);
    doc.text = doc.lines.map((x) => x.text).join("\n");
    state.activeLineIdx = doc.lines.length ? Math.min(idx, doc.lines.length - 1) : -1;
    saveDocToDB(doc);
    renderBoxes(doc);
    renderEditor(doc);
  }

  let dragLineIdx = -1;

  function renderEditor(doc) {
    const hasContent = doc.status === "done" || doc.text.trim().length > 0;
    el.editorPlaceholder.classList.toggle("hidden", hasContent);
    el.btnCopy.disabled = !hasContent;
    el.btnDownload.disabled = !hasContent;

    if (!hasContent) {
      el.linesEditor.classList.add("hidden");
      el.plainEditor.classList.add("hidden");
      updateStats(doc);
      return;
    }

    const showLines = state.editorTab === "lines" && doc.lines.length > 0;
    el.linesEditor.classList.toggle("hidden", !showLines);
    el.plainEditor.classList.toggle("hidden", showLines);
    el.tabLines.classList.toggle("active", state.editorTab === "lines");
    el.tabPlain.classList.toggle("active", state.editorTab === "plain");

    if (showLines) {
      el.linesEditor.innerHTML = "";
      doc.lines.forEach((ln, idx) => {
        const row = document.createElement("div");
        row.className = `line-row ${idx === state.activeLineIdx ? "active" : ""}`;
        row.dataset.idx = String(idx);

        const handle = document.createElement("span");
        handle.className = "line-drag-handle";
        handle.title = "Перетащить строку";
        handle.innerHTML = `<svg width="12" height="14" viewBox="0 0 12 14" fill="currentColor"><circle cx="3.5" cy="2.5" r="1.2"/><circle cx="8.5" cy="2.5" r="1.2"/><circle cx="3.5" cy="7" r="1.2"/><circle cx="8.5" cy="7" r="1.2"/><circle cx="3.5" cy="11.5" r="1.2"/><circle cx="8.5" cy="11.5" r="1.2"/></svg>`;
        handle.addEventListener("mousedown", () => { row.draggable = true; });
        handle.addEventListener("mouseup", () => { row.draggable = false; });

        row.addEventListener("dragstart", (e) => {
          dragLineIdx = idx;
          row.classList.add("dragging");
          if (e.dataTransfer) {
            e.dataTransfer.effectAllowed = "move";
            e.dataTransfer.setData("text/plain", String(idx));
          }
        });
        row.addEventListener("dragend", () => {
          row.draggable = false;
          row.classList.remove("dragging");
          el.linesEditor.querySelectorAll(".line-row").forEach((n) => n.classList.remove("drop-before", "drop-after"));
          dragLineIdx = -1;
        });
        row.addEventListener("dragover", (e) => {
          if (dragLineIdx === -1 || dragLineIdx === idx) return;
          e.preventDefault();
          const rect = row.getBoundingClientRect();
          const after = e.clientY > rect.top + rect.height / 2;
          row.classList.toggle("drop-before", !after);
          row.classList.toggle("drop-after", after);
        });
        row.addEventListener("dragleave", () => {
          row.classList.remove("drop-before", "drop-after");
        });
        row.addEventListener("drop", (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (dragLineIdx === -1 || dragLineIdx === idx) return;
          const rect = row.getBoundingClientRect();
          const after = e.clientY > rect.top + rect.height / 2;
          let targetIdx = after ? idx + 1 : idx;
          if (dragLineIdx < targetIdx) targetIdx -= 1;
          const from = dragLineIdx;
          dragLineIdx = -1;
          moveLine(from, targetIdx);
        });

        const num = document.createElement("span");
        num.className = "line-num";
        num.textContent = String(idx + 1);

        const ta = document.createElement("textarea");
        ta.className = "line-input";
        ta.rows = 1;
        ta.value = ln.text;
        ta.addEventListener("focus", () => focusLine(idx, false));
        ta.addEventListener("input", () => {
          ln.text = ta.value;
          doc.text = doc.lines.map((x) => x.text).join("\n");
          autoResizeTextarea(ta);
          updateStats(doc);
          scheduleSaveDoc(doc);
        });
        ta.addEventListener("keydown", (e) => {
          if (e.altKey && e.key === "ArrowUp") {
            e.preventDefault();
            moveLine(idx, idx - 1);
            return;
          }
          if (e.altKey && e.key === "ArrowDown") {
            e.preventDefault();
            moveLine(idx, idx + 1);
            return;
          }
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            const next = el.linesEditor.querySelector(`.line-row[data-idx="${idx + 1}"] textarea`);
            if (next) next.focus();
          } else if (e.key === "ArrowDown" && ta.selectionStart === ta.value.length) {
            const next = el.linesEditor.querySelector(`.line-row[data-idx="${idx + 1}"] textarea`);
            if (next) { e.preventDefault(); next.focus(); }
          } else if (e.key === "ArrowUp" && ta.selectionStart === 0) {
            const prev = el.linesEditor.querySelector(`.line-row[data-idx="${idx - 1}"] textarea`);
            if (prev) { e.preventDefault(); prev.focus(); }
          }
        });

        const actions = document.createElement("div");
        actions.className = "line-actions";

        const btnUp = document.createElement("button");
        btnUp.type = "button";
        btnUp.className = "line-act-btn";
        btnUp.title = "Переместить вверх (Alt+↑)";
        btnUp.textContent = "↑";
        btnUp.disabled = idx === 0;
        btnUp.addEventListener("click", (e) => { e.stopPropagation(); moveLine(idx, idx - 1); });

        const btnDown = document.createElement("button");
        btnDown.type = "button";
        btnDown.className = "line-act-btn";
        btnDown.title = "Переместить вниз (Alt+↓)";
        btnDown.textContent = "↓";
        btnDown.disabled = idx === doc.lines.length - 1;
        btnDown.addEventListener("click", (e) => { e.stopPropagation(); moveLine(idx, idx + 1); });

        const btnDel = document.createElement("button");
        btnDel.type = "button";
        btnDel.className = "line-act-btn del";
        btnDel.title = "Удалить строку";
        btnDel.textContent = "×";
        btnDel.addEventListener("click", (e) => { e.stopPropagation(); deleteLine(idx); });

        actions.appendChild(btnUp);
        actions.appendChild(btnDown);
        actions.appendChild(btnDel);

        row.addEventListener("mouseenter", () => setHoverLine(idx, true));
        row.addEventListener("mouseleave", () => setHoverLine(idx, false));
        row.addEventListener("click", () => {
          ta.focus();
          focusLine(idx, false);
        });

        row.appendChild(handle);
        row.appendChild(num);
        row.appendChild(ta);
        row.appendChild(actions);
        el.linesEditor.appendChild(row);
        autoResizeTextarea(ta);
      });
    } else {
      el.plainEditor.value = doc.text;
    }

    updateStats(doc);
  }

  function autoResizeTextarea(ta) {
    ta.style.height = "auto";
    ta.style.height = `${Math.max(24, ta.scrollHeight)}px`;
  }

  function setHoverLine(idx, isHovered) {
    const box = el.boxesLayer.querySelector(`.line-box[data-idx="${idx}"]`);
    const row = el.linesEditor.querySelector(`.line-row[data-idx="${idx}"]`);
    if (box) box.classList.toggle("hovered", isHovered);
    if (row) row.classList.toggle("hovered", isHovered);
  }

  function focusLine(idx, scrollEditor) {
    state.activeLineIdx = idx;
    el.boxesLayer.querySelectorAll(".line-box").forEach((n) => {
      n.classList.toggle("active", Number(n.dataset.idx) === idx);
    });
    el.linesEditor.querySelectorAll(".line-row").forEach((n) => {
      n.classList.toggle("active", Number(n.dataset.idx) === idx);
    });
    if (scrollEditor && state.editorTab === "lines") {
      const row = el.linesEditor.querySelector(`.line-row[data-idx="${idx}"]`);
      if (row) {
        row.scrollIntoView({ behavior: "smooth", block: "center" });
        const ta = row.querySelector("textarea");
        if (ta) ta.focus({ preventScroll: true });
      }
    }
  }

  function updateStats(doc) {
    const txt = (doc?.text || "").trim();
    const linesCount = txt ? txt.split(/\r?\n/).filter((l) => l.trim()).length : 0;
    const wordsCount = txt ? txt.split(/\s+/).filter(Boolean).length : 0;
    const charsCount = txt.length;
    el.statsText.textContent = `Строк: ${linesCount} · Слов: ${wordsCount} · Символов: ${charsCount}`;
  }

  // Zoom & Pan
  function applyTransform() {
    el.canvasStage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    el.btnZoomFit.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function fitToViewport() {
    const imgW = el.scanImg.naturalWidth;
    const imgH = el.scanImg.naturalHeight;
    if (!imgW || !imgH) return;
    const rect = el.canvasViewport.getBoundingClientRect();
    const pad = 28;
    const scaleX = (rect.width - pad) / imgW;
    const scaleY = (rect.height - pad) / imgH;
    state.zoom = Math.max(0.1, Math.min(2.5, Math.min(scaleX, scaleY)));
    state.panX = 0;
    state.panY = 0;
    applyTransform();
  }

  function zoomBy(factor) {
    state.zoom = Math.max(0.15, Math.min(4.0, state.zoom * factor));
    applyTransform();
  }

  el.btnZoomIn.addEventListener("click", () => zoomBy(1.2));
  el.btnZoomOut.addEventListener("click", () => zoomBy(1 / 1.2));
  el.btnZoomFit.addEventListener("click", fitToViewport);

  el.canvasViewport.addEventListener(
    "wheel",
    (e) => {
      if (!getActiveDoc()) return;
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 1.12 : 1 / 1.12);
    },
    { passive: false }
  );

  // Panning + Crop rectangle drawing
  let isPanning = false;
  let panStartX = 0;
  let panStartY = 0;
  let isCropping = false;
  let cropStart = null;
  let cropRect = null;

  function setCropMode(enabled) {
    state.cropMode = enabled;
    el.btnCropMode.classList.toggle("active", enabled);
    el.cropBanner.classList.toggle("hidden", !enabled);
    el.canvasViewport.classList.toggle("crop-cursor", enabled);
    el.cropSelection.classList.add("hidden");
    const doc = getActiveDoc();
    if (doc) renderBoxes(doc);
  }

  el.btnCropMode.addEventListener("click", () => setCropMode(!state.cropMode));
  el.btnExitCrop.addEventListener("click", () => setCropMode(false));

  el.canvasViewport.addEventListener("mousedown", (e) => {
    if (e.button !== 0 || !getActiveDoc()) return;
    if (state.cropMode) {
      const rect = el.canvasStage.getBoundingClientRect();
      const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      isCropping = true;
      cropStart = { x, y };
      cropRect = { x1: x, y1: y, x2: x, y2: y };
      el.cropSelection.classList.remove("hidden");
      updateCropSelectionBox();
    } else {
      if (e.target.closest(".line-box")) return;
      isPanning = true;
      panStartX = e.clientX - state.panX;
      panStartY = e.clientY - state.panY;
      el.canvasViewport.classList.add("panning");
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (isPanning) {
      state.panX = e.clientX - panStartX;
      state.panY = e.clientY - panStartY;
      applyTransform();
    } else if (isCropping && cropStart) {
      const rect = el.canvasStage.getBoundingClientRect();
      const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      cropRect = {
        x1: Math.min(cropStart.x, x),
        y1: Math.min(cropStart.y, y),
        x2: Math.max(cropStart.x, x),
        y2: Math.max(cropStart.y, y),
      };
      updateCropSelectionBox();
    }
  });

  window.addEventListener("mouseup", () => {
    if (isPanning) {
      isPanning = false;
      el.canvasViewport.classList.remove("panning");
    }
    if (isCropping && cropRect) {
      isCropping = false;
      const w = cropRect.x2 - cropRect.x1;
      const h = cropRect.y2 - cropRect.y1;
      if (w > 0.01 && h > 0.01) {
        const bboxNorm = [
          Math.round(cropRect.y1 * 1000),
          Math.round(cropRect.x1 * 1000),
          Math.round(cropRect.y2 * 1000),
          Math.round(cropRect.x2 * 1000),
        ];
        recognizeCropBox(bboxNorm);
      }
      setCropMode(false);
    }
  });

  function updateCropSelectionBox() {
    if (!cropRect) return;
    el.cropSelection.style.left = `${cropRect.x1 * 100}%`;
    el.cropSelection.style.top = `${cropRect.y1 * 100}%`;
    el.cropSelection.style.width = `${(cropRect.x2 - cropRect.x1) * 100}%`;
    el.cropSelection.style.height = `${(cropRect.y2 - cropRect.y1) * 100}%`;
  }

  // Resizable split pane
  let isResizing = false;
  el.paneResizer.addEventListener("mousedown", () => {
    isResizing = true;
    el.paneResizer.classList.add("dragging");
  });
  window.addEventListener("mousemove", (e) => {
    if (!isResizing) return;
    const wbRect = el.workbench.getBoundingClientRect();
    const ratio = (e.clientX - wbRect.left) / wbRect.width;
    const clamped = Math.max(0.28, Math.min(0.75, ratio));
    el.viewerPane.style.flex = String(clamped);
    el.editorPane.style.flex = String(1 - clamped);
  });
  window.addEventListener("mouseup", () => {
    if (isResizing) {
      isResizing = false;
      el.paneResizer.classList.remove("dragging");
    }
  });

  // Toolbar & Editor actions
  el.btnToggleSidebar.addEventListener("click", () => {
    el.sidebar.classList.toggle("collapsed");
    setTimeout(fitToViewport, 210);
  });

  el.btnAddFiles.addEventListener("click", () => el.fileInput.click());
  el.btnEmptyPick.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", (e) => {
    addFiles(e.target.files);
    el.fileInput.value = "";
  });

  el.btnRecognize.addEventListener("click", () => recognizeDoc(getActiveDoc()));
  el.btnRunBatch.addEventListener("click", runBatchRecognition);
  el.btnRotate.addEventListener("click", rotateActiveDoc);

  el.btnToggleBoxes.addEventListener("click", () => {
    state.showBoxes = !state.showBoxes;
    el.btnToggleBoxes.classList.toggle("active", state.showBoxes);
    savePrefs();
    const doc = getActiveDoc();
    if (doc) renderBoxes(doc);
  });

  el.tabLines.addEventListener("click", () => {
    state.editorTab = "lines";
    savePrefs();
    const doc = getActiveDoc();
    if (doc) renderEditor(doc);
  });

  el.tabPlain.addEventListener("click", () => {
    state.editorTab = "plain";
    savePrefs();
    const doc = getActiveDoc();
    if (doc) renderEditor(doc);
  });

  el.plainEditor.addEventListener("input", () => {
    const doc = getActiveDoc();
    if (!doc) return;
    doc.text = el.plainEditor.value;
    const split = doc.text.split("\n");
    if (doc.lines.length === split.length) {
      doc.lines.forEach((ln, i) => { ln.text = split[i]; });
    }
    updateStats(doc);
    scheduleSaveDoc(doc);
  });

  el.btnCopy.addEventListener("click", async () => {
    const doc = getActiveDoc();
    if (!doc || !doc.text.trim()) return;
    try {
      await navigator.clipboard.writeText(doc.text);
      toast("Текст скопирован в буфер обмена", "success");
    } catch (_) {
      toast("Не удалось скопировать", "error");
    }
  });

  function downloadTextFile(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 100);
  }

  el.btnDownload.addEventListener("click", () => {
    const doc = getActiveDoc();
    if (!doc || !doc.text.trim()) return;
    const base = doc.name.replace(/\.[^.]+$/, "");
    downloadTextFile(`${base}.txt`, doc.text);
    toast(`Сохранён файл ${base}.txt`, "success");
  });

  el.btnExportAll.addEventListener("click", () => {
    const done = state.docs.filter((d) => d.status === "done" && d.text.trim());
    if (!done.length) return;
    const combined = done.map((d) => `=== ${d.name} ===\n${d.text}`).join("\n\n");
    downloadTextFile("recognized_all.txt", combined);
    toast(`Экспортировано документов: ${done.length}`, "success");
  });

  el.btnClearAll.addEventListener("click", () => {
    state.docs.forEach((d) => {
      if (d.sourceUrl && d.sourceUrl.startsWith("blob:")) URL.revokeObjectURL(d.sourceUrl);
    });
    state.docs = [];
    state.activeId = null;
    clearDB();
    savePrefs();
    renderAll();
  });

  // Crop card buttons
  el.btnCropCopy.addEventListener("click", async () => {
    if (!state.lastCropText) return;
    await navigator.clipboard.writeText(state.lastCropText);
    toast("Фрагмент скопирован", "success");
  });
  el.btnCropAppend.addEventListener("click", () => {
    const doc = getActiveDoc();
    if (!doc || !state.lastCropText) return;
    const newLine = {
      text: state.lastCropText,
      boundingBox: state.lastCropBbox || [0, 0, 0, 0],
      wordsCount: state.lastCropText.split(/\s+/).filter(Boolean).length,
    };

    let insertIdx = doc.lines.length;
    if (state.activeLineIdx >= 0 && state.activeLineIdx < doc.lines.length) {
      insertIdx = state.activeLineIdx + 1;
    } else if (state.lastCropBbox && doc.lines.length > 0) {
      const cropMidY = (state.lastCropBbox[0] + state.lastCropBbox[2]) * 0.5;
      const foundIdx = doc.lines.findIndex((ln) => {
        const b = ln.boundingBox || [0, 0, 0, 0];
        return (b[0] + b[2]) * 0.5 > cropMidY;
      });
      if (foundIdx !== -1) insertIdx = foundIdx;
    }

    doc.lines.splice(insertIdx, 0, newLine);
    doc.text = doc.lines.map((x) => x.text).join("\n");
    if (doc.status === "idle") doc.status = "done";
    state.editorTab = "lines";
    state.activeLineIdx = insertIdx;
    saveDocToDB(doc);
    savePrefs();
    renderAll();
    focusLine(insertIdx, true);
    toast(`Фрагмент добавлен (строка ${insertIdx + 1}) — можно двигать ↑/↓ или мышкой`, "success");
  });
  el.btnCropClose.addEventListener("click", () => el.cropResultCard.classList.add("hidden"));

  // Confidence popover
  function setConf(val) {
    state.conf = Math.round(Number(val) * 100) / 100;
    el.confSlider.value = String(state.conf);
    el.confValue.textContent = state.conf.toFixed(2);
    el.settingsPopover.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.conf) - state.conf) < 0.001);
    });
    savePrefs();
  }

  el.btnSettings.addEventListener("click", (e) => {
    e.stopPropagation();
    el.settingsPopover.classList.toggle("hidden");
  });
  el.confSlider.addEventListener("input", (e) => setConf(e.target.value));
  el.settingsPopover.querySelectorAll(".preset-btn").forEach((b) => {
    b.addEventListener("click", () => setConf(b.dataset.conf));
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".popover-anchor")) el.settingsPopover.classList.add("hidden");
  });

  // Shortcuts modal
  el.btnShortcuts.addEventListener("click", () => el.shortcutsModal.classList.remove("hidden"));
  el.btnCloseShortcuts.addEventListener("click", () => el.shortcutsModal.classList.add("hidden"));
  el.shortcutsModal.addEventListener("click", (e) => {
    if (e.target === el.shortcutsModal) el.shortcutsModal.classList.add("hidden");
  });

  // Drag & Drop anywhere on window
  let dragDepth = 0;
  function isFileDrag(e) {
    return dragLineIdx === -1 && e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  }
  window.addEventListener("dragenter", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    dragDepth++;
    el.dragOverlay.classList.remove("hidden");
    el.dropCard.classList.add("drag-over");
  });
  window.addEventListener("dragover", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
  });
  window.addEventListener("dragleave", (e) => {
    if (!isFileDrag(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      el.dragOverlay.classList.add("hidden");
      el.dropCard.classList.remove("drag-over");
    }
  });
  window.addEventListener("drop", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    dragDepth = 0;
    el.dragOverlay.classList.add("hidden");
    el.dropCard.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      addFiles(e.dataTransfer.files);
    }
  });

  // Paste image from clipboard (Ctrl+V)
  window.addEventListener("paste", (e) => {
    if (document.activeElement && (document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "INPUT")) {
      return;
    }
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const files = [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) addFiles(files);
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    const typing = document.activeElement && (document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "INPUT");
    if (e.key === "Escape") {
      if (state.cropMode) setCropMode(false);
      el.shortcutsModal.classList.add("hidden");
      el.settingsPopover.classList.add("hidden");
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      recognizeDoc(getActiveDoc());
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "c") {
      e.preventDefault();
      el.btnCopy.click();
      return;
    }
    if (typing) return;

    if (e.code === "Space" && getActiveDoc()) {
      e.preventDefault();
      el.btnToggleBoxes.click();
      return;
    }

    const k = e.key.toLowerCase();
    if (k === "r") rotateActiveDoc();
    else if (k === "c" && getActiveDoc()) setCropMode(!state.cropMode);
    else if (k === "b") el.btnToggleSidebar.click();
    else if (k === "0" && getActiveDoc()) fitToViewport();
    else if (e.key === "?") el.shortcutsModal.classList.toggle("hidden");
  });

  window.addEventListener("resize", () => {
    if (getActiveDoc()) fitToViewport();
  });

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  restoreSession();
})();
