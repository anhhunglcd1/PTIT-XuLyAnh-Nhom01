const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });
const formatNumber = (value) => value == null ? "—" : number.format(value);

const video = {
  source: null, result: null, job: null, progress: null, uploading: false,
  starting: false, stopping: false, stage: "original", frame: 0,
  player: null, playback: null, seek: null, scrubTimer: null, presentation: null, objectUrl: null, upload: null,
  activeMethod: null, outputMethod: null, activeModel: null, outputModel: null,
};
const image = {
  file: null, localUrl: null, result: null, busy: false, stage: "original",
  activeMethod: null, outputMethod: null, activeModel: null, outputModel: null,
};
const resultsById = new Map();
const videoMetrics = new Map();
const emptyStates = {};
const activeInlinePlayers = new Map();
let resultsError = "";
let evaluationBusy = false;

const methods = { FrameDiff: "Frame Differencing", MOG2: "MOG2", AI: "AI" };
const stages = {
  original: "Gốc", gray: "Ảnh xám", clahe: "CLAHE", filtered: "Gaussian Blur", mask: "Mặt nạ nhị phân",
  erosion: "Erosion", dilation: "Dilation", opened: "Opening", cleaned: "Closing",
  annotated: "Kết quả phát hiện",
};
const classicMethodDefaults = { video: "both", image: "otsu" };

function make(tag, content, className) {
  const element = document.createElement(tag);
  if (content != null) element.textContent = content;
  if (className) element.className = className;
  return element;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const error = new Error(data?.error || "Không thể kết nối với ứng dụng Python. Hãy thử lại.");
    error.status = response.status;
    throw error;
  }
  return data;
}

function status(mode, message, type = "") {
  const element = byId(`${mode}-status`);
  if (element.textContent !== message) element.textContent = message;
  element.dataset.status = type;
}

function showView(name) {
  const current = document.querySelector("[data-panel]:not([hidden])")?.dataset.panel;
  for (const panel of document.querySelectorAll("[data-panel]")) {
    panel.hidden = panel.dataset.panel !== name;
  }
  for (const link of document.querySelectorAll("[data-navigation] [data-view]")) {
    if (link.dataset.view === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (name !== "video") stopPlayback();
  if (name === "video") renderVideoPreview();
  if (name === "stats") renderStats();
  if (name === "results") renderResults();
  if (name !== current) {
    stopInlinePlayers();
    window.scrollTo(0, 0);
  }
}

function downloadLink(label, url) {
  const link = make("a", label, "download-link");
  link.href = url;
  link.download = "";
  return link;
}

function usesAi(method) {
  return method === "ai" || method === "yolo";
}

function configuredModelId(form) {
  const method = form.elements.method;
  const picker = form.elements.model_id;
  if (method.value === "yolo" && picker && !picker.disabled) return picker.value;
  return method.selectedOptions[0]?.dataset.modelId || "";
}

function setStageButtons(mode, selected, available) {
  const form = byId(`${mode}-form`);
  const configuredMethod = form.elements.method.value;
  const classic = !usesAi(configuredMethod);
  for (const button of document.querySelectorAll(`[data-${mode}-stage]`)) {
    const stage = button.dataset[`${mode}Stage`];
    const ready = available.has(stage);
    button.setAttribute("aria-pressed", String(stage === selected));
    button.disabled = !ready;
    button.hidden = !classic && !ready && stage !== "original" && stage !== "annotated";
  }

  const state = mode === "video" ? video : image;
  const busy = mode === "video" ? state.starting || state.job : state.busy;
  const configuredModel = configuredModelId(form);
  const claheEnabled = classic && Boolean(form.elements.use_clahe?.checked);
  const hasClahe = available.has("clahe");
  const priorResult = state.result && (state.outputMethod !== configuredMethod ||
    (classic && claheEnabled !== hasClahe) || (configuredModel && state.outputModel !== configuredModel));
  const help = byId(`${mode}-stage-help`);
  const includeClahe = "Bật CLAHE và chạy lại để xem bước tăng tương phản.";
  let message;
  if (busy && state.activeMethod && (state.activeMethod !== configuredMethod ||
    (configuredModel && state.activeModel !== configuredModel))) {
    message = "Đang xử lý với phương pháp đã chọn khi bắt đầu. Thiết lập mới áp dụng cho lượt tiếp theo.";
  } else if (priorResult && !busy) {
    message = "Đang xem các bước của lượt trước. Bấm Bắt đầu để áp dụng thiết lập mới.";
  } else if (busy && classic) {
    message = "Các bước xem trước sẽ mở khi quá trình xử lý tạo ra kết quả.";
  } else if (!classic) {
    message = "Chọn “Dùng OpenCV” để xem các bước xử lý như Gaussian Blur và hình thái.";
  } else if (available.has("filtered")) {
    message = hasClahe ? "Chọn một bước để xem ảnh tương ứng." : `Chọn một bước để xem. ${includeClahe}`;
  } else {
    const hasInput = mode === "video" ? video.source : image.file;
    message = hasInput ? "Bấm Bắt đầu để xem từng bước OpenCV." : "Chọn tệp và bấm Bắt đầu để xem từng bước OpenCV.";
    if (!claheEnabled) message += " Bật CLAHE trong Thiết lập nếu muốn xem bước tăng tương phản.";
  }
  if (selected === "mask" && available.has("mask")) {
    const method = mode === "video" ? selectedVideoMethod()?.label || video.progress?.method_label : image.result?.method;
    if (method) {
      const description = mode === "video" ? "Mặt nạ chuyển động" : "Ảnh nhị phân";
      const detail = `${description} theo ${method}.`;
      message = busy || priorResult ? `${detail} ${message}` : hasClahe ? detail : `${detail} ${includeClahe}`;
    }
  }
  if (mode === "video" && video.player?.stream_url && selected !== "original" && selected !== "annotated") {
    message += " Dùng Phát hoặc thanh khung hình để xem bước này theo thời gian.";
  }
  if (help && help.textContent !== message) help.textContent = message;
}

function dimensions(info) {
  return info ? `${formatNumber(info.width)} × ${formatNumber(info.height)}` : "";
}

function duration(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return "";
  const minutes = Math.floor(seconds / 60);
  const wholeSeconds = Math.floor(seconds % 60);
  if (minutes) return `${minutes}:${String(wholeSeconds).padStart(2, "0")}`;
  return `${formatNumber(seconds)} giây`;
}

function frameUrl(url, index) {
  if (!url) return null;
  const page = new URL(url, location.href);
  page.searchParams.set("index", index);
  return page.href;
}

function positionLine() {
  const line = byId("video-line");
  const media = byId("video-media");
  const viewport = byId("video-preview");
  const bounds = media.getBoundingClientRect();
  const info = video.source?.info;
  const show = info && video.stage === "original" && !video.job && !video.starting && bounds.width > 0 && bounds.height > 0;
  line.hidden = !show;
  if (!show) return;

  const previewBounds = viewport.getBoundingClientRect();
  const scale = Math.min(bounds.width / info.width, bounds.height / info.height);
  const percent = Number(byId("video-form").elements.line_percent.value) / 100;
  const width = info.width * scale;
  const height = info.height * scale;
  line.style.left = `${bounds.left - previewBounds.left - viewport.clientLeft + (bounds.width - width) / 2 + percent * width}px`;
  line.style.top = `${bounds.top - previewBounds.top - viewport.clientTop + (bounds.height - height) / 2}px`;
  line.style.height = `${height}px`;
}

function previewImage(mode, url, alt) {
  const media = byId(`${mode}-media`);
  const placeholder = byId(`${mode}-placeholder`);
  if (placeholder) placeholder.hidden = Boolean(url);
  media.hidden = !url;
  if (!url) {
    media.querySelector("img")?.removeAttribute("src");
    media.replaceChildren();
    return null;
  }

  let element = media.querySelector("img");
  if (!element) {
    element = make("img", null, "preview-image");
    element.addEventListener("load", positionLine);
    media.replaceChildren(element);
  }
  element.alt = alt;
  if (element.getAttribute("src") !== url) element.src = url;
  return element;
}

function selectedVideoMethod() {
  const selected = byId("video-method-results").value;
  return video.result?.methods.find((method) => method.method === selected) || video.result?.methods[0];
}

function updatePlayback(player) {
  video.player = player;
  const controls = byId("video-playback");
  const scrub = byId("video-scrub");
  const play = byId("video-play");
  const total = player?.info?.total_frames || 0;
  const maxFrame = total ? total - 1 : video.frame;
  if (total) video.frame = Math.min(video.frame, maxFrame);
  const frameLabel = `${formatNumber(video.frame)}${total ? ` / ${formatNumber(maxFrame)}` : ""}`;
  if (controls) controls.hidden = !player?.frame_url && !player?.stream_url;
  if (scrub) {
    scrub.max = maxFrame;
    scrub.value = video.frame;
    scrub.disabled = !player?.frame_url || total < 2;
    scrub.setAttribute("aria-valuetext", `Khung hình ${frameLabel}`);
  }
  if (play) {
    play.disabled = !player?.stream_url;
    const label = video.playback ? "Tạm dừng" : "Phát";
    const labelElement = play.querySelector("[data-play-label]");
    if (labelElement && labelElement.textContent !== label) labelElement.textContent = label;
    const accessibleLabel = [label, stages[video.stage], player?.methodLabel].filter(Boolean).join(" · ");
    if (play.getAttribute("aria-label") !== accessibleLabel) play.setAttribute("aria-label", accessibleLabel);
    const pressed = String(Boolean(video.playback));
    if (play.getAttribute("aria-pressed") !== pressed) play.setAttribute("aria-pressed", pressed);
  }
  const position = byId("video-frame-number");
  if (position && position.textContent !== frameLabel) position.textContent = frameLabel;
}

function playbackStatus(message = "") {
  const element = byId("video-playback-status");
  if (!element) return;
  if (element.textContent !== message) element.textContent = message;
  if (element.hidden !== !message) element.hidden = !message;
}

function videoStagePlayer(method, views) {
  if (video.job || video.starting) return null;
  if (video.stage === "original" && video.source) {
    return {
      ...video.source, key: video.source.frame_url, still: views.original || video.source.preview_url,
      stillFrame: views.original ? method?.preview_frame ?? 0 : 0,
    };
  }
  if (!method) return null;
  const replay = video.stage === "annotated" ? method : method.stage_playback?.[video.stage];
  if (!replay?.frame_url && !replay?.stream_url) return null;
  return {
    frame_url: replay.frame_url, stream_url: replay.stream_url, key: replay.frame_url || replay.stream_url,
    still: views[video.stage], stillFrame: method.preview_frame,
    info: method.info || video.result.info, methodLabel: method.label,
  };
}

function showVideoFrame(url, player = null, index = null, objectUrl = null) {
  previewImage("video", url, `Video · ${stages[video.stage]}`);
  video.presentation = url && index !== null ? { key: player?.key, index } : null;
  if (video.objectUrl && video.objectUrl !== objectUrl) URL.revokeObjectURL(video.objectUrl);
  video.objectUrl = objectUrl;
}

function presentVideoJpeg(jpeg, player, index) {
  const url = URL.createObjectURL(jpeg);
  showVideoFrame(url, player, index, url);
  refreshVideoFrameCounts();
}

function cancelVideoSeek() {
  video.seek?.controller.abort();
  video.seek = null;
}

async function seekVideoFrame(player) {
  const index = video.frame;
  if (video.seek?.key === player.key && video.seek.index === index) return;
  cancelVideoSeek();
  const operation = { controller: new AbortController(), key: player.key, index };
  video.seek = operation;
  playbackStatus(`Đang chuẩn bị khung hình ${formatNumber(index)}…`);
  try {
    const response = await fetch(frameUrl(player.frame_url, index), { signal: operation.controller.signal });
    if (!response.ok) throw new Error("Không tải được khung hình.");
    const jpeg = await response.blob();
    if (video.seek !== operation) return;
    presentVideoJpeg(jpeg, player, index);
    playbackStatus();
  } catch {
    if (video.seek !== operation) return;
    video.frame = video.presentation?.index ?? player.stillFrame ?? 0;
    updatePlayback(player);
    playbackStatus("Không tải được khung hình. Hãy thử lại.");
  } finally {
    if (video.seek === operation) video.seek = null;
  }
}

function renderVideoPreview() {
  const method = selectedVideoMethod();
  const views = method?.stages || video.progress?.stages || {};
  if (video.stage !== "original" && !views[video.stage]) {
    stopPlayback(false);
    video.stage = "original";
  }
  const player = videoStagePlayer(method, views);
  updatePlayback(player);
  if (!video.playback) {
    const presented = video.presentation;
    if (!player) {
      cancelVideoSeek();
      playbackStatus();
      showVideoFrame(views[video.stage] || (video.stage === "original" && video.source?.preview_url), null, method?.preview_frame ?? null);
    } else if (!presented || presented.key !== player.key || presented.index !== video.frame) {
      if (player.still && (video.frame === player.stillFrame || !player.frame_url)) {
        cancelVideoSeek();
        playbackStatus();
        showVideoFrame(player.still, player, player.stillFrame);
      } else {
        if (presented?.key !== player.key && player.still) showVideoFrame(player.still, player, player.stillFrame);
        if (player.frame_url) seekVideoFrame(player);
      }
    }
  }
  const available = new Set(Object.keys(views));
  if (video.source || method?.stages?.original || !video.progress?.stages) available.add("original");
  setStageButtons("video", video.stage, available);
  refreshVideoFrameCounts();
  positionLine();
}

async function* replayFrames(response) {
  if (!response.ok || !response.body) throw new Error("Không mở được luồng video.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let remaining = new Uint8Array();
  let jpegSize = 0;
  let frameIndex;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const bytes = new Uint8Array(remaining.length + value.length);
      bytes.set(remaining);
      bytes.set(value, remaining.length);
      remaining = bytes;

      while (remaining.length) {
        if (!jpegSize) {
          // Luồng MJPEG của Python ghi Content-Length cho từng ảnh JPEG.
          let end = 0;
          while (end + 3 < remaining.length && !(remaining[end] === 13 && remaining[end + 1] === 10
            && remaining[end + 2] === 13 && remaining[end + 3] === 10)) end++;
          if (end + 3 >= remaining.length) {
            if (end > 4096) throw new Error("Tiêu đề luồng video không hợp lệ.");
            break;
          }
          const header = decoder.decode(remaining.subarray(0, end));
          const length = /^Content-Length:[ \t]*(\d+)\r?$/im.exec(header);
          const index = /^X-Frame-Index:[ \t]*(\d+)\r?$/im.exec(header);
          jpegSize = Number(length?.[1]);
          if (!jpegSize) throw new Error("Luồng video thiếu dữ liệu khung hình.");
          frameIndex = index ? Number(index[1]) : undefined;
          remaining = remaining.subarray(end + 4);
        }
        if (remaining.length < jpegSize) break;
        yield { jpeg: new Blob([remaining.subarray(0, jpegSize)], { type: "image/jpeg" }), frameIndex };
        remaining = remaining.subarray(jpegSize);
        jpegSize = 0;
      }
    }
    if (jpegSize) throw new Error("Luồng video bị gián đoạn.");
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function stopPlayback(refresh = true) {
  clearTimeout(video.scrubTimer);
  cancelVideoSeek();
  video.playback?.abort();
  video.playback = null;
  playbackStatus();
  if (!refresh) return;
  const presented = video.presentation;
  if (presented && presented.key === video.player?.key) video.frame = presented.index;
  updatePlayback(video.player);
}

async function playVideo() {
  if (video.playback) {
    stopPlayback();
    return;
  }
  const player = video.player;
  if (!player?.stream_url) return;
  stopInlinePlayers();
  clearTimeout(video.scrubTimer);
  cancelVideoSeek();
  const total = player.info?.total_frames;
  const start = total && video.frame >= total - 1 ? 0 : video.frame;
  const operation = new AbortController();
  video.playback = operation;
  playbackStatus("Đang chuẩn bị phát video…");
  updatePlayback(player);

  try {
    const response = await fetch(frameUrl(player.stream_url, start), { signal: operation.signal });
    let index = start;
    for await (const { jpeg, frameIndex } of replayFrames(response)) {
      if (video.playback !== operation) return;
      index = frameIndex ?? index;
      presentVideoJpeg(jpeg, player, index);
      video.frame = index++;
      updatePlayback(player);
      playbackStatus();
    }
    if (video.playback !== operation) return;
    if (index === start) throw new Error("Video không có khung hình.");
    stopPlayback();
  } catch {
    if (video.playback !== operation) return;
    stopPlayback();
    playbackStatus("Không phát được bước này. Hãy thử lại hoặc chọn một khung hình khác.");
  }
}

function setVideoStage(stage) {
  if (video.stage === stage) return;
  stopPlayback(false);
  video.stage = stage;
  renderVideoPreview();
}

function syncVideoControls() {
  const processing = Boolean(video.job) || video.starting;
  byId("video-run").disabled = processing || video.uploading || !video.source;
  byId("video-stop").disabled = !video.job || video.stopping;
  byId("video-file").disabled = processing;
  for (const button of document.querySelectorAll('[data-pick="video"]')) button.disabled = processing;
}

function renderVideoProgress(detail) {
  const bar = byId("video-progress");
  if (detail?.fraction == null && detail && !["done", "cancelled", "error"].includes(detail.status)) {
    bar.removeAttribute("value");
  } else {
    bar.max = 100;
    bar.value = Math.round((detail?.fraction || 0) * 100);
  }
  const label = byId("video-progress-value");
  if (label) label.textContent = bar.hasAttribute("value") ? `${bar.value}%` : "…";
  showVideoCounts(detail);
}

function showVideoCounts(detail, frame) {
  const output = byId("video-detections");
  const crossings = byId("video-crossings");
  const labels = [
    [output, detail?.detected, "Số vùng phát hiện", frame == null ? "Ở khung hình hiện tại" : `Ở khung hình ${formatNumber(frame)}`],
    [crossings, detail?.counted, "Số ID đã qua vạch", frame == null ? "Mỗi ID được tính tối đa một lần" : `Lũy kế đến khung ${formatNumber(frame)}`],
  ];
  for (const [metric, value, description, caption] of labels) {
    const text = formatNumber(value);
    const name = `${description}. ${caption}`;
    if (metric.textContent !== text) metric.textContent = text;
    if (metric.getAttribute("aria-label") !== name) metric.setAttribute("aria-label", name);
    if (metric.nextElementSibling && metric.nextElementSibling.textContent !== caption) metric.nextElementSibling.textContent = caption;
  }
}

function methodMetrics(method) {
  const url = method.csv_url;
  if (!url) return null;
  if (videoMetrics.has(url)) return videoMetrics.get(url);

  const entry = { data: null };
  videoMetrics.set(url, entry);
  entry.ready = fetch(url).then(async (response) => {
    if (!response.ok) return null;
    const lines = (await response.text()).trim().split(/\r?\n/);
    if (lines[0] !== "Frame,Time,Detected,Counted") return null;
    const first = method.first_frame || 0;
    const length = method.analyzed_frames ?? lines.length - 1;
    const detected = new Int32Array(length).fill(-1);
    const counted = new Int32Array(length).fill(-1);
    let peak = 0;
    let positive = 0;
    for (let row = 1; row < lines.length; row++) {
      const [frame, , found, crossed] = lines[row].split(",").map(Number);
      const index = frame - first;
      if (!Number.isInteger(index) || index < 0 || index >= length || !Number.isInteger(found) || !Number.isInteger(crossed)) continue;
      detected[index] = found;
      counted[index] = crossed;
      peak = Math.max(peak, found);
      if (found > 0) positive++;
    }
    return { first, detected, counted, peak, positive };
  }).catch(() => null).then((data) => {
    entry.data = data;
    if (selectedVideoMethod()?.csv_url === url) refreshVideoFrameCounts();
    return data;
  });
  return entry;
}

function refreshVideoFrameCounts() {
  const method = selectedVideoMethod();
  const frame = video.presentation?.index;
  if (!method || frame == null) return;
  const data = methodMetrics(method)?.data;
  if (data) {
    const index = frame - data.first;
    const detected = data.detected[index];
    const counted = data.counted[index];
    showVideoCounts(detected >= 0 && counted >= 0 ? { detected, counted } : null, frame);
  } else {
    const finalFrame = method.info?.total_frames - 1;
    showVideoCounts(frame === finalFrame ? method : null, frame);
  }
}

function updateVideoMethodOptions() {
  const select = byId("video-method-results");
  const methodList = video.result?.methods || [];
  select.replaceChildren(...methodList.map((method) => {
    const option = make("option", method.label || methods[method.method] || method.method);
    option.value = method.method;
    return option;
  }));
  select.hidden = methodList.length < 2;
  const wrapper = byId("video-method-select");
  if (wrapper) wrapper.hidden = select.hidden;
}

async function chooseVideo(file) {
  if (!file || video.job || video.starting) return;
  stopPlayback(false);
  video.upload?.abort();
  const upload = new AbortController();
  video.upload = upload;
  video.uploading = true;
  video.source = null;
  video.result = null;
  video.progress = null;
  video.frame = 0;
  video.stage = "original";
  byId("video-file-name").textContent = file.name;
  byId("video-metadata").textContent = "";
  renderInlineResult("video", null);
  updateVideoMethodOptions();
  renderVideoProgress(null);
  renderVideoPreview();
  syncVideoControls();

  try {
    if (!/\.(mp4|avi|mov)$/i.test(file.name)) throw new Error("Hãy chọn video MP4, AVI hoặc MOV.");
    status("video", "Đang đọc video…");
    const form = new FormData();
    form.set("file", file);
    const source = await request("/api/video/source", { method: "POST", body: form, signal: upload.signal });
    if (video.upload !== upload) return;
    video.source = source;
    byId("video-metadata").textContent = [dimensions(source.info), `${formatNumber(source.info.fps)} FPS`, duration(source.info.duration)].filter(Boolean).join(" · ");
    renderVideoPreview();
    status("video", "Video sẵn sàng để phân tích.", "ready");
  } catch (error) {
    if (video.upload === upload) status("video", error.message, "error");
  } finally {
    if (video.upload === upload) {
      video.upload = null;
      video.uploading = false;
      syncVideoControls();
    }
  }
}

function formSettings(form) {
  const settings = new FormData(form);
  settings.delete("file");
  const modelId = configuredModelId(form);
  if (modelId) settings.set("model_id", modelId);
  else settings.delete("model_id");
  return settings;
}

function syncMethodSettings(mode) {
  const form = byId(`${mode}-form`);
  const method = form.elements.method.value;
  const useAI = usesAi(method);
  for (const field of form.querySelectorAll("[data-ai-classic], [data-ai-thresholds]")) {
    field.hidden = useAI;
    for (const input of field.querySelectorAll("input, select")) input.disabled = useAI;
  }
  for (const button of document.querySelectorAll(`[data-classic-mode="${mode}"]`)) button.hidden = !useAI;
  if (mode === "video") {
    const modelField = byId("video-model-field");
    const model = form.elements.model_id;
    modelField.hidden = method !== "yolo" || model.options.length < 2;
    model.disabled = modelField.hidden;
    renderVideoPreview();
  } else renderImagePreview();
}

async function processVideo(event) {
  event.preventDefault();
  if (!video.source || video.uploading || video.starting || video.job) return;
  const settings = formSettings(event.currentTarget);
  settings.set("source_id", video.source.id);
  stopPlayback(false);
  video.activeMethod = settings.get("method");
  video.activeModel = settings.get("model_id");
  video.starting = true;
  video.result = null;
  video.progress = null;
  video.frame = 0;
  video.stage = "original";
  syncVideoControls();
  updateVideoMethodOptions();
  renderInlineResult("video", null);
  renderVideoPreview();
  renderVideoProgress(null);
  status("video", "Đang gửi yêu cầu xử lý…");

  try {
    const job = await request("/api/video", { method: "POST", body: settings });
    video.job = job.id;
    pollVideo(job.id);
  } catch (error) {
    status("video", error.message, "error");
  } finally {
    video.starting = false;
    renderVideoPreview();
    syncVideoControls();
  }
}

async function pollVideo(id) {
  let detail;
  try {
    detail = await request(`/api/jobs/${encodeURIComponent(id)}`);
  } catch (error) {
    if (video.job !== id) return;
    if (error.status !== 404) {
      status("video", "Đang kết nối lại để cập nhật tiến độ…", "error");
      setTimeout(() => pollVideo(id), 1600);
      return;
    }
    detail = { status: "error", error: error.message };
  }
  if (video.job !== id) return;
  video.progress = detail;
  renderVideoProgress(detail);

  if (detail.status === "done") {
    stopPlayback(false);
    video.result = detail.result;
    video.outputMethod = video.activeMethod;
    video.outputModel = detail.result.model_id || video.activeModel;
    updateVideoMethodOptions();
    const method = selectedVideoMethod();
    video.frame = method?.preview_frame || 0;
    renderInlineResult("video", detail.result);
    recordResult(detail.result);
    status("video", "Đã xử lý xong. Kết quả hiển thị bên dưới.", "ready");
  } else if (["cancelled", "error"].includes(detail.status)) {
    video.progress = null;
    video.stage = "original";
    video.frame = 0;
    const message = detail.status === "cancelled" ? "Đã dừng xử lý video." : detail.error || "Quá trình xử lý video gặp lỗi.";
    status("video", message, detail.status === "error" ? "error" : "");
  } else {
    const label = detail.method_label || methods[detail.method] || detail.method;
    const action = detail.initializing && detail.method !== "AI" ? "Đang khởi tạo nền" : "Đang phân tích";
    const frames = detail.frames_read == null ? "" : ` · ${formatNumber(detail.frames_read)}${detail.total_frames ? ` / ${formatNumber(detail.total_frames)}` : ""} khung`;
    let message = label ? `${action} · ${label}${frames}` : "Đang chuẩn bị video…";
    if (detail.reporting) message = "Đang chuẩn bị kết quả…";
    if (video.stopping) message = "Đang dừng xử lý…";
    status("video", message);
    renderVideoPreview();
    setTimeout(() => pollVideo(id), 650);
    return;
  }
  video.job = null;
  video.stopping = false;
  renderVideoPreview();
  syncVideoControls();
}

async function cancelVideo() {
  const id = video.job;
  if (!id || video.stopping) return;
  video.stopping = true;
  syncVideoControls();
  status("video", "Đang dừng xử lý…");
  try {
    await request(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
  } catch (error) {
    if (video.job === id) {
      video.stopping = false;
      syncVideoControls();
      status("video", error.message, "error");
    }
  }
}

function renderImagePreview() {
  const views = image.result?.stages || {};
  const url = views[image.stage] || (image.stage === "original" ? image.localUrl : null);
  const element = previewImage("image", url, stages[image.stage]);
  if (element && !image.result) {
    element.onload = () => {
      byId("image-metadata").textContent = dimensions({ width: element.naturalWidth, height: element.naturalHeight });
    };
    element.onerror = () => status("image", "Không đọc được ảnh. Hãy chọn ảnh JPG hoặc PNG hợp lệ.", "error");
  } else if (element) {
    element.onload = null;
    element.onerror = null;
  }
  setStageButtons("image", image.stage, new Set(["original", ...Object.keys(views)]));
}

function chooseImage(file) {
  if (!file || image.busy) return;
  if (image.localUrl) URL.revokeObjectURL(image.localUrl);
  image.file = null;
  image.localUrl = null;
  image.result = null;
  image.stage = "original";
  byId("image-file-name").textContent = file.name;
  byId("image-metadata").textContent = "";
  byId("image-detections").textContent = "—";
  renderInlineResult("image", null);

  if (/\.(jpe?g|png)$/i.test(file.name)) {
    image.file = file;
    image.localUrl = URL.createObjectURL(file);
    status("image", "Ảnh sẵn sàng để phân tích.", "ready");
  } else {
    status("image", "Hãy chọn ảnh JPG, JPEG hoặc PNG.", "error");
  }
  byId("image-run").disabled = !image.file;
  renderImagePreview();
}

async function processImage(event) {
  event.preventDefault();
  if (!image.file || image.busy) return;
  const settings = formSettings(event.currentTarget);
  settings.set("file", image.file);
  image.activeMethod = settings.get("method");
  image.activeModel = settings.get("model_id");
  image.busy = true;
  byId("image-run").disabled = true;
  byId("image-file").disabled = true;
  for (const button of document.querySelectorAll('[data-pick="image"]')) button.disabled = true;
  renderInlineResult("image", null);
  renderImagePreview();
  status("image", usesAi(image.activeMethod) ? "Đang nhận diện bằng AI…" : "Đang phân đoạn ảnh…");

  try {
    const result = await request("/api/image", { method: "POST", body: settings });
    image.result = result;
    image.outputMethod = settings.get("method");
    image.outputModel = result.model_id || image.activeModel;
    byId("image-metadata").textContent = dimensions(result.info);
    byId("image-detections").textContent = formatNumber(result.count);
    if (!result.stages?.[image.stage]) image.stage = "original";
    renderImagePreview();
    renderInlineResult("image", result);
    recordResult(result);
    status("image", "Đã xử lý xong. Kết quả hiển thị bên dưới.", "ready");
  } catch (error) {
    status("image", error.message, "error");
  } finally {
    image.busy = false;
    renderImagePreview();
    byId("image-run").disabled = false;
    byId("image-file").disabled = false;
    for (const button of document.querySelectorAll('[data-pick="image"]')) button.disabled = false;
  }
}

function orderedResults() {
  return [...resultsById.values()];
}

function setEvaluationOptions(preferredId) {
  const select = byId("eval-job");
  const previousId = select.value;
  const selected = evaluationBusy ? previousId : preferredId || previousId;
  const jobs = orderedResults().filter((result) => result.kind === "image" || result.kind === "video");
  const empty = make("option", jobs.length ? "Chọn lượt xử lý" : "Chưa có lượt xử lý");
  empty.value = "";
  empty.disabled = true;
  select.replaceChildren(empty);
  for (const [kind, label] of [["image", "Ảnh đã xử lý"], ["video", "Video đã xử lý"]]) {
    const records = jobs.filter((job) => job.kind === kind);
    if (!records.length) continue;
    const group = make("optgroup");
    group.label = label;
    for (const [index, job] of records.entries()) {
      const method = kind === "image" ? job.method :
        job.methods.map((entry) => entry.label || methods[entry.method] || entry.method).join(" + ");
      const option = make("option", `${job.source} · ${method} · Lượt ${records.length - index}`);
      option.value = job.id;
      group.append(option);
    }
    select.append(group);
  }
  select.value = jobs.some((job) => job.id === selected) ? selected : jobs[0]?.id || "";
  if (previousId !== select.value) resetEvaluationInput();
  else syncEvaluationControls();
}

function manualImageCount() {
  const count = byId("eval-manual-count").valueAsNumber;
  return Number.isSafeInteger(count) && count >= 0 ? count : null;
}

function syncEvaluationControls() {
  const select = byId("eval-job");
  const result = resultsById.get(select.value);
  const isImage = result?.kind === "image";
  const isVideo = result?.kind === "video";
  const file = byId("eval-file");
  const submit = byId("eval-run");
  byId("eval-form").hidden = !result;
  byId("eval-image-field").hidden = !isImage;
  byId("eval-video-field").hidden = !isVideo;
  byId("eval-video-guide").hidden = !isVideo;
  select.disabled = evaluationBusy || !result;
  file.disabled = evaluationBusy || !isVideo;
  byId("eval-manual-count").disabled = evaluationBusy || !isImage;
  submit.textContent = isImage ? "Đối chiếu số đếm" : "Tính chỉ số";
  submit.disabled = evaluationBusy || !(isImage ? manualImageCount() !== null : isVideo && file.files.length);
}

function resetEvaluationInput() {
  const result = resultsById.get(byId("eval-job").value);
  byId("eval-file").value = "";
  byId("eval-manual-count").value = result?.kind === "image" ? result.evaluation?.manual_count ?? "" : "";
  status("eval", "");
  syncEvaluationControls();
}

function recordResult(result) {
  const remaining = [...resultsById.entries()].filter(([id]) => id !== result.id);
  resultsById.clear();
  resultsById.set(result.id, result);
  for (const [id, saved] of remaining) resultsById.set(id, saved);
  setEvaluationOptions(result.id);
  renderStats();
  renderResults();
}

function statsTable(headings, rows, label) {
  const wrapper = make("div", null, "stats-table-wrap");
  const table = make("table", null, "stats-table");
  table.setAttribute("aria-label", label);
  const head = table.createTHead().insertRow();
  for (const heading of headings) {
    const cell = make("th", heading);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    const method = make("th", cells[0]);
    method.scope = "row";
    row.append(method);
    for (const value of cells.slice(1)) row.insertCell().textContent = value;
  }
  wrapper.append(table);
  return wrapper;
}

function chart(url, description) {
  const figure = make("figure", null, "stats-chart");
  const img = make("img");
  img.loading = "lazy";
  img.src = url;
  img.alt = description;
  figure.append(img);
  return figure;
}

function stopInlinePlayers(container) {
  for (const [element, stop] of activeInlinePlayers) {
    if (!container || container.contains(element)) stop();
  }
}

function resultMedia(url, alt, info) {
  const holder = make("div", null, "inline-result-media");
  const preview = make("img");
  preview.alt = alt;
  preview.loading = "lazy";
  if (info?.width && info?.height) {
    preview.width = info.width;
    preview.height = info.height;
  }
  if (url) preview.src = url;
  holder.append(preview);
  return { holder, preview };
}

function resultMetrics(items) {
  const metrics = make("dl", null, "inline-result-metrics");
  for (const [label, value] of items) {
    const item = make("div");
    item.append(make("dt", label), make("dd", typeof value === "string" ? value : formatNumber(value)));
    metrics.append(item);
  }
  return metrics;
}

function videoResultMetrics(method) {
  const values = (data) => {
    const peak = method.peak_detected ?? data?.peak;
    const positive = method.frames_with_detections ?? data?.positive;
    const frames = positive == null ? null : `${formatNumber(positive)} / ${formatNumber(method.analyzed_frames)}`;
    return [
      ["Tổng ID qua vạch", method.counted],
      ["Phát hiện tối đa trong một khung", peak],
      ["Khung hình có phát hiện", frames],
      ["FPS xử lý", method.processing_fps],
    ];
  };
  const summary = resultMetrics(values());
  if (method.peak_detected == null || method.frames_with_detections == null) {
    methodMetrics(method)?.ready.then((data) => {
      if (data) summary.replaceChildren(...resultMetrics(values(data)).children);
    });
  }
  return summary;
}

function inlineVideoControls(preview, method, label) {
  const total = method.info?.total_frames || 1;
  const maxFrame = Math.max(0, total - 1);
  const sample = Math.min(maxFrame, method.preview_frame || 0);
  const fps = method.info?.fps;
  let frame = sample;
  let timer = null;
  let seek;

  const controls = make("div", null, "inline-result-controls");
  const play = make("button", "Phát video", "button button-secondary");
  play.type = "button";
  play.disabled = !method.stream_url;
  const scrub = make("input");
  scrub.type = "range";
  scrub.min = 0;
  scrub.max = maxFrame;
  scrub.disabled = !method.frame_url || maxFrame === 0;
  scrub.setAttribute("aria-label", `Khung hình · ${label}`);
  const position = make("span");
  controls.append(play, scrub, position);

  function updatePosition() {
    scrub.value = frame;
    position.textContent = `${formatNumber(frame)} / ${formatNumber(maxFrame)}`;
    scrub.setAttribute("aria-valuetext", `Khung ${position.textContent}`);
    play.textContent = timer ? "Tạm dừng" : "Phát video";
    play.setAttribute("aria-label", `${play.textContent} · ${label}`);
    play.setAttribute("aria-pressed", String(Boolean(timer)));
  }

  function showFrame() {
    const still = method.stages?.annotated;
    const url = frame === sample ? still || frameUrl(method.frame_url, frame) : frameUrl(method.frame_url, frame) || still;
    updatePosition();
    if (!url) return;
    preview.onerror = still && url !== still ? () => {
      preview.onerror = null;
      preview.src = still;
    } : null;
    preview.src = url;
  }

  function pause() {
    clearInterval(timer);
    timer = null;
    activeInlinePlayers.delete(preview);
    preview.removeAttribute("src");
    showFrame();
  }

  play.addEventListener("click", () => {
    if (timer) {
      pause();
      return;
    }
    clearTimeout(seek);
    stopPlayback();
    stopInlinePlayers();
    if (frame >= maxFrame) frame = 0;
    const startFrame = frame;
    const startTime = performance.now();
    preview.loading = "eager";
    preview.onerror = pause;
    preview.src = frameUrl(method.stream_url, startFrame);
    timer = setInterval(() => {
      if (!fps || !maxFrame) return;
      frame = Math.min(maxFrame, startFrame + Math.floor((performance.now() - startTime) * fps / 1000));
      if (frame >= maxFrame) pause();
      else updatePosition();
    }, 200);
    activeInlinePlayers.set(preview, pause);
    updatePosition();
  });

  scrub.addEventListener("input", () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
      activeInlinePlayers.delete(preview);
      preview.onerror = null;
      preview.removeAttribute("src");
    }
    frame = Number(scrub.value);
    updatePosition();
    clearTimeout(seek);
    seek = setTimeout(showFrame, 85);
  });

  updatePosition();
  return controls;
}

function resultContent(result, heading = "h3") {
  const grid = make("div", null, "inline-result-grid");
  const content = document.createDocumentFragment();
  content.append(grid);
  if (result.kind === "image") {
    const card = make("article", null, "inline-result-card");
    const { holder } = resultMedia(result.stages?.annotated, `Ảnh kết quả ${result.source}`, result.info);
    card.append(make(heading, result.method), holder, resultMetrics([["Vùng phát hiện", result.count]]));
    grid.append(card);
    return content;
  }

  for (const method of result.methods) {
    const label = method.label || methods[method.method] || method.method;
    const card = make("article", null, "inline-result-card");
    const { holder, preview } = resultMedia(method.stages?.annotated, `Khung hình kết quả · ${label}`, method.info || result.info);
    card.append(make(heading, label), holder);
    if (method.stream_url || method.frame_url) card.append(inlineVideoControls(preview, method, label));
    card.append(videoResultMetrics(method));
    grid.append(card);
  }
  if (result.chart_url) {
    const figure = chart(result.chart_url, "Biểu đồ số vùng phát hiện theo thời gian");
    figure.classList.add("inline-result-chart");
    content.append(figure);
  }
  return content;
}

function renderInlineResult(mode, result) {
  const container = byId(`${mode}-inline-results`);
  stopInlinePlayers(container);
  container.replaceChildren();
  container.hidden = !result;
  if (!result) return;

  const heading = make("div", null, "inline-results-heading");
  const title = make("div", null, "inline-results-title");
  title.append(make("h2", mode === "video" ? "Kết quả video" : "Kết quả ảnh"), make("p", result.source));
  heading.append(title);
  const hasPipeline = mode === "video" ? result.methods.some((method) => method.stages?.filtered) : result.stages?.filtered;
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  if (hasPipeline) {
    const pipeline = make("button", "Xem từng bước", "button button-secondary view-pipeline");
    pipeline.type = "button";
    pipeline.setAttribute("aria-controls", `${mode}-stages`);
    pipeline.addEventListener("click", () => {
      const steps = byId(`${mode}-stages`);
      const available = "button:not([hidden]):not(:disabled)";
      const active = steps.querySelector(`${available}[aria-pressed="true"]`) || steps.querySelector(available);
      active?.focus({ preventScroll: true });
      steps.scrollIntoView({ behavior: motion.matches ? "instant" : "smooth", block: "start" });
    });
    heading.append(pipeline);
  }
  container.append(heading, resultContent(result));
  requestAnimationFrame(() => {
    if (!container.isConnected || container.hidden || container.closest("[data-panel]").hidden) return;
    if (container.getBoundingClientRect().top > window.innerHeight - heading.offsetHeight) {
      const behavior = motion.matches ? "instant" : "smooth";
      container.scrollIntoView({ behavior, block: "start" });
    }
  });
}

function sampleFrames(result) {
  const details = make("details", null, "sample-frames");
  const grid = make("div", null, "sample-grid");
  details.append(make("summary", `Xem ${formatNumber(result.sample_frames.length)} khung hình mẫu`), grid);
  details.addEventListener("toggle", () => {
    if (!details.open || grid.childElementCount) return;
    for (const sample of result.sample_frames) {
      const label = `Khung ${formatNumber(sample.frame)}`;
      const link = make("a", null, "sample-frame");
      link.href = sample.url;
      link.target = "_blank";
      link.rel = "noopener";
      const img = make("img");
      img.loading = "lazy";
      img.src = sample.url;
      img.alt = "";
      link.append(img, make("span", label));
      grid.append(link);
    }
  });
  return details;
}

function renderImageStats(panel, result) {
  const metrics = [["Số phát hiện", result.count], ["Phương pháp", result.method]];
  if (result.evaluation?.kind === "image") {
    metrics.push(["Số đếm tay", result.evaluation.manual_count], ["Sai số tuyệt đối", result.evaluation.absolute_error]);
  }
  panel.replaceChildren(resultMetrics(metrics));
  const previews = make("div", null, "stats-image-previews");
  for (const [stage, label] of [["original", "Ảnh gốc"], ["annotated", "Ảnh kết quả"]]) {
    const url = result.stages?.[stage];
    if (!url) continue;
    const figure = make("figure");
    const link = make("a");
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener";
    const { holder } = resultMedia(url, `${label} · ${result.source}`, result.info);
    link.append(holder);
    figure.append(make("figcaption", label), link);
    previews.append(figure);
  }
  if (previews.childElementCount) panel.append(previews);
}

function renderStats() {
  const panel = byId("stats-content");
  const downloadPanel = byId("eval-downloads");
  const result = resultsById.get(byId("eval-job").value);
  downloadPanel?.replaceChildren();
  if (!result) {
    panel.replaceChildren(emptyStates.stats.cloneNode(true));
    return;
  }
  if (result.kind === "image") {
    renderImageStats(panel, result);
    return;
  }

  const summary = statsTable(
    ["Phương pháp", "FPS xử lý", "Khung đã phân tích", "ID qua vạch"],
    result.methods.map((method) => [
      method.label || methods[method.method] || method.method, formatNumber(method.processing_fps),
      formatNumber(method.analyzed_frames), formatNumber(method.counted),
    ]), "Thống kê xử lý video",
  );
  panel.replaceChildren(summary);
  if (result.chart_url) panel.append(chart(result.chart_url, "Biểu đồ số vùng phát hiện theo thời gian"));
  if (downloadPanel && result.manual_csv_url) {
    downloadPanel.append(downloadLink("Tải mẫu đếm tay", result.manual_csv_url));
  }
  if (result.sample_frames?.length) (downloadPanel || panel).append(sampleFrames(result));

  const evaluation = result.evaluation;
  if (!evaluation?.metrics?.length) {
    panel.append(make("p", "Chưa có số đếm tay để tính MAE và tỉ lệ đếm đúng.", "stats-caption"));
    return;
  }
  panel.append(statsTable(
    ["Phương pháp", "MAE", "Khung đánh giá", "Tỉ lệ đếm đúng"],
    evaluation.metrics.map((metric) => [
      metric.method, formatNumber(metric.mae), formatNumber(metric.frames), `${formatNumber(metric.accuracy)}%`,
    ]), "Đánh giá với số đếm tay",
  ));
  if (evaluation.chart_url) panel.append(chart(evaluation.chart_url, "Biểu đồ đánh giá bằng số đếm tay"));
}

async function evaluate(event) {
  event.preventDefault();
  const result = resultsById.get(byId("eval-job").value);
  if (!result || evaluationBusy) return;
  const options = { method: "POST" };
  if (result.kind === "image") {
    const count = manualImageCount();
    if (count === null) return;
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify({ manual_count: count });
  } else {
    const file = byId("eval-file").files[0];
    if (!file) return;
    const form = new FormData();
    form.set("file", file);
    options.body = form;
  }
  evaluationBusy = true;
  syncEvaluationControls();
  status("eval", "Đang đối chiếu với số đếm tay…");
  try {
    const response = await request(`/api/results/${encodeURIComponent(result.id)}/evaluate`, options);
    result.evaluation = response;
    renderStats();
    status("eval", "Đã cập nhật chỉ số đánh giá.", "ready");
  } catch (error) {
    status("eval", error.message, "error");
  } finally {
    evaluationBusy = false;
    syncEvaluationControls();
  }
}

function renderResults() {
  const panel = byId("result-content");
  const results = orderedResults();
  if (!results.length) {
    stopInlinePlayers(panel);
    panel.replaceChildren(resultsError ? make("p", resultsError, "view-empty") : emptyStates.results.cloneNode(true));
    return;
  }
  const existing = new Map([...panel.children].map((entry) => [entry.dataset.resultId, entry]));
  const entries = results.map((result) => {
    if (existing.has(result.id)) return existing.get(result.id);
    const entry = make("article", null, "result-entry");
    entry.dataset.resultId = result.id;
    const header = make("header", null, "result-header");
    const title = make("div");
    title.append(make("h3", result.source));
    if (result.kind === "image") {
      title.append(make("p", `Ảnh tĩnh · ${result.method} · ${formatNumber(result.count)} vùng phát hiện`));
    } else {
      title.append(make("p", ["Video", dimensions(result.info), duration(result.info?.duration)].filter(Boolean).join(" · ")));
    }
    header.append(title);
    entry.append(header);

    if (result.kind === "video") {
      const stats = make("button", "Xem thống kê", "button button-secondary");
      stats.type = "button";
      stats.addEventListener("click", () => {
        setEvaluationOptions(result.id);
        showView("stats");
      });
      header.append(stats);
    }
    const detail = make("details", null, "result-details");
    const content = make("div", null, "result-detail-content");
    detail.append(make("summary", "Xem kết quả"), content);
    detail.addEventListener("toggle", () => {
      if (!detail.open) stopInlinePlayers(content);
      else if (!content.childElementCount) content.append(resultContent(result, "h4"));
    });
    entry.append(detail);
    return entry;
  });
  if (entries.length !== panel.childElementCount || entries.some((entry, index) => entry !== panel.children[index])) {
    stopInlinePlayers(panel);
    panel.replaceChildren(...entries);
  }
}

async function loadResults() {
  try {
    const records = await request("/api/results");
    for (const record of records) if (!resultsById.has(record.id)) resultsById.set(record.id, record);
    setEvaluationOptions();
    renderStats();
    renderResults();
  } catch (error) {
    resultsError = error.message;
    renderResults();
  }
}

function setupInput(mode, onChoose) {
  const input = byId(`${mode}-file`);
  input.addEventListener("change", () => {
    onChoose(input.files[0]);
    input.value = "";
  });
  for (const button of document.querySelectorAll(`[data-pick="${mode}"]`)) {
    button.addEventListener("click", () => {
      showView(mode);
      input.click();
    });
  }
  for (const zone of document.querySelectorAll(`[data-drop="${mode}"]`)) {
    zone.addEventListener("dragover", (event) => {
      if (!Array.from(event.dataTransfer.types).includes("Files")) return;
      event.preventDefault();
      if (!input.disabled) zone.classList.add("is-dragover");
    });
    zone.addEventListener("dragleave", (event) => {
      if (!zone.contains(event.relatedTarget)) zone.classList.remove("is-dragover");
    });
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      zone.classList.remove("is-dragover");
      if (!input.disabled) onChoose(event.dataTransfer.files[0]);
    });
  }
}

function init() {
  emptyStates.stats = byId("stats-content").firstElementChild.cloneNode(true);
  emptyStates.results = byId("result-content").firstElementChild.cloneNode(true);
  document.addEventListener("click", (event) => {
    const control = event.target.closest("[data-view]");
    if (control) showView(control.dataset.view);
  });
  document.addEventListener("invalid", (event) => {
    const settings = event.target.closest("details");
    if (settings) settings.open = true;
  }, true);
  setupInput("video", chooseVideo);
  setupInput("image", chooseImage);
  for (const mode of ["video", "image"]) {
    const form = byId(`${mode}-form`);
    const methodSelect = form.elements.method;
    methodSelect.addEventListener("change", (event) => {
      if (event.isTrusted) methodSelect.dataset.manualChoice = "true";
      syncMethodSettings(mode);
    });
    form.elements.use_clahe?.addEventListener("change", () => syncMethodSettings(mode));
    form.elements.model_id?.addEventListener("change", () => syncMethodSettings(mode));
    for (const button of document.querySelectorAll(`[data-classic-mode="${mode}"]`)) {
      button.addEventListener("click", () => {
        methodSelect.dataset.manualChoice = "true";
        methodSelect.value = classicMethodDefaults[mode];
        methodSelect.dispatchEvent(new Event("change", { bubbles: true }));
        methodSelect.focus({ preventScroll: true });
      });
    }
    syncMethodSettings(mode);
  }
  byId("video-form").addEventListener("submit", processVideo);
  byId("video-stop").addEventListener("click", cancelVideo);
  byId("image-form").addEventListener("submit", processImage);
  byId("eval-form").addEventListener("submit", evaluate);
  byId("eval-file").addEventListener("change", syncEvaluationControls);
  byId("eval-manual-count").addEventListener("input", syncEvaluationControls);
  byId("eval-job").addEventListener("change", () => {
    resetEvaluationInput();
    renderStats();
  });
  byId("video-method-results").addEventListener("change", () => {
    stopPlayback(false);
    renderVideoPreview();
  });
  for (const button of document.querySelectorAll("[data-video-stage]")) {
    button.addEventListener("click", () => setVideoStage(button.dataset.videoStage));
  }
  for (const button of document.querySelectorAll("[data-image-stage]")) {
    button.addEventListener("click", () => {
      image.stage = button.dataset.imageStage;
      renderImagePreview();
    });
  }
  const lineInput = byId("video-form").elements.line_percent;
  lineInput.addEventListener("input", () => {
    const label = `${formatNumber(Number(lineInput.value))}%`;
    byId("video-line-value").textContent = label;
    lineInput.setAttribute("aria-valuetext", label);
    positionLine();
  });
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(positionLine).observe(byId("video-media"));
  const play = byId("video-play");
  if (play) {
    for (const node of [...play.childNodes]) if (node.nodeType === Node.TEXT_NODE) node.remove();
    const label = make("span", "Phát");
    label.dataset.playLabel = "";
    play.append(label);
    play.addEventListener("click", playVideo);
  }
  byId("video-scrub")?.addEventListener("input", (event) => {
    stopPlayback(false);
    video.frame = Number(event.currentTarget.value);
    updatePlayback(video.player);
    video.scrubTimer = setTimeout(renderVideoPreview, 150);
  });
  syncVideoControls();
  setEvaluationOptions();
  renderVideoPreview();
  renderImagePreview();
  loadResults();
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
