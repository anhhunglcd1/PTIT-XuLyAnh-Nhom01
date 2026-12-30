(() => {
  const minimumPositiveImages = 3;
  const minimumBoxes = 5;
  const minimumBoxSide = 6;
  const maximumImages = 80;
  const maximumVideoFrames = 8;
  const maximumBoxes = 2000;
  const maximumUploadBytes = 119 * 1024 * 1024;
  const coordinates = ["x", "y", "width", "height"];
  const validationSources = new Map([["pond", "Bộ ảnh ao"], ["brackish", "Brackish"], ["aquarium_video", "Clip bể cá"]]);
  const f1Format = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 1 });

  function initTraining() {
    if (!byId("panel-training")) return;
    const form = byId("training-form");
    const files = byId("training-files");
    const browse = byId("training-open-files");
    const videoFile = byId("training-video-file");
    const browseVideo = byId("training-open-video");
    const fileList = byId("training-list");
    const editor = byId("training-editor");
    const placeholder = byId("panel-training").querySelector(".training-placeholder");
    const canvas = byId("training-canvas");
    const context = canvas.getContext("2d");
    const selectedName = byId("training-selected");
    const background = byId("training-background");
    const removeImage = byId("training-remove-image");
    const boxList = byId("training-boxes");
    const boxForm = byId("training-box-form");
    const saveBox = boxForm.querySelector('[type="submit"]');
    const cancelBox = make("button", "Hủy sửa", "button button-secondary");
    cancelBox.type = "button";
    cancelBox.hidden = true;
    saveBox.after(cancelBox);
    const summary = byId("training-summary");
    const progress = byId("training-progress");
    const submit = byId("training-submit");
    const actions = submit.closest(".training-actions");
    const stop = byId("training-stop");
    const modelInfo = byId("training-model");
    const videoModelPicker = byId("video-model-id");
    const useButtons = [byId("training-use-image"), byId("training-use-video")];
    const state = {
      items: [], selected: null, preview: null, editIndex: null, drag: null,
      importing: false, starting: false, stopping: false, job: null,
      model: null, hogModel: null, yoloModel: null, videoModel: null,
    };

    function isBusy() {
      return state.importing || state.starting || Boolean(state.job);
    }

    function datasetSize() {
      const positive = state.items.filter((item) => item.boxes.length);
      const backgrounds = state.items.filter((item) => item.background).length;
      const boxes = positive.reduce((total, item) => total + item.boxes.length, 0);
      return {
        positives: positive.length,
        boxes,
        backgrounds,
        unmarked: state.items.length - positive.length - backgrounds,
        neededImages: Math.max(0, minimumPositiveImages - positive.length),
        neededBoxes: Math.max(0, minimumBoxes - boxes),
      };
    }

    function updateControls() {
      const busy = isBusy();
      const { positives, boxes, backgrounds, unmarked, neededImages, neededBoxes } = datasetSize();
      const missing = [];
      if (neededImages) missing.push(`${formatNumber(neededImages)} ảnh có nhãn`);
      if (neededBoxes) missing.push(`${formatNumber(neededBoxes)} khung bao`);
      const dataset = backgrounds ? ` · ${formatNumber(backgrounds)} ảnh nền` : "";
      const readiness = missing.length ? `Cần thêm ${missing.join(" và ")}.` : "Sẵn sàng gửi huấn luyện.";
      const skipped = unmarked ? ` Bỏ qua ${formatNumber(unmarked)} ảnh chưa gán nhãn.` : "";
      const message = `${formatNumber(positives)} ảnh có nhãn · ${formatNumber(boxes)} khung bao${dataset}. ${readiness}${skipped}`;
      if (summary.textContent !== message) summary.textContent = message;
      browse.disabled = files.disabled = busy || state.items.length >= maximumImages;
      browseVideo.disabled = videoFile.disabled = browse.disabled;
      submit.disabled = busy;
      stop.disabled = !state.job || state.stopping;
      stop.hidden = !state.job;
      background.disabled = busy || Boolean(state.selected?.boxes.length);
      removeImage.disabled = busy || !state.selected;
      for (const field of boxForm.elements) field.disabled = busy || !state.selected || state.selected.background;
      for (const button of boxList.querySelectorAll("button")) button.disabled = busy;
      for (const button of useButtons) if (button) button.disabled = !state.model;
      canvas.setAttribute("aria-disabled", String(busy || Boolean(state.selected?.background)));
    }

    function renderFileList() {
      const focused = document.activeElement.dataset.trainingIndex;
      fileList.replaceChildren();
      if (!state.items.length) {
        fileList.append(make("p", "Chưa có ảnh huấn luyện.", "training-image-count"));
        return;
      }
      state.items.forEach((item, index) => {
        const row = make("div", null, "training-image-row");
        const button = make("button", item.file.name, "training-image-select");
        button.type = "button";
        button.title = item.file.name;
        button.dataset.trainingIndex = index;
        button.setAttribute("aria-pressed", String(state.selected === item));
        button.addEventListener("click", () => selectItem(item));
        const text = item.boxes.length ? `${formatNumber(item.boxes.length)} khung` : item.background ? "Nền" : "Chưa gán nhãn";
        row.append(button, make("span", text, "training-image-count"));
        fileList.append(row);
        if (String(index) === focused) button.focus({ preventScroll: true });
      });
    }

    function drawCanvas() {
      const item = state.selected;
      if (!item || !state.preview) return;
      const sx = canvas.width / item.width;
      const sy = canvas.height / item.height;
      const pen = Math.max(1.6, canvas.width / 480);
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(state.preview, 0, 0, canvas.width, canvas.height);
      context.lineWidth = pen;
      context.font = `${Math.max(12, canvas.width / 70)}px system-ui`;
      for (const [index, box] of item.boxes.entries()) {
        const [x, y, w, h] = box;
        context.strokeStyle = state.editIndex === index ? "#ffd479" : "#6df4b4";
        context.strokeRect(x * sx, y * sy, w * sx, h * sy);
        const label = String(index + 1);
        const labelWidth = context.measureText(label).width + 8;
        const labelHeight = Math.max(16, pen * 7);
        const labelY = Math.max(0, y * sy - labelHeight);
        context.fillStyle = "#101b18";
        context.fillRect(x * sx, labelY, labelWidth, labelHeight);
        context.fillStyle = context.strokeStyle;
        context.textBaseline = "middle";
        context.fillText(label, x * sx + 4, labelY + labelHeight / 2);
      }
      if (state.drag) {
        const [x, y, w, h] = dragBox(state.drag);
        context.strokeStyle = "#ffd479";
        context.setLineDash([pen * 4, pen * 3]);
        context.strokeRect(x * sx, y * sy, w * sx, h * sy);
        context.setLineDash([]);
      }
    }

    function resetBoxForm() {
      state.editIndex = null;
      boxForm.reset();
      saveBox.textContent = "Thêm khung";
      cancelBox.hidden = true;
    }

    function renderBoxList() {
      boxList.replaceChildren();
      const item = state.selected;
      if (!item) return;
      if (!item.boxes.length) {
        boxList.append(make("p", item.background ? "Ảnh nền đã xác nhận." : "Chưa có vùng được khoanh.", "training-image-count"));
      }
      item.boxes.forEach(([x, y, w, h], index) => {
        const row = make("div", null, "training-label-row");
        const label = make("span", `${index + 1}. ${formatNumber(w)} × ${formatNumber(h)} px tại (${formatNumber(x)}, ${formatNumber(y)})`);
        const edit = make("button", "Sửa", "button button-secondary");
        const remove = make("button", "Xóa", "button button-secondary");
        edit.type = remove.type = "button";
        edit.setAttribute("aria-label", `Sửa vùng ${index + 1}`);
        remove.setAttribute("aria-label", `Xóa vùng ${index + 1}`);
        edit.addEventListener("click", () => {
          if (isBusy()) return;
          state.editIndex = index;
          coordinates.forEach((name, i) => { boxForm.elements.namedItem(name).value = item.boxes[index][i]; });
          saveBox.textContent = "Lưu khung";
          cancelBox.hidden = false;
          const entry = boxForm.closest("details");
          if (entry) entry.open = true;
          drawCanvas();
          boxForm.elements.namedItem("x").focus();
        });
        remove.addEventListener("click", () => {
          if (isBusy()) return;
          item.boxes.splice(index, 1);
          resetBoxForm();
          refreshLabels();
          boxForm.elements.namedItem("x").focus();
        });
        row.append(label, edit, remove);
        boxList.append(row);
      });
    }

    function refreshLabels() {
      renderFileList();
      renderBoxList();
      updateControls();
      drawCanvas();
    }

    async function selectItem(item) {
      state.selected = item;
      state.preview = null;
      state.drag = null;
      resetBoxForm();
      editor.hidden = !item;
      if (placeholder) placeholder.hidden = Boolean(item);
      if (item && actions.parentElement !== editor) {
        canvas.parentElement.after(actions);
      } else if (!item && actions.parentElement === editor) {
        editor.before(actions);
      }
      if (item) {
        selectedName.textContent = `${item.file.name} · ${formatNumber(item.width)} × ${formatNumber(item.height)} px`;
        background.checked = item.background;
        const maxFor = { x: item.width - 1, y: item.height - 1, width: item.width, height: item.height };
        for (const name of coordinates) boxForm.elements.namedItem(name).max = maxFor[name];
        const scale = Math.min(1, 1280 / item.width, 900 / item.height);
        canvas.width = Math.max(1, Math.round(item.width * scale));
        canvas.height = Math.max(1, Math.round(item.height * scale));
      }
      refreshLabels();
      if (!item) return;
      try {
        const preview = await readPreview(item.url);
        if (state.selected !== item) return;
        state.preview = preview;
        drawCanvas();
      } catch {
        if (state.selected === item) status("training", "Không thể mở ảnh đã chọn. Hãy đổi ảnh khác.", "error");
      }
    }

    async function readPreview(url) {
      const photo = new Image();
      photo.src = url;
      await photo.decode();
      return photo;
    }

    async function extractVideoFrames(file, limit, warnings) {
      if (!/\.(mp4|avi|mov)$/i.test(file.name)) throw new Error("Chỉ hỗ trợ video MP4, AVI và MOV.");
      const upload = new FormData();
      upload.set("file", file);
      const source = await request("/api/video/source", { method: "POST", body: upload });
      const total = source.info.total_frames || 1;
      const count = Math.min(total, limit);
      const stem = file.name.replace(/\.[^.]+$/, "");
      const images = [];
      for (let index = 0; index < count; index++) {
        const frame = count > 1 ? Math.round(index * (total - 1) / (count - 1)) : 0;
        status("training", `Đang trích khung hình ${formatNumber(index + 1)} / ${formatNumber(count)}…`);
        try {
          const response = await fetch(frameUrl(source.frame_url, frame));
          if (!response.ok) throw new Error();
          const jpeg = await response.blob();
          images.push(new File([jpeg], `${stem} - khung ${frame}.jpg`, { type: "image/jpeg", lastModified: file.lastModified }));
        } catch {
          warnings.add(`Không đọc được khung ${formatNumber(frame)}.`);
        }
      }
      return images;
    }

    async function importFiles(incoming, fromVideo = false) {
      if (!incoming.length || isBusy() || state.items.length >= maximumImages) return;
      state.importing = true;
      updateControls();
      status("training", fromVideo ? "Đang đọc video…" : "Đang đọc ảnh…");
      const warnings = new Set();
      let bytes = state.items.reduce((total, item) => total + item.file.size, 0);
      const countBefore = state.items.length;
      try {
        const limit = Math.min(maximumVideoFrames, maximumImages - state.items.length);
        const images = fromVideo ? await extractVideoFrames(incoming[0], limit, warnings) : incoming;
        for (const file of images) {
          if (state.items.length >= maximumImages) {
            warnings.add(`Tối đa ${maximumImages} ảnh mỗi lượt.`);
            break;
          }
          if (state.items.some((item) => item.file.name === file.name && item.file.size === file.size && item.file.lastModified === file.lastModified)) continue;
          if (!/\.(jpe?g|png)$/i.test(file.name)) {
            warnings.add("Chỉ hỗ trợ ảnh JPG, JPEG và PNG.");
            continue;
          }
          if (bytes + file.size > maximumUploadBytes) {
            warnings.add("Tổng ảnh phải nhỏ hơn 120 MiB.");
            continue;
          }
          const url = URL.createObjectURL(file);
          try {
            const photo = await readPreview(url);
            if (photo.naturalWidth < minimumBoxSide || photo.naturalHeight < minimumBoxSide) throw new Error();
            state.items.push({ file, url, width: photo.naturalWidth, height: photo.naturalHeight, boxes: [], background: false });
            bytes += file.size;
          } catch {
            URL.revokeObjectURL(url);
            warnings.add(`Không đọc được ${file.name}.`);
          }
        }
      } catch (error) {
        warnings.add(error.message || "Không đọc được tệp đã chọn.");
      } finally {
        state.importing = false;
        if (!state.selected && state.items.length) await selectItem(state.items[0]);
        else refreshLabels();
        const added = state.items.length - countBefore;
        if (warnings.size) status("training", `${added ? `Đã thêm ${formatNumber(added)} ảnh. ` : ""}${[...warnings].join(" ")}`, "error");
        else if (fromVideo && added) status("training", `Đã thêm ${formatNumber(added)} khung hình từ video. Khoanh từng tôm/cá hoặc xác nhận ảnh chỉ có nền.`);
        else status("training", added ? "Khoanh sát từng tôm/cá hoặc xác nhận ảnh chỉ có nền." : "Các ảnh này đã có trong danh sách.");
      }
    }

    function photoPoint(event) {
      const bounds = canvas.getBoundingClientRect();
      const { width, height } = state.selected;
      return [
        Math.max(0, Math.min(width, Math.round((event.clientX - bounds.left) * width / bounds.width))),
        Math.max(0, Math.min(height, Math.round((event.clientY - bounds.top) * height / bounds.height))),
      ];
    }

    function dragBox({ start, end }) {
      return [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1])];
    }

    function canEditBoxes() {
      return !isBusy() && Boolean(state.selected) && !state.selected.background;
    }

    function storeBox(box, editIndex = null) {
      const [x, y, w, h] = box;
      const item = state.selected;
      const valid = box.every(Number.isInteger) && x >= 0 && y >= 0 && w >= minimumBoxSide && h >= minimumBoxSide &&
        x + w <= item.width && y + h <= item.height;
      if (!valid) {
        status("training", `Khung phải nằm trong ảnh và mỗi cạnh có ít nhất ${minimumBoxSide} pixel.`, "error");
        return;
      }
      if (editIndex === null) {
        if (datasetSize().boxes >= maximumBoxes) {
          status("training", `Mỗi lượt hỗ trợ tối đa ${formatNumber(maximumBoxes)} khung.`, "error");
          return;
        }
        item.boxes.push(box);
      } else {
        item.boxes[editIndex] = box;
      }
      resetBoxForm();
      refreshLabels();
      status("training", editIndex === null ? "Đã thêm vùng." : "Đã lưu vùng.");
    }

    function isYolo(model) {
      return model?.backend === "yolov8-onnx" || /^YOLO/i.test(model?.algorithm || "");
    }

    function selectAiMethod(mode, method) {
      const select = byId(`${mode}-form`).elements.method;
      const option = Array.from(select.options).find((item) => item.value === method);
      if (!option || option.disabled) return;
      select.value = method;
      select.dispatchEvent(new Event("change"));
    }

    function updateMethodOptions() {
      for (const mode of ["image", "video"]) {
        const select = byId(`${mode}-form`).elements.method;
        const hog = select.querySelector('option[value="ai"]');
        const yolo = select.querySelector('option[value="yolo"]');
        hog.disabled = !state.hogModel;
        if (state.hogModel?.id) hog.dataset.modelId = state.hogModel.id;
        else delete hog.dataset.modelId;
        if (yolo) yolo.disabled = !(state.yoloModel || (mode === "video" && state.videoModel));
      }
    }

    function updateVideoModelChoices() {
      const previous = videoModelPicker.selectedOptions[0]?.dataset.profile;
      const choices = [];
      if (state.videoModel?.id && state.yoloModel?.id && state.videoModel.id !== state.yoloModel.id) {
        for (const [model, profile, label] of [[state.videoModel, "aquarium", "bể cá"], [state.yoloModel, "general", "tổng quát"]]) {
          const option = make("option", `YOLOv8n (${label})`);
          option.value = model.id;
          option.dataset.profile = profile;
          option.selected = profile === previous;
          choices.push(option);
        }
      }
      videoModelPicker.replaceChildren(...choices);
      syncMethodSettings("video");
    }

    function renderModel(model, preferredMethod) {
      state.model = model;
      const algorithm = typeof model?.algorithm === "string" ? model.algorithm.trim() : "";
      updateMethodOptions();
      updateVideoModelChoices();
      modelInfo.replaceChildren();
      if (model) {
        modelInfo.append(make("strong", algorithm ? `Mô hình sẵn sàng · ${algorithm}` : "Mô hình sẵn sàng"));
        const timestamp = new Date(model.created_at);
        const details = [];
        if (Number.isFinite(model.images)) details.push(`${formatNumber(model.images)} ảnh`);
        if (Number.isFinite(model.boxes)) details.push(`${formatNumber(model.boxes)} khung`);
        if (model.created_at && !Number.isNaN(timestamp.getTime())) {
          const format = new Intl.DateTimeFormat("vi-VN", { dateStyle: "medium", timeStyle: "short" });
          details.push(format.format(timestamp));
        }
        if (details.length) modelInfo.append(make("p", details.join(" · "), "training-model-meta"));
        appendValidation(model.public_test);
      } else {
        modelInfo.textContent = "Chưa có mô hình đã huấn luyện.";
      }
      if (preferredMethod) {
        for (const mode of ["image", "video"]) {
          const method = byId(`${mode}-form`).elements.method;
          if (!method.hasAttribute("data-manual-choice")) selectAiMethod(mode, preferredMethod);
        }
      }
      updateControls();
    }

    function appendValidation(publicTest) {
      const rows = [];
      for (const [source, metrics] of Object.entries(publicTest || {})) {
        if (!metrics) continue;
        const numbers = [];
        if (Number.isFinite(metrics.images)) {
          const unit = source === "aquarium_video" ? "khung hình" : "ảnh";
          numbers.push(`${formatNumber(metrics.images)} ${unit}`);
        }
        if (Number.isFinite(metrics.f1)) numbers.push(`F1 ${f1Format.format(metrics.f1)}`);
        if (Number.isFinite(metrics.mae_count)) numbers.push(`MAE đếm ${formatNumber(metrics.mae_count)}`);
        if (!numbers.length) continue;
        const label = validationSources.get(source.toLowerCase()) || source;
        rows.push(make("p", `${label} · ${numbers.join(" · ")}`, "training-model-meta"));
      }
      if (rows.length) modelInfo.append(make("strong", "Kiểm thử mô hình"), ...rows);
    }

    function updateProgress(fraction, completed = false) {
      progress.hidden = false;
      if (!Number.isFinite(fraction)) {
        progress.removeAttribute("value");
        return;
      }
      progress.max = 100;
      progress.value = completed ? 100 : Math.round(Math.min(1, Math.max(0, fraction)) * 100);
    }

    async function pollTraining(id) {
      if (state.job !== id) return;
      let detail;
      try {
        detail = await request(`/api/ai/jobs/${encodeURIComponent(id)}`, { cache: "no-store" });
      } catch (error) {
        if (state.job !== id) return;
        if (error.status !== 404) {
          status("training", "Đang kết nối lại để cập nhật tiến độ…", "error");
          setTimeout(() => pollTraining(id), 1600);
          return;
        }
        detail = { status: "error", error: error.message };
      }
      if (state.job !== id) return;
      if (detail.status === "queued" || detail.status === "running") {
        updateProgress(detail.fraction);
        const message = state.stopping ? "Đang dừng huấn luyện…" : detail.message || "Đang huấn luyện mô hình…";
        status("training", message);
        setTimeout(() => pollTraining(id), 600);
        return;
      }

      state.job = null;
      state.stopping = false;
      if (detail.status === "done" && detail.model) {
        state.hogModel = detail.model;
        renderModel(detail.model, state.yoloModel || state.videoModel ? null : "ai");
        updateProgress(1, true);
        status("training", "Huấn luyện hoàn tất. Có thể dùng mô hình để xử lý ảnh hoặc video.", "ready");
      } else if (detail.status === "cancelled") {
        progress.hidden = true;
        status("training", "Đã dừng huấn luyện.");
      } else {
        progress.hidden = true;
        status("training", detail.error || "Không thể hoàn tất huấn luyện.", "error");
      }
      updateControls();
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (isBusy()) return;
      const { neededImages, neededBoxes, unmarked } = datasetSize();
      if (neededImages || neededBoxes) {
        if (neededImages > unmarked) {
          status("training", "Thêm ảnh hoặc video để có đủ ảnh gán nhãn.", "error");
        } else if (neededImages) {
          status("training", "Chọn ảnh khác trong danh sách Ảnh huấn luyện rồi khoanh vùng.", "error");
        } else {
          status("training", "Vẽ thêm khung bao quanh tôm hoặc cá nhìn thấy.", "error");
        }
        return;
      }
      const payload = new FormData();
      const items = state.items.filter((item) => item.boxes.length || item.background);
      for (const { file } of items) payload.append("images", file);
      payload.set("labels", JSON.stringify(items.map((item) => item.boxes)));
      state.starting = true;
      state.drag = null;
      drawCanvas();
      updateProgress(0);
      updateControls();
      status("training", "Đang gửi ảnh và nhãn huấn luyện…");
      try {
        const job = await request("/api/ai/train", { method: "POST", body: payload });
        state.job = job.id;
        pollTraining(job.id);
      } catch (error) {
        progress.hidden = true;
        status("training", error.message, "error");
      } finally {
        state.starting = false;
        updateControls();
      }
    });

    stop.addEventListener("click", async () => {
      const id = state.job;
      if (!id || state.stopping) return;
      state.stopping = true;
      updateControls();
      status("training", "Đang dừng huấn luyện…");
      try {
        await request(`/api/ai/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
      } catch (error) {
        if (state.job !== id) return;
        state.stopping = false;
        updateControls();
        status("training", error.message, "error");
      }
    });

    function selectImportSource(selected) {
      for (const button of [browse, browseVideo]) {
        const active = button === selected;
        button.classList.toggle("button-primary", active);
        button.classList.toggle("button-secondary", !active);
        button.setAttribute("aria-pressed", String(active));
      }
    }

    selectImportSource(browse);
    for (const [button, input] of [[browse, files], [browseVideo, videoFile]]) {
      button.addEventListener("click", () => {
        selectImportSource(button);
        input.click();
      });
    }
    files.addEventListener("change", () => {
      const incoming = Array.from(files.files);
      files.value = "";
      importFiles(incoming);
    });
    videoFile.addEventListener("change", () => {
      const incoming = Array.from(videoFile.files);
      videoFile.value = "";
      importFiles(incoming, true);
    });
    removeImage.addEventListener("click", () => {
      if (!state.selected || isBusy()) return;
      const index = state.items.indexOf(state.selected);
      const [removed] = state.items.splice(index, 1);
      URL.revokeObjectURL(removed.url);
      selectItem(state.items[Math.min(index, state.items.length - 1)] || null);
      status("training", "Đã xóa ảnh khỏi lượt huấn luyện.");
    });
    background.addEventListener("change", () => {
      state.selected.background = background.checked;
      resetBoxForm();
      refreshLabels();
    });
    boxForm.addEventListener("submit", (event) => {
      event.preventDefault();
      if (!canEditBoxes()) return;
      const entries = coordinates.map((name) => boxForm.elements.namedItem(name).valueAsNumber);
      storeBox(entries, state.editIndex);
    });
    cancelBox.addEventListener("click", () => {
      resetBoxForm();
      drawCanvas();
      boxForm.elements.namedItem("x").focus();
    });
    canvas.addEventListener("pointerdown", (event) => {
      if (!canEditBoxes() || !state.preview || state.drag || event.button !== 0) return;
      event.preventDefault();
      const start = photoPoint(event);
      state.drag = { id: event.pointerId, start, end: start };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (state.drag?.id !== event.pointerId) return;
      state.drag.end = photoPoint(event);
      drawCanvas();
    });
    canvas.addEventListener("pointerup", (event) => {
      if (state.drag?.id !== event.pointerId) return;
      state.drag.end = photoPoint(event);
      const box = dragBox(state.drag);
      state.drag = null;
      drawCanvas();
      if (canEditBoxes() && box[2] && box[3]) storeBox(box);
    });
    canvas.addEventListener("lostpointercapture", (event) => {
      if (state.drag?.id !== event.pointerId) return;
      state.drag = null;
      drawCanvas();
    });
    useButtons.forEach((button, index) => {
      const mode = index === 0 ? "image" : "video";
      button?.addEventListener("click", () => {
        if (!state.model) return;
        const method = isYolo(state.model) ? "yolo" : "ai";
        if (method === "yolo" && mode === "video" && videoModelPicker.options.length) {
          const choice = [...videoModelPicker.options].find((option) => option.value === state.model.id);
          videoModelPicker.value = choice?.value ?? state.yoloModel.id;
        }
        selectAiMethod(mode, method);
        showView(mode);
        byId(`browse-${mode}`)?.focus();
      });
    });

    refreshLabels();
    request("/api/ai/model", { cache: "no-store" }).then(({ model, hog_model, video_model, yolo_model, yolo_video_model }) => {
      if (!state.hogModel) state.hogModel = hog_model || (model && !isYolo(model) ? model : null);
      state.yoloModel = yolo_model || (isYolo(model) ? model : null);
      state.videoModel = yolo_video_model || (isYolo(video_model) ? video_model : null);
      if (!state.job && !state.model) {
        const displayed = model || state.hogModel || state.yoloModel || state.videoModel;
        renderModel(displayed, state.yoloModel || state.videoModel ? "yolo" : "ai");
      } else {
        updateMethodOptions();
        updateVideoModelChoices();
      }
    }).catch(() => {
      if (!state.job && !state.model) modelInfo.textContent = "Chưa đọc được trạng thái mô hình từ Python.";
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initTraining);
  else initTraining();
})();
