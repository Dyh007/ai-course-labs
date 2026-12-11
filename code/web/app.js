"use strict";

const byId = (id) => document.getElementById(id);
const input = byId("file-input");
const dropZone = byId("drop-zone");
const previewImage = byId("preview-image");
const recognize = byId("recognize");
const retry = byId("retry");
const result = byId("latex-result");
const copy = byId("copy-result");
const formulaImage = byId("formula-image");
const formulaPlaceholder = byId("formula-placeholder");
const supportedTypes = ["image/png", "image/jpeg", "image/webp"];
const imageExtension = /\.(png|jpe?g|webp)$/i;
let selectedImage = null;
let previewUrl = "";
let busy = null;
let dragDepth = 0;
let modelOnline = false;
let visionAvailable = false;
let visionName = "大模型";

function feedback(id, message = "", tone = "") {
  const element = byId(id);
  element.textContent = message;
  element.dataset.tone = tone;
}

function refreshControls() {
  for (const id of ["choose-image", "paste-image", "replace-image", "clear-image"]) {
    byId(id).disabled = Boolean(busy);
  }
  recognize.disabled = Boolean(busy || !selectedImage || !modelOnline);
  retry.disabled = Boolean(busy || !selectedImage || !visionAvailable);
  copy.disabled = Boolean(busy || !result.value);
  recognize.classList.toggle("is-working", busy === "local");
  retry.classList.toggle("is-working", busy === "vision");
  byId("recognize-label").textContent = busy === "local" ? "正在识别…" : "本地识别";
  byId("retry-label").textContent = busy === "vision" ? `${visionName}识别中…` : `用${visionName}重新识别`;
}

function showFormulaPreview(png = null, error = "") {
  formulaImage.hidden = !png;
  formulaPlaceholder.hidden = Boolean(png || error);
  if (png) {
    formulaImage.src = "data:image/png;base64," + png;
  } else {
    formulaImage.removeAttribute("src");
  }
  byId("formula-status").hidden = !error;
  feedback("formula-status", error, error ? "error" : "");
}

function showSelection(file = null, {message = "", tone = "", fromClipboard = false} = {}) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedImage = file;
  previewUrl = file ? URL.createObjectURL(file) : "";
  if (file) {
    const name = fromClipboard ? "剪贴板图片" : file.name;
    previewImage.src = previewUrl;
    byId("file-name").textContent = name;
    byId("file-name").title = name;
  } else {
    previewImage.removeAttribute("src");
    input.value = "";
  }
  byId("drop-empty").hidden = Boolean(file);
  byId("preview").hidden = !file;
  byId("clear-image").hidden = !file;
  dropZone.classList.toggle("has-image", Boolean(file));
  result.value = "";
  showFormulaPreview();
  feedback("result-status");
  feedback("retry-status");
  feedback("upload-status", message || (file ? "图片已就绪。" : "裁剪到单条公式，保留完整的符号和上下标。"), tone);
  refreshControls();
}

function selectImage(file, fromClipboard = false) {
  if (busy) return;
  if (!imageExtension.test(file.name || "") && !supportedTypes.includes(file.type)) {
    feedback("upload-status", "请选择 PNG、JPG 或 WebP 图片。", "error");
    return;
  }
  if (!file.size || file.size > 10 * 1024 ** 2) {
    feedback("upload-status", "请选择不超过 10 MB 的有效图片。", "error");
    return;
  }
  showSelection(file, {fromClipboard});
  void recognizeImage();
}

async function recognizeImage(engine = "local") {
  const useVision = engine === "vision";
  if (busy || !selectedImage || !(useVision ? visionAvailable : modelOnline)) return;
  const status = useVision ? "retry-status" : "upload-status";
  busy = engine;
  if (!useVision) feedback("retry-status");
  feedback(status, useVision ? `正在用${visionName}重新识别…` : "正在识别并渲染公式…");
  feedback("result-status");
  refreshControls();
  try {
    const response = await fetch(useVision ? "/api/retry" : "/api/recognize", {
      method: "POST",
      headers: {"Content-Type": "application/octet-stream"},
      body: selectedImage,
    });
    const payload = await response.json();
    if (!response.ok) {
      feedback(status, payload.error || "识别失败，请重试。", "error");
      return;
    }
    if (!payload.latex) {
      feedback(status, "未识别出 LaTeX，请裁剪公式后重试。", "error");
      return;
    }
    result.value = payload.latex;
    showFormulaPreview(payload.formula_png, payload.formula_error);
    if (useVision) {
      feedback("upload-status", `当前结果来自${visionName}。`, "success");
      feedback("retry-status", "请对照原图核对。", "success");
    } else if (payload.termination === "length_cap") {
      feedback(status, "生成到达步数上限，序列可能不完整。", "notice");
    } else if (payload.needs_review) {
      feedback(status, "已给出最接近的候选，请对照图片核对。", "notice");
    } else {
      feedback(status, "本地模型识别完成。", "success");
    }
  } catch {
    feedback(status, "连接中断，请确认本地识别服务仍在运行。", "error");
  } finally {
    busy = null;
    refreshControls();
  }
}

function openPicker() {
  input.value = "";
  input.click();
}
byId("choose-image").addEventListener("click", openPicker);
byId("replace-image").addEventListener("click", openPicker);
byId("clear-image").addEventListener("click", () => {
  showSelection();
  byId("choose-image").focus();
});
input.addEventListener("change", () => {
  if (input.files.length === 1) selectImage(input.files[0]);
});
previewImage.addEventListener("error", () => {
  if (!busy && selectedImage) {
    showSelection(null, {message: "无法预览这张图片，请选择未损坏的文件。", tone: "error"});
  }
});
formulaImage.addEventListener("error", () => {
  if (formulaImage.getAttribute("src")) {
    showFormulaPreview(null, "公式图片无法显示，仍可复制 LaTeX 源码。");
  }
});

document.addEventListener("paste", (event) => {
  const data = event.clipboardData;
  if (!data) return;
  const files = Array.from(data.files).filter((file) => file.type.startsWith("image/") || imageExtension.test(file.name));
  const images = files.length ? files : Array.from(data.items)
    .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
    .map((item) => item.getAsFile()).filter(Boolean);
  if (!images.length) return;
  event.preventDefault();
  if (busy) return;
  if (images.length === 1) {
    selectImage(images[0], true);
  } else {
    feedback("upload-status", "每次可以转换一张图片。", "error");
  }
});

byId("paste-image").addEventListener("click", async () => {
  if (busy) return;
  const previousImage = selectedImage;
  try {
    const items = await navigator.clipboard.read();
    const images = items.map((item) => ({item, type: supportedTypes.find((type) => item.types.includes(type))}))
      .filter(({type}) => type);
    if (images.length === 1) {
      const {item, type} = images[0];
      const file = await item.getType(type);
      if (!busy && selectedImage === previousImage) selectImage(file, true);
      return;
    }
    if (!busy && selectedImage === previousImage) {
      feedback("upload-status", images.length ? "每次可以转换一张图片。" : "剪贴板中没有可用的 PNG、JPG 或 WebP 图片。", "error");
    }
  } catch {
    if (!busy && selectedImage === previousImage) {
      feedback("upload-status", "请按 ⌘ V 或 Ctrl V 粘贴截图。");
    }
  }
});

dropZone.addEventListener("dragenter", (event) => {
  event.preventDefault();
  if (!busy && event.dataTransfer.types.includes("Files")) {
    dragDepth += 1;
    dropZone.classList.add("is-dragging");
  }
});
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = busy ? "none" : "copy";
});
dropZone.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) dropZone.classList.remove("is-dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropZone.classList.remove("is-dragging");
  if (busy) return;
  const files = event.dataTransfer.files;
  if (files.length > 1) {
    feedback("upload-status", "每次可以转换一张图片。", "error");
  } else if (files.length === 1) {
    selectImage(files[0]);
  }
});
for (const name of ["dragover", "drop"]) {
  window.addEventListener(name, (event) => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}

recognize.addEventListener("click", () => recognizeImage());
retry.addEventListener("click", () => recognizeImage("vision"));
copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(result.value);
    feedback("result-status", "已复制 LaTeX。", "success");
  } catch {
    result.focus();
    result.select();
    let copied = false;
    try {
      copied = document.execCommand("copy");
    } catch {
      // The selection remains available for keyboard copy.
    }
    feedback("result-status", copied ? "已复制 LaTeX。" : "已选中序列，请按 ⌘/Ctrl + C 复制。", copied ? "success" : "");
  }
});

async function connectModel() {
  const indicator = byId("model-status");
  const modelLabel = byId("model-label");
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("model unavailable");
    const model = await response.json();
    modelOnline = true;
    visionAvailable = Boolean(model.vision_available);
    if (model.vision_model === "qwen4-max") visionName = "千问 4 Max";
    feedback("vision-hint", visionAvailable
      ? `本地结果有误时，可将当前图片发给${visionName}重试。`
      : model.vision_error || "配置视觉模型 API 后可使用大模型重试。");
    indicator.dataset.state = "ready";
    modelLabel.textContent = "模型就绪 · " + String(model.device).toUpperCase();
    indicator.title = "MLE 检查点，第 " + model.epoch + " 轮";
  } catch {
    indicator.dataset.state = "error";
    modelLabel.textContent = "模型未连接";
    feedback("upload-status", "请启动本地识别服务，然后刷新页面。", "error");
  } finally {
    refreshControls();
    if (modelOnline && selectedImage) void recognizeImage();
  }
}

connectModel();
