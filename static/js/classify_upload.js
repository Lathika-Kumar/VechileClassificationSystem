(function (root) {
  "use strict";

  const ALLOWED_MIME_TYPES = new Set(["image/jpeg", "image/jpg", "image/png"]);
  const ALLOWED_EXTENSIONS = new Set(["jpg", "jpeg", "png"]);
  const DEFAULT_MAX_BYTES = 10 * 1024 * 1024;

  function getFileExtension(filename) {
    if (!filename || typeof filename !== "string" || !filename.includes(".")) {
      return "";
    }
    return filename.split(".").pop().toLowerCase();
  }

  function isSupportedImageFile(file) {
    if (!file) return false;
    const mime = (file.type || "").toLowerCase();
    const ext = getFileExtension(file.name);
    if (mime) {
      return ALLOWED_MIME_TYPES.has(mime);
    }
    return ALLOWED_EXTENSIONS.has(ext);
  }

  function isEditableTarget(target) {
    if (!target) return false;
    if (target.isContentEditable) return true;
    const tag = (target.tagName || "").toUpperCase();
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") {
      const inputType = (target.type || "text").toLowerCase();
      return inputType !== "file" && inputType !== "button" && inputType !== "submit";
    }
    return false;
  }

  function normalizeClipboardFile(blob, FileCtor) {
    const Ctor = FileCtor || (typeof File !== "undefined" ? File : null);
    const mime = (blob && blob.type ? blob.type : "image/png").toLowerCase();
    const ext = mime === "image/jpeg" || mime === "image/jpg" ? "jpg" : "png";
    const defaultName = `pasted-image.${ext}`;
    const rawName = blob && blob.name ? blob.name : "";
    const finalName = !rawName || rawName === "image.png" ? defaultName : rawName;

    if (Ctor && (!(blob instanceof Ctor) || blob.name !== finalName)) {
      return new Ctor([blob], finalName, {
        type: mime,
        lastModified: Date.now(),
      });
    }
    return blob;
  }

  function extractImageFromClipboard(clipboardData, FileCtor) {
    if (!clipboardData) {
      return { status: "unsupported" };
    }

    const items = clipboardData.items ? Array.from(clipboardData.items) : [];
    for (const item of items) {
      if (item.kind === "file" && (item.type || "").toLowerCase().startsWith("image/")) {
        const blob = typeof item.getAsFile === "function" ? item.getAsFile() : null;
        if (blob) {
          return { status: "image", file: normalizeClipboardFile(blob, FileCtor) };
        }
      }
    }

    const files = clipboardData.files ? Array.from(clipboardData.files) : [];
    for (const f of files) {
      if ((f.type || "").toLowerCase().startsWith("image/") || isSupportedImageFile(f)) {
        return { status: "image", file: normalizeClipboardFile(f, FileCtor) };
      }
    }

    if (items.length > 0 || files.length > 0) {
      return { status: "no_image" };
    }
    return { status: "empty" };
  }

  function validateSelectedFile(file, maxBytes) {
    if (!file) {
      return { valid: false, message: "No file selected." };
    }
    if (!isSupportedImageFile(file)) {
      return { valid: false, message: "Unsupported image format." };
    }
    if (typeof file.size === "number" && file.size > maxBytes) {
      return { valid: false, message: "Image exceeds the maximum allowed size." };
    }
    return { valid: true, message: "" };
  }

  function initClassifyUpload() {
    if (typeof document === "undefined") return;
    const form = document.getElementById("classifyForm");
    if (!form || form.dataset.uploadInitialized === "true") return;
    form.dataset.uploadInitialized = "true";

    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const previewContainer = document.getElementById("previewContainer");
    const imagePreview = document.getElementById("imagePreview");
    const fileMeta = document.getElementById("fileMeta");
    const clearBtn = document.getElementById("clearImageBtn");
    const feedback = document.getElementById("uploadFeedback");
    const submitBtn = document.getElementById("submitBtn");
    const btnLabel = document.getElementById("btnLabel");
    const btnSpinner = document.getElementById("btnSpinner");

    const maxBytes = Number(form.dataset.maxBytes || DEFAULT_MAX_BYTES);

    function showFeedback(message, level) {
      if (!feedback) return;
      if (!message) {
        feedback.className = "alert d-none mt-3 mb-0 py-2 small";
        feedback.textContent = "";
        return;
      }
      feedback.className = `alert alert-${level} mt-3 mb-0 py-2 small`;
      feedback.textContent = message;
    }

    function clearSelection(showClearedMessage) {
      if (fileInput) {
        fileInput.value = "";
      }
      if (imagePreview) {
        imagePreview.removeAttribute("src");
      }
      if (previewContainer) {
        previewContainer.style.display = "none";
      }
      if (fileMeta) {
        fileMeta.textContent = "";
      }
      if (showClearedMessage) {
        showFeedback("Image cleared.", "secondary");
      }
    }

    function assignFileToInput(file) {
      if (!fileInput) return false;
      if (typeof DataTransfer !== "undefined") {
        const dt = new DataTransfer();
        dt.items.add(file);
        fileInput.files = dt.files;
        return true;
      }
      return false;
    }

    function handleSelectedFile(file, source) {
      const check = validateSelectedFile(file, maxBytes);
      if (!check.valid) {
        clearSelection(false);
        showFeedback(check.message, "danger");
        return false;
      }

      if (source !== "input") {
        assignFileToInput(file);
      }

      const reader = new FileReader();
      reader.onload = function (e) {
        if (imagePreview) imagePreview.src = e.target.result;
        if (previewContainer) previewContainer.style.display = "block";
        if (fileMeta) {
          const kb = (file.size / 1024).toFixed(1);
          fileMeta.textContent = `${file.name} (${kb} KB)`;
        }
      };
      reader.readAsDataURL(file);

      if (source === "paste") {
        showFeedback("Image pasted successfully.", "success");
      } else {
        showFeedback("", "info");
      }
      return true;
    }

    if (fileInput) {
      fileInput.addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        if (file) {
          handleSelectedFile(file, "input");
        }
      });
    }

    if (dropZone) {
      ["dragenter", "dragover"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropZone.classList.add("drag-over");
        });
      });

      ["dragleave", "drop"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropZone.classList.remove("drag-over");
        });
      });

      dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length > 0) {
          handleSelectedFile(files[0], "drop");
        }
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        clearSelection(true);
      });
    }

    document.addEventListener("paste", (e) => {
      if (isEditableTarget(e.target)) return;

      const extracted = extractImageFromClipboard(e.clipboardData);
      if (extracted.status === "unsupported") {
        showFeedback(
          "Clipboard paste is not supported in this browser. Use file selection instead.",
          "warning"
        );
        return;
      }
      if (extracted.status === "no_image") {
        showFeedback(
          "No image found in clipboard. Copy an image and try again.",
          "warning"
        );
        return;
      }
      if (extracted.status === "image" && extracted.file) {
        e.preventDefault();
        handleSelectedFile(extracted.file, "paste");
      }
    });

    form.addEventListener("submit", () => {
      if (btnLabel) btnLabel.classList.add("d-none");
      if (btnSpinner) btnSpinner.classList.remove("d-none");
      if (submitBtn) submitBtn.disabled = true;
    });
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", initClassifyUpload);
  }

  const exported = {
    ALLOWED_MIME_TYPES,
    ALLOWED_EXTENSIONS,
    DEFAULT_MAX_BYTES,
    extractImageFromClipboard,
    getFileExtension,
    initClassifyUpload,
    isEditableTarget,
    isSupportedImageFile,
    normalizeClipboardFile,
    validateSelectedFile,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    root.ClassifyUpload = exported;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
