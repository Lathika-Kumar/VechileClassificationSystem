"""Automated tests for clipboard image paste JS behavior and Flask integration."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from services import query_predictions


def test_classify_page_contains_clipboard_paste_ui_and_script(client):
    resp = client.get("/classify")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Paste an image here using" in html
    assert "Ctrl" in html and "V" in html
    assert 'id="clearImageBtn"' in html
    assert 'id="uploadFeedback"' in html
    assert "classify_upload.js" in html
    assert "data-max-bytes=" in html

    js_resp = client.get("/static/js/classify_upload.js")
    assert js_resp.status_code == 200


def test_pasted_image_submits_to_existing_classify_endpoint(
    client, synthetic_png: Path, isolated_env
):
    with open(synthetic_png, "rb") as f:
        resp = client.post(
            "/classify",
            data={"file": (f, "pasted-image.png")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Classification Result" in html
    assert "Grad-CAM Visual Explanation" in html

    records = query_predictions(isolated_env.DATABASE_PATH).items
    assert len(records) == 1
    assert records[0]["original_filename"] == "pasted-image.png"


def test_clipboard_javascript_behavior_via_node():
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("Node.js is not installed")

    js_path = (Path(__file__).resolve().parent.parent / "static" / "js" / "classify_upload.js").as_posix()

    script = f"""
const assert = require("assert");
const mod = require("{js_path}");

class MockFile {{
  constructor(parts, name, opts = {{}}) {{
    this.parts = parts;
    this.name = name;
    this.type = opts.type || "";
    this.size = opts.size ?? 1024;
  }}
}}

// 1. Normalize clipboard blob without filename -> pasted-image.png
const resImg = mod.extractImageFromClipboard({{
  items: [{{ kind: "file", type: "image/png", getAsFile: () => ({{ type: "image/png", size: 512 }}) }}]
}}, MockFile);
assert.strictEqual(resImg.status, "image");
assert.strictEqual(resImg.file.name, "pasted-image.png");

// 2. Non-image clipboard content -> no_image
const resText = mod.extractImageFromClipboard({{
  items: [{{ kind: "string", type: "text/plain", getAsFile: () => null }}]
}}, MockFile);
assert.strictEqual(resText.status, "no_image");

// 3. Unsupported clipboardData -> unsupported
assert.strictEqual(mod.extractImageFromClipboard(null, MockFile).status, "unsupported");

// 4. Unsupported image format & oversized validation
assert.deepStrictEqual(
  mod.validateSelectedFile({{ name: "a.webp", type: "image/webp", size: 100 }}, 10000),
  {{ valid: false, message: "Unsupported image format." }}
);
assert.deepStrictEqual(
  mod.validateSelectedFile({{ name: "big.png", type: "image/png", size: 20000 }}, 10000),
  {{ valid: false, message: "Image exceeds the maximum allowed size." }}
);
assert.deepStrictEqual(
  mod.validateSelectedFile({{ name: "ok.png", type: "image/png", size: 500 }}, 10000),
  {{ valid: true, message: "" }}
);

// 5. Editable target detection
assert.strictEqual(mod.isEditableTarget({{ tagName: "INPUT", type: "text" }}), true);
assert.strictEqual(mod.isEditableTarget({{ tagName: "TEXTAREA" }}), true);
assert.strictEqual(mod.isEditableTarget({{ isContentEditable: true }}), true);
assert.strictEqual(mod.isEditableTarget({{ tagName: "INPUT", type: "file" }}), false);
assert.strictEqual(mod.isEditableTarget({{ tagName: "DIV" }}), false);

// 6. Full simulated DOM workflow: paste -> preview -> replace -> clear -> drag/drop -> input
function makeEl(id, extra = {{}}) {{
  const listeners = {{}};
  return Object.assign({{
    id,
    listeners,
    style: {{}},
    dataset: {{}},
    className: "",
    textContent: "",
    value: "",
    files: [],
    classList: {{
      _set: new Set(),
      add(c) {{ this._set.add(c); }},
      remove(c) {{ this._set.delete(c); }},
      contains(c) {{ return this._set.has(c); }}
    }},
    addEventListener(type, fn) {{
      listeners[type] = listeners[type] || [];
      listeners[type].push(fn);
    }},
    dispatch(type, evt = {{}}) {{
      (listeners[type] || []).forEach(fn => fn(evt));
    }},
    removeAttribute(attr) {{
      if (attr === "src") this.src = "";
    }}
  }}, extra);
}}

const elements = {{
  classifyForm: makeEl("classifyForm", {{ dataset: {{ maxBytes: "2048" }} }}),
  dropZone: makeEl("dropZone"),
  fileInput: makeEl("fileInput"),
  previewContainer: makeEl("previewContainer", {{ style: {{ display: "none" }} }}),
  imagePreview: makeEl("imagePreview"),
  fileMeta: makeEl("fileMeta"),
  clearImageBtn: makeEl("clearImageBtn"),
  uploadFeedback: makeEl("uploadFeedback"),
  submitBtn: makeEl("submitBtn", {{ disabled: false }}),
  btnLabel: makeEl("btnLabel"),
  btnSpinner: makeEl("btnSpinner")
}};

const docListeners = {{}};
global.document = {{
  getElementById: (id) => elements[id] || null,
  addEventListener: (type, fn) => {{
    docListeners[type] = docListeners[type] || [];
    docListeners[type].push(fn);
  }}
}};
global.File = MockFile;
global.DataTransfer = class {{
  constructor() {{ this._files = []; this.items = {{ add: (f) => this._files.push(f) }}; }}
  get files() {{ return this._files; }}
}};
global.FileReader = class {{
  readAsDataURL() {{
    if (this.onload) this.onload({{ target: {{ result: "data:image/png;base64,AAA" }} }});
  }}
}};

mod.initClassifyUpload();
// Calling initClassifyUpload a second time must not duplicate paste listeners
mod.initClassifyUpload();
assert.strictEqual(docListeners.paste.length, 1);

let submitted = false;
elements.classifyForm.addEventListener("submit", () => {{ submitted = true; }});

// Paste valid image
let prevented = false;
docListeners.paste[0]({{
  target: {{ tagName: "BODY" }},
  preventDefault: () => {{ prevented = true; }},
  clipboardData: {{
    items: [{{ kind: "file", type: "image/png", getAsFile: () => new MockFile(["x"], "image.png", {{ type: "image/png", size: 600 }}) }}]
  }}
}});
assert.strictEqual(prevented, true);
assert.strictEqual(submitted, false, "Paste must NOT auto-submit");
assert.strictEqual(elements.previewContainer.style.display, "block");
assert.strictEqual(elements.fileInput.files.length, 1);
assert.strictEqual(elements.fileInput.files[0].name, "pasted-image.png");
assert.strictEqual(elements.uploadFeedback.textContent, "Image pasted successfully.");

// Replace with another pasted JPEG
docListeners.paste[0]({{
  target: {{ tagName: "BODY" }},
  preventDefault: () => {{}},
  clipboardData: {{
    items: [{{ kind: "file", type: "image/jpeg", getAsFile: () => new MockFile(["y"], "car.jpg", {{ type: "image/jpeg", size: 800 }}) }}]
  }}
}});
assert.strictEqual(elements.fileInput.files[0].name, "car.jpg");

// Reject oversized pasted image
docListeners.paste[0]({{
  target: {{ tagName: "BODY" }},
  preventDefault: () => {{}},
  clipboardData: {{
    items: [{{ kind: "file", type: "image/png", getAsFile: () => new MockFile(["z"], "huge.png", {{ type: "image/png", size: 5000 }}) }}]
  }}
}});
assert.strictEqual(elements.uploadFeedback.textContent, "Image exceeds the maximum allowed size.");
assert.strictEqual(elements.previewContainer.style.display, "none");

// Clear button
elements.clearImageBtn.dispatch("click", {{ preventDefault() {{}}, stopPropagation() {{}} }});
assert.strictEqual(elements.uploadFeedback.textContent, "Image cleared.");
assert.strictEqual(elements.previewContainer.style.display, "none");

// Drag & drop still works
elements.dropZone.dispatch("drop", {{
  preventDefault() {{}},
  dataTransfer: {{ files: [new MockFile(["d"], "dropped.png", {{ type: "image/png", size: 400 }})] }}
}});
assert.strictEqual(elements.fileInput.files[0].name, "dropped.png");
assert.strictEqual(elements.previewContainer.style.display, "block");

console.log("ALL_NODE_CLIPBOARD_TESTS_PASSED");
"""
    proc = subprocess.run(
        [node_exe, "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
    assert "ALL_NODE_CLIPBOARD_TESTS_PASSED" in proc.stdout
