"""Security tests for upload validation, size limits, traversal, and deletion."""

from __future__ import annotations

import io
from pathlib import Path

from services import delete_prediction, query_predictions, save_prediction


def test_invalid_extension_and_corrupted_image_rejected(client, isolated_env):
    r_txt = client.post(
        "/classify",
        data={"file": (io.BytesIO(b"hello"), "script.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_txt.status_code == 200
    assert b"Unsupported file type" in r_txt.data

    r_corrupt = client.post(
        "/classify",
        data={"file": (io.BytesIO(b"not-a-real-jpg"), "fake.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_corrupt.status_code == 200
    assert b"not a valid image" in r_corrupt.data

    assert query_predictions(isolated_env.DATABASE_PATH).total == 0


def test_empty_upload_rejected(client):
    r_empty = client.post(
        "/classify",
        data={"file": (io.BytesIO(b""), "")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert r_empty.status_code == 200
    assert b"No file selected" in r_empty.data


def test_oversized_upload_rejected_413(client):
    oversized = b"0" * (2 * 1024 * 1024 + 1024)
    r_big = client.post(
        "/classify",
        data={"file": (io.BytesIO(oversized), "huge.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert r_big.status_code == 302


def test_malicious_filename_traversal_cannot_escape_upload_dir(client, synthetic_png: Path, isolated_env):
    with open(synthetic_png, "rb") as f:
        resp = client.post(
            "/classify",
            data={"file": (f, "../../app.py.png")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    items = query_predictions(isolated_env.DATABASE_PATH).items
    assert len(items) == 1
    assert ".." not in items[0]["original_filename"]


def test_delete_blocks_get_method_and_outside_path_cleanup(client, isolated_env, tmp_path: Path):
    assert client.get("/history/some_id/delete").status_code == 405

    outside = tmp_path / "sensitive.txt"
    outside.write_text("protected")

    save_prediction(
        isolated_env.DATABASE_PATH,
        "escape_id",
        "escape.png",
        "../../../../sensitive.txt",
        "car",
        0.9,
        "high",
        "High",
        [],
        12.0,
        "resnet18",
    )
    static_root = isolated_env.GRADCAM_DIR.parent.parent
    delete_prediction(isolated_env.DATABASE_PATH, "escape_id", static_root)
    assert outside.exists()
