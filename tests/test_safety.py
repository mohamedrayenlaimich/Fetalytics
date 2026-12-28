import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from AI.analysis.pipelines import ModelCheckpointError, UltrasoundInferenceEngine
from Backend.app.core.config import settings
from Backend.app.main import app

client = TestClient(app)
AUTH_HEADERS = {"X-API-Key": settings.API_KEY_SECRET}


def _replace_path_params(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "1", path)


def test_all_api_v1_routes_reject_unauthenticated_requests() -> None:
    failures = []
    checked = 0
    schema = app.openapi()
    for path, operations in schema["paths"].items():
        if not path.startswith("/api/v1"):
            continue
        for method in sorted(operations):
            response = client.request(method.upper(), _replace_path_params(path))
            checked += 1
            if response.status_code != 401:
                failures.append((method.upper(), path, response.status_code))

    assert checked > 0
    assert failures == [], f"Routes did not return 401 without credentials: {failures}"


def test_cors_rejects_wildcard_and_allows_localhost_frontend() -> None:
    assert "*" not in settings.cors_origins_list
    preflight_headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "GET",
    }
    allowed = client.options("/api/v1/patients/", headers=preflight_headers)
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    disallowed = client.options(
        "/api/v1/patients/",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None


def test_inference_engine_fails_closed_when_checkpoint_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError, match="checkpoint") as exc_info:
        UltrasoundInferenceEngine(checkpoint_path=missing)
    assert "Refusing to run inference" in str(exc_info.value)
    assert list(tmp_path.iterdir()) == []


def test_inference_engine_fails_closed_when_checkpoint_invalid(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.pt"
    invalid.write_bytes(b"this is not a torch checkpoint")
    with pytest.raises(ModelCheckpointError, match="checkpoint"):
        UltrasoundInferenceEngine(checkpoint_path=invalid)


def test_inference_api_fails_closed_without_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import AI.analysis.pipelines as pipelines
    import cv2
    import numpy as np

    monkeypatch.setattr(pipelines, "BASE_DIR", tmp_path)
    image = np.full((128, 128, 3), 64, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    response = client.post(
        "/api/v1/jobs/analyze",
        headers=AUTH_HEADERS,
        data={"patient_anonymized_id": "PAT-MISSING-CKPT-TEST", "run_sync": "true"},
        files={"file": ("no_checkpoint.png", encoded.tobytes(), "image/png")},
    )
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["status"] == "failed"
    assert "checkpoint" in (job.get("error_message") or "").lower()

    measurements = client.get(f"/api/v1/jobs/{job['id']}/measurements", headers=AUTH_HEADERS)
    assert measurements.status_code == 200
    assert measurements.json() == []
    report = client.get(f"/api/v1/jobs/{job['id']}/report", headers=AUTH_HEADERS)
    assert report.status_code == 404


SECRET_PATTERNS = {
    "backblaze_key_id": re.compile(r"\b005[0-9a-f]{20,}\b"),
    "backblaze_application_key": re.compile(r"\bK00[0-9A-Za-z+]{20,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"),
    "openai_api_key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "hardcoded_credential_assignment": re.compile(
        r"(?:API_KEY_SECRET|JWT_SECRET_KEY|B2_KEY_ID|B2_APPLICATION_KEY|GEMINI_API_KEY)"
        r"\s*[:=]\s*[\"'][^\"']{6,}[\"']"
    ),
    "notebook_b2_literal": re.compile(
        r"os\.environ\[[\"']B2_(?:KEY_ID|APPLICATION_KEY)[\"']\]\s*=\s*[\"'][^\"']+[\"']"
    ),
    "frontend_api_key_literal": re.compile(
        r"X-API-Key\s*[\"']?\s*[:=]\s*[\"'][^\"']{6,}[\"']"
    ),
}


def test_no_secret_patterns_or_dependencies_in_tracked_files() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    )
    paths = [p for p in listed.stdout.decode("utf-8", errors="replace").split("\0") if p]
    assert ".env" not in paths
    assert not any(p.startswith("Frontend/node_modules/") for p in paths)

    findings = []
    for rel_path in paths:
        path = Path(rel_path)
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="ignore")
        for pattern_name, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                findings.append(f"{rel_path}: {pattern_name}")

    assert findings == [], "Potential hardcoded secrets found: " + ", ".join(findings)
