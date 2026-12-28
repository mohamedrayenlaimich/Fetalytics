from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from Backend.app.core.config import settings
from Backend.app.core.database import engine, get_db
from Backend.app.main import app

client = TestClient(app)
AUTH_HEADERS = {"X-API-Key": settings.API_KEY_SECRET}


def test_health_reports_actual_database_dialect() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["database"] == f"connected ({engine.dialect.name})"


def test_health_hides_database_error_details() -> None:
    class BrokenDatabase:
        def execute(self, _query: object) -> None:
            raise RuntimeError("private connection detail")

    def broken_database_dependency():
        yield BrokenDatabase()

    app.dependency_overrides[get_db] = broken_database_dependency
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 503
    assert response.json()["detail"] == "Database connection failed."
    assert "private connection detail" not in response.text


def test_security_rejects_invalid_api_key() -> None:
    res = client.get(
        "/api/v1/datasets/",
        headers={"X-API-Key": settings.API_KEY_SECRET + "-invalid"},
    )
    assert res.status_code == 401


def test_security_rejects_unauthenticated_requests() -> None:
    for ep in (
        "/api/v1/patients/",
        "/api/v1/scans/",
        "/api/v1/measurements/",
        "/api/v1/reports/",
        "/api/v1/datasets/",
        "/api/v1/models/versions",
        "/api/v1/jobs/",
    ):
        res = client.get(ep)
        assert res.status_code == 401, f"Expected 401 for unauthenticated GET {ep}, got {res.status_code}"


def test_datasets_and_models_endpoints() -> None:
    res_ds = client.get("/api/v1/datasets/", headers=AUTH_HEADERS)
    assert res_ds.status_code == 200
    datasets = res_ds.json()
    assert isinstance(datasets, list)

    res_mv = client.get("/api/v1/models/versions", headers=AUTH_HEADERS)
    assert res_mv.status_code == 200
    assert isinstance(res_mv.json(), list)

    res_tr = client.get("/api/v1/models/training-runs", headers=AUTH_HEADERS)
    assert res_tr.status_code == 200
    assert isinstance(res_tr.json(), list)


def test_corrupt_image_is_rejected_before_scan_registration() -> None:
    response = client.post(
        "/api/v1/uploads/initiate",
        headers=AUTH_HEADERS,
        data={"patient_anonymized_id": "PAT-CORRUPT-TEST"},
        files={"file": ("corrupt.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400
    assert "corrupt or unreadable" in response.json()["detail"]


def test_upload_validation_and_end_to_end_image_analysis_job(tmp_path: Path) -> None:
    # 1. Reject unsupported file extension (.exe)
    bad_res = client.post(
        "/api/v1/uploads/initiate",
        headers=AUTH_HEADERS,
        data={"patient_anonymized_id": "PAT-SEC-TEST"},
        files={"file": ("malware.exe", b"MZ_bad", "application/octet-stream")},
    )
    assert bad_res.status_code == 400

    # 2. Use a real extracted frame from IUGC2024 if available, else synthetic ultrasound image
    real_frame = Path("AI/datasets/extracted/frames/test_10_80_frame_80.png")
    if real_frame.exists():
        img_bytes = real_frame.read_bytes()
        fname = real_frame.name
    else:
        arr = np.full((256, 256, 3), 80, dtype=np.uint8)
        cv2.ellipse(arr, (128, 128), (60, 45), 10, 0, 360, (220, 220, 220), -1)
        ok, enc = cv2.imencode(".png", arr)
        assert ok
        img_bytes = enc.tobytes()
        fname = "sample_ultrasound.png"

    res_job = client.post(
        "/api/v1/jobs/analyze",
        headers=AUTH_HEADERS,
        data={
            "patient_anonymized_id": "PAT-JOB-TEST-01",
            "pixel_spacing_mm": "0.22",
            "run_sync": "true",
        },
        files={"file": (fname, img_bytes, "image/png")},
    )
    assert res_job.status_code == 202, res_job.text
    job_data = res_job.json()
    job_id = job_data["id"]

    default_checkpoint = (
        Path(__file__).resolve().parent.parent
        / "AI"
        / "models"
        / "weights"
        / "fetal_head_unet_best.pt"
    )
    if not default_checkpoint.is_file():
        assert job_data["status"] == "failed"
        assert "checkpoint" in (job_data.get("error_message") or "").lower()
        meas_res = client.get(f"/api/v1/jobs/{job_id}/measurements", headers=AUTH_HEADERS)
        assert meas_res.status_code == 200
        assert meas_res.json() == []
        rep_res = client.get(f"/api/v1/jobs/{job_id}/report", headers=AUTH_HEADERS)
        assert rep_res.status_code == 404
        return

    assert job_data["status"] == "completed"
    assert job_data["is_calibrated"] is True
    assert job_data["scan_id"] is not None
    assert job_data["examination_id"] is not None
    assert job_data["session_id"] is not None

    # The upload workflow creates a pseudonymous patient, scan, examination, and analysis session.
    patients = client.get("/api/v1/patients/", headers=AUTH_HEADERS)
    assert patients.status_code == 200
    patient = next(p for p in patients.json() if p["anonymized_id"] == "PAT-JOB-TEST-01")

    scans = client.get(
        f"/api/v1/scans/?patient_id={patient['id']}", headers=AUTH_HEADERS
    )
    assert scans.status_code == 200
    assert any(scan["id"] == job_data["scan_id"] for scan in scans.json())

    # 3. Verify job detail, measurements, report, and media streaming endpoints
    res_detail = client.get(f"/api/v1/jobs/{job_id}", headers=AUTH_HEADERS)
    assert res_detail.status_code == 200
    assert res_detail.json()["status"] == "completed"

    res_meas = client.get(f"/api/v1/jobs/{job_id}/measurements", headers=AUTH_HEADERS)
    assert res_meas.status_code == 200
    meas_list = res_meas.json()
    assert isinstance(meas_list, list)

    res_rep = client.get(f"/api/v1/jobs/{job_id}/report", headers=AUTH_HEADERS)
    assert res_rep.status_code == 200
    rep_json = res_rep.json()
    assert "DECISION-SUPPORT ONLY" in rep_json["disclaimer"]
    assert rep_json["source_file_sha256"] == job_data["source_sha256"]
    assert rep_json["report_json"]["model_version_tag"] == rep_json["model_version_tag"]
    expected_summary = {f"{m['measurement_type']}_{m['unit']}": m["value"] for m in meas_list}
    assert rep_json["measurements_summary"] == expected_summary

    res_history = client.get("/api/v1/jobs/", headers=AUTH_HEADERS)
    assert res_history.status_code == 200
    assert any(item["id"] == job_id for item in res_history.json())

    res_media = client.get(f"/api/v1/jobs/{job_id}/media/annotated", headers=AUTH_HEADERS)
    assert res_media.status_code == 200
    assert len(res_media.content) > 100

    # 4. Test retention cleanup dry-run and job deletion
    res_ret = client.post(
        "/api/v1/retention/cleanup",
        headers=AUTH_HEADERS,
        json={"dry_run": True},
    )
    assert res_ret.status_code == 200
    assert res_ret.json()["dry_run"] is True

    res_del = client.delete(f"/api/v1/jobs/{job_id}", headers=AUTH_HEADERS)
    assert res_del.status_code == 200
    assert res_del.json()["deleted_job_uuid"] == job_data["uuid"]
