# Fetalytics — Setup, Execution, and Deployment Guide

> **Clinical Decision-Support Disclaimer**: Fetalytics is an AI-assisted research and clinical decision-support system. It is not an autonomous diagnostic system. All outputs, contours, and biometric measurements must be reviewed and verified by a qualified healthcare professional.

---

## 1. Environment Configuration

1. Copy `.env.example` to `.env` in the repository root:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Configure the required environment variables in `.env`:
   - `DATABASE_URL`: Neon PostgreSQL connection string (`postgresql://...`)
   - `B2_KEY_ID`, `B2_KEY_NAME`, `B2_APPLICATION_KEY`, `B2_ENDPOINT_URL`, `B2_BUCKET_NAME`
   - `API_KEY_SECRET`, `MAX_UPLOAD_SIZE_MB`, `RATE_LIMIT_PER_MINUTE`
   - Generate a high-entropy `API_KEY_SECRET`; the server refuses protected requests if it is unset.

The current API uses one shared API key and does not provide user accounts, roles, or patient-level authorization. The browser prompts for the key at runtime and keeps it in tab-scoped storage; it is still accessible to the browser user. This is a development integration only. Do not use it with identifiable patient data or expose the API directly to the internet. Production use requires an authenticated server-side proxy or a reviewed user-authentication system.
3. Install Python dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## 2. Database Schema & Migrations (Neon PostgreSQL)

Schema migrations are managed via Alembic (`alembic.ini` and `Backend/alembic/`) and idempotently synchronized via `Backend/app/core/migrations.py`.

To run Alembic migrations manually:
```powershell
python -m alembic upgrade head
```

---

## 3. Dataset Ingestion Pipeline (Backblaze B2 → Controlled Storage → Neon PostgreSQL)

To inspect and ingest an authorized dataset from Backblaze B2 (`fetalytics-videos`):

- **Dry-run mode** (validates archives, checks corruption/duplicates/leakage without writing to DB):
  ```powershell
  python AI/datasets/cli.py --bucket fetalytics-videos --b2-key datasets/DatasetV3.zip --subset val --dry-run
  ```
- **Full ingestion into Neon PostgreSQL**:
  ```powershell
  python AI/datasets/cli.py --bucket fetalytics-videos --b2-key datasets/DatasetV3.zip --subset val
  ```

---

## 4. Reproducible Model Training & Held-Out Evaluation

Train `FetalHeadUNet` with deterministic random seeds, subject-level train/val/test separation, baseline Otsu/Ellipse comparison, B2 artifact upload, and PostgreSQL `TrainingRun` / `ModelVersion` registration:

```powershell
python AI/training/cli.py --epochs 16 --batch-size 8 --seed 42
```

Evaluation reports (Dice, IoU, 95% bootstrap confidence intervals, MAE/RMSE, Bland-Altman agreement, Standard-Plane sensitivity/specificity/F1/Brier score, and subgroup analyses) are saved to `results/reports/training_evaluation_report.json`.

---

## 5. Image & Video Inference CLI

- **Single Ultrasound Image (uncalibrated or calibrated)**:
  ```powershell
  python AI/analysis/cli.py --input AI/datasets/extracted/frames/test_10_80_frame_80.png --pixel-spacing-mm 0.25
  ```
- **Ultrasound Video Sequence**:
  ```powershell
  python AI/analysis/cli.py --input tmp_ingest/DatasetV3/extracted/val/videos/test_10_80.avi --frame-step 4
  ```

---

## 6. Running the FastAPI Backend & React Frontend

### Backend (FastAPI)
```powershell
python -m uvicorn Backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### Frontend (React + TypeScript + Vite)
```powershell
cd Frontend
npm install
npm run dev
```

---

## 7. Running the Automated Test Suite

```powershell
python -m pytest tests/ Backend/test_api_endpoints.py -v
```

## 8. Local Windows Quick Start

This project can run locally with SQLite; Neon and Backblaze B2 are optional for the local image-analysis workflow. Use Python 3.11 and Node.js. Do not point a local test run at a production database.

### One-time setup

From PowerShell:

```powershell
cd C:\Users\MSI\OneDrive\Documents\Fetalytics
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set these values in the root `.env`:

- `DATABASE_URL=sqlite:///./fetalytics_local.db` for a local database. This is a file in the repository root; no separate database server is needed.
- `API_KEY_SECRET=` followed by a long, randomly generated local secret. Enter the same secret in Fetalytics when the page asks for the API key.
- `GEMINI_API_KEY=` is optional. Without it, image analysis works and the Gemini commentary button will return an unavailable-service error.
- `GEMINI_MODEL=gemini-3.1-flash-lite` is the default model setting.
- B2 credentials are optional unless you want cloud storage or dataset ingestion. Keep all credentials in `.env`, never in frontend files.

The inference checkpoint is intentionally excluded from Git. Put the authorized checkpoint at `AI\models\weights\fetal_head_unet_best.pt`. If it is missing, the server starts but analysis jobs fail clearly; the model will not run with random weights. Training comparison can also use `AI\models\weights\FetalHeadUNet-v1.0-seed42_ORIGINAL.pt` when that reference file is available.

### Terminal 1 — database migration and backend

```powershell
cd C:\Users\MSI\OneDrive\Documents\Fetalytics
& .\.venv\Scripts\python.exe -m alembic upgrade head
& .\.venv\Scripts\python.exe -m uvicorn Backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/health`; a healthy local run reports `connected (sqlite)`. API documentation is at `http://127.0.0.1:8000/docs`.

### Terminal 2 — frontend

```powershell
cd C:\Users\MSI\OneDrive\Documents\Fetalytics\Frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`. The frontend calls `http://127.0.0.1:8000/api/v1` by default. At the API-key prompt, enter the same `API_KEY_SECRET` value from `.env`.

### Training configuration

The existing training pipeline exposes dataset, epochs, batch size, learning rate, image size, device, output directory, and seed. It requires the authorized extracted dataset and segmentation labels; training was not run as part of local application verification.

```powershell
cd C:\Users\MSI\OneDrive\Documents\Fetalytics
& .\.venv\Scripts\python.exe AI\training\cli.py --extracted-dir tmp_ingest\DatasetV3\extracted --epochs 16 --batch-size 8 --lr 0.003 --image-size 256 --device auto --output-dir results\training --seed 42 --no-b2-upload
```

`--device` accepts `auto`, `cpu`, or `cuda`; an unavailable requested CUDA device fails with a clear error. Image size must be at least 64 and divisible by 16. Training checkpoints and reports go under the selected output directory. A newly trained checkpoint is not used for inference unless you explicitly pass `--activate-for-production` after reviewing its held-out evaluation.

## 9. Local application walkthrough

1. Start both terminals and open `http://127.0.0.1:5173`.
2. Enter the local API key.
3. Choose an anonymized subject ID or keep the generated pseudonym, select an image, and optionally enter its real pixel spacing. Do not guess calibration.
4. Submit the image. The backend creates the patient record, examination, scan, and analysis session as part of the upload workflow.
5. Select the job in the queue to view its source, segmentation overlay, QC warnings, measurements, and generated JSON report.
6. Save a reviewer-entered draft if needed; it remains unsigned. Re-select a previous job from the queue to view its saved results.

A local sample at `sample_ultrasounds\standard_axial_head_plane_sample.png` (not distributed in Git) can be used to check the upload, inference, annotation, QC, and report flow if you have it under its original source and licence terms. Its current model output fails contour QC and therefore has no biometric measurements. That is an expected safe rejection; it is not evidence that every scan will produce measurements. Only measurements from a QC-passing segmentation are displayed. Fetalytics does not provide a validated diagnosis.
