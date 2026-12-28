# Fetalytics

Fetalytics is a research prototype for AI-assisted analysis of fetal ultrasound images and video. It is in active development and is **not a medical device**. It does not provide diagnosis or clinical recommendations, and all outputs require review by a qualified healthcare professional.

## Current Scope

The implemented pipeline focuses on:

- Fetal head segmentation (class `FetalHeadUNet`, PyTorch U-Net)
- Pubic symphysis segmentation
- Standard-plane classification
- Fetal head and intrapartum biometry:
  - BPD - Biparietal Diameter
  - OFD - Occipitofrontal Diameter
  - HC - Head Circumference
  - HSD - Head-Symphysis Distance
  - AOP - Angle of Progression
- Temporal tracking for ultrasound video frames

All findings are research outputs. Contour quality checks can reject invalid segmentations, in which case no measurements are produced.

## Project Structure

```text
AI/
  analysis/        Inference engine and pipelines
  datasets/        Dataset ingestion and splits
  measurements/    Biometry and landmark extraction
  preprocessing/   Image preprocessing and quality checks
  segmentation/    FetalHeadUNet and standard-plane classifier
  tracking/        Temporal tracking
  training/        Training and evaluation code
Backend/           FastAPI API, database models, storage, and tests
Frontend/          React + TypeScript + Vite interface
notebooks/         Cloud GPU training notebook and guide
tests/             Automated tests
docs/              Setup and deployment notes
```

## Safety and Configuration

- Credentials are read from environment variables only. Copy `.env.example` to `.env` and set values locally; never commit `.env`.
- All `/api/v1` routes require an `X-API-Key` header or `Authorization: Bearer` token matching `API_KEY_SECRET`. Requests without credentials receive HTTP 401.
- Inference requires an explicit trained checkpoint at `AI/models/weights/fetal_head_unet_best.pt` (or a path passed to the CLI). If the checkpoint is missing or invalid, inference fails with a clear error and produces no contours or measurements. Untrained weights are never used.
- CORS is restricted to configured localhost frontend origins.
- Model checkpoints, datasets, dataset caches, and sample ultrasound images are not distributed in this repository. Sample images are not redistributed; any local samples remain subject to their original source and licence terms.
- Training is cloud-only: `AI/training/preflight.py` blocks CPU and low-memory local training by default. Use the free Colab T4 workflow in [TRAINING.md](TRAINING.md) and never extract or load `train.zip` for the Phase 3 340-case cohort.

## Development Status

This project is under development. The current baseline covers fetal head and pubic symphysis analysis. Additional model validation, calibration, and production hardening are still in progress.

See [docs/SETUP_AND_DEPLOYMENT.md](docs/SETUP_AND_DEPLOYMENT.md) for local setup, training, and API usage.

## Disclaimer

Fetalytics is a research prototype, not a medical device. It must not be used for autonomous diagnosis, clinical decision-making, or as the sole basis for patient care. Outputs may be inaccurate and must be independently verified by a qualified healthcare professional.
