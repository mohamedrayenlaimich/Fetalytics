# Fetalytics Cloud Training Notebook

The authoritative step-by-step guide is [`../TRAINING.md`](../TRAINING.md). Use it with [`Fetalytics_Cloud_Training_Colab.ipynb`](Fetalytics_Cloud_Training_Colab.ipynb).

## Quick Start (Colab T4 GPU)

1. Upload `val.zip` and `test.zip` from IUGC2024 DatasetV3 to Google Drive at `/MyDrive/Fetalytics_Data/`. Do **not** upload `train.zip`; Phase 3 uses the 143-subject `val` + `test` cohort only.
2. Open `Fetalytics_Cloud_Training_Colab.ipynb` in Google Colab.
3. Select **Runtime > Change runtime type > T4 GPU**, then save.
4. Optionally add B2/Neon credentials in **Colab Secrets** (`B2_KEY_ID`, `B2_APPLICATION_KEY`, `B2_ENDPOINT_URL`, `B2_BUCKET_NAME`, `B2_REGION_NAME`, `DATABASE_URL`). Never hardcode secrets in the notebook.
5. Select **Runtime > Run all**. The notebook hard-fails on CPU, mounts Drive, extracts only `val.zip` / `test.zip`, audits the dataset, runs `AI/training/train_cloud.py`, and downloads the trained checkpoint bundle.

## Important

- Local training is deliberately blocked by `AI/training/preflight.py` (CPU and low-memory hosts fail closed). Do not pass `--allow-cpu` / `--allow-low-memory` on the 8 GB laptop.
- Expected output: `FetalHeadUNet-v2.0-seed42.pt`, `training_evaluation_report.json`, and diagnostic sheets, saved under `/MyDrive/Fetalytics_Models/` and offered as a ZIP download.
- Training in Colab does not activate the checkpoint for production inference. Review the report, then place the checkpoint at `AI/models/weights/FetalHeadUNet-v2.0-seed42.pt` and follow `TRAINING.md` for optional activation.

## Other Cloud Terminals

On a GPU cloud instance, install the repo dependencies (keep a CUDA-enabled PyTorch build) and run:

```bash
python AI/training/train_cloud.py \
  --data-path "/path/to/folder/with/val.zip/and/test.zip" \
  --epochs 12 --batch-size 16 --lr 0.003 --seed 42 --patience 4
```

See [`../TRAINING.md`](../TRAINING.md) for the manual command, audit command, download instructions, root-cause notes, and troubleshooting.
