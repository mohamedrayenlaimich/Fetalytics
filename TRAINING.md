# Fetalytics Training Guide (Colab T4 GPU)

Phase 3 training must run on a cloud GPU, not on the local 8 GB laptop. The training entry points now fail closed: `AI/training/preflight.py` blocks CPU training by default and refuses hosts with less than 10 GB total RAM or less than 1 GB available RAM unless an explicit override flag is passed. Do not use those overrides on the laptop.

## What You Need

- A Google account with Colab access.
- The two Phase 3 dataset archives: `val.zip` and `test.zip` from IUGC2024 DatasetV3.
  - `val.zip`: 40 videos / 40 masks (84 entries).
  - `test.zip`: 300 videos / 300 masks (604 entries).
  - **Do not upload or extract `train.zip`.** It is a much larger separate cohort (about 5,592 entries) that Phase 3 does not use. Loading it would change the validated patient split and exhaust RAM.
- Optional: Backblaze B2 credentials and a Neon PostgreSQL `DATABASE_URL` if you want automatic B2 upload and DB registration.
- The checkpoint produced in Colab will be downloaded afterwards; local activation is a separate, optional step.

Expected dataset audit after extraction:

| Split item | Expected |
| --- | --- |
| Segmented pairs | 340 (`val` 40 + `test` 300) |
| NSP frames | 300 (`val` 37 + `test` 263) |
| Unique subjects | 143 (`val` 40 + `test` 103) |
| Patient split | train 100 / val 21 / held-out test 22 |
| Subject leakage | none |
| Mask format | 512x512 uint8, values `{0, 127, 255}` |

## Exact Colab Steps

1. Upload `val.zip` and `test.zip` to Google Drive in a dedicated folder, for example:
   ```text
   /MyDrive/Fetalytics_Data/val.zip
   /MyDrive/Fetalytics_Data/test.zip
   ```
   Keep both files there; the script searches `/MyDrive/Fetalytics_Data`, `/MyDrive/DatasetV3`, and `/MyDrive/Fetalytics`.

2. Open Colab and select the GPU runtime:
   - Open [https://colab.research.google.com](https://colab.research.google.com) or upload `notebooks/Fetalytics_Cloud_Training_Colab.ipynb`.
   - Go to **Runtime > Change runtime type**.
   - Select **T4 GPU** (free tier) and click **Save**.
   - If the notebook was already open on CPU, use **Runtime > Restart session** after changing the runtime.

3. Optional credentials: click the key icon in the Colab sidebar and add any secrets you plan to use. Enable notebook access for each one:
   - `B2_KEY_ID`
   - `B2_APPLICATION_KEY`
   - `B2_ENDPOINT_URL`
   - `B2_BUCKET_NAME`
   - `B2_REGION_NAME`
   - `DATABASE_URL`

   If these are absent, training still runs and saves the checkpoint locally and to Google Drive; B2 upload and DB registration are skipped gracefully. Never paste secrets directly into notebook cells or commit them.

4. Run **Runtime > Run all** in `notebooks/Fetalytics_Cloud_Training_Colab.ipynb`. The notebook will:
   - Hard-fail if CUDA is unavailable.
   - Clone the repository and install non-PyTorch dependencies.
   - Mount Google Drive and locate `val.zip` / `test.zip` (or an already extracted `val/` + `test/` folder).
   - Load Colab secrets into environment variables without printing values.
   - Run `AI/training/train_cloud.py` with the standard parameters below.

5. The training command executed by the notebook is equivalent to:
   ```bash
   python AI/training/train_cloud.py \
     --data-path "/content/drive/MyDrive/Fetalytics_Data" \
     --epochs 12 \
     --batch-size 16 \
     --lr 0.003 \
     --seed 42 \
     --patience 4
   ```
   What happens inside:
   - The preflight guard verifies CUDA and sufficient RAM before any training starts.
   - `extract_all_nested_zips` safely extracts only `val.zip` / `test.zip` (and skips any `train.zip`) using `safe_inspect_and_extract_zip`.
   - `AI/training/audit_data.py` validates the 340-pair / 300-NSP / 143-subject cohort and blocks training if pairs, masks, labels, or splits are invalid.
   - Training uses only the 143-subject `val` + `test` cohort, producing 340 segmented pairs and 300 NSP frames with a patient-disjoint 100 / 21 / 22 split.
   - The script trains `FetalHeadUNet-v2.0`, the shallow supervised baseline, and the standard-plane classifier, then evaluates strictly on the held-out test patients.
   - Outputs are written to:
     - `AI/models/weights/FetalHeadUNet-v2.0-seed42.pt`
     - `results/reports/training_evaluation_report.json`
     - `results/reports/training_evaluation_report_v2.0.json`
     - diagnostic comparison sheets under `results/diagnostics/`

6. Save and download the checkpoint. The final notebook cell bundles the checkpoint, report, and diagnostics into `/content/FetalHeadUNet-v2.0-seed42_artifacts.zip`, copies it to `/MyDrive/Fetalytics_Models/`, and triggers a Colab download. The checkpoint itself is also copied to `/MyDrive/Fetalytics_Models/FetalHeadUNet-v2.0-seed42.pt`. If automatic browser download is blocked, download the file from the Colab **Files** pane or from Google Drive.

7. Bring the checkpoint back to the local repository. For example, download `FetalHeadUNet-v2.0-seed42.pt` and place it at:
   ```text
   AI/models/weights/FetalHeadUNet-v2.0-seed42.pt
   ```
   Verify its SHA-256 matches the value printed by the notebook:
   ```powershell
   Get-FileHash -Algorithm SHA256 "AI\models\weights\FetalHeadUNet-v2.0-seed42.pt"
   ```
   Training in Colab does **not** activate the checkpoint for production inference by default. Review the report first. Optional local activation (no training) is:
   ```powershell
   .venv-run\Scripts\python.exe AI\training\activate_v2.py
   ```
   Follow the active-version verification and upload scripts only after the evaluation is reviewed (`verify_v2_active.py`, `upload_v2_to_b2.py`, `register_v2_in_neon.py`).

## Manual Command Reference (Colab Terminal)

If you prefer a Colab terminal instead of the notebook cells:

```bash
cd /content
git clone https://github.com/mohamedrayenlaimich/Fetalytics.git
cd /content/Fetalytics
pip install -q boto3 botocore sqlalchemy psycopg2-binary pydantic python-dotenv gdown google-api-python-client google-auth google-auth-oauthlib google-auth-httplib2
python AI/training/train_cloud.py \
  --data-path "/content/drive/MyDrive/Fetalytics_Data" \
  --epochs 12 --batch-size 16 --lr 0.003 --seed 42 --patience 4
```

Lightweight audit only (no training), useful after extracting data or before launching training:

```bash
python AI/training/audit_data.py \
  --extracted-dir /content/Fetalytics/tmp_ingest/DatasetV3/extracted
```

Run without `--data-path` only if `val.zip` / `test.zip` are discoverable in the mounted Drive locations or if B2 credentials are configured.

## Why Local Training Is Blocked (Phase 3 Root Cause)

The previous local run crash was caused by unsafe local training conditions, not by a model math bug:

- The laptop has 8 GB total RAM (about 0.6 GB free at audit time), while the training script eagerly decodes ~640 frames at 512x512 and previously kept masks as int64 arrays, pushing memory into exhaustion before CPU training could proceed.
- The environment had CPU-only PyTorch (`cuda_available=False`), so the script would silently run all three models on CPU.
- `load_iugc_samples_from_extracted_dir` also included `extracted_root/train` and the cloud extractor unpacked `train.zip`; if `train.zip` was present, thousands of extra videos could be loaded, worsening both memory use and split validity.
- The cloud path had a broken database probe (`torch.text` / raw SQL string with SQLAlchemy 2.0), so DB setup silently failed rather than reporting cleanly.

Phase 3 fixes:

1. Fail-closed preflight guard blocks CPU training and low-memory hosts (`AI/training/preflight.py`); overrides require explicit `--allow-cpu` / `--allow-low-memory` flags.
2. Masks are decoded and stored as compact `uint8` class IDs instead of int64.
3. Phase 3 loader ignores `extracted_root/train`; `train.zip` is detected and skipped during cloud extraction.
4. Extraction uses `safe_inspect_and_extract_zip` with validation; missing/incomplete dataset states raise clear errors.
5. The Colab notebook requires CUDA up front, reads credentials from Colab Secrets, and downloads the trained checkpoint.
6. Lightweight dataset audit and regression tests run without any training.

The laptop must not be used for training, overfit smoke runs, or any heavy PyTorch job. Use Colab T4 only.

## Troubleshooting

- **`No GPU detected` / preflight `[BLOCKED]`**: set **Runtime > Change runtime type > T4 GPU**, then **Runtime > Restart session** and run all cells again.
- **Low RAM `[BLOCKED]`**: confirm you are on Colab T4, not the local laptop. If on a lower-memory cloud runtime, restart the runtime to clear memory.
- **`No ultrasound dataset found`**: confirm `val.zip` and `test.zip` are directly inside `/MyDrive/Fetalytics_Data/` (or one of the other searched folders). Do not upload only `DatasetV3.zip` unless it contains both partitions.
- **`Incomplete dataset`**: both `val.zip` and `test.zip` are required; extracting only one is rejected.
- **Audit failure**: read the listed issue (missing mask pair, unexpected mask values, subject leakage). Do not bypass the audit.
- **CUDA out of memory during training**: restart the runtime and rerun with `--batch-size 8` (the notebook command can be edited to `'8'`).
- **No B2/DB notice**: optional credentials are missing or invalid; training still completes and saves to Drive.
- **Need a quick light check locally**: run only
  ```powershell
  .venv-run\Scripts\python.exe -m pytest tests/test_phase3_training_safety.py -q
  .venv-run\Scripts\python.exe AI/training/audit_data.py --extracted-dir tmp_ingest/DatasetV3/extracted --verify-cache
  ```
  Neither command starts training.
