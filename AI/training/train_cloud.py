"""
Fetalytics — Automated Cloud GPU Training Script
Designed to run in free cloud environments (Google Colab, Kaggle, Lightning AI, AWS/GCP GPU instances).
Automatically downloads authorized dataset partitions from Backblaze B2,
trains FetalHeadUNet-v2.0 on GPU, evaluates on the held-out test split,
uploads the checkpoint to Backblaze B2, and registers in Neon PostgreSQL.
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from sqlalchemy import text as sql_text

from AI.datasets.ingestion import DatasetIngestionPipeline
from AI.training.audit_data import audit_extracted_dataset
from AI.training.preflight import TrainingEnvironmentError, check_training_environment
from AI.training.trainer import run_reproducible_training_and_evaluation
from Backend.app.core.config import settings
from Backend.app.core.database import SessionLocal, engine
from Backend.app.core.migrations import run_schema_migrations
from Backend.app.services.b2_storage import B2StorageService, safe_inspect_and_extract_zip


def _is_train_archive(filename: str) -> bool:
    """Return True for the huge separate `train.zip` partitions, which Phase 3 never uses."""
    stem = Path(filename).stem.lower().replace("-", "_").replace(" ", "_")
    tokens = set(stem.split("_"))
    return bool({"train", "training"} & tokens) or stem.startswith("train")


def verify_gpu_environment() -> str:
    print("=" * 70)
    print("  FETALYTICS CLOUD TRAINING ENVIRONMENT CHECK")
    print("=" * 70)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  [+] CUDA Hardware GPU Detected: {gpu_name}")
        print(f"  [+] Total VRAM Available:       {vram_gb:.2f} GB")
        print(f"  [+] PyTorch Version:            {torch.__version__}")
        print(f"  [+] CUDA Version:               {torch.version.cuda}")
        return "cuda"
    else:
        print("  [!] WARNING: No CUDA GPU detected. CPU training is blocked unless explicitly overridden.")
        print("      In Google Colab, go to: Runtime > Change runtime type > T4 GPU")
        return "cpu"


def extract_all_nested_zips(target_dir: Path, max_depth: int = 3) -> None:
    """Safely unpack nested val/test zips while skipping the unused train.zip cohort."""
    for depth in range(max_depth):
        all_zips = [z for z in target_dir.rglob("*.zip") if z.is_file() and z.stat().st_size > 1000]
        skipped = [z for z in all_zips if _is_train_archive(z.name)]
        for zf in skipped:
            print(f"  [*] Skipping unused training archive: {zf.name} (Phase 3 uses val+test only)", flush=True)
        inner_zips = [z for z in all_zips if not _is_train_archive(z.name)]
        if not inner_zips:
            break
        print(f"  [*] Found {len(inner_zips)} archive(s) to unpack (depth {depth+1}): {[z.name for z in inner_zips]}", flush=True)
        for zf in inner_zips:
            print(f"  [*] Unpacking archive safely: {zf.name} ({zf.stat().st_size / 1e6:.1f} MB)...", flush=True)
            try:
                safe_inspect_and_extract_zip(zf, target_dir)
                zf.unlink()
                print(f"  [+] Unpacked {zf.name} successfully.", flush=True)
            except Exception as e:
                print(f"  [!] Notice unpacking {zf.name}: {e}")


def auto_discover_drive_dataset(target_extract_dir: Path) -> Optional[Path]:
    """Search for dataset in mounted Google Drive, Drive API, or download via gdown."""
    folder_id = "1am61JzoUFojmqvhQ1ztc2dllkmxtmlSD"
    search_roots = [
        Path("/content/dataset_drive"),
        Path("/content/drive/MyDrive"),
        Path("/content/drive/Shareddrives"),
    ]

    for root in search_roots:
        try:
            if not root.exists():
                continue
            if (root / "videos").exists() or (root / "val" / "videos").exists():
                return root

            # Recursive search up to all folders in Drive for DatasetV3.zip or partition zips
            cand_zips = list(root.rglob("*Dataset*.zip")) + list(root.rglob("*dataset*.zip"))
            if not cand_zips:
                cand_zips = [
                    z for z in root.rglob("*.zip")
                    if any(k in z.name.lower() for k in ("val", "test", "fetal", "iugc"))
                ]
            cand_zips = [z for z in cand_zips if not _is_train_archive(z.name)]
            if cand_zips:
                for sz in cand_zips:
                    print(f"  [*] Extracting found Drive zip safely: {sz}...", flush=True)
                    safe_inspect_and_extract_zip(sz, target_extract_dir)
                extract_all_nested_zips(target_extract_dir)
                return target_extract_dir
        except Exception as e:
            print(f"  [!] Notice during Drive scan of {root}: {e}")

    # Try authenticated Google Drive API v3 (works in Colab even for private/shared folders)
    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload

        print("  [*] Querying Google Drive API v3 to locate DatasetV3...", flush=True)
        try:
            import IPython
            from google.colab import auth
            if IPython.get_ipython() is not None:
                auth.authenticate_user()
        except Exception:
            pass

        service = build("drive", "v3")

        # Search inside the target folder ID or anywhere in Drive for DatasetV3.zip / partition zips
        query = (
            f"('{folder_id}' in parents or name contains 'Dataset' or name contains 'dataset' "
            f"or name contains 'val-2025' or name contains 'test-2025' or name contains 'train-2025') "
            f"and trashed = false"
        )
        results = service.files().list(
            q=query,
            pageSize=50,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
            fields="files(id, name, mimeType, size)",
        ).execute()
        items = results.get("files", [])

        # Also check one level inside any returned folders
        for folder_item in [it for it in items if it.get("mimeType") == "application/vnd.google-apps.folder"]:
            sub_res = service.files().list(
                q=f"'{folder_item['id']}' in parents and trashed = false",
                pageSize=50,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
                fields="files(id, name, mimeType, size)",
            ).execute()
            items.extend(sub_res.get("files", []))

        # Deduplicate by file id and skip the huge unused training partition
        seen_ids = set()
        zip_items = []
        for it in items:
            if (
                it["id"] not in seen_ids
                and it["name"].lower().endswith(".zip")
                and not _is_train_archive(it["name"])
            ):
                seen_ids.add(it["id"])
                zip_items.append(it)

        # If DatasetV3.zip is present, prefer downloading only DatasetV3.zip (since it contains the others)
        dataset_v3_only = [it for it in zip_items if "datasetv3" in it["name"].lower()]
        if dataset_v3_only:
            zip_items = dataset_v3_only[:1]

        if zip_items:
            out_gdown = Path("/content/dataset_drive")
            out_gdown.mkdir(parents=True, exist_ok=True)
            for it in zip_items:
                dest_zip = out_gdown / it["name"]
                print(f"  [*] Downloading {it['name']} ({int(it.get('size', 0)) / 1e6:.1f} MB) via Google Drive API...", flush=True)
                request = service.files().get_media(fileId=it["id"], supportsAllDrives=True)
                with open(dest_zip, "wb") as fh:
                    downloader = MediaIoBaseDownload(fh, request, chunksize=50 * 1024 * 1024)
                    done = False
                    while not done:
                        status, done = downloader.next_chunk()
                print(f"  [*] Extracting {dest_zip.name} safely...", flush=True)
                safe_inspect_and_extract_zip(dest_zip, target_extract_dir)
                dest_zip.unlink()
            extract_all_nested_zips(target_extract_dir)
            return target_extract_dir
    except Exception as api_err:
        print(f"  [!] Google Drive API lookup note: {api_err}")

    # Fallback: try gdown on the user's Google Drive folder
    try:
        import gdown
        out_gdown = Path("/content/dataset_drive")
        out_gdown.mkdir(parents=True, exist_ok=True)
        print(f"  [*] Attempting direct download of Google Drive folder ({folder_id})...", flush=True)
        gdown.download_folder(id=folder_id, output=str(out_gdown), quiet=False, use_cookies=False)
        extract_all_nested_zips(out_gdown)
        if list(out_gdown.rglob("*.avi")) or list(out_gdown.rglob("*.zip")):
            return out_gdown
    except Exception as ge:
        print(f"  [!] gdown automatic download note: {ge}")

    return None


def ensure_cloud_dataset(
    extracted_dir: Path,
    drive_path: Optional[str] = None,
    bucket_name: str = "fetalytics-videos",
) -> Path:
    extracted_dir.mkdir(parents=True, exist_ok=True)
    val_dir = extracted_dir / "val"
    test_dir = extracted_dir / "test"

    # First unpack any existing nested zips that were already extracted
    extract_all_nested_zips(extracted_dir)

    # 1. Check if user passed an explicit --data-path
    if drive_path:
        cand = Path(drive_path)
        if not cand.exists():
            raise RuntimeError(f"--data-path does not exist: {cand}")
        print(f"  [+] Using specified dataset path: {cand}")
        if cand.is_file() and cand.suffix.lower() == ".zip":
            if _is_train_archive(cand.name):
                raise RuntimeError(
                    f"Refusing to extract {cand.name}: Phase 3 uses val.zip and test.zip only, not train.zip."
                )
            print(f"  [*] Extracting specified ZIP archive {cand.name} safely...", flush=True)
            safe_inspect_and_extract_zip(cand, extracted_dir)
            extract_all_nested_zips(extracted_dir)
        elif cand.is_dir():
            if (cand / "val" / "videos").exists() or (cand / "videos").exists():
                return cand
            zip_files = [zf for zf in sorted(cand.glob("*.zip")) if not _is_train_archive(zf.name)]
            if zip_files:
                for zf in zip_files:
                    print(f"  [*] Extracting zip inside folder safely: {zf.name}...", flush=True)
                    safe_inspect_and_extract_zip(zf, extracted_dir)
                extract_all_nested_zips(extracted_dir)
            elif (cand / "val").exists() or (cand / "test").exists():
                return cand
        else:
            raise RuntimeError(f"--data-path must be a directory or .zip file: {cand}")

    # 2. Check if already extracted locally or pre-extracted keyframes cache is present
    cache_pt = PROJECT_ROOT / "AI" / "datasets" / "iugc_340_keyframes_cache.pt"
    if cache_pt.exists() and cache_pt.stat().st_size > 1_000_000:
        print(f"  [+] Pre-extracted 340 ultrasound keyframes cache ready: {cache_pt.name}")
        return extracted_dir

    val_vids = list((val_dir / "videos").glob("*.avi")) if (val_dir / "videos").exists() else []
    test_vids = list((test_dir / "videos").glob("*.avi")) if (test_dir / "videos").exists() else []
    if len(val_vids) >= 40 and len(test_vids) >= 300:
        print(f"  [+] Dataset already present on disk: {len(val_vids) + len(test_vids)} paired ultrasound cases.")
        return extracted_dir

    if (extracted_dir / "videos").exists():
        flat_count = len(list((extracted_dir / "videos").glob("*.avi")))
        if flat_count > 0:
            print(f"  [+] Dataset ready in flat directory: {flat_count} ultrasound videos.")
            return extracted_dir

    # 3. Auto-discover from mounted Google Drive or gdown
    print("  [*] Searching for dataset in Google Drive...", flush=True)
    discovered = auto_discover_drive_dataset(extracted_dir)
    extract_all_nested_zips(extracted_dir)

    if discovered and discovered != extracted_dir:
        extract_all_nested_zips(discovered)
        if (discovered / "val" / "videos").exists() or (discovered / "videos").exists():
            return discovered

    # 4. Fallback to Backblaze B2 only if credentials are set
    if settings.b2_is_configured:
        try:
            print("  [*] Connecting to Backblaze B2 to fetch dataset partitions...")
            pipeline = DatasetIngestionPipeline(db=None, storage=B2StorageService(bucket_name=bucket_name))

            for subset in ("val", "test"):
                sub_vids = list((extracted_dir / subset / "videos").glob("*.avi")) if (extracted_dir / subset / "videos").exists() else []
                if len(sub_vids) > 0:
                    continue
                local_zip = pipeline.ensure_sample_archive_from_b2(
                    bucket=bucket_name,
                    outer_key="datasets/DatasetV3.zip",
                    inner_subset=subset,
                )
                safe_inspect_and_extract_zip(local_zip, extracted_dir)
        except Exception as b2_err:
            print(f"  [!] Backblaze B2 notice: {b2_err}. Proceeding with local/Drive data.")

    extract_all_nested_zips(extracted_dir)

    val_count = len(list((extracted_dir / "val" / "videos").glob("*.avi")))
    test_count = len(list((extracted_dir / "test" / "videos").glob("*.avi")))
    flat_count = len(list((extracted_dir / "videos").glob("*.avi")))
    total_found = val_count + test_count + flat_count

    if total_found == 0:
        for sub in extracted_dir.iterdir():
            if sub.is_dir():
                sub_vids = len(list((sub / "val" / "videos").glob("*.avi"))) + len(list((sub / "test" / "videos").glob("*.avi"))) + len(list((sub / "videos").glob("*.avi")))
                if sub_vids > 0:
                    print(f"  [+] Found extracted dataset in subfolder: {sub} ({sub_vids} cases)")
                    return sub
        raise RuntimeError(
            "No ultrasound dataset found. Upload val.zip and test.zip to Google Drive "
            "(e.g. /content/drive/MyDrive/Fetalytics_Data/) and pass --data-path, or configure "
            "B2 credentials. Do not upload/extract train.zip. See TRAINING.md."
        )

    if flat_count == 0 and (val_count == 0 or test_count == 0):
        raise RuntimeError(
            f"Incomplete dataset: found val={val_count} and test={test_count} videos. "
            "Both val.zip and test.zip are required. See TRAINING.md."
        )
    if flat_count == 0 and (val_count != 40 or test_count != 300):
        print(
            f"  [!] Warning: expected 40 val and 300 test videos, found val={val_count}, test={test_count}."
        )

    print(f"  [+] Total Ultrasound Cases Located: {total_found}")
    return extracted_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetalytics Cloud GPU Training Runner")
    parser.add_argument("--data-path", type=str, default=None, help="Path to dataset ZIP file or folder in Google Drive")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size (default: 16 on GPU)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate (default: 0.003)")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible random seed (default: 42)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (default: 4)")
    parser.add_argument("--no-b2-upload", action="store_true", help="Skip uploading artifact to Backblaze B2")
    parser.add_argument("--activate-for-production", action="store_true", help="Set active flag on model version")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="EXPLICIT override: allow CPU training (not recommended; see TRAINING.md)",
    )
    parser.add_argument(
        "--allow-low-memory",
        action="store_true",
        help="EXPLICIT override: allow training below the RAM safety thresholds",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  FETALYTICS CLOUD TRAINING PREFLIGHT")
    print("=" * 70)
    dev_type = verify_gpu_environment()
    try:
        resolved_device = check_training_environment(
            dev_type,
            allow_cpu=args.allow_cpu,
            allow_low_memory=args.allow_low_memory,
        )
    except TrainingEnvironmentError as exc:
        print(f"  [BLOCKED] {exc}", file=sys.stderr)
        return 2

    extracted_root = settings.TEMP_STORAGE_DIR / "DatasetV3" / "extracted"

    final_data_root = ensure_cloud_dataset(
        extracted_root,
        drive_path=args.data_path,
        bucket_name=settings.B2_BUCKET_NAME,
    )

    if (final_data_root / "val").exists() or (final_data_root / "test").exists():
        audit = audit_extracted_dataset(final_data_root)
        totals = audit.get("totals", {})
        print(
            f"  [Audit] pairs={totals.get('valid_pairs')} "
            f"nsp={totals.get('nsp_videos')} subjects={totals.get('subjects')} "
            f"splits={totals.get('split_subjects')} "
            f"class_fractions={audit.get('class_fractions')}",
            flush=True,
        )
        if audit.get("issues"):
            raise RuntimeError("Dataset audit failed: " + "; ".join(audit["issues"]))

    print("\n" + "=" * 70)
    print(f"  STARTING REPRODUCIBLE TRAINING & HELD-OUT EVALUATION ON {resolved_device.upper()}")
    print("=" * 70)

    try:
        run_schema_migrations(engine)
    except Exception as e:
        print(f"  [*] Notice on schema migrations: {e}")

    db = None
    try:
        db = SessionLocal()
        db.execute(sql_text("SELECT 1"))
    except Exception as e:
        print(f"  [*] Database unavailable ({e}); continuing without DB registration.")
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        db = None

    try:
        report = run_reproducible_training_and_evaluation(
            extracted_root=final_data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            device_name=resolved_device,
            upload_to_b2=(not args.no_b2_upload),
            activate_for_production=bool(args.activate_for_production),
            early_stopping_patience=args.patience,
            allow_cpu=args.allow_cpu,
            allow_low_memory=args.allow_low_memory,
            db=db,
        )
    finally:
        if db is not None:
            db.close()

    seg = report["evaluation_metrics"]["segmentation"]
    cls_m = report["evaluation_metrics"]["standard_plane_classification"]
    bio = report["evaluation_metrics"]["biometry_and_landmarks"]

    print("\n" + "=" * 70)
    print("  TRAINING & HELD-OUT EVALUATION COMPLETED")
    print("=" * 70)
    print(f"  Model Version Tag:      {report['version_tag']}")
    print(f"  Best Val Epoch:         Epoch {report.get('best_epoch', 'N/A')}")
    print(f"  Held-out Test Dice:     {seg['fetal_head_dice_mean']} (95% CI: {seg['fetal_head_dice_ci95']})")
    print(f"  Held-out Test IoU:      {seg['fetal_head_iou_mean']}")
    print(f"  Baseline Otsu Dice:     {seg['baseline_otsu_fetal_head_dice_mean']}")
    print(f"  Shallow Baseline Dice:  {seg['baseline_supervised_shallow_fetal_head_dice_mean']}")
    print(f"  Pubic Symphysis Dice:   {seg['pubic_symphysis_dice_mean']} (95% CI: {seg['pubic_symphysis_dice_ci95']})")
    print(f"  Standard Plane F1:      {cls_m['f1_score']} (Sensitivity: {cls_m['sensitivity']}, Specificity: {cls_m['specificity']})")
    print(f"  QC Accepted Contours:   {bio['qc_accepted_contours']} / {bio['qc_accepted_contours'] + bio['qc_rejected_contours']}")
    print(f"  B2 Model Artifact Key:  {report.get('b2_artifact_key')}")
    print("=" * 70 + "\n")

    # Automatically back up trained checkpoint and diagnostics to Google Drive if mounted
    ckpt_path = Path(report.get("checkpoint_path", PROJECT_ROOT / "AI" / "models" / "weights" / f"{report['version_tag']}.pt"))
    drive_models_dir = Path("/content/drive/MyDrive/Fetalytics_Models")
    if Path("/content/drive/MyDrive").exists() and ckpt_path.exists():
        drive_models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_path, drive_models_dir / ckpt_path.name)
        report_json = PROJECT_ROOT / "results" / "reports" / "training_evaluation_report.json"
        if report_json.exists():
            shutil.copy2(report_json, drive_models_dir / report_json.name)
        diag_dir = PROJECT_ROOT / "results" / "diagnostics"
        if diag_dir.exists():
            for artifact in diag_dir.glob("*"):
                if artifact.is_file():
                    shutil.copy2(artifact, drive_models_dir / artifact.name)
        print(f"  [+] Saved trained checkpoint to Google Drive: {drive_models_dir / ckpt_path.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

