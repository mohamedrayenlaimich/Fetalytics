"""Lightweight IUGC Phase 3 dataset sanity audit (no video decoding, no training).

Usage:
    python AI/training/audit_data.py --extracted-dir tmp_ingest/DatasetV3/extracted
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from AI.datasets.ingestion import (
    assign_subject_splits,
    extract_subject_id_from_filename,
    verify_no_subject_leakage,
)

SUBSET_NAMES = ("val", "test")
EXPECTED_MASK_VALUES = {0, 127, 255}


def _read_seg_info(subset_dir: Path) -> Dict[str, int]:
    info: Dict[str, int] = {}
    csv_path = subset_dir / "seg" / "seg_info.csv"
    if not csv_path.exists():
        return info
    with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            fn = (row.get("filename") or "").strip()
            idx_str = (row.get("labeled_frame_index") or row.get("labeled_index") or "0").strip()
            if "," in idx_str:
                idx_str = idx_str.split(",")[0].strip()
            if fn and idx_str.isdigit():
                info[fn] = int(idx_str)
    return info


def _read_sp_nsp_info(subset_dir: Path) -> Dict[str, Tuple[List[int], List[int]]]:
    mapping: Dict[str, Tuple[List[int], List[int]]] = {}
    for info_name in ("val_info.csv", "test_info.csv", "train_info.csv"):
        csv_path = subset_dir / info_name
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                fn = (row.get("filename") or "").strip()
                try:
                    sp_list = [int(x) for x in ast.literal_eval(row.get("SP_index") or "[]")]
                except Exception:
                    sp_list = []
                try:
                    nsp_list = [int(x) for x in ast.literal_eval(row.get("NSP_index") or "[]")]
                except Exception:
                    nsp_list = []
                mapping[fn] = (sp_list, nsp_list)
    return mapping


def _resolve_mask_path(subset_dir: Path, stem: str, labeled_fidx: int) -> Optional[Path]:
    candidates = [
        subset_dir / "seg" / f"{stem}_{labeled_fidx}.png",
        subset_dir / "seg" / f"{stem}.png",
        subset_dir / "seg" / f"{stem}_{labeled_fidx}_6.png",
    ]
    return next((c for c in candidates if c.exists()), None)


def audit_extracted_dataset(
    extracted_root: Path,
    *,
    verify_cache: bool = False,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate the val/test cohort used by Phase 3 and return a JSON-serializable report."""
    extracted_root = Path(extracted_root)
    report: Dict[str, Any] = {
        "extracted_root": str(extracted_root),
        "subsets": {},
        "totals": {},
        "class_fractions": {},
        "subject_split_counts": {},
        "subject_leakage_detected": False,
        "issues": [],
        "warnings": [],
    }
    issues: List[str] = report["issues"]
    warnings: List[str] = report["warnings"]

    class_pixels = np.zeros(3, dtype=np.int64)
    pixel_total = 0
    total_videos = 0
    total_masks = 0
    total_pairs = 0
    total_nsp = 0
    total_sp = 0
    all_subject_to_splits: Dict[str, set] = {}
    split_subjects_manifest: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for subset_name in SUBSET_NAMES:
        subset_dir = extracted_root / subset_name
        if not subset_dir.exists():
            issues.append(f"Missing subset directory: {subset_dir}")
            continue

        videos = sorted((subset_dir / "videos").glob("*.avi"))
        seg_info = _read_seg_info(subset_dir)
        sp_nsp = _read_sp_nsp_info(subset_dir)
        subjects = sorted({extract_subject_id_from_filename(v.name) for v in videos})
        split_map = assign_subject_splits(subjects, seed=42)
        for sid, sp in split_map.items():
            all_subject_to_splits.setdefault(sid, set()).add(sp)
            split_subjects_manifest[sp].append(sid)

        subset_pairs = 0
        subset_masks = 0
        subset_sp = 0
        subset_nsp = 0
        missing_masks: List[str] = []
        bad_masks: List[str] = []
        for vpath in videos:
            stem = vpath.stem
            fidx = seg_info.get(vpath.name, 0)
            mask_path = _resolve_mask_path(subset_dir, stem, fidx)
            sp_list, nsp_list = sp_nsp.get(vpath.name, ([], []))
            if sp_list:
                subset_sp += 1
            if nsp_list:
                subset_nsp += 1
            if mask_path is None:
                missing_masks.append(vpath.name)
                continue
            subset_masks += 1
            mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask_raw is None:
                bad_masks.append(f"{mask_path.name}: unreadable")
                continue
            unique_vals = {int(v) for v in np.unique(mask_raw)}
            if unique_vals - EXPECTED_MASK_VALUES:
                bad_masks.append(f"{mask_path.name}: unexpected values {sorted(unique_vals)}")
                continue
            if mask_raw.ndim != 2:
                bad_masks.append(f"{mask_path.name}: expected 2D mask, got {mask_raw.shape}")
                continue
            subset_pairs += 1
            class_pixels[0] += int(np.count_nonzero(mask_raw == 0))
            class_pixels[1] += int(np.count_nonzero((mask_raw >= 80) & (mask_raw < 190)))
            class_pixels[2] += int(np.count_nonzero(mask_raw >= 190))
            pixel_total += int(mask_raw.size)

        report["subsets"][subset_name] = {
            "videos": len(videos),
            "masks_resolved": subset_masks,
            "valid_pairs": subset_pairs,
            "standard_plane_videos": subset_sp,
            "nsp_videos": subset_nsp,
            "subjects": len(subjects),
            "split_subjects": {sp: sum(1 for s in subjects if split_map.get(s) == sp) for sp in ("train", "val", "test")},
            "missing_masks": missing_masks[:20],
            "missing_mask_count": len(missing_masks),
            "bad_masks": bad_masks[:20],
            "bad_mask_count": len(bad_masks),
        }
        total_videos += len(videos)
        total_masks += subset_masks
        total_pairs += subset_pairs
        total_sp += subset_sp
        total_nsp += subset_nsp
        if missing_masks:
            issues.append(f"{subset_name}: {len(missing_masks)} videos without a resolvable mask")
        if bad_masks:
            issues.append(f"{subset_name}: {len(bad_masks)} invalid masks")
        if not videos:
            issues.append(f"{subset_name}: no .avi videos found")

    leakage = verify_no_subject_leakage(all_subject_to_splits)
    report["subject_leakage_detected"] = leakage
    if leakage:
        issues.append("Subject leakage detected across train/val/test splits")
    report["subject_split_counts"] = {
        sp: len(sorted(set(sids))) for sp, sids in split_subjects_manifest.items()
    }
    if pixel_total > 0:
        report["class_fractions"] = {
            "background": round(float(class_pixels[0] / pixel_total), 4),
            "pubic_symphysis": round(float(class_pixels[1] / pixel_total), 4),
            "fetal_head": round(float(class_pixels[2] / pixel_total), 4),
        }
    report["totals"] = {
        "videos": total_videos,
        "masks_resolved": total_masks,
        "valid_pairs": total_pairs,
        "standard_plane_videos": total_sp,
        "nsp_videos": total_nsp,
        "subjects": len(all_subject_to_splits),
        "split_subjects": {sp: len(sorted(set(sids))) for sp, sids in split_subjects_manifest.items()},
    }

    if total_pairs == 0:
        issues.append("No valid segmented pairs found under val/test")
    if total_nsp == 0:
        warnings.append("No NSP frames found; standard-plane classifier will have no negatives")
    if total_pairs != total_masks:
        issues.append("Some resolved masks failed validation")

    if verify_cache:
        cache_file = Path(cache_path) if cache_path else (
            PROJECT_ROOT / "AI" / "datasets" / "iugc_340_keyframes_cache.pt"
        )
        if not cache_file.exists():
            warnings.append(f"Cache not found at {cache_file}; skipped cache check")
        else:
            try:
                import torch

                packed = torch.load(str(cache_file), map_location="cpu", weights_only=False)
                cache_splits = packed.get("splits", {})
                cache_subjects = packed.get("split_subjects", {})
                cache_to_splits: Dict[str, set] = {}
                cache_counts = {sp: len(cache_splits.get(sp, [])) for sp in ("train", "val", "test")}
                for sp_name, items in cache_splits.items():
                    for item in items:
                        cache_to_splits.setdefault(item["subject_id"], set()).add(sp_name)
                cache_leak = verify_no_subject_leakage(cache_to_splits)
                report["cache"] = {
                    "path": str(cache_file),
                    "counts": cache_counts,
                    "total": sum(cache_counts.values()),
                    "split_subjects": {sp: len(cache_subjects.get(sp, [])) for sp in ("train", "val", "test")},
                    "subject_leakage_detected": cache_leak,
                }
                if cache_leak:
                    issues.append("Cache split_subjects contain subject leakage")
            except Exception as exc:
                issues.append(f"Failed to inspect cache {cache_file}: {exc}")

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Lightweight IUGC Phase 3 dataset sanity audit")
    parser.add_argument(
        "--extracted-dir",
        type=Path,
        default=Path("tmp_ingest") / "DatasetV3" / "extracted",
        help="Extracted dataset root containing val/ and test/",
    )
    parser.add_argument("--verify-cache", action="store_true", help="Also inspect the local keyframe cache")
    parser.add_argument("--cache-path", type=Path, default=None, help="Optional override cache path")
    parser.add_argument("--json-out", type=Path, default=None, help="Write the audit report JSON here")
    args = parser.parse_args(argv)

    report = audit_extracted_dataset(
        args.extracted_dir,
        verify_cache=args.verify_cache,
        cache_path=args.cache_path,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
