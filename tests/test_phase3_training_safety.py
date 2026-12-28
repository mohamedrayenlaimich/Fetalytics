from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest
import torch

from AI.preprocessing.pipeline import PreprocessingConfig, encode_segmentation_mask
from AI.training import train_cloud, trainer
from AI.training.preflight import (
    SystemMemory,
    TrainingEnvironmentError,
    check_training_environment,
)
from AI.training.trainer import TrainingSample, UltrasoundMultiTaskDataset


def test_preflight_blocks_cpu_by_default() -> None:
    with pytest.raises(TrainingEnvironmentError, match="CPU training"):
        check_training_environment(
            "auto",
            cuda_available=False,
            memory=SystemMemory(total_gb=32.0, available_gb=16.0),
        )


def test_preflight_blocks_low_memory_even_with_cuda() -> None:
    with pytest.raises(TrainingEnvironmentError, match="RAM"):
        check_training_environment(
            "auto",
            cuda_available=True,
            memory=SystemMemory(total_gb=7.7, available_gb=0.6),
        )


def test_preflight_allows_cloud_gpu_host() -> None:
    resolved = check_training_environment(
        "auto",
        cuda_available=True,
        memory=SystemMemory(total_gb=12.7, available_gb=11.0),
    )
    assert resolved == "cuda"


def test_preflight_requires_override_for_cpu_and_low_memory() -> None:
    resolved = check_training_environment(
        "cpu",
        allow_cpu=True,
        allow_low_memory=True,
        cuda_available=False,
        memory=SystemMemory(total_gb=4.0, available_gb=0.2),
    )
    assert resolved == "cpu"


def test_encode_segmentation_mask_returns_compact_uint8() -> None:
    raw = np.zeros((128, 128), dtype=np.uint8)
    raw[10:25, 10:25] = 127
    raw[60:100, 50:110] = 255
    classes = encode_segmentation_mask(raw, target_size=(128, 128))
    assert classes.dtype == np.uint8
    assert set(np.unique(classes).tolist()) == {0, 1, 2}


def test_augmentation_keeps_mask_aligned_with_image() -> None:
    rng = np.random.default_rng(7)
    image = rng.normal(50, 20, size=(512, 512, 3)).clip(0, 255).astype(np.uint8)
    mask_cls = np.zeros((512, 512), dtype=np.uint8)
    mask_cls[190:310, 210:330] = 2
    expected_fraction = float((mask_cls == 2).mean())

    sample = TrainingSample(
        subject_id="SUBJ-AUG",
        video_name="test_1_1.avi",
        frame_index=1,
        image_bgr=image,
        mask_classes=mask_cls,
        is_standard_plane=1,
    )
    dataset = UltrasoundMultiTaskDataset(
        [sample],
        PreprocessingConfig(target_height=256, target_width=256),
        augment=True,
        seed=11,
    )
    for _ in range(5):
        item = dataset[0]
        mask = item["mask"].numpy()
        assert mask.shape == (256, 256)
        fraction = float((mask == 2).mean())
        assert 0.6 * expected_fraction < fraction < 1.6 * expected_fraction
        ys, xs = np.nonzero(mask == 2)
        assert len(xs) > 0
        assert 40 < float(xs.mean()) < 216
        assert 40 < float(ys.mean()) < 216


def test_load_iugc_ignores_train_subdirectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    extracted = tmp_path / "extracted"
    (extracted / "val" / "videos").mkdir(parents=True)
    (extracted / "test" / "videos").mkdir(parents=True)
    (extracted / "train" / "videos").mkdir(parents=True)
    calls: list[str] = []

    def fake_loader(subset_dir: Path, cfg: PreprocessingConfig, max_videos=None):
        calls.append(subset_dir.name)
        if subset_dir.name == "val":
            sids = ["VAL-A"]
        elif subset_dir.name == "test":
            sids = ["TEST-A", "TEST-B", "TEST-C", "TEST-D", "TEST-E"]
        else:
            sids = ["TRAIN-X"]
        return [
            TrainingSample(
                subject_id=sid,
                video_name=f"{sid}.avi",
                frame_index=0,
                image_bgr=np.zeros((8, 8, 3), dtype=np.uint8),
                mask_classes=np.zeros((8, 8), dtype=np.uint8),
                is_standard_plane=1,
            )
            for sid in sids
        ]

    monkeypatch.setattr(trainer, "_load_subset_directory_samples", fake_loader)
    splits, split_subjects = trainer.load_iugc_samples_from_extracted_dir(
        extracted,
        PreprocessingConfig(target_height=64, target_width=64),
    )
    assert set(calls) == {"val", "test"}
    all_subjects = {s.subject_id for items in splits.values() for s in items}
    assert "TRAIN-X" not in all_subjects
    assert "VAL-A" in all_subjects and "TEST-A" in all_subjects

    seen: set[str] = set()
    for sp in ("train", "val", "test"):
        assert seen.isdisjoint(split_subjects[sp])
        seen.update(split_subjects[sp])


def _encode_png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_load_iugc_cache_fallback_decodes_compact_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_path = tmp_path / "AI" / "datasets" / "iugc_340_keyframes_cache.pt"
    cache_path.parent.mkdir(parents=True)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:32, 16:32] = 2
    sig = _encode_png(image)
    msg = _encode_png(mask)
    subject_by_split = {"train": "SUBJ-TRN", "val": "SUBJ-VAL", "test": "SUBJ-TST"}
    packed = {
        "split_subjects": {sp: [sid] for sp, sid in subject_by_split.items()},
        "splits": {
            sp: [
                {
                    "subject_id": subject_by_split[sp],
                    "video_name": f"{sp}.avi",
                    "frame_index": 0,
                    "img_png": sig,
                    "mask_png": msg,
                    "is_standard_plane": 1,
                    "gt_biometry": {"hsd_px": 10.0, "aop_deg": 45.0},
                    "quality_score": 80.0,
                }
            ]
            for sp in ("train", "val", "test")
        },
    }
    torch.save(packed, cache_path)
    monkeypatch.setattr(trainer, "BASE_DIR", tmp_path)
    extracted = tmp_path / "empty_extracted"
    extracted.mkdir()

    splits, split_subjects = trainer.load_iugc_samples_from_extracted_dir(
        extracted,
        PreprocessingConfig(target_height=64, target_width=64),
    )
    assert sum(len(v) for v in splits.values()) == 3
    assert split_subjects == {
        "train": ["SUBJ-TRN"],
        "val": ["SUBJ-VAL"],
        "test": ["SUBJ-TST"],
    }
    sample = splits["train"][0]
    assert sample.mask_classes is not None
    assert sample.mask_classes.dtype == np.uint8
    assert int((sample.mask_classes == 2).sum()) == 256


def test_train_archive_detection() -> None:
    assert train_cloud._is_train_archive("train.zip")
    assert train_cloud._is_train_archive("train-2025.zip")
    assert train_cloud._is_train_archive("iugc_train_part1.zip")
    assert not train_cloud._is_train_archive("val.zip")
    assert not train_cloud._is_train_archive("test.zip")
    assert not train_cloud._is_train_archive("DatasetV3.zip")
    assert not train_cloud._is_train_archive("constraint.zip")


def test_nested_zip_extraction_skips_train_archive(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    val_zip = tmp_path / "val.zip"
    train_zip = tmp_path / "train.zip"
    with zipfile.ZipFile(val_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("val/seg/sample.png", rng.bytes(4096))
    with zipfile.ZipFile(train_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train/seg/secret.png", rng.bytes(4096))

    train_cloud.extract_all_nested_zips(tmp_path)
    assert (tmp_path / "val" / "seg" / "sample.png").exists()
    assert not (tmp_path / "train" / "seg" / "secret.png").exists()
    assert train_zip.exists()
    assert not val_zip.exists()
