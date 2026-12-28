# Fetalytics Model Card

**Last updated:** 2026-12-28  
**Status:** Research prototype checkpoint only. **Not a medical device. Not validated for clinical use.**

## Model Details

- **Model:** `FetalHeadUNet-v1.0-seed42` (checkpoint file `fetal_head_unet_best.pt`)
- **Architecture:** `FetalHeadUNet` v1, a 4-level residual U-Net with a 3-class segmentation head and an auxiliary standard-plane head (`use_context_stage=False`)
- **Parameters:** 1,142,020
- **Input:** Preprocessed grayscale ultrasound image, 1 x 256 x 256 (CLAHE, normalization per `PreprocessingConfig`)
- **Output:** Pixel-wise class mask; classes `0 = background`, `1 = pubic symphysis`, `2 = fetal head`
- **Checkpoint metadata:** version tag `FetalHeadUNet-v1.0-seed42`; recorded epoch `3`; recorded best validation combined Dice `0.0287`
- **Checkpoint file:** `AI/models/weights/fetal_head_unet_best.pt` (not committed to Git)
- **Checkpoint size:** 4,611,322 bytes
- **SHA-256:** `030b0154d62dd07aec3781abd3651cb55088c42d688f34291c0e7ba402c6bc45`
- **Checkpoint date:** 2026-10-29 20:25:24 +01:00 (local file modification time)
- **Duplicate local copy:** `AI/models/weights/FetalHeadUNet-v1.0-seed42_ORIGINAL.pt` has the same size and SHA-256

This checkpoint is the older v1 architecture. It is not the v2 context-stage model described by the current training pipeline.

## Intended Use and Scope

Fetalytics is a research prototype for AI-assisted analysis of fetal ultrasound images and video. The current scope covers:

- Fetal head segmentation
- Pubic symphysis segmentation
- Downstream biometry where the extracted contour passes quality control: BPD, OFD, HC, HSD, and AOP
- Standard-plane classification as part of the broader project scope; it is not independently validated for this checkpoint

This model must not be used for diagnosis, clinical decision-making, autonomous reporting, or as the sole basis for patient care. All outputs are research outputs and require review by a qualified healthcare professional.

## Training Data

- **Dataset:** IUGC2024, referenced in the repository as `IUGC2024-Fetal-Ultrasound-V3`
- **Local cohort prepared for evaluation:** 143 unique subjects; 340 segmented keyframe pairs and 300 additional non-standard-plane samples (640 cached samples total)
- **Split method:** deterministic subject-level 70/15/15 split with `seed=42`; subject identifiers are shuffled and partitioned so no subject appears in more than one split. The loader asserts disjoint train/validation/test subject sets.
- **Split sizes:** 100 train subjects, 21 validation subjects, 22 held-out test subjects
  - Segmented samples: 225 train / 58 validation / 57 held-out test
  - Additional non-standard-plane samples: 196 train / 56 validation / 48 held-out test
- **Evaluation split caveat:** this is an internal subject-level holdout over the locally available cohort. It was not verified as the official IUGC2024 challenge test protocol.

### Dataset and Image Licence Note

The IUGC2024 dataset, dataset caches, and sample ultrasound images are not redistributed in this Git repository. No dataset licence file was found in the local dataset copy during this review. Obtain the data from its official source and comply with its access, licence, and redistribution terms before using or sharing the data, caches, or derived images. The dataset cache was removed from Git tracking while kept locally for evaluation.

## Training Procedure

The repository's training pipeline uses PyTorch with subject-disjoint splits, 256 x 256 preprocessing, AdamW, a cosine learning-rate schedule, weighted cross-entropy plus per-class balanced Dice loss, and a small auxiliary standard-plane loss. This checkpoint is a v1 checkpoint with recorded epoch 3 and best validation combined Dice 0.0287; it was not retrained for this evaluation. No training was run as part of this model-card evaluation.

## Evaluation

Evaluation was run on the found local checkpoint without training, using the existing held-out data loader, preprocessing, segmentation metric functions, and biometry extraction code.

- **Test subjects:** 22
- **Test samples total:** 105
- **Segmented test images evaluated:** 57 (48 additional non-standard-plane samples were not part of segmentation scoring)
- **Split:** deterministic subject-level 70/15/15 holdout, `seed=42`, zero subject leakage asserted by the loader
- **Biometry QC:** 0 accepted / 57 rejected

### Segmentation Metrics

Metrics are computed at the 256 x 256 preprocessing resolution using the repository's `compute_segmentation_metrics_detailed` function. Confidence intervals are 95% bootstrap intervals from that function.

| Class | n | Dice mean | Dice 95% CI | IoU mean | IoU 95% CI | Sensitivity | Specificity |
|---|---:|---:|---|---:|---|---:|---:|
| Fetal head (class 2) | 57 | 0.1049 | 0.0808–0.1324 | 0.0584 | 0.0446–0.0745 | 0.1483 | 0.6040 |
| Pubic symphysis (class 1) | 57 | 0.0000 | 0.0000–0.0000 | 0.0000 | 0.0000–0.0000 | 0.0000 | 1.0000 |

Background is not reported by the existing evaluation summary.

### Biometry and Landmark Error

All fetal head predictions failed the repository contour quality-control check, so no biometric measurements were produced. MAE is therefore **not available** for every requested measurement:

| Measurement | Unit | MAE | n |
|---|---|---:|---:|
| BPD | px (uncalibrated) | Not available | 0 |
| OFD | px (uncalibrated) | Not available | 0 |
| HC | px (uncalibrated) | Not available | 0 |
| HSD | px (uncalibrated) | Not available | 0 |
| AOP | degrees | Not available | 0 |

The null results are a model/QC outcome, not a zero-error result.

### Standard-Plane Classification

Standard-plane classification metrics were not independently evaluated for this v1 checkpoint. The repository's dedicated classifier evaluation path belongs to the newer v2 pipeline.

## Limitations

- **Performance is poor:** fetal head Dice is 0.1049 and IoU is 0.0584; pubic symphysis is not detected on the held-out test set.
- **No usable biometry:** all 57 test contours failed QC, so BPD/OFD/HC/HSD/AOP accuracy could not be measured.
- **Early checkpoint:** the checkpoint metadata records epoch 3 and best validation combined Dice 0.0287.
- **Single-dataset evidence:** results cover one locally prepared IUGC2024 cohort and do not establish multi-center or external validity.
- **No calibration guarantee:** linear biometry requires accurate `pixel_spacing_mm` from the ultrasound system. The evaluation ran in uncalibrated pixel space; no millimetre-level accuracy is claimed. AOP is scale-invariant but still depends on segmentation quality and landmark geometry.
- **Not the current architecture:** this is the v1 segmentation model, not the v2 context-stage model.
- **No clinical validation:** no prospective clinical, reader-study, subgroup, or deployment validation has been performed.

## Calibration Warning

Do not guess or infer `pixel_spacing_mm`. Linear measurements (BPD, OFD, HC, HSD) are pixel-only without explicit machine calibration and must not be interpreted as clinical millimetre measurements. Contour QC rejection means no measurement should be reported.

## Safety Statement

**Fetalytics is not a medical device.** It is a research prototype. It must not be used for autonomous diagnosis, clinical decision-making, or patient care. Outputs may be inaccurate and must be independently verified by a qualified healthcare professional.
