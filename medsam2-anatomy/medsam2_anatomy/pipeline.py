"""
Batch MedSAM2 Pipeline for NIfTI Inputs

Processes multiple NIfTI scans through MedSAM2 with optional resampling and
morphological smoothing.

Pipeline:
1. Load NIfTI scan (preserve spatial metadata)
2. Resample to isotropic spacing (optional, linear interpolation)
3. Run MedSAM2 segmentation (bounding-box, 2-D mask, or text prompt)
4. Resample segmentation back to original spacing
5. Apply morphological smoothing (optional)

Usage (as a module)::

    from medsam2_anatomy.pipeline import process_single_scan, BatchConfig

    config = BatchConfig(
        prompt_mode="text",
        anatomy_names=["humerus_left", "scapula_right"],
        modality="CT",
        ct_window="bone",
    )
    result = process_single_scan(nifti_path, "subject1", output_dir, config)

Author: DMU-ORX Research Team
License: Apache-2.0
"""

import sys
import os
import argparse
import logging
import json
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from datetime import datetime
from dataclasses import dataclass, field

import pandas as pd
import SimpleITK as sitk
import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
# Data-classes
# ===========================================================================

@dataclass
class BatchConfig:
    """Configuration for a batch MedSAM2 run."""

    input_dir: str = ""
    output_dir: str = ""

    prompt_mode: str = "text"
    anatomy_names: Optional[List[str]] = None
    bbox: Optional[List[int]] = None
    middle_slice_idx: Optional[int] = None
    mask_dir: Optional[str] = None

    modality: str = "CT"
    ct_window: str = "bone"
    device: str = "gpu"
    score_threshold: float = 0.0
    largest_cc_only: bool = True

    ts_fast: bool = True
    text_prompt_type: str = "bbox"
    num_prompt_slices: int = 1

    resample_spacing: Optional[float] = None
    scan_interpolation: str = "linear"

    smoothing_method: Optional[str] = None
    smoothing_radius: int = 2
    kernel_type: str = "ball"

    csv_file: Optional[str] = None
    dir_path: Optional[str] = None
    subfolder_column: str = "experiment_label"
    nii_filename_column: str = "nii_filename"

    skip_existing: bool = False
    keep_intermediate: bool = True
    verbose: bool = False

    save_debug_slice: bool = False


@dataclass
class ScanResult:
    """Outcome for a single scan."""

    scan_path: Path = None
    subject: str = ""
    success: bool = False

    original_nifti: Optional[Path] = None
    resampled_nifti: Optional[Path] = None
    segmentation_raw: Optional[Path] = None
    segmentation_original_spacing: Optional[Path] = None
    segmentation_smoothed: Optional[Path] = None

    original_spacing: Optional[Tuple[float, float, float]] = None
    processing_time: float = 0.0
    error: Optional[str] = None


# ===========================================================================
# CT window presets  (centre, width) for debug visualisation
# ===========================================================================

CT_WINDOW_PRESETS: Dict[str, Tuple[float, float]] = {
    "bone":        (400, 1800),
    "soft_tissue": (40, 400),
    "lung":        (-600, 1500),
    "brain":       (40, 80),
}


# ===========================================================================
# File discovery
# ===========================================================================

def find_nifti_files(input_dir: Path) -> List[Tuple[Path, str]]:
    """Find all NIfTI files inside ``input_dir/<subject>/*.nii.gz``."""
    nifti_files: List[Tuple[Path, str]] = []

    for subject_dir in sorted(input_dir.iterdir()):
        if not subject_dir.is_dir():
            continue
        subject_label = subject_dir.name
        for nifti_file in subject_dir.glob("*.nii.gz"):
            nifti_files.append((nifti_file, subject_label))
        for nifti_file in subject_dir.glob("*.nii"):
            if not str(nifti_file).endswith(".nii.gz"):
                nifti_files.append((nifti_file, subject_label))

    return nifti_files


def find_nifti_files_from_csv(
    csv_path: Path,
    dir_path: Path,
    subfolder_col: str = "experiment_label",
    filename_col: str = "nii_filename",
) -> List[Tuple[Path, str]]:
    """Discover NIfTI files listed in a CSV instead of walking directories."""
    if not csv_path.is_file():
        logger.error("CSV file not found: %s", csv_path)
        return []

    df = pd.read_csv(csv_path)
    logger.info("CSV loaded: %d rows from %s", len(df), csv_path.name)

    for col in (subfolder_col, filename_col):
        if col not in df.columns:
            logger.error(
                "Column '%s' not found in CSV. Available: %s",
                col,
                ", ".join(df.columns),
            )
            return []

    nifti_files: List[Tuple[Path, str]] = []
    missing = 0

    for _, row in df.iterrows():
        subject = str(row[subfolder_col]).strip()
        filename = str(row[filename_col]).strip()
        full_path = dir_path / subject / filename

        if not full_path.is_file():
            logger.warning("  File not found, skipping: %s", full_path)
            missing += 1
            continue

        nifti_files.append((full_path, subject))

    logger.info(
        "Resolved %d NIfTI files (%d missing) from CSV",
        len(nifti_files),
        missing,
    )
    return nifti_files


# ===========================================================================
# Pipeline steps
# ===========================================================================

def step1_resample_scan(
    nifti_path: Path,
    output_dir: Path,
    target_spacing: float,
    interpolation: str = "linear",
    output_basename: Optional[str] = None,
) -> Tuple[Path, Tuple[float, float, float]]:
    """Step 1 — resample the scan to isotropic spacing."""
    from medsam2_anatomy.resampling import (
        resample_to_isotropic,
        needs_resampling,
        get_interpolation_method,
    )

    logger.info("  [Step 1] Resampling scan...")

    image = sitk.ReadImage(str(nifti_path))
    original_spacing = image.GetSpacing()
    logger.info(
        "    Original spacing: %.3f x %.3f x %.3f mm",
        *original_spacing,
    )

    needs_resample, reason = needs_resampling(image, target_spacing)
    if not needs_resample:
        logger.info("    Resampling not needed: %s", reason)
        return nifti_path, original_spacing

    logger.info("    Resampling to %.1f mm isotropic (%s)", target_spacing, interpolation)

    interp_method = get_interpolation_method(interpolation)
    resampled = resample_to_isotropic(
        image=image,
        target_spacing=target_spacing,
        interpolator=interp_method,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_basename or nifti_path.stem.replace(".nii", "")
    out_path = output_dir / f"{base}_resampled_{target_spacing}mm.nii.gz"
    sitk.WriteImage(resampled, str(out_path))
    logger.info("    Saved: %s", out_path.name)

    return out_path, original_spacing


def step2_segment(
    nifti_path: Path,
    output_dir: Path,
    config: BatchConfig,
    output_basename: Optional[str] = None,
) -> Optional[Path]:
    """Step 2 — run MedSAM2 segmentation."""
    logger.info("  [Step 2] Running MedSAM2 segmentation...")

    try:
        from medsam2_anatomy.medsam2_api import MedSAM2API

        api = MedSAM2API(device=config.device)

        output_dir.mkdir(parents=True, exist_ok=True)
        base = output_basename or nifti_path.stem.replace(".nii", "")
        seg_path = output_dir / f"{base}_medsam2_seg.nii.gz"

        seg_kwargs: Dict = {
            "prompt_mode": config.prompt_mode,
            "modality": config.modality,
            "ct_window": config.ct_window,
            "score_threshold": config.score_threshold,
            "largest_cc_only": config.largest_cc_only,
            "quiet": not config.verbose,
            "verbose": config.verbose,
        }

        if config.prompt_mode == "bounding_box":
            seg_kwargs["bbox"] = config.bbox
            seg_kwargs["middle_slice_idx"] = config.middle_slice_idx

        elif config.prompt_mode == "mask_2d":
            mask_2d = _load_mask_for_scan(nifti_path, config.mask_dir)
            if mask_2d is None:
                logger.error("    No mask found for %s", nifti_path.name)
                return None
            seg_kwargs["mask_2d"] = mask_2d
            seg_kwargs["middle_slice_idx"] = config.middle_slice_idx

        elif config.prompt_mode == "text":
            seg_kwargs["anatomy_names"] = config.anatomy_names
            seg_kwargs["ts_fast"] = config.ts_fast
            seg_kwargs["text_prompt_type"] = config.text_prompt_type
            seg_kwargs["num_prompt_slices"] = config.num_prompt_slices

        result = api.segment(
            input_path=nifti_path,
            output_path=seg_path,
            **seg_kwargs,
        )

        logger.info("    MedSAM2 complete (%.1f s)", result.elapsed_time)
        return seg_path

    except ImportError as exc:
        logger.error("    MedSAM2 import failed: %s", exc)
        return None
    except Exception as exc:
        logger.error("    MedSAM2 segmentation error: %s", exc)
        return None


def _load_mask_for_scan(
    nifti_path: Path,
    mask_dir: Optional[str],
) -> Optional[np.ndarray]:
    """Load a 2-D binary mask matching a scan name from *mask_dir*."""
    if mask_dir is None:
        return None

    stem = nifti_path.stem.replace(".nii", "")
    mask_dir_p = Path(mask_dir)

    npy_path = mask_dir_p / f"{stem}.npy"
    if npy_path.exists():
        return np.load(str(npy_path)).astype(bool)

    png_path = mask_dir_p / f"{stem}.png"
    if png_path.exists():
        from PIL import Image as PILImage

        mask = np.array(PILImage.open(str(png_path)).convert("L"))
        return (mask > 127).astype(bool)

    return None


def step3_resample_back(
    segmentation_path: Path,
    reference_path: Path,
    output_dir: Path,
    output_basename: Optional[str] = None,
) -> Optional[Path]:
    """Step 3 — resample the segmentation back to the original spacing."""
    logger.info("  [Step 3] Resampling segmentation to original spacing...")

    try:
        seg_image = sitk.ReadImage(str(segmentation_path))
        ref_image = sitk.ReadImage(str(reference_path))

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(ref_image)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampled = resampler.Execute(seg_image)

        output_dir.mkdir(parents=True, exist_ok=True)
        base = output_basename or segmentation_path.stem.replace(".nii", "")
        out_path = output_dir / f"{base}_seg.nii.gz"
        sitk.WriteImage(resampled, str(out_path))

        new_sp = resampled.GetSpacing()
        logger.info("    Resampled to %.3f x %.3f x %.3f mm", *new_sp)
        return out_path

    except Exception as exc:
        logger.error("    Resample-back error: %s", exc)
        return None


def step4_smooth(
    segmentation_path: Path,
    output_dir: Path,
    output_basename: Optional[str] = None,
    method: str = "morphological",
    radius: int = 2,
    kernel_type: str = "ball",
) -> Optional[Path]:
    """Step 4 — morphological / SDM smoothing."""
    from medsam2_anatomy.smoothing import (
        morphological_smoothing,
        sdm_smoothing,
        process_multilabel,
        get_kernel_type,
    )

    logger.info("  [Step 4] Smoothing (%s, radius=%d)...", method, radius)

    try:
        image = sitk.ReadImage(str(segmentation_path))
        array = sitk.GetArrayFromImage(image)
        labels = sorted(set(np.unique(array)) - {0})

        if len(labels) == 0:
            logger.warning("    Empty segmentation — nothing to smooth")
            return segmentation_path

        kernel = get_kernel_type(kernel_type)

        if len(labels) == 1:
            binary_mask = sitk.Cast(image > 0, sitk.sitkUInt8)
            if method == "morphological":
                smoothed_mask = morphological_smoothing(binary_mask, radius, kernel)
            else:
                smoothed_mask = sdm_smoothing(binary_mask, radius, "median")
            smoothed_image = sitk.Cast(smoothed_mask, image.GetPixelID()) * int(labels[0])
            smoothed_image.CopyInformation(image)
        else:
            smoothed_image = process_multilabel(
                image=image,
                method=method,
                radius=radius,
                kernel_type=kernel,
                filter_type="median",
                volume_tolerance=0.05,
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        base = output_basename or segmentation_path.stem.replace(".nii", "")
        out_path = output_dir / f"{base}_seg.nii.gz"
        sitk.WriteImage(smoothed_image, str(out_path))
        logger.info("    Saved: %s", out_path.name)
        return out_path

    except Exception as exc:
        logger.error("    Smoothing error: %s", exc)
        return None


# ===========================================================================
# Debug visualisation
# ===========================================================================

def save_middle_slice_debug(
    scan_path: Path,
    seg_path: Path,
    output_dir: Path,
    subject: str,
    middle_slice_idx: Optional[int] = None,
    ct_window: Optional[Tuple[float, float]] = None,
    alpha: float = 0.35,
) -> Optional[Path]:
    """Save a PNG of the middle axial slice with the segmentation overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        scan_img = sitk.ReadImage(str(scan_path))
        seg_img = sitk.ReadImage(str(seg_path))

        scan_arr = sitk.GetArrayFromImage(scan_img)
        seg_arr = sitk.GetArrayFromImage(seg_img)

        if middle_slice_idx is not None:
            z = int(middle_slice_idx)
        else:
            roi_area_per_slice = (seg_arr > 0).sum(axis=(1, 2))
            if roi_area_per_slice.max() == 0:
                logger.warning("    Debug PNG skipped — empty segmentation")
                return None
            z = int(np.argmax(roi_area_per_slice))

        z = np.clip(z, 0, scan_arr.shape[0] - 1)

        ct_slice = scan_arr[z].astype(float)
        seg_slice = seg_arr[z]

        if ct_window is not None:
            wc, ww = ct_window
            vmin, vmax = wc - ww / 2, wc + ww / 2
        else:
            vmin, vmax = float(ct_slice.min()), float(ct_slice.max())
        ct_slice = np.clip(ct_slice, vmin, vmax)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(ct_slice, cmap="gray", vmin=vmin, vmax=vmax, origin="upper")

        if seg_slice.max() > 0:
            mask_rgba = np.zeros((*seg_slice.shape, 4))
            mask_rgba[seg_slice > 0] = [1.0, 0.4, 0.4, alpha]
            ax.imshow(mask_rgba, origin="upper")

        ax.set_title(f"Middle slice: s{z}", fontsize=13, fontweight="bold")
        ax.axis("off")
        fig.tight_layout()

        output_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{subject}_middle_s{z}_debug.png"
        out_path = output_dir / out_name
        fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("    Debug slice saved → %s", out_path.name)
        return out_path

    except Exception as exc:
        logger.error("    Debug slice error: %s", exc)
        return None


# ===========================================================================
# Single-scan orchestrator
# ===========================================================================

def _short_scan_id(subject: str, nifti_path: Path) -> str:
    """Build a short but unique scan ID."""
    stem = nifti_path.stem.replace(".nii", "")
    scan_tag = ""
    if "-scan-" in stem:
        scan_tag = "-scan-" + stem.split("-scan-")[-1]
    return f"{subject}{scan_tag}"


def process_single_scan(
    nifti_path: Path,
    subject: str,
    output_base_dir: Path,
    config: BatchConfig,
) -> ScanResult:
    """Run the full pipeline on one NIfTI scan."""

    result = ScanResult(scan_path=nifti_path, subject=subject)
    result.original_nifti = nifti_path
    start = time.time()

    logger.info("\nProcessing: %s / %s", subject, nifti_path.name)
    logger.info("-" * 50)

    short_name = _short_scan_id(subject, nifti_path)

    try:
        subj_dir = output_base_dir / subject
        seg_input = nifti_path
        original_ref = nifti_path
        was_resampled = False

        # ===== STEP 1: RESAMPLE (optional) ================================
        if config.resample_spacing is not None:
            resamp_dir = subj_dir / "nifti-linear-resampling"
            seg_input, orig_sp = step1_resample_scan(
                nifti_path, resamp_dir, config.resample_spacing,
                config.scan_interpolation, short_name,
            )
            result.original_spacing = orig_sp
            if seg_input != nifti_path:
                result.resampled_nifti = seg_input
                was_resampled = True
        else:
            img = sitk.ReadImage(str(nifti_path))
            result.original_spacing = img.GetSpacing()
            logger.info("  [Step 1] Skipping resampling (not configured)")

        # ===== STEP 2: MEDSAM2 SEGMENTATION ==============================
        seg_raw_dir = subj_dir / "medsam2-segmentation"
        seg_path = step2_segment(seg_input, seg_raw_dir, config, short_name)
        if seg_path is None:
            result.error = "Segmentation failed"
            return result
        result.segmentation_raw = seg_path
        current_seg = seg_path

        # ===== STEP 3: RESAMPLE BACK (if needed) =========================
        if was_resampled:
            seg_orig_dir = subj_dir / "seg-original-size"
            resampled_seg = step3_resample_back(
                current_seg, original_ref, seg_orig_dir, short_name,
            )
            if resampled_seg:
                result.segmentation_original_spacing = resampled_seg
                current_seg = resampled_seg
        else:
            logger.info("  [Step 3] Skipping resample-back (no resampling done)")
            result.segmentation_original_spacing = seg_path

        # ===== STEP 4: SMOOTHING (optional) ===============================
        if config.smoothing_method:
            smooth_dir = subj_dir / "segs-morphological-smoothing"
            smoothed = step4_smooth(
                current_seg, smooth_dir, short_name,
                config.smoothing_method, config.smoothing_radius, config.kernel_type,
            )
            if smoothed:
                result.segmentation_smoothed = smoothed
        else:
            logger.info("  [Step 4] Skipping smoothing (not configured)")

        # ===== DEBUG: save middle-slice visualisation ======================
        if config.save_debug_slice:
            final_seg = (
                result.segmentation_smoothed
                or result.segmentation_original_spacing
                or result.segmentation_raw
            )
            if final_seg is not None:
                debug_dir = subj_dir / "debug-slices"
                ct_wnd = CT_WINDOW_PRESETS.get(config.ct_window)
                save_middle_slice_debug(
                    scan_path=original_ref,
                    seg_path=final_seg,
                    output_dir=debug_dir,
                    subject=short_name,
                    middle_slice_idx=config.middle_slice_idx,
                    ct_window=ct_wnd,
                )

        result.success = True
        result.processing_time = time.time() - start
        logger.info("  Complete (%.1f s)", result.processing_time)

    except Exception as exc:
        result.error = str(exc)
        result.processing_time = time.time() - start
        logger.error("  Error: %s", exc)

    return result


# ===========================================================================
# Batch runner
# ===========================================================================

def run_batch(config: BatchConfig) -> Dict:
    """Process all NIfTI files in the input directory."""

    input_dir = Path(config.input_dir)
    output_dir = Path(config.output_dir)

    logger.info("")
    logger.info("=" * 60)
    logger.info("BATCH MEDSAM2 PIPELINE FOR NIFTI INPUTS")
    logger.info("=" * 60)
    logger.info("Input directory : %s", input_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Prompt mode     : %s", config.prompt_mode)
    if config.anatomy_names:
        logger.info("Anatomy targets : %s", ", ".join(config.anatomy_names))
    if config.prompt_mode == "text":
        ts_mode = "fast" if config.ts_fast else "full"
        logger.info("TS prior mode   : %s", ts_mode)
        logger.info("Text prompt type: %s", config.text_prompt_type)
        logger.info("Prompt slices   : %d", config.num_prompt_slices)
    if config.bbox:
        logger.info("Bounding box    : %s", config.bbox)
    if config.resample_spacing:
        logger.info("Resample spacing: %.1f mm", config.resample_spacing)
    if config.smoothing_method:
        logger.info("Smoothing       : %s (r=%d)", config.smoothing_method, config.smoothing_radius)
    if config.csv_file:
        logger.info("CSV file      : %s", config.csv_file)
        logger.info("Dir path      : %s", config.dir_path)
    logger.info("=" * 60)

    if config.csv_file:
        nifti_files = find_nifti_files_from_csv(
            csv_path=Path(config.csv_file),
            dir_path=Path(config.dir_path),
            subfolder_col=config.subfolder_column,
            filename_col=config.nii_filename_column,
        )
    else:
        nifti_files = find_nifti_files(input_dir)

    if not nifti_files:
        logger.error("No NIfTI files found!")
        return {"total": 0, "success": 0, "failed": 0}

    logger.info("Found %d NIfTI file(s) to process", len(nifti_files))

    results: List[ScanResult] = []
    stats = {"total": len(nifti_files), "success": 0, "failed": 0, "skipped": 0}
    consecutive_failures = 0

    for idx, (nifti_path, subject) in enumerate(nifti_files, 1):
        logger.info("\n[%d/%d]", idx, len(nifti_files))

        if config.skip_existing:
            short = _short_scan_id(subject, nifti_path)
            candidate = output_dir / subject / "medsam2-segmentation" / f"{short}_medsam2_seg.nii.gz"
            if candidate.exists():
                logger.info("  Skipping (output exists): %s", candidate.name)
                stats["skipped"] += 1
                continue

        scan_result = process_single_scan(nifti_path, subject, output_dir, config)
        results.append(scan_result)

        if scan_result.success:
            stats["success"] += 1
            consecutive_failures = 0
        else:
            stats["failed"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 3:
                logger.error(
                    "3 consecutive failures — aborting.  Last error: %s",
                    scan_result.error,
                )
                break

    logger.info("\n" + "=" * 60)
    logger.info("BATCH COMPLETE")
    logger.info("=" * 60)
    logger.info("  Total   : %d", stats["total"])
    logger.info("  Success : %d", stats["success"])
    logger.info("  Failed  : %d", stats["failed"])
    logger.info("  Skipped : %d", stats["skipped"])

    summary_path = output_dir / "batch_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "input_dir": str(config.input_dir),
            "output_dir": str(config.output_dir),
            "prompt_mode": config.prompt_mode,
            "anatomy_names": config.anatomy_names,
            "modality": config.modality,
            "ct_window": config.ct_window,
            "resample_spacing": config.resample_spacing,
            "smoothing_method": config.smoothing_method,
        },
        "stats": stats,
        "results": [
            {
                "subject": r.subject,
                "scan": str(r.scan_path),
                "success": r.success,
                "time": round(r.processing_time, 1),
                "error": r.error,
            }
            for r in results
        ],
    }
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("  Summary saved → %s", summary_path)

    return stats


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch MedSAM2 Pipeline for NIfTI inputs",
    )

    p.add_argument("--input-dir", default=None, help="Directory with subject/scan NIfTIs")
    p.add_argument("--output-dir", default=None, help="Output root directory")

    csv_grp = p.add_argument_group("CSV-driven mode")
    csv_grp.add_argument("--csv-file", default=None,
                         help="CSV file listing scans to process (replaces --input-dir)")
    csv_grp.add_argument("--dir-path", default=None,
                         help="Base directory containing experiment subfolders")
    csv_grp.add_argument("--subfolder-column", default="experiment_label",
                         help='CSV column for subfolder name (default: "experiment_label")')
    csv_grp.add_argument("--nii-filename-column", default="nii_filename",
                         help='CSV column for NIfTI filename (default: "nii_filename")')

    p.add_argument(
        "--prompt-mode",
        default="text",
        choices=["bounding_box", "mask_2d", "text"],
        help="Prompt mode (default: text)",
    )
    p.add_argument("--anatomy", type=str, default=None, help="Comma-separated anatomy names (text mode)")
    p.add_argument("--bbox", type=str, default=None, help="x_min,y_min,x_max,y_max (bbox mode)")
    p.add_argument("--middle-slice", type=int, default=None, help="Middle slice index")
    p.add_argument("--mask-dir", type=str, default=None, help="Directory with 2-D masks (mask_2d mode)")

    p.add_argument("--modality", default="CT", help="CT | MRI | PET")
    p.add_argument("--ct-window", default="bone", help="CT window preset")
    p.add_argument("--device", default="gpu", help="gpu | cpu | mps")

    p.add_argument("--ts-fast", action="store_true", default=True,
                   help="Use TotalSegmentator fast mode for prior (default: on)")
    p.add_argument("--no-ts-fast", dest="ts_fast", action="store_false",
                   help="Use TotalSegmentator full mode for higher-quality prior")
    p.add_argument("--text-prompt-type", default="bbox", choices=["bbox", "mask"],
                   help="Prompt type for text mode: 'bbox' (default) or 'mask' (richer shape info)")
    p.add_argument("--num-prompt-slices", type=int, default=1,
                   help="Number of prompt slices per anatomy (default: 1). Use 3-5 for more robust results")

    p.add_argument("--resample-spacing", type=float, default=None, help="Isotropic spacing (mm)")
    p.add_argument("--scan-interpolation", default="linear", help="Interpolation for resampling")

    p.add_argument("--smoothing-method", default=None, choices=["morphological", "sdm"], help="Smoothing method")
    p.add_argument("--smoothing-radius", type=int, default=2, help="Smoothing radius (voxels)")
    p.add_argument("--kernel-type", default="ball", help="Kernel type for smoothing")

    p.add_argument("--skip-existing", action="store_true", help="Skip scans with existing output")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")

    p.add_argument("--save-debug-slice", action="store_true",
                   help="Save a PNG of the middle axial slice with segmentation overlay")

    p.add_argument("--list-anatomies", action="store_true", help="List available anatomy names")
    p.add_argument("--list-modes", action="store_true", help="List available prompt modes")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.list_anatomies:
        from medsam2_anatomy.medsam2_api import MedSAM2API, ANATOMY_REGISTRY

        print("\nAvailable anatomies for text-prompt mode:")
        print("=" * 55)
        for name in MedSAM2API.list_anatomies():
            reg = ANATOMY_REGISTRY[name]
            print(f"  {name:25s}  id={reg['label_id']}  — {reg['description']}")
        sys.exit(0)

    if args.list_modes:
        from medsam2_anatomy.medsam2_api import MedSAM2API

        print("\nAvailable prompt modes:")
        for m in MedSAM2API.list_prompt_modes():
            print(f"  - {m}")
        sys.exit(0)

    if args.csv_file:
        if not args.dir_path:
            parser.error("--dir-path is required when using --csv-file")
        if not args.output_dir:
            parser.error("--output-dir is required for processing")
    else:
        if not args.input_dir or not args.output_dir:
            parser.error("--input-dir and --output-dir are required for processing")

    config = BatchConfig(
        input_dir=args.input_dir or "",
        output_dir=args.output_dir,
        csv_file=args.csv_file,
        dir_path=args.dir_path,
        subfolder_column=args.subfolder_column,
        nii_filename_column=args.nii_filename_column,
        prompt_mode=args.prompt_mode,
        modality=args.modality,
        ct_window=args.ct_window,
        device=args.device,
        ts_fast=args.ts_fast,
        text_prompt_type=args.text_prompt_type,
        num_prompt_slices=args.num_prompt_slices,
        resample_spacing=args.resample_spacing,
        scan_interpolation=args.scan_interpolation,
        smoothing_method=args.smoothing_method,
        smoothing_radius=args.smoothing_radius,
        kernel_type=args.kernel_type,
        skip_existing=args.skip_existing,
        verbose=args.verbose,
        save_debug_slice=args.save_debug_slice,
        middle_slice_idx=args.middle_slice,
        mask_dir=args.mask_dir,
    )

    if args.anatomy:
        config.anatomy_names = [s.strip() for s in args.anatomy.split(",")]

    if args.bbox:
        config.bbox = [int(x) for x in args.bbox.split(",")]

    if config.prompt_mode == "text" and not config.anatomy_names:
        parser.error("--anatomy is required for text prompt mode")
    if config.prompt_mode == "bounding_box" and not config.bbox:
        parser.error("--bbox is required for bounding_box prompt mode")

    run_batch(config)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
