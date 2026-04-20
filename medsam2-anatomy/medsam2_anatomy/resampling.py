"""
NIfTI Resampling Utilities

Resamples NIfTI files to isotropic resolution with configurable interpolation
methods.  Designed for preparing medical imaging data for AI/ML model input.

Supported interpolation methods:
- BSpline: Smooth interpolation, best for medical images (default)
- Linear: Fast, good quality
- WindowedSinc: High quality, slower, best for preserving fine details

Usage::

    from medsam2_anatomy.resampling import resample_to_isotropic, needs_resampling
    import SimpleITK as sitk

    image = sitk.ReadImage("scan.nii.gz")
    needs, reason = needs_resampling(image, target_spacing=1.5)
    if needs:
        resampled = resample_to_isotropic(image, target_spacing=1.5)

Author: DMU-ORX Research Team
License: Apache-2.0
"""

import sys
import os
import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple
import SimpleITK as sitk

logger = logging.getLogger(__name__)

INTERPOLATION_METHODS = {
    'linear': sitk.sitkLinear,
    'bspline': sitk.sitkBSpline,
    'windowedsinc': sitk.sitkLanczosWindowedSinc,
    'nearestneighbor': sitk.sitkNearestNeighbor
}

INTERPOLATION_NAMES = {
    sitk.sitkLinear: "Linear",
    sitk.sitkBSpline: "BSpline",
    sitk.sitkLanczosWindowedSinc: "Windowed Sinc (Lanczos)",
    sitk.sitkNearestNeighbor: "Nearest Neighbor"
}


def get_interpolation_method(method_name: str) -> int:
    """Convert interpolation method name to SimpleITK constant."""
    method_name = method_name.lower().strip()
    if method_name not in INTERPOLATION_METHODS:
        available = ', '.join(INTERPOLATION_METHODS.keys())
        raise ValueError(f"Unknown interpolation method: {method_name}. Available: {available}")
    return INTERPOLATION_METHODS[method_name]


def get_image_info(image: sitk.Image) -> dict:
    """Extract detailed information from SimpleITK image."""
    spacing = image.GetSpacing()
    size = image.GetSize()
    origin = image.GetOrigin()
    direction = image.GetDirection()

    return {
        'spacing': spacing,
        'size': size,
        'origin': origin,
        'direction': direction,
        'dimension': image.GetDimension(),
        'pixel_type': image.GetPixelIDTypeAsString()
    }


def needs_resampling(image: sitk.Image, target_spacing: float = 1.5, tolerance: float = 0.01) -> Tuple[bool, str]:
    """Check if image needs resampling to target isotropic spacing."""
    spacing = image.GetSpacing()

    all_close_to_target = all(
        abs(s - target_spacing) < tolerance for s in spacing
    )

    if all_close_to_target:
        return False, f"Already at {target_spacing}mm isotropic spacing (within {tolerance}mm tolerance)"

    max_spacing = max(spacing)
    min_spacing = min(spacing)
    spacing_diff = max_spacing - min_spacing
    is_isotropic = spacing_diff < tolerance

    if is_isotropic:
        avg_spacing = sum(spacing) / len(spacing)
        return True, f"Isotropic {avg_spacing:.3f}mm -> resampling to {target_spacing}mm"
    else:
        return True, (
            f"Non-isotropic spacing: {spacing[0]:.3f} x {spacing[1]:.3f} x {spacing[2]:.3f} mm "
            f"-> resampling to {target_spacing}mm isotropic"
        )


def resample_to_isotropic(
    image: sitk.Image,
    target_spacing: float = 1.5,
    interpolator: int = sitk.sitkLinear
) -> sitk.Image:
    """Resample image to isotropic spacing using specified interpolation."""
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    logger.info(f"Original spacing: {original_spacing[0]:.3f} x {original_spacing[1]:.3f} x {original_spacing[2]:.3f} mm")
    logger.info(f"Original size: {original_size[0]} x {original_size[1]} x {original_size[2]} voxels")

    new_spacing = [target_spacing, target_spacing, target_spacing]
    new_size = [
        int(round(original_size[0] * (original_spacing[0] / new_spacing[0]))),
        int(round(original_size[1] * (original_spacing[1] / new_spacing[1]))),
        int(round(original_size[2] * (original_spacing[2] / new_spacing[2])))
    ]

    logger.info(f"Target spacing: {new_spacing[0]:.3f} x {new_spacing[1]:.3f} x {new_spacing[2]:.3f} mm")
    logger.info(f"Target size: {new_size[0]} x {new_size[1]} x {new_size[2]} voxels")

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(interpolator)

    interp_name = INTERPOLATION_NAMES.get(interpolator, "Unknown")
    logger.info(f"Resampling with {interp_name} interpolation...")
    resampled_image = resampler.Execute(image)

    logger.info("Resampling complete")

    return resampled_image


def parse_filename(input_path: Path) -> Tuple[Optional[str], str]:
    """Parse subject label from input filename."""
    parent = input_path.parent
    if parent.name != 'nii':
        subject = parent.name
    else:
        subject = None

    filename = input_path.name
    if filename.endswith('.nii.gz'):
        base_filename = filename[:-7]
    elif filename.endswith('.nii'):
        base_filename = filename[:-4]
    else:
        base_filename = filename

    return subject, base_filename


def resample_nifti_file(
    input_path: Path,
    output_dir: Path,
    target_spacing: float = 1.5,
    interpolation: int = sitk.sitkBSpline,
    force: bool = False,
    verbose: bool = False
) -> Optional[Path]:
    """Resample a NIfTI file to isotropic resolution."""
    try:
        logger.info("=" * 60)
        logger.info("NIFTI RESAMPLING TO ISOTROPIC")
        logger.info("=" * 60)
        logger.info(f"Input file: {input_path}")
        logger.info(f"Target spacing: {target_spacing}mm isotropic")

        if not input_path.exists():
            logger.error(f"Input file does not exist: {input_path}")
            return None

        if not input_path.is_file():
            logger.error(f"Input path is not a file: {input_path}")
            return None

        logger.info("Loading NIfTI file...")
        image = sitk.ReadImage(str(input_path))

        info = get_image_info(image)
        logger.info(f"Image dimension: {info['dimension']}D")
        logger.info(f"Pixel type: {info['pixel_type']}")

        needs_resample, reason = needs_resampling(image, target_spacing)

        if not needs_resample and not force:
            logger.info(f"Resampling not needed: {reason}")
            return input_path

        logger.info(f"Resampling required: {reason}")

        resampled_image = resample_to_isotropic(
            image=image,
            target_spacing=target_spacing,
            interpolator=interpolation
        )

        subject, base_filename = parse_filename(input_path)

        if not subject:
            subject = "unknown_subject"
            logger.warning(f"Could not extract subject from path, using: {subject}")

        resampled_output_dir = output_dir / "resampled_nii" / subject
        resampled_output_dir.mkdir(parents=True, exist_ok=True)

        if "-scan-" in base_filename:
            output_filename = base_filename.replace("-scan-", "-resampled_scan-") + ".nii.gz"
        else:
            output_filename = f"{base_filename}-resampled.nii.gz"

        output_path = resampled_output_dir / output_filename

        logger.info(f"Saving resampled image to: {output_path}")
        sitk.WriteImage(resampled_image, str(output_path))

        file_size_mb = output_path.stat().st_size / (1024 * 1024)

        logger.info("=" * 60)
        logger.info("RESAMPLING SUCCESSFUL")
        logger.info("=" * 60)
        logger.info(f"Output file: {output_path}")
        logger.info(f"File size: {file_size_mb:.2f} MB")
        logger.info(f"Final spacing: {target_spacing}mm isotropic")
        logger.info("=" * 60)

        return output_path

    except Exception as e:
        logger.error(f"Error during resampling: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None


def resample_mask_to_reference(
    mask_path: Path,
    reference_scan_path: Path,
    output_dir: Path,
    verbose: bool = False
) -> Optional[Path]:
    """Resample a segmentation mask back to the original scan's spacing and size."""
    try:
        logger.info("=" * 60)
        logger.info("MASK RESAMPLING TO REFERENCE SCAN")
        logger.info("=" * 60)
        logger.info(f"Input mask: {mask_path}")
        logger.info(f"Reference scan: {reference_scan_path}")

        if not mask_path.exists():
            logger.error(f"Mask file does not exist: {mask_path}")
            return None

        if not reference_scan_path.exists():
            logger.error(f"Reference scan does not exist: {reference_scan_path}")
            return None

        logger.info("Loading mask and reference scan...")
        mask = sitk.ReadImage(str(mask_path))
        reference = sitk.ReadImage(str(reference_scan_path))

        mask_info = get_image_info(mask)
        ref_info = get_image_info(reference)

        logger.info(f"Mask spacing: {mask_info['spacing'][0]:.3f} x {mask_info['spacing'][1]:.3f} x {mask_info['spacing'][2]:.3f} mm")
        logger.info(f"Reference spacing: {ref_info['spacing'][0]:.3f} x {ref_info['spacing'][1]:.3f} x {ref_info['spacing'][2]:.3f} mm")

        logger.info("Resampling mask to reference scan space...")

        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference)
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
        resampler.SetTransform(sitk.Transform())

        resampled_mask = resampler.Execute(mask)

        mask_filename = mask_path.stem
        if mask_filename.endswith('.nii'):
            mask_filename = mask_filename[:-4]

        subject = None
        for parent in mask_path.parents:
            if parent.name not in ['resampled_segs', 'nii', 'segs']:
                subject = parent.name
                break

        if not subject:
            subject = "unknown_subject"

        mask_output_dir = output_dir / "resampled_mask" / subject
        mask_output_dir.mkdir(parents=True, exist_ok=True)

        output_filename = f"{mask_filename}-resampled-mask.nii.gz"
        output_path = mask_output_dir / output_filename

        logger.info(f"Saving resampled mask to: {output_path}")
        sitk.WriteImage(resampled_mask, str(output_path))

        file_size_mb = output_path.stat().st_size / (1024 * 1024)

        logger.info("=" * 60)
        logger.info("MASK RESAMPLING SUCCESSFUL")
        logger.info("=" * 60)
        logger.info(f"Output file: {output_path}")
        logger.info(f"File size: {file_size_mb:.2f} MB")
        logger.info("=" * 60)

        return output_path

    except Exception as e:
        logger.error(f"Error during mask resampling: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None


def batch_resample(
    input_dir: Path,
    output_dir: Path,
    target_spacing: float = 1.5,
    interpolation: int = sitk.sitkBSpline,
    pattern: str = "**/*.nii.gz",
    force: bool = False,
    verbose: bool = False
) -> dict:
    """Batch resample multiple NIfTI files."""
    logger.info("=" * 60)
    logger.info("BATCH NIFTI RESAMPLING")
    logger.info("=" * 60)

    nifti_files = list(input_dir.glob(pattern))

    if not nifti_files:
        logger.warning(f"No NIfTI files found with pattern: {pattern}")
        return {'total': 0, 'success': 0, 'failed': 0, 'skipped': 0}

    logger.info(f"Found {len(nifti_files)} NIfTI file(s)")

    stats = {'total': len(nifti_files), 'success': 0, 'failed': 0, 'skipped': 0}

    for idx, nifti_path in enumerate(nifti_files, 1):
        logger.info(f"\n[{idx}/{stats['total']}] Processing: {nifti_path.name}")

        result = resample_nifti_file(
            input_path=nifti_path,
            output_dir=output_dir,
            target_spacing=target_spacing,
            interpolation=interpolation,
            force=force,
            verbose=verbose
        )

        if result:
            if result == nifti_path:
                stats['skipped'] += 1
            else:
                stats['success'] += 1
        else:
            stats['failed'] += 1

    logger.info("\n" + "=" * 60)
    logger.info("BATCH RESAMPLING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total files: {stats['total']}")
    logger.info(f"Resampled: {stats['success']}")
    logger.info(f"Skipped: {stats['skipped']}")
    logger.info(f"Failed: {stats['failed']}")
    logger.info("=" * 60)

    return stats
