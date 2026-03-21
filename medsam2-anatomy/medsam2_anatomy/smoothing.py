"""
Segmentation Mask Smoothing Utilities

Applies morphological smoothing to segmentation masks in voxel space.
Supports both morphological operations and signed distance map (SDM) methods.

Supported methods:
- Morphological: Binary closing followed by opening (removes holes and islands)
- SDM: Signed distance map with median/gaussian filtering (smooth boundaries)

Usage::

    from medsam2_anatomy.smoothing import morphological_smoothing, process_multilabel
    import SimpleITK as sitk

    image = sitk.ReadImage("segmentation.nii.gz")
    smoothed = process_multilabel(image, method="morphological", radius=2)

Author: DMU-ORX Research Team
License: Apache-2.0
"""

import sys
import os
import logging
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import SimpleITK as sitk

logger = logging.getLogger(__name__)

KERNEL_TYPES = {
    'ball': sitk.sitkBall,
    'box': sitk.sitkBox,
    'cross': sitk.sitkCross
}

SMOOTHING_METHODS = ['morphological', 'sdm']

FILTER_TYPES = ['median', 'gaussian']


def get_kernel_type(kernel_name: str) -> int:
    """Convert kernel type name to SimpleITK constant."""
    kernel_name = kernel_name.lower().strip()
    if kernel_name not in KERNEL_TYPES:
        available = ', '.join(KERNEL_TYPES.keys())
        raise ValueError(f"Unknown kernel type: {kernel_name}. Available: {available}")
    return KERNEL_TYPES[kernel_name]


def get_volume_voxels(image: sitk.Image, label: int = 1) -> int:
    """Calculate volume in voxels for a specific label."""
    array = sitk.GetArrayFromImage(image)
    return np.sum(array == label)


def validate_volume_change(original_volume: int, smoothed_volume: int,
                          tolerance: float = 0.05) -> Tuple[bool, float]:
    """Validate that volume change is within acceptable tolerance."""
    if original_volume == 0:
        return True, 0.0

    percent_change = abs(smoothed_volume - original_volume) / original_volume
    is_valid = percent_change <= tolerance

    return is_valid, percent_change


def morphological_smoothing(
    image: sitk.Image,
    radius: int = 1,
    kernel_type: int = sitk.sitkBall
) -> sitk.Image:
    """Apply morphological smoothing (closing followed by opening)."""
    logger.info(f"Applying morphological smoothing with radius={radius} voxels")

    kernel_name = {
        sitk.sitkBall: "Ball",
        sitk.sitkBox: "Box",
        sitk.sitkCross: "Cross"
    }.get(kernel_type, "Unknown")

    logger.info(f"Kernel type: {kernel_name}")

    logger.info("Step 1/2: Binary closing (removes small holes)")
    closing = sitk.BinaryMorphologicalClosing(image, [radius]*3, kernel_type)

    logger.info("Step 2/2: Binary opening (removes small islands)")
    opening = sitk.BinaryMorphologicalOpening(closing, [radius]*3, kernel_type)

    logger.info("Morphological smoothing complete")

    return opening


def sdm_smoothing(
    image: sitk.Image,
    radius: int = 1,
    filter_type: str = 'median'
) -> sitk.Image:
    """Apply signed distance map (SDM) smoothing."""
    logger.info(f"Applying SDM smoothing with {filter_type} filter, radius={radius} voxels")

    logger.info("Step 1/3: Computing signed distance map")
    sdm = sitk.SignedMaurerDistanceMap(
        image,
        insideIsPositive=True,
        squaredDistance=False,
        useImageSpacing=False
    )

    logger.info(f"Step 2/3: Applying {filter_type} filter")
    if filter_type.lower() == 'median':
        smoothed_sdm = sitk.Median(sdm, [radius]*3)
    elif filter_type.lower() == 'gaussian':
        sigma = max(0.5, radius / 2.0)
        smoothed_sdm = sitk.SmoothingRecursiveGaussian(sdm, sigma)
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")

    logger.info("Step 3/3: Re-thresholding to binary mask")
    smoothed_mask = smoothed_sdm > 0

    logger.info("SDM smoothing complete")

    return smoothed_mask


def process_multilabel(
    image: sitk.Image,
    method: str = 'morphological',
    radius: int = 1,
    kernel_type: int = sitk.sitkBall,
    filter_type: str = 'median',
    volume_tolerance: float = 0.05
) -> sitk.Image:
    """Process multi-label segmentation mask (smooths each label separately)."""
    array = sitk.GetArrayFromImage(image)
    labels = np.unique(array)
    labels = labels[labels != 0]

    if len(labels) == 0:
        logger.warning("No labels found in image (only background)")
        return image

    logger.info(f"Found {len(labels)} label(s): {list(labels)}")

    output_array = np.zeros_like(array)

    for label in labels:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing label {label}")
        logger.info(f"{'=' * 60}")

        binary_mask = image == label

        original_volume = get_volume_voxels(binary_mask, label=1)
        logger.info(f"Original volume: {original_volume} voxels")

        if method == 'morphological':
            smoothed_mask = morphological_smoothing(binary_mask, radius, kernel_type)
        elif method == 'sdm':
            smoothed_mask = sdm_smoothing(binary_mask, radius, filter_type)
        else:
            raise ValueError(f"Unknown smoothing method: {method}")

        smoothed_volume = get_volume_voxels(smoothed_mask, label=1)
        logger.info(f"Smoothed volume: {smoothed_volume} voxels")

        is_valid, percent_change = validate_volume_change(
            original_volume, smoothed_volume, volume_tolerance
        )

        volume_change_pct = (smoothed_volume - original_volume) / original_volume * 100 if original_volume > 0 else 0
        logger.info(f"Volume change: {volume_change_pct:+.2f}% ({smoothed_volume - original_volume:+d} voxels)")

        if not is_valid:
            logger.warning(
                f"Volume change ({percent_change*100:.1f}%) exceeds tolerance "
                f"({volume_tolerance*100:.1f}%) for label {label}"
            )
        else:
            logger.info("Volume change within tolerance")

        smoothed_array = sitk.GetArrayFromImage(smoothed_mask)
        output_array[smoothed_array > 0] = label

    output_image = sitk.GetImageFromArray(output_array)
    output_image.CopyInformation(image)

    return output_image


def smooth_labelmap_file(
    input_path: Path,
    output_dir: Path,
    method: str = 'morphological',
    radius: int = 1,
    kernel_type: int = sitk.sitkBall,
    filter_type: str = 'median',
    volume_tolerance: float = 0.05,
    verbose: bool = False
) -> Optional[Path]:
    """Smooth a segmentation labelmap file."""
    try:
        logger.info("=" * 60)
        logger.info("SEGMENTATION LABELMAP SMOOTHING")
        logger.info("=" * 60)
        logger.info(f"Input file: {input_path}")
        logger.info(f"Method: {method}")
        logger.info(f"Kernel/filter radius: {radius} voxels")

        if not input_path.exists():
            logger.error(f"Input file does not exist: {input_path}")
            return None

        logger.info("Loading labelmap...")
        image = sitk.ReadImage(str(input_path))

        spacing = image.GetSpacing()
        size = image.GetSize()
        logger.info(f"Image size: {size[0]} x {size[1]} x {size[2]} voxels")
        logger.info(f"Image spacing: {spacing[0]:.3f} x {spacing[1]:.3f} x {spacing[2]:.3f} mm")

        array = sitk.GetArrayFromImage(image)
        unique_labels = np.unique(array)
        unique_labels = unique_labels[unique_labels != 0]

        if len(unique_labels) == 0:
            logger.warning("Image contains only background (no labels found)")
            return None

        logger.info(f"Found {len(unique_labels)} label(s): {list(unique_labels)}")

        if len(unique_labels) == 1:
            logger.info("Processing as binary mask")
            binary_mask = image > 0
            original_volume = get_volume_voxels(binary_mask, label=1)
            logger.info(f"Original volume: {original_volume} voxels")

            if method == 'morphological':
                smoothed_mask = morphological_smoothing(binary_mask, radius, kernel_type)
            elif method == 'sdm':
                smoothed_mask = sdm_smoothing(binary_mask, radius, filter_type)
            else:
                raise ValueError(f"Unknown smoothing method: {method}")

            smoothed_image = sitk.Cast(smoothed_mask, image.GetPixelID()) * int(unique_labels[0])
            smoothed_image.CopyInformation(image)

            smoothed_volume = get_volume_voxels(smoothed_mask, label=1)
            logger.info(f"Smoothed volume: {smoothed_volume} voxels")

            is_valid, percent_change = validate_volume_change(
                original_volume, smoothed_volume, volume_tolerance
            )
            volume_change_pct = (smoothed_volume - original_volume) / original_volume * 100 if original_volume > 0 else 0
            logger.info(f"Volume change: {volume_change_pct:+.2f}% ({smoothed_volume - original_volume:+d} voxels)")

            if not is_valid:
                logger.warning(
                    f"Volume change ({percent_change*100:.1f}%) exceeds tolerance "
                    f"({volume_tolerance*100:.1f}%)"
                )
        else:
            logger.info("Processing as multi-label mask")
            smoothed_image = process_multilabel(
                image=image,
                method=method,
                radius=radius,
                kernel_type=kernel_type,
                filter_type=filter_type,
                volume_tolerance=volume_tolerance
            )

        subject = None
        for parent in input_path.parents:
            if parent.name not in ['resampled_segs', 'segs', 'smoothed_segs']:
                subject = parent.name
                break

        if not subject:
            subject = "unknown_subject"
            logger.warning(f"Could not extract subject from path, using: {subject}")

        smoothed_output_dir = output_dir / "smoothed_segs" / subject
        smoothed_output_dir.mkdir(parents=True, exist_ok=True)

        base_filename = input_path.stem
        if base_filename.endswith('.nii'):
            base_filename = base_filename[:-4]

        if input_path.suffix == '.gz':
            extension = '.nii.gz'
        elif input_path.suffix == '.nrrd':
            extension = '.nrrd'
        elif input_path.suffix == '.nii':
            extension = '.nii.gz'
        else:
            extension = input_path.suffix

        output_filename = f"{base_filename}-smoothed{extension}"
        output_path = smoothed_output_dir / output_filename

        logger.info(f"Saving smoothed labelmap to: {output_path}")
        sitk.WriteImage(smoothed_image, str(output_path))

        file_size_mb = output_path.stat().st_size / (1024 * 1024)

        logger.info("=" * 60)
        logger.info("SMOOTHING SUCCESSFUL")
        logger.info("=" * 60)
        logger.info(f"Output file: {output_path}")
        logger.info(f"File size: {file_size_mb:.2f} MB")
        logger.info("=" * 60)

        return output_path

    except Exception as e:
        logger.error(f"Error during smoothing: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None


def batch_smooth(
    input_dir: Path,
    output_dir: Path,
    method: str = 'morphological',
    radius: int = 1,
    kernel_type: int = sitk.sitkBall,
    filter_type: str = 'median',
    pattern: str = "**/*.nii.gz",
    volume_tolerance: float = 0.05,
    verbose: bool = False
) -> dict:
    """Batch smooth multiple labelmap files."""
    logger.info("=" * 60)
    logger.info("BATCH LABELMAP SMOOTHING")
    logger.info("=" * 60)

    labelmap_files = list(input_dir.glob(pattern))

    if '.nrrd' not in pattern:
        nrrd_pattern = pattern.replace('.nii.gz', '.nrrd')
        labelmap_files.extend(list(input_dir.glob(nrrd_pattern)))

    if not labelmap_files:
        logger.warning(f"No labelmap files found with pattern: {pattern}")
        return {'total': 0, 'success': 0, 'failed': 0}

    logger.info(f"Found {len(labelmap_files)} labelmap file(s)")

    stats = {'total': len(labelmap_files), 'success': 0, 'failed': 0}

    for idx, labelmap_path in enumerate(labelmap_files, 1):
        logger.info(f"\n[{idx}/{stats['total']}] Processing: {labelmap_path.name}")

        result = smooth_labelmap_file(
            input_path=labelmap_path,
            output_dir=output_dir,
            method=method,
            radius=radius,
            kernel_type=kernel_type,
            filter_type=filter_type,
            volume_tolerance=volume_tolerance,
            verbose=verbose
        )

        if result:
            stats['success'] += 1
        else:
            stats['failed'] += 1

    logger.info("\n" + "=" * 60)
    logger.info("BATCH SMOOTHING SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total files: {stats['total']}")
    logger.info(f"Successful: {stats['success']}")
    logger.info(f"Failed: {stats['failed']}")
    logger.info("=" * 60)

    return stats
