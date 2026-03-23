"""
Bridge module for MedSAM2 anatomy-prompt segmentation in OHIF-AI.

Translates OHIF-AI frontend parameters into a call to the ``medsam2_anatomy``
package and returns the segmented NIfTI path alongside metadata compatible
with the existing multipart response format used in ``basic_infer.py``.
"""

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import SimpleITK as sitk

from medsam2_anatomy import (
    MedSAM2API,
    ANATOMY_REGISTRY,
    MedSAM2Result,
)

logger = logging.getLogger(__name__)

ANATOMY_SHORTHAND_MAP: Dict[str, List[str]] = {
    "humerus": ["humerus_left", "humerus_right"],
    "scapula": ["scapula_left", "scapula_right"],
    "hip": ["hip_left", "hip_right"],
    "femur": ["femur_left", "femur_right"],
    "clavicula": ["clavicula_left", "clavicula_right"],
    "clavicle": ["clavicula_left", "clavicula_right"],
    "gluteus_medius": ["gluteus_medius_left", "gluteus_medius_right"],
    "gluteus_minimus": ["gluteus_minimus_left", "gluteus_minimus_right"],
    "gluteus_maximus": ["gluteus_maximus_left", "gluteus_maximus_right"],
    "autochthon": ["autochthon_left", "autochthon_right"],
    "iliopsoas": ["iliopsoas_left", "iliopsoas_right"],
    "kidney": ["kidney_left", "kidney_right"],
    "adrenal_gland": ["adrenal_gland_left", "adrenal_gland_right"],
    "lung": ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
    "rib": [f"rib_{side}_{i}" for side in ("left", "right") for i in range(1, 13)],
}


def expand_anatomy_targets(raw_targets: str) -> List[str]:
    """Expand shorthand anatomy names into full qualified names.

    Accepts a comma-separated string like ``"humerus, scapula_left"`` and
    returns ``["humerus_left", "humerus_right", "scapula_left"]``.
    """
    tokens = [t.strip().lower().replace(" ", "_") for t in raw_targets.split(",") if t.strip()]
    expanded: List[str] = []
    for token in tokens:
        if token in ANATOMY_SHORTHAND_MAP:
            for name in ANATOMY_SHORTHAND_MAP[token]:
                if name not in expanded:
                    expanded.append(name)
        elif token in ANATOMY_REGISTRY:
            if token not in expanded:
                expanded.append(token)
        else:
            logger.warning("Unknown anatomy target '%s' — skipping. Available: %s",
                           token, ", ".join(sorted(ANATOMY_REGISTRY.keys())))
    return expanded


def run_medsam2_anatomy_segmentation(
    nifti_path: str,
    output_dir: str,
    anatomy_targets: str,
    modality: str = "CT",
    ct_window: str = "bone",
    text_prompt_type: str = "mask",
    num_prompt_slices: int = 3,
    ts_fast: bool = False,
    dicom_image=None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run MedSAM2 anatomy-prompt segmentation.

    Parameters
    ----------
    nifti_path : str
        Path to the input NIfTI file (used by TotalSegmentator).
    output_dir : str
        Directory to write segmentation results into.
    anatomy_targets : str
        Comma-separated anatomy target string from the frontend.
    modality : str
        ``'CT'`` or ``'MRI'``.
    ct_window : str
        CT windowing preset (e.g. ``'bone'``, ``'soft_tissue'``).
    text_prompt_type : str
        ``'mask'`` or ``'bbox'`` — how the text-derived prior is passed to MedSAM2.
    num_prompt_slices : int
        Number of middle-slice prompts for text-prompt mode.
    ts_fast : bool
        Whether to use TotalSegmentator fast mode.
    dicom_image : SimpleITK.Image, optional
        Original DICOM SimpleITK image.  When provided the MedSAM2 predictor
        works directly in the DICOM voxel space, avoiding any orientation
        changes introduced by the NIfTI roundtrip.

    Returns
    -------
    tuple[np.ndarray, dict]
        ``(segmentation_array, metadata_dict)``
    """
    start = time.time()

    expanded = expand_anatomy_targets(anatomy_targets)
    if not expanded:
        raise ValueError(
            f"No valid anatomy targets found in '{anatomy_targets}'. "
            f"Available: {', '.join(sorted(ANATOMY_REGISTRY.keys()))}"
        )

    logger.info("MedSAM2 anatomy segmentation — targets: %s, modality: %s, ct_window: %s",
                expanded, modality, ct_window)

    os.makedirs(output_dir, exist_ok=True)

    api = MedSAM2API()
    seg_output_path = os.path.join(output_dir, "medsam2_anatomy_seg.nii.gz")
    result: MedSAM2Result = api.segment(
        input_path=nifti_path,
        output_path=seg_output_path,
        input_image=dicom_image,
        prompt_mode="text",
        modality=modality,
        ct_window=ct_window,
        anatomy_names=expanded,
        ts_fast=ts_fast,
        text_prompt_type=text_prompt_type,
        num_prompt_slices=num_prompt_slices,
    )

    elapsed = time.time() - start
    logger.info("MedSAM2 anatomy segmentation completed in %.1f s", elapsed)

    metadata = {
        "anatomy_targets": expanded,
        "modality": modality,
        "ct_window": ct_window,
        "elapsed": f"{elapsed:.1f}s",
    }

    return result.segmentation, metadata
