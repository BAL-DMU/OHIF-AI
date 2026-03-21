"""
medsam2-anatomy — MedSAM2 anatomy-prompt segmentation for OHIF-AI.

Self-contained package bundling the MedSAM2 text/anatomy prompt pipeline
with TotalSegmentator priors, resampling, and smoothing utilities.

Usage::

    from medsam2_anatomy import MedSAM2API, ANATOMY_REGISTRY, segment_anatomy

    api = MedSAM2API(checkpoint_path="/code/checkpoints/MedSAM2_latest.pt")
    result = api.segment(
        "scan.nii.gz", "out/seg.nii.gz",
        prompt_mode="text",
        anatomy_names=["humerus_left", "scapula_right"],
    )
"""

__version__ = "0.1.0"

from medsam2_anatomy.medsam2_api import (
    MedSAM2API,
    MedSAM2Config,
    MedSAM2Result,
    ANATOMY_REGISTRY,
    CT_WINDOW_PRESETS,
    PromptMode,
    Modality,
    segment,
    segment_anatomy,
)

__all__ = [
    "MedSAM2API",
    "MedSAM2Config",
    "MedSAM2Result",
    "ANATOMY_REGISTRY",
    "CT_WINDOW_PRESETS",
    "PromptMode",
    "Modality",
    "segment",
    "segment_anatomy",
]
