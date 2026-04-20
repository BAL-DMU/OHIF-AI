# medsam2-anatomy

Self-contained Python package for MedSAM2 anatomy-prompt segmentation,
designed to be copied into **OHIF-AI** alongside `sam2/` and `sam3/`.

## What's inside

| Module | Origin | Purpose |
|--------|--------|---------|
| `medsam2_api.py` | `ai_models/third_party/medsam2_api.py` | MedSAM2 API (bbox, mask, text-prompt modes) |
| `totalsegmentator_api.py` | `ai_models/third_party/totalsegmentator_api.py` | TotalSegmentator wrapper (anatomy priors) |
| `pipeline.py` | `pipelines/batch_medsam2_nifti.py` | Batch & single-scan orchestration |
| `resampling.py` | `converters/resampling_scan_thickness.py` | NIfTI isotropic resampling |
| `smoothing.py` | `converters/labelmap_smoothing.py` | Labelmap morphological smoothing |

## Deployment to OHIF-AI

```bash
# 1. Copy this package into OHIF-AI
cp -r packaging/medsam2-anatomy  /path/to/OHIF-AI/medsam2-anatomy

# 2. Install in the Docker build (Dockerfile)
COPY ./medsam2-anatomy/. /install-medsam2-anatomy/
RUN pip install -e /install-medsam2-anatomy/.

# 3. Import from backend code
from medsam2_anatomy.medsam2_api import MedSAM2API, ANATOMY_REGISTRY
from medsam2_anatomy.pipeline import process_single_scan
```

## Prerequisites

This package imports `sam2.build_sam.build_sam2_video_predictor_npz` at
runtime — the `sam2` package must already be on `PYTHONPATH` (which it is
inside OHIF-AI's MONAI Label container).

## Quick test

```python
from medsam2_anatomy import MedSAM2API, ANATOMY_REGISTRY

api = MedSAM2API(checkpoint_path="/code/checkpoints/MedSAM2_latest.pt")
result = api.segment(
    "scan.nii.gz", "out/seg.nii.gz",
    prompt_mode="text",
    anatomy_names=["humerus_left", "scapula_right"],
    modality="CT", ct_window="bone",
)
```
