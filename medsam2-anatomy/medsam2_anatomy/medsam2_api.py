"""
MedSAM2 API Integration Script

A clean Python API for programmatic execution of MedSAM2 (Segment Anything in
3D Medical Images and Videos) with automatic model weight downloading and
comprehensive configuration options.

MedSAM2 is a promptable segmentation foundation model built on SAM2.1-Tiny,
fine-tuned on 455K+ 3D image-mask pairs and 76K video frames.  It supports
bounding-box, 2-D mask, and derived text prompts for 3-D volumetric and video
segmentation.

Requirements:
    - Python >= 3.10
    - PyTorch >= 2.5.1
    - sam2 package on PYTHONPATH (provided by OHIF-AI monai-label container)

Optional Dependencies:
    - TotalSegmentator >= 2.4.0  (for text-prompt anatomy resolution)

Usage Examples:
    >>> from medsam2_anatomy import MedSAM2API
    >>>
    >>> api = MedSAM2API()
    >>>
    >>> # Text prompt (anatomy names — resolved via TotalSegmentator prior)
    >>> result = api.segment("ct.nii.gz", "output/", prompt_mode="text",
    ...                      anatomy_names=["humerus_left", "scapula_right"])

Author: DMU-ORX Research Team
License: Apache-2.0
"""

import os
import sys
import logging
import time
import urllib.request
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
# Enums
# ===========================================================================

class PromptMode(Enum):
    """Available prompt modes for MedSAM2 segmentation."""
    BOUNDING_BOX = "bounding_box"
    MASK_2D = "mask_2d"
    TEXT = "text"


class SegmentationMode(Enum):
    """Segmentation input type."""
    VOLUME_3D = "volume_3d"
    VIDEO = "video"


class DeviceType(Enum):
    """Compute device options."""
    GPU = "gpu"
    CPU = "cpu"
    MPS = "mps"


class Modality(Enum):
    """Imaging modality — determines pre-processing pipeline."""
    CT = "CT"
    MRI = "MRI"
    PET = "PET"


# ===========================================================================
# CT windowing presets (width, level)
# ===========================================================================

CT_WINDOW_PRESETS: Dict[str, Tuple[float, float]] = {
    "bone": (1800.0, 400.0),
    "abdomen": (400.0, 40.0),
    "brain": (80.0, 40.0),
    "lung": (1500.0, -600.0),
    "mediastinum": (400.0, 40.0),
    "shoulder": (1800.0, 400.0),
    "soft_tissue": (400.0, 40.0),
}


# ===========================================================================
# Anatomy Registry  (extensible — add rows as needed)
# ===========================================================================

ANATOMY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "humerus_left":   {"label_id": 1, "ts_name": "humerus_left",   "description": "Left humerus"},
    "humerus_right":  {"label_id": 2, "ts_name": "humerus_right",  "description": "Right humerus"},
    "scapula_left":   {"label_id": 3, "ts_name": "scapula_left",   "description": "Left scapula"},
    "scapula_right":  {"label_id": 4, "ts_name": "scapula_right",  "description": "Right scapula"},
    "hip_left":       {"label_id": 5, "ts_name": "hip_left",       "description": "Left hip bone"},
    "hip_right":      {"label_id": 6, "ts_name": "hip_right",      "description": "Right hip bone"},
    "femur_left":     {"label_id": 7, "ts_name": "femur_left",     "description": "Left femur"},
    "femur_right":    {"label_id": 8, "ts_name": "femur_right",    "description": "Right femur"},
}


# ===========================================================================
# Default paths — tuned for OHIF-AI deployment layout
# ===========================================================================

_DEFAULT_CHECKPOINT = Path("/code/checkpoints/MedSAM2_latest.pt")
_DEFAULT_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_t512.yaml"

HF_CHECKPOINT_URL = (
    "https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt"
)

_IMG_MEAN = (0.485, 0.456, 0.406)
_IMG_STD = (0.229, 0.224, 0.225)


# ===========================================================================
# Data-classes
# ===========================================================================

@dataclass
class MedSAM2Config:
    """Configuration for a MedSAM2 segmentation run."""
    prompt_mode: str = "bounding_box"
    segmentation_mode: str = "volume_3d"
    modality: str = "CT"
    ct_window: str = "bone"
    device: str = "gpu"
    checkpoint_path: str = str(_DEFAULT_CHECKPOINT)
    model_cfg: str = _DEFAULT_MODEL_CFG
    image_size: int = 512
    score_threshold: float = 0.0
    largest_cc_only: bool = True
    quiet: bool = False
    verbose: bool = False


@dataclass
class MedSAM2Result:
    """Results from a MedSAM2 segmentation run."""
    segmentation: Any  # np.ndarray | Nifti1Image
    output_path: Optional[Path] = None
    prompt_mode: str = "bounding_box"
    anatomy_targets: Optional[List[str]] = None
    elapsed_time: float = 0.0
    metadata: Optional[Dict[str, Any]] = None


# ===========================================================================
# Helper functions
# ===========================================================================

def _mask2d_to_bbox(mask_2d: np.ndarray, padding: int = 5) -> np.ndarray:
    """Derive a tight bounding box from a 2-D binary mask."""
    ys, xs = np.where(mask_2d > 0)
    if len(xs) == 0:
        raise ValueError("Cannot derive bbox — mask is empty.")
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    H, W = mask_2d.shape
    x_min = max(0, x_min - padding)
    x_max = min(W - 1, x_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(H - 1, y_max + padding)
    return np.array([x_min, y_min, x_max, y_max])


def _find_middle_slice(mask_3d: np.ndarray) -> int:
    """Return the slice index at the centre of the non-zero region along axis 0."""
    z_indices = np.where(np.any(mask_3d > 0, axis=(1, 2)))[0]
    if len(z_indices) == 0:
        return mask_3d.shape[0] // 2
    return int(z_indices[len(z_indices) // 2])


def _select_prompt_slices(mask_3d: np.ndarray, num_slices: int) -> list:
    """Select *num_slices* evenly-spaced slice indices from the non-zero z-range."""
    z_indices = np.where(np.any(mask_3d > 0, axis=(1, 2)))[0]
    if len(z_indices) == 0:
        return [mask_3d.shape[0] // 2]
    if num_slices <= 1:
        return [int(z_indices[len(z_indices) // 2])]
    z_min, z_max = int(z_indices[0]), int(z_indices[-1])
    if z_max == z_min:
        return [z_min]
    step = (z_max - z_min) / (num_slices + 1)
    return [int(z_min + step * (i + 1)) for i in range(num_slices)]


def _majority_vote(masks: list, shape: tuple) -> np.ndarray:
    """Merge multiple binary masks via majority voting."""
    if len(masks) == 0:
        return np.zeros(shape, dtype=np.uint8)
    if len(masks) == 1:
        return masks[0]
    stacked = np.stack(masks, axis=0)
    vote_count = stacked.sum(axis=0)
    threshold = len(masks) / 2.0
    return (vote_count >= threshold).astype(np.uint8)


def _largest_connected_component(seg: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component (background = 0)."""
    try:
        from skimage import measure
        labels = measure.label(seg)
    except (ImportError, Exception):
        try:
            from scipy.ndimage import label as scipy_label
            labels, _ = scipy_label(seg > 0)
        except (ImportError, Exception):
            return seg

    counts = np.bincount(labels.flat)
    if len(counts) <= 1:
        return seg
    largest_label = int(np.argmax(counts[1:])) + 1
    return (labels == largest_label).astype(np.uint8)


def _resize_grayscale_to_rgb(volume: np.ndarray, size: int) -> np.ndarray:
    """Convert (D, H, W) uint8 grayscale volume to (D, 3, size, size) float RGB."""
    from PIL import Image as PILImage
    D, H, W = volume.shape
    out = np.zeros((D, 3, size, size), dtype=np.float64)
    for i in range(D):
        img = PILImage.fromarray(volume[i].astype(np.uint8))
        img = img.convert("RGB").resize((size, size))
        out[i] = np.array(img).transpose(2, 0, 1)
    return out


def _preprocess_ct(volume: np.ndarray, window: str = "bone") -> np.ndarray:
    """Apply CT windowing and rescale to [0, 255] uint8."""
    width, level = CT_WINDOW_PRESETS.get(window, CT_WINDOW_PRESETS["bone"])
    lower = level - width / 2.0
    upper = level + width / 2.0
    volume = np.clip(volume, lower, upper).astype(np.float64)
    vmin, vmax = volume.min(), volume.max()
    if vmax - vmin > 0:
        volume = (volume - vmin) / (vmax - vmin) * 255.0
    return volume.astype(np.uint8)


def _preprocess_mri_pet(volume: np.ndarray) -> np.ndarray:
    """Intensity clip (0.5 %–99.5 % percentile) and rescale to [0, 255] uint8."""
    fg = volume[volume > 0] if np.any(volume > 0) else volume.ravel()
    lower = np.percentile(fg, 0.5) if len(fg) > 0 else 0.0
    upper = np.percentile(fg, 99.5) if len(fg) > 0 else 1.0
    volume = np.clip(volume, lower, upper).astype(np.float64)
    vmin, vmax = volume.min(), volume.max()
    if vmax - vmin > 0:
        volume = (volume - vmin) / (vmax - vmin) * 255.0
    return volume.astype(np.uint8)


def _resolve_device(device_str: str) -> str:
    """Map user-friendly device string to a torch device string."""
    if device_str.startswith("gpu"):
        suffix = device_str.replace("gpu", "")
        idx = suffix.lstrip(":") if suffix else "0"
        return f"cuda:{idx}"
    return device_str


# ===========================================================================
# Main API class
# ===========================================================================

class MedSAM2API:
    """High-level API for MedSAM2 3-D medical image segmentation.

    Example::

        api = MedSAM2API()
        result = api.segment("scan.nii.gz", "out/",
                             prompt_mode="text",
                             anatomy_names=["humerus_left", "scapula_right"])
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model_cfg: Optional[str] = None,
        device: str = "gpu",
    ):
        self._checkpoint_path = checkpoint_path or str(_DEFAULT_CHECKPOINT)
        self._model_cfg = model_cfg or _DEFAULT_MODEL_CFG
        self._device_str = device
        self._initialized = False
        self._predictor = None

        self._torch = None
        self._sitk = None

    # ------------------------------------------------------------------
    # Lazy initialisation
    # ------------------------------------------------------------------

    def _ensure_initialized(self):
        """Lazily import heavy dependencies and build the SAM2 video predictor."""
        if self._initialized:
            return

        try:
            import torch
            import SimpleITK as sitk
            from sam2.build_sam import build_sam2_video_predictor_npz

            self._torch = torch
            self._sitk = sitk

            device = _resolve_device(self._device_str)

            ckpt = Path(self._checkpoint_path)
            if not ckpt.exists():
                logger.warning(
                    "Checkpoint not found at %s — attempting download …", ckpt
                )
                self.download_checkpoint(dest=str(ckpt))

            logger.info("Building MedSAM2 predictor  (cfg=%s, ckpt=%s, device=%s)",
                        self._model_cfg, ckpt, device)

            self._predictor = build_sam2_video_predictor_npz(
                config_file=self._model_cfg,
                ckpt_path=str(ckpt),
                device=device,
            )
            self._initialized = True
            logger.info("MedSAM2 initialised successfully")

        except ImportError as exc:
            raise ImportError(
                f"Failed to import MedSAM2 dependencies: {exc}\n"
                "Ensure the sam2 package is on PYTHONPATH and PyTorch is installed."
            ) from exc

    # ------------------------------------------------------------------
    # Public: main entry-point
    # ------------------------------------------------------------------

    def segment(
        self,
        input_path: Union[str, Path, None] = None,
        output_path: Optional[Union[str, Path]] = None,
        *,
        input_image=None,
        prompt_mode: str = "bounding_box",
        segmentation_mode: str = "volume_3d",
        modality: str = "CT",
        ct_window: str = "bone",
        bbox: Optional[List[int]] = None,
        middle_slice_idx: Optional[int] = None,
        mask_2d: Optional[np.ndarray] = None,
        anatomy_names: Optional[List[str]] = None,
        prior_segmentation_path: Optional[Union[str, Path]] = None,
        ts_fast: bool = False,
        text_prompt_type: str = "bbox",
        num_prompt_slices: int = 1,
        score_threshold: float = 0.0,
        largest_cc_only: bool = True,
        quiet: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> MedSAM2Result:
        """Run MedSAM2 segmentation on a 3-D medical image.

        Args:
            input_path: Path to NIfTI file (used for TotalSegmentator in text mode).
            input_image: SimpleITK image to use directly for the predictor.
                         When provided, this takes precedence for the MedSAM2
                         predictor, ensuring the segmentation stays in the
                         original image coordinate space (e.g. DICOM orientation).
                         ``input_path`` is still required for text-prompt mode
                         so TotalSegmentator can read the file.
        """
        start_time = time.time()
        self._ensure_initialized()

        self._validate_parameters(prompt_mode, bbox, mask_2d, anatomy_names)

        if input_path is not None:
            input_path = Path(input_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Input not found: {input_path}")

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        if not quiet:
            logger.info("MedSAM2 segment — mode=%s  input=%s", prompt_mode, input_path)

        if input_image is not None:
            nii_image = input_image
        elif input_path is not None:
            nii_image = self._sitk.ReadImage(str(input_path))
        else:
            raise ValueError("Either input_path or input_image must be provided")

        volume_raw = self._sitk.GetArrayFromImage(nii_image)
        original_shape = volume_raw.shape

        volume_pre = self._preprocess_volume(volume_raw, modality, ct_window)

        video_height, video_width = original_shape[1], original_shape[2]

        img_tensor = self._volume_to_tensor(volume_pre)

        if middle_slice_idx is None:
            middle_slice_idx = original_shape[0] // 2

        metadata: Dict[str, Any] = {"original_shape": original_shape}

        if prompt_mode == "bounding_box":
            seg_3d = self._segment_with_bbox(
                nii_image, video_height, video_width,
                np.asarray(bbox), middle_slice_idx,
                score_threshold, largest_cc_only,
            )

        elif prompt_mode == "mask_2d":
            seg_3d = self._segment_with_mask(
                nii_image, video_height, video_width,
                mask_2d, middle_slice_idx,
                score_threshold, largest_cc_only,
            )

        elif prompt_mode == "text":
            seg_3d, used_bboxes = self._segment_with_text(
                input_path, nii_image,
                img_tensor, volume_raw, video_height, video_width,
                anatomy_names, prior_segmentation_path,
                modality, ct_window,
                middle_slice_idx, score_threshold, largest_cc_only,
                quiet,
                ts_fast=ts_fast,
                text_prompt_type=text_prompt_type,
                num_prompt_slices=num_prompt_slices,
            )
            metadata["bboxes_per_anatomy"] = used_bboxes
        else:
            raise ValueError(f"Unknown prompt_mode: {prompt_mode}")

        if seg_3d.shape != original_shape:
            seg_3d = self._resize_mask_to_original(seg_3d, original_shape)

        saved_path = None
        if output_path is not None:
            saved_path = self._save_nifti(seg_3d, nii_image, output_path)

        elapsed = time.time() - start_time
        if not quiet:
            logger.info("MedSAM2 done — %.1f s  output=%s", elapsed, saved_path)

        return MedSAM2Result(
            segmentation=seg_3d,
            output_path=saved_path,
            prompt_mode=prompt_mode,
            anatomy_targets=anatomy_names,
            elapsed_time=elapsed,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Prompt mode handlers
    # ------------------------------------------------------------------

    def _get_autocast_ctx(self):
        """Return the appropriate autocast context based on device."""
        torch = self._torch
        device_str = str(self._predictor.device)
        if device_str.startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast(device_str.split(":")[0], dtype=torch.bfloat16, enabled=False)

    def _segment_with_bbox(
        self,
        nii_image,
        video_height: int,
        video_width: int,
        bbox: np.ndarray,
        mid_idx: int,
        score_thr: float,
        largest_cc: bool,
    ) -> np.ndarray:
        """Bounding-box prompt on the middle slice, bidirectional propagation."""
        torch = self._torch
        predictor = self._predictor
        D = nii_image.GetSize()[2]
        seg = np.zeros((D, video_height, video_width), dtype=np.uint8)

        with torch.inference_mode(), self._get_autocast_ctx():
            state = predictor.init_state(nii_image)

            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=mid_idx,
                obj_id=1,
                box=bbox,
            )

            for frame_idx, _, logits in predictor.propagate_in_video(state):
                seg[frame_idx][(logits[0] > score_thr).cpu().numpy()[0]] = 1

            predictor.reset_state(state)

            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=mid_idx,
                obj_id=1,
                box=bbox,
            )
            for frame_idx, _, logits in predictor.propagate_in_video(state, reverse=True):
                seg[frame_idx][(logits[0] > score_thr).cpu().numpy()[0]] = 1

            predictor.reset_state(state)

        if largest_cc and np.any(seg):
            seg = _largest_connected_component(seg)

        return seg

    def _segment_with_mask(
        self,
        nii_image,
        video_height: int,
        video_width: int,
        mask_2d: np.ndarray,
        mid_idx: int,
        score_thr: float,
        largest_cc: bool,
    ) -> np.ndarray:
        """2-D mask prompt on the middle slice, bidirectional propagation."""
        torch = self._torch
        predictor = self._predictor
        from PIL import Image as PILImage

        mask_pil = PILImage.fromarray(mask_2d.astype(np.uint8) * 255)
        mask_resized = np.array(
            mask_pil.resize((self._image_size, self._image_size), PILImage.NEAREST)
        ) > 0

        D = nii_image.GetSize()[2]
        seg = np.zeros((D, video_height, video_width), dtype=np.uint8)

        with torch.inference_mode(), self._get_autocast_ctx():
            state = predictor.init_state(nii_image)

            predictor.add_new_mask(
                inference_state=state,
                frame_idx=mid_idx,
                obj_id=1,
                mask=mask_resized,
            )

            for frame_idx, _, logits in predictor.propagate_in_video(state):
                seg[frame_idx][(logits[0] > score_thr).cpu().numpy()[0]] = 1

            predictor.reset_state(state)

            predictor.add_new_mask(
                inference_state=state,
                frame_idx=mid_idx,
                obj_id=1,
                mask=mask_resized,
            )
            for frame_idx, _, logits in predictor.propagate_in_video(state, reverse=True):
                seg[frame_idx][(logits[0] > score_thr).cpu().numpy()[0]] = 1

            predictor.reset_state(state)

        if largest_cc and np.any(seg):
            seg = _largest_connected_component(seg)

        return seg

    def _segment_with_text(
        self,
        input_path: Path,
        nii_image,
        img_tensor,
        volume_raw: np.ndarray,
        video_height: int,
        video_width: int,
        anatomy_names: List[str],
        prior_seg_path: Optional[Union[str, Path]],
        modality: str,
        ct_window: str,
        default_mid_idx: int,
        score_thr: float,
        largest_cc: bool,
        quiet: bool,
        *,
        ts_fast: bool = False,
        text_prompt_type: str = "bbox",
        num_prompt_slices: int = 1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Text prompt -> resolve anatomy names to prompts -> segment each."""
        sitk = self._sitk

        prior_masks: Dict[str, np.ndarray] = {}

        if prior_seg_path is not None:
            prior_seg_path = Path(prior_seg_path)
            if prior_seg_path.exists() and prior_seg_path.is_file():
                prior_arr = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(prior_seg_path))
                )
                try:
                    from totalsegmentator.map_to_binary import class_map
                    label_map = class_map.get("total", {})
                    for lid, name in label_map.items():
                        lid_int = int(lid) if not isinstance(lid, int) else lid
                        if np.any(prior_arr == lid_int):
                            prior_masks[name] = (prior_arr == lid_int).astype(np.uint8)
                except ImportError:
                    for uid in np.unique(prior_arr):
                        if uid != 0:
                            prior_masks[str(int(uid))] = (prior_arr == uid).astype(np.uint8)
            elif prior_seg_path.exists() and prior_seg_path.is_dir():
                for anatomy_name in anatomy_names:
                    if anatomy_name in ANATOMY_REGISTRY:
                        ts_name = ANATOMY_REGISTRY[anatomy_name]["ts_name"]
                        fp = prior_seg_path / f"{ts_name}.nii.gz"
                        if fp.exists():
                            arr = sitk.GetArrayFromImage(sitk.ReadImage(str(fp)))
                            if np.any(arr > 0):
                                prior_masks[ts_name] = (arr > 0).astype(np.uint8)

        if not prior_masks:
            prior_masks = self._run_totalsegmentator_prior(
                input_path, anatomy_names, quiet,
                fast=ts_fast, modality=modality,
                reference_image=nii_image,
            )

        D = nii_image.GetSize()[2]
        multi_label = np.zeros((D, video_height, video_width), dtype=np.uint8)
        bboxes_info: Dict[str, Any] = {}

        for anatomy_name in anatomy_names:
            if anatomy_name not in ANATOMY_REGISTRY:
                logger.warning("Unknown anatomy '%s' — skipping", anatomy_name)
                continue

            reg = ANATOMY_REGISTRY[anatomy_name]
            label_id = reg["label_id"]
            ts_name = reg["ts_name"]

            anatomy_mask_3d = self._extract_anatomy_from_prior(
                prior_masks, ts_name
            )

            if anatomy_mask_3d is None or not np.any(anatomy_mask_3d):
                logger.warning(
                    "Anatomy '%s' not found in prior segmentation — skipping",
                    anatomy_name,
                )
                continue

            if anatomy_mask_3d.shape[0] != D:
                logger.warning(
                    "Prior mask for '%s' has %d slices but volume has %d "
                    "— resizing along depth axis",
                    anatomy_name, anatomy_mask_3d.shape[0], D,
                )
                from scipy.ndimage import zoom as scipy_zoom
                scale_factors = (
                    D / anatomy_mask_3d.shape[0],
                    1.0,
                    1.0,
                )
                anatomy_mask_3d = (scipy_zoom(anatomy_mask_3d.astype(np.float32),
                                              scale_factors, order=0) > 0.5).astype(np.uint8)

            prompt_slices = _select_prompt_slices(
                anatomy_mask_3d, num_prompt_slices,
            )
            prompt_slices = [max(0, min(s, D - 1)) for s in prompt_slices]

            if not quiet:
                logger.info(
                    "  [text] anatomy=%s  prompt_type=%s  slices=%s/%d",
                    anatomy_name, text_prompt_type, prompt_slices, D,
                )

            mid_idx = prompt_slices[len(prompt_slices) // 2]
            bbox_orig = _mask2d_to_bbox(anatomy_mask_3d[mid_idx])
            bboxes_info[anatomy_name] = {
                "bbox_original": bbox_orig.tolist(),
                "middle_slice_idx": mid_idx,
                "prompt_slices": prompt_slices,
                "text_prompt_type": text_prompt_type,
                "num_prompt_slices": len(prompt_slices),
            }

            per_slice_masks: List[np.ndarray] = []
            for p_idx in prompt_slices:
                mask_2d_slice = anatomy_mask_3d[p_idx]
                if not np.any(mask_2d_slice > 0):
                    if not quiet:
                        logger.warning(
                            "  [text] anatomy=%s  slice=%d has empty mask — skipped",
                            anatomy_name, p_idx,
                        )
                    continue

                if text_prompt_type == "mask":
                    seg_single = self._segment_with_mask(
                        nii_image, video_height, video_width,
                        mask_2d_slice, p_idx, score_thr, largest_cc,
                    )
                else:
                    bbox_for_slice = _mask2d_to_bbox(mask_2d_slice)
                    seg_single = self._segment_with_bbox(
                        nii_image, video_height, video_width,
                        bbox_for_slice, p_idx, score_thr, largest_cc,
                    )
                fg = int(np.sum(seg_single > 0))
                if not quiet:
                    logger.info(
                        "  [text] anatomy=%s  slice=%d/%d  seg_fg_voxels=%d",
                        anatomy_name, p_idx, D, fg,
                    )
                per_slice_masks.append(seg_single)

            if per_slice_masks:
                merged = _majority_vote(
                    per_slice_masks,
                    (D, video_height, video_width),
                )
                merged_fg = int(np.sum(merged > 0))
                if not quiet:
                    logger.info(
                        "  [text] anatomy=%s  majority_vote: %d masks → %d fg_voxels (label_id=%d)",
                        anatomy_name, len(per_slice_masks), merged_fg, label_id,
                    )
                multi_label[merged > 0] = label_id
            else:
                if not quiet:
                    logger.warning(
                        "  [text] anatomy=%s  no valid per-slice masks produced",
                        anatomy_name,
                    )

        return multi_label, bboxes_info

    # ------------------------------------------------------------------
    # TotalSegmentator prior (for text mode)
    # ------------------------------------------------------------------

    _REGIONAL_Z_THRESHOLD_MM = 500.0

    def _run_totalsegmentator_prior(
        self,
        input_path: Path,
        anatomy_names: List[str],
        quiet: bool,
        fast: bool = False,
        modality: str = "CT",
        reference_image=None,
    ) -> Dict[str, np.ndarray]:
        """Run TotalSegmentator to get per-anatomy binary masks.

        For regional scans (Z-extent < 500 mm) the ROI-subset cropping model
        reliably fails because the 6 mm rough-segmentation cannot detect
        anatomy in partial-body volumes.  In that case we skip the ROI-subset
        attempt and run full segmentation directly, saving ~20-40 s.
        """
        try:
            from medsam2_anatomy.totalsegmentator_api import TotalSegmentatorAPI
        except ImportError:
            logger.error(
                "TotalSegmentator is required for text-prompt mode but is not "
                "installed.  Install it with: pip install TotalSegmentator"
            )
            return {}

        ts_names = [
            ANATOMY_REGISTRY[n]["ts_name"]
            for n in anatomy_names
            if n in ANATOMY_REGISTRY
        ]
        if not ts_names:
            return {}

        import tempfile, shutil

        ts_task = "total_mr" if modality.upper() == "MRI" else "total"
        mode_label = "fast" if fast else "full"

        _sitk = self._sitk
        if reference_image is not None:
            _size = reference_image.GetSize()
            _spacing = reference_image.GetSpacing()
        else:
            _tmp_img = _sitk.ReadImage(str(input_path))
            _size = _tmp_img.GetSize()
            _spacing = _tmp_img.GetSpacing()

        z_extent_mm = _size[2] * _spacing[2]
        is_regional = z_extent_mm < self._REGIONAL_Z_THRESHOLD_MM

        if not quiet:
            logger.info(
                "Running TotalSegmentator prior (%s mode, task=%s) for: %s",
                mode_label, ts_task, ts_names,
            )
            logger.info(
                "  Volume size=%s  spacing=(%.2f, %.2f, %.2f)  Z-extent=%.1fmm  "
                "scan_type=%s",
                _size, _spacing[0], _spacing[1], _spacing[2],
                z_extent_mm, "regional" if is_regional else "full-body",
            )

        ts_api = TotalSegmentatorAPI()

        def _read_masks(out_dir: Path) -> Dict[str, np.ndarray]:
            result: Dict[str, np.ndarray] = {}
            for ts_name in ts_names:
                mask_path = out_dir / f"{ts_name}.nii.gz"
                if mask_path.exists():
                    mask_img = _sitk.ReadImage(str(mask_path))
                    if reference_image is not None:
                        mask_img = _sitk.Resample(
                            mask_img, reference_image, _sitk.Transform(),
                            _sitk.sitkNearestNeighbor, 0,
                        )
                    arr = _sitk.GetArrayFromImage(mask_img)
                    if np.any(arr > 0):
                        result[ts_name] = (arr > 0).astype(np.uint8)
                        logger.info(
                            "    TS prior: %-20s  fg_voxels=%d", ts_name, np.sum(arr > 0)
                        )
                    else:
                        logger.warning("    TS prior: %-20s  EMPTY", ts_name)
                else:
                    logger.warning("    TS prior: %-20s  file not found", ts_name)
            return result

        def _cleanup(d: Path) -> None:
            try:
                shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass

        if is_regional:
            logger.info(
                "  Regional scan detected — skipping ROI-subset cropping, "
                "running full segmentation directly"
            )
            tmp_dir = Path(tempfile.mkdtemp(prefix="medsam2_ts_prior_full_"))
            ts_api.segment(
                input_path=input_path,
                output_path=tmp_dir,
                task=ts_task,
                fast=fast,
                ml=False,
                roi_subset=None,
                quiet=quiet,
            )
            masks = _read_masks(tmp_dir)
            _cleanup(tmp_dir)
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="medsam2_ts_prior_"))
            ts_api.segment(
                input_path=input_path,
                output_path=tmp_dir,
                task=ts_task,
                fast=fast,
                ml=False,
                roi_subset=ts_names,
                quiet=quiet,
            )
            masks = _read_masks(tmp_dir)
            _cleanup(tmp_dir)

            if not masks:
                logger.warning(
                    "ROI-subset cropping returned empty masks — "
                    "retrying with roi_subset=None (full segmentation)"
                )
                tmp_dir = Path(tempfile.mkdtemp(prefix="medsam2_ts_prior_full_"))
                ts_api.segment(
                    input_path=input_path,
                    output_path=tmp_dir,
                    task=ts_task,
                    fast=fast,
                    ml=False,
                    roi_subset=None,
                    quiet=quiet,
                )
                masks = _read_masks(tmp_dir)
                _cleanup(tmp_dir)

        return masks

    def _extract_anatomy_from_prior(
        self,
        prior_masks: Dict[str, np.ndarray],
        ts_name: str,
    ) -> Optional[np.ndarray]:
        """Look up a per-anatomy binary mask from the TS prior dict."""
        return prior_masks.get(ts_name)

    # ------------------------------------------------------------------
    # Pre-processing pipeline
    # ------------------------------------------------------------------

    @property
    def _image_size(self) -> int:
        return 512

    def _preprocess_volume(
        self,
        volume: np.ndarray,
        modality: str = "CT",
        ct_window: str = "bone",
    ) -> np.ndarray:
        """Apply modality-specific preprocessing → uint8 [0, 255]."""
        if modality.upper() == "CT":
            return _preprocess_ct(volume, ct_window)
        else:
            return _preprocess_mri_pet(volume)

    def _volume_to_tensor(self, volume_uint8: np.ndarray):
        """Convert uint8 (D, H, W) → normalised tensor (D, 3, 512, 512) on device."""
        torch = self._torch

        img_rgb = _resize_grayscale_to_rgb(volume_uint8, self._image_size)
        img_rgb = img_rgb / 255.0

        tensor = torch.from_numpy(img_rgb).to(
            device=self._predictor.device, dtype=torch.float32
        )

        mean = torch.tensor(_IMG_MEAN, dtype=torch.float32,
                            device=tensor.device)[:, None, None]
        std = torch.tensor(_IMG_STD, dtype=torch.float32,
                           device=tensor.device)[:, None, None]
        tensor -= mean
        tensor /= std

        return tensor

    # ------------------------------------------------------------------
    # Post-processing / IO
    # ------------------------------------------------------------------

    @staticmethod
    def _resize_mask_to_original(
        seg: np.ndarray, target_shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """Resize segmentation back to target_shape using nearest-neighbour."""
        from PIL import Image as PILImage
        D_target, H_target, W_target = target_shape
        out = np.zeros(target_shape, dtype=seg.dtype)

        for z in range(min(seg.shape[0], D_target)):
            slice_img = PILImage.fromarray(seg[z])
            resized = slice_img.resize((W_target, H_target), PILImage.NEAREST)
            out[z] = np.array(resized)

        return out

    def _save_nifti(
        self, seg_data: np.ndarray, reference_image, output_path: Path
    ) -> Path:
        """Save segmentation as NIfTI, copying spatial metadata from reference."""
        sitk = self._sitk
        seg_sitk = sitk.GetImageFromArray(seg_data.astype(np.uint8))
        seg_sitk.CopyInformation(reference_image)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(seg_sitk, str(output_path))
        logger.info("Saved segmentation → %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_parameters(
        prompt_mode: str,
        bbox: Optional[List[int]],
        mask_2d: Optional[np.ndarray],
        anatomy_names: Optional[List[str]],
    ):
        valid_modes = {m.value for m in PromptMode}
        if prompt_mode not in valid_modes:
            raise ValueError(
                f"Invalid prompt_mode '{prompt_mode}'. "
                f"Valid: {sorted(valid_modes)}"
            )
        if prompt_mode == "bounding_box" and bbox is None:
            raise ValueError("prompt_mode='bounding_box' requires `bbox` parameter.")
        if prompt_mode == "mask_2d" and mask_2d is None:
            raise ValueError("prompt_mode='mask_2d' requires `mask_2d` parameter.")
        if prompt_mode == "text" and (anatomy_names is None or len(anatomy_names) == 0):
            raise ValueError(
                "prompt_mode='text' requires `anatomy_names` (e.g. ['humerus_left'])."
            )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def check_gpu_available(self) -> bool:
        """Check if CUDA GPU is available."""
        self._ensure_initialized()
        return self._torch.cuda.is_available()

    def get_gpu_info(self) -> Dict[str, Any]:
        """Return GPU device information."""
        self._ensure_initialized()
        torch = self._torch
        info: Dict[str, Any] = {
            "cuda_available": torch.cuda.is_available(),
            "device_count": 0,
            "devices": [],
        }
        if info["cuda_available"]:
            info["device_count"] = torch.cuda.device_count()
            for i in range(info["device_count"]):
                info["devices"].append({
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_total": torch.cuda.get_device_properties(i).total_mem,
                    "memory_allocated": torch.cuda.memory_allocated(i),
                })
        return info

    @staticmethod
    def download_checkpoint(
        url: str = HF_CHECKPOINT_URL,
        dest: Optional[str] = None,
    ) -> Path:
        """Download the MedSAM2 checkpoint from HuggingFace."""
        dest = Path(dest or _DEFAULT_CHECKPOINT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MedSAM2 checkpoint → %s", dest)
        urllib.request.urlretrieve(url, str(dest))
        logger.info("Download complete (%.1f MB)", dest.stat().st_size / 1e6)
        return dest

    @staticmethod
    def list_anatomies() -> List[str]:
        """List all anatomy names available for text-prompt mode."""
        return sorted(ANATOMY_REGISTRY.keys())

    @staticmethod
    def list_prompt_modes() -> List[str]:
        """List available prompt modes."""
        return [m.value for m in PromptMode]


# ===========================================================================
# Module-level convenience functions
# ===========================================================================

def segment(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    prompt_mode: str = "bounding_box",
    device: str = "gpu",
    **kwargs,
) -> MedSAM2Result:
    """Quick segmentation convenience function."""
    api = MedSAM2API(device=device)
    return api.segment(
        input_path=input_path,
        output_path=output_path,
        prompt_mode=prompt_mode,
        **kwargs,
    )


def segment_anatomy(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    anatomy_names: List[str],
    device: str = "gpu",
    **kwargs,
) -> MedSAM2Result:
    """Segment named anatomies using text-prompt mode."""
    api = MedSAM2API(device=device)
    return api.segment(
        input_path=input_path,
        output_path=output_path,
        prompt_mode="text",
        anatomy_names=anatomy_names,
        **kwargs,
    )
