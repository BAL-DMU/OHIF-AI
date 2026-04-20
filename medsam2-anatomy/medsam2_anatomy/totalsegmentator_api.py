"""
TotalSegmentator API Integration Script

A clean Python API for programmatic execution of TotalSegmentator with automatic
model weight downloading and comprehensive configuration options.

Requirements:
    - Python >= 3.9
    - PyTorch >= 2.0.0
    - TotalSegmentator (pip install TotalSegmentator)

Usage Examples:
    >>> from medsam2_anatomy.totalsegmentator_api import TotalSegmentatorAPI
    >>>
    >>> api = TotalSegmentatorAPI()
    >>> result = api.segment("ct_scan.nii.gz", "output_dir")

Author: DMU-ORX Research Team
License: Apache-2.0
"""

import os
import sys
import logging
import tempfile
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class SegmentationTask(Enum):
    """Available TotalSegmentator segmentation tasks."""
    TOTAL = "total"
    TOTAL_MR = "total_mr"
    LUNG_VESSELS = "lung_vessels"
    BODY = "body"
    BODY_MR = "body_mr"
    VERTEBRAE_MR = "vertebrae_mr"
    CEREBRAL_BLEED = "cerebral_bleed"
    HIP_IMPLANT = "hip_implant"
    PLEURAL_PERICARD_EFFUSION = "pleural_pericard_effusion"
    HEAD_GLANDS_CAVITIES = "head_glands_cavities"
    HEAD_MUSCLES = "head_muscles"
    HEADNECK_BONES_VESSELS = "headneck_bones_vessels"
    HEADNECK_MUSCLES = "headneck_muscles"
    LIVER_VESSELS = "liver_vessels"
    OCULOMOTOR_MUSCLES = "oculomotor_muscles"
    LUNG_NODULES = "lung_nodules"
    KIDNEY_CYSTS = "kidney_cysts"
    BREASTS = "breasts"
    LIVER_SEGMENTS = "liver_segments"
    LIVER_SEGMENTS_MR = "liver_segments_mr"
    CRANIOFACIAL_STRUCTURES = "craniofacial_structures"
    ABDOMINAL_MUSCLES = "abdominal_muscles"
    TEETH = "teeth"
    TRUNK_CAVITIES = "trunk_cavities"
    VENTRICLE_PARTS = "ventricle_parts"
    VERTEBRAE_BODY = "vertebrae_body"
    HEARTCHAMBERS_HIGHRES = "heartchambers_highres"
    APPENDICULAR_BONES = "appendicular_bones"
    APPENDICULAR_BONES_MR = "appendicular_bones_mr"
    TISSUE_TYPES = "tissue_types"
    TISSUE_TYPES_MR = "tissue_types_mr"
    TISSUE_4_TYPES = "tissue_4_types"
    FACE = "face"
    FACE_MR = "face_mr"
    BRAIN_STRUCTURES = "brain_structures"
    THIGH_SHOULDER_MUSCLES = "thigh_shoulder_muscles"
    THIGH_SHOULDER_MUSCLES_MR = "thigh_shoulder_muscles_mr"
    CORONARY_ARTERIES = "coronary_arteries"
    AORTIC_SINUSES = "aortic_sinuses"


class OutputType(Enum):
    """Supported output formats for segmentation results."""
    NIFTI = "nifti"
    DICOM_SEG = "dicom_seg"
    DICOM_RTSTRUCT = "dicom_rtstruct"


class DeviceType(Enum):
    """Compute device options."""
    GPU = "gpu"
    CPU = "cpu"
    MPS = "mps"


@dataclass
class SegmentationConfig:
    """Configuration options for TotalSegmentator segmentation."""
    task: str = "total"
    fast: bool = False
    fastest: bool = False
    device: str = "gpu"
    ml: bool = False
    roi_subset: Optional[List[str]] = None
    statistics: bool = False
    radiomics: bool = False
    preview: bool = False
    body_seg: bool = False
    force_split: bool = False
    quiet: bool = False
    verbose: bool = False
    output_type: str = "nifti"
    license_number: Optional[str] = None
    nr_thr_resamp: int = 1
    nr_thr_saving: int = 6
    statistics_exclude_masks_at_border: bool = True
    no_derived_masks: bool = False
    v1_order: bool = False
    robust_crop: bool = False
    higher_order_resampling: bool = False


@dataclass
class SegmentationResult:
    """Results from TotalSegmentator segmentation."""
    segmentation: Any  # Nifti1Image
    output_path: Optional[Path] = None
    statistics: Optional[Dict[str, Any]] = None
    task: str = "total"
    elapsed_time: float = 0.0


class TotalSegmentatorAPI:
    """High-level API for TotalSegmentator medical image segmentation."""

    FAST_INCOMPATIBLE_TASKS = {
        "lung_vessels", "cerebral_bleed", "hip_implant", "pleural_pericard_effusion",
        "liver_vessels", "head_glands_cavities", "headneck_bones_vessels",
        "head_muscles", "headneck_muscles", "oculomotor_muscles", "lung_nodules",
        "kidney_cysts", "breasts", "ventricle_parts", "liver_segments",
        "liver_segments_mr", "craniofacial_structures", "abdominal_muscles", "teeth",
        "trunk_cavities", "vertebrae_body", "heartchambers_highres", "appendicular_bones",
        "appendicular_bones_mr", "tissue_types", "tissue_types_mr", "tissue_4_types",
        "face", "face_mr", "brain_structures", "thigh_shoulder_muscles",
        "thigh_shoulder_muscles_mr", "coronary_arteries", "aortic_sinuses"
    }

    LICENSED_TASKS = {
        "vertebrae_body", "heartchambers_highres", "appendicular_bones",
        "appendicular_bones_mr", "tissue_types", "tissue_types_mr", "tissue_4_types",
        "face", "face_mr", "brain_structures", "thigh_shoulder_muscles",
        "thigh_shoulder_muscles_mr", "coronary_arteries", "aortic_sinuses"
    }

    MR_TASKS = {
        "total_mr", "body_mr", "vertebrae_mr", "appendicular_bones_mr",
        "tissue_types_mr", "face_mr", "thigh_shoulder_muscles_mr", "liver_segments_mr"
    }

    def __init__(self, weights_path: Optional[str] = None,
                 home_dir: Optional[str] = None,
                 license_number: Optional[str] = None):
        self._weights_path = weights_path
        self._home_dir = home_dir
        self._license_number = license_number
        self._initialized = False

        if weights_path:
            os.environ["TOTALSEG_WEIGHTS_PATH"] = weights_path
        if home_dir:
            os.environ["TOTALSEG_HOME_DIR"] = home_dir

    def _ensure_initialized(self):
        """Lazy initialization of TotalSegmentator dependencies."""
        if self._initialized:
            return

        try:
            import nibabel as nib
            import torch
            from totalsegmentator.python_api import totalsegmentator
            from totalsegmentator.config import setup_nnunet, setup_totalseg

            self._nib = nib
            self._torch = torch
            self._totalsegmentator = totalsegmentator
            self._setup_nnunet = setup_nnunet
            self._setup_totalseg = setup_totalseg
            self._initialized = True

            logger.info("TotalSegmentator initialized successfully")

        except ImportError as e:
            raise ImportError(
                f"Failed to import TotalSegmentator dependencies: {e}\n"
                "Please install TotalSegmentator: pip install TotalSegmentator"
            )

    def segment(
        self,
        input_path: Union[str, Path, "nib.Nifti1Image"],
        output_path: Optional[Union[str, Path]] = None,
        task: str = "total",
        fast: bool = False,
        fastest: bool = False,
        device: str = "gpu",
        ml: bool = False,
        roi_subset: Optional[List[str]] = None,
        statistics: bool = False,
        radiomics: bool = False,
        preview: bool = False,
        body_seg: bool = False,
        force_split: bool = False,
        quiet: bool = False,
        verbose: bool = False,
        output_type: str = "nifti",
        license_number: Optional[str] = None,
        **kwargs
    ) -> SegmentationResult:
        """Run TotalSegmentator segmentation on input image."""
        import time
        start_time = time.time()

        self._ensure_initialized()

        self._validate_parameters(task, fast, roi_subset)

        if isinstance(input_path, (str, Path)):
            input_path = Path(input_path)
            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_path}")

        if output_path is not None:
            output_path = Path(output_path)

        license_key = license_number or self._license_number

        if task in self.LICENSED_TASKS and not license_key:
            logger.warning(
                f"Task '{task}' requires a license for commercial use. "
                "Free academic licenses available at: "
                "https://backend.totalsegmentator.com/license-academic/"
            )

        if not quiet:
            logger.info(f"Starting segmentation with task: {task}")
            logger.info(f"Input: {input_path}")
            logger.info(f"Output: {output_path}")
            logger.info(f"Device: {device}, Fast: {fast}")

        try:
            result = self._totalsegmentator(
                input=input_path,
                output=output_path,
                task=task,
                fast=fast,
                fastest=fastest,
                device=device,
                ml=ml,
                roi_subset=roi_subset,
                statistics=statistics,
                radiomics=radiomics,
                preview=preview,
                body_seg=body_seg,
                force_split=force_split,
                quiet=quiet,
                verbose=verbose,
                output_type=output_type,
                license_number=license_key,
                **kwargs
            )

            elapsed = time.time() - start_time

            if statistics:
                seg_image, stats = result
            else:
                seg_image = result
                stats = None

            if not quiet:
                logger.info(f"Segmentation completed in {elapsed:.1f}s")

            return SegmentationResult(
                segmentation=seg_image,
                output_path=output_path,
                statistics=stats,
                task=task,
                elapsed_time=elapsed
            )

        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            raise RuntimeError(f"Segmentation failed: {e}") from e

    def _validate_parameters(self, task: str, fast: bool, roi_subset: Optional[List[str]]):
        """Validate segmentation parameters."""
        valid_tasks = {t.value for t in SegmentationTask}
        if task not in valid_tasks:
            raise ValueError(
                f"Invalid task: '{task}'. Valid tasks: {sorted(valid_tasks)}"
            )

        if fast and task in self.FAST_INCOMPATIBLE_TASKS:
            raise ValueError(f"Task '{task}' does not support --fast mode")

        if roi_subset is not None:
            if not task.startswith("total"):
                raise ValueError("roi_subset only works with 'total' or 'total_mr' tasks")
            if not isinstance(roi_subset, list):
                raise ValueError("roi_subset must be a list of class names")

    def download_weights(self, task: str = "total", quiet: bool = False) -> None:
        """Pre-download model weights for specified task."""
        self._ensure_initialized()

        try:
            from totalsegmentator.libs import download_pretrained_weights

            if not quiet:
                logger.info(f"Downloading weights for task: {task}")

            task_ids = self._get_task_ids(task)

            for task_id in task_ids:
                download_pretrained_weights(task_id)

            if not quiet:
                logger.info(f"Weights downloaded successfully for task: {task}")

        except Exception as e:
            logger.error(f"Failed to download weights: {e}")
            raise

    def _get_task_ids(self, task: str) -> List[int]:
        """Get nnUNet task IDs for a given task name."""
        task_id_map = {
            "total": [291, 292, 293, 294, 295],
            "total_mr": [850, 851],
            "lung_vessels": [258],
            "body": [299],
            "body_mr": [597],
            "vertebrae_mr": [756],
            "cerebral_bleed": [150],
            "hip_implant": [260],
            "pleural_pericard_effusion": [315],
            "head_glands_cavities": [775],
            "head_muscles": [777],
            "headneck_bones_vessels": [776],
            "headneck_muscles": [778, 779],
            "liver_vessels": [8],
            "oculomotor_muscles": [351],
            "lung_nodules": [913],
            "kidney_cysts": [789],
            "breasts": [527],
            "ventricle_parts": [552],
            "liver_segments": [570],
            "liver_segments_mr": [576],
            "craniofacial_structures": [115],
            "abdominal_muscles": [952],
            "teeth": [113],
            "trunk_cavities": [343],
            "vertebrae_body": [305],
            "heartchambers_highres": [301],
            "appendicular_bones": [304],
            "appendicular_bones_mr": [855],
            "tissue_types": [481],
            "tissue_types_mr": [925],
            "tissue_4_types": [485],
            "face": [303],
            "face_mr": [856],
            "brain_structures": [409],
            "thigh_shoulder_muscles": [857],
            "thigh_shoulder_muscles_mr": [857],
            "coronary_arteries": [507],
            "aortic_sinuses": [920],
        }
        return task_id_map.get(task, [])

    def get_available_classes(self, task: str = "total") -> List[str]:
        """Get list of available segmentation classes for a task."""
        self._ensure_initialized()

        try:
            from totalsegmentator.map_to_binary import class_map

            if task in class_map:
                return list(class_map[task].values())
            else:
                logger.warning(f"Class map not found for task: {task}")
                return []

        except ImportError:
            logger.warning("Could not import class_map from TotalSegmentator")
            return []

    def check_gpu_available(self) -> bool:
        """Check if CUDA GPU is available."""
        self._ensure_initialized()
        return self._torch.cuda.is_available()

    def get_gpu_info(self) -> Dict[str, Any]:
        """Get information about available GPUs."""
        self._ensure_initialized()

        info = {
            "cuda_available": self._torch.cuda.is_available(),
            "device_count": 0,
            "devices": []
        }

        if info["cuda_available"]:
            info["device_count"] = self._torch.cuda.device_count()
            for i in range(info["device_count"]):
                info["devices"].append({
                    "id": i,
                    "name": self._torch.cuda.get_device_name(i),
                    "memory_total": self._torch.cuda.get_device_properties(i).total_memory,
                    "memory_allocated": self._torch.cuda.memory_allocated(i),
                })

        return info

    @staticmethod
    def list_tasks(licensed_only: bool = False, mr_only: bool = False) -> List[str]:
        """List available segmentation tasks."""
        tasks = [t.value for t in SegmentationTask]

        if licensed_only:
            tasks = [t for t in tasks if t in TotalSegmentatorAPI.LICENSED_TASKS]

        if mr_only:
            tasks = [t for t in tasks if t in TotalSegmentatorAPI.MR_TASKS]

        return sorted(tasks)
