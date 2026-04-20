"""
download_checkpoints.py — Pre-download all OHIF-AI model checkpoints.

Run this ONCE on a machine with internet access, then copy the resulting
./checkpoints/ and ./hf_cache/ directories to any deployment target.

Usage:
    set HF_TOKEN=hf_YOUR_TOKEN_HERE     (Windows)  or
    export HF_TOKEN=hf_YOUR_TOKEN_HERE  (Linux/Mac)

    python download_checkpoints.py
"""

import os
import sys
import urllib.request
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = SCRIPT_DIR / "checkpoints"
HF_CACHE_DIR = SCRIPT_DIR / "hf_cache"

CHECKPOINTS_DIR.mkdir(exist_ok=True)
HF_CACHE_DIR.mkdir(exist_ok=True)


def download_file(url: str, dest: Path, label: str):
    """Download a file with progress reporting."""
    if dest.exists():
        print(f"  [ok] {label} already exists, skipping.")
        return
    print(f"  [..] Downloading {label}...")
    try:
        def _progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 // total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                print(f"\r  [..] {label}: {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", flush=True)

        urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
        print(f"\n  [ok] {label} downloaded.")
    except Exception as e:
        print(f"\n  [FAIL] {label}: {e}")
        if dest.exists():
            dest.unlink()
        sys.exit(1)


def download_hf_snapshot(repo_id: str, patterns: list, local_dir: Path, label: str):
    """Download from Hugging Face Hub using snapshot_download."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(f"  [FAIL] huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    print(f"  [..] Downloading {label} from {repo_id}...")
    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=patterns,
            local_dir=str(local_dir),
        )
        print(f"  [ok] {label} downloaded.")
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        sys.exit(1)


def main():
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    print("=" * 50)
    print("  OHIF-AI Model Checkpoint Downloader")
    print("=" * 50)
    print()
    print(f"  Checkpoints dir : {CHECKPOINTS_DIR}")
    print(f"  HF cache dir    : {HF_CACHE_DIR}")
    print(f"  HF_TOKEN        : {'set' if hf_token else 'NOT SET'}")
    print()

    # ── 1. SAM2.1 Hiera Tiny ────────────────────────────────────────────
    print("[1/6] SAM2.1 Hiera Tiny")
    download_file(
        url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        dest=CHECKPOINTS_DIR / "sam2.1_hiera_tiny.pt",
        label="SAM2.1 Hiera Tiny (~149 MB)",
    )
    print()

    # ── 2. MedSAM2 ──────────────────────────────────────────────────────
    print("[2/6] MedSAM2")
    download_file(
        url="https://huggingface.co/wanglab/MedSAM2/resolve/main/MedSAM2_latest.pt",
        dest=CHECKPOINTS_DIR / "MedSAM2_latest.pt",
        label="MedSAM2 (~149 MB)",
    )
    print()

    # ── 3. nnInteractive ─────────────────────────────────────────────────
    print("[3/6] nnInteractive v1.0")
    nnint_dir = CHECKPOINTS_DIR / "nnInteractive_v1.0"
    if nnint_dir.is_dir() and any(nnint_dir.iterdir()):
        print("  [ok] nnInteractive v1.0 already exists, skipping.")
    else:
        download_hf_snapshot(
            repo_id="nnInteractive/nnInteractive",
            patterns=["nnInteractive_v1.0/*"],
            local_dir=CHECKPOINTS_DIR,
            label="nnInteractive v1.0",
        )
    print()

    # ── 4. VoxTell ───────────────────────────────────────────────────────
    print("[4/6] VoxTell v1.1")
    vox_dir = CHECKPOINTS_DIR / "voxtell_v1.1"
    if vox_dir.is_dir() and any(vox_dir.iterdir()):
        print("  [ok] VoxTell v1.1 already exists, skipping.")
    else:
        download_hf_snapshot(
            repo_id="mrokuss/VoxTell",
            patterns=["voxtell_v1.1/*", "*.json"],
            local_dir=CHECKPOINTS_DIR,
            label="VoxTell v1.1",
        )
    print()

    # ── 5. SAM3 (gated — manual) ────────────────────────────────────────
    print("[5/6] SAM3 (optional, gated model)")
    sam3_file = CHECKPOINTS_DIR / "sam3.pt"
    if sam3_file.exists():
        print("  [ok] SAM3 checkpoint found.")
    else:
        print("  [!!] SAM3 checkpoint NOT found.")
        print("       SAM3 is a gated model. To get it:")
        print("       1. Request access at https://huggingface.co/facebook/sam3")
        print("       2. Download the checkpoint once approved")
        print(f"       3. Place it at: {sam3_file}")
        print("       (The app works fine without SAM3)")
    print()

    # ── 6. MedGemma 1.5 4B ──────────────────────────────────────────────
    print("[6/6] MedGemma 1.5 4B (requires HF_TOKEN)")
    gemma_marker = HF_CACHE_DIR / "medgemma_downloaded"
    if not hf_token:
        print("  [!!] HF_TOKEN is not set. Skipping MedGemma.")
        print("       MedGemma requires a Hugging Face token with access to:")
        print("       https://huggingface.co/google/medgemma-1.5-4b-it")
        print()
        print("       To download, set the token and re-run:")
        print("         set HF_TOKEN=hf_YOUR_TOKEN   (Windows)")
        print("         python download_checkpoints.py")
    elif gemma_marker.exists():
        print("  [ok] MedGemma 1.5 4B already cached, skipping.")
    else:
        print("  [..] Downloading MedGemma 1.5 4B (~8 GB, this takes a while)...")
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        try:
            import transformers
            model_id = "google/medgemma-1.5-4b-it"
            print("       Downloading processor...")
            transformers.AutoProcessor.from_pretrained(model_id, use_fast=True)
            print("       Downloading model weights...")
            transformers.AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype="auto",
            )
            gemma_marker.touch()
            print("  [ok] MedGemma 1.5 4B downloaded and cached.")
        except ImportError:
            print("  [FAIL] 'transformers' not installed. Run: pip install transformers")
            sys.exit(1)
        except Exception as e:
            print(f"  [FAIL] MedGemma download error: {e}")
            sys.exit(1)
    print()

    # ── Summary ──────────────────────────────────────────────────────────
    print("=" * 50)
    print("  Download Summary")
    print("=" * 50)
    print()
    print("  Checkpoints directory contents:")
    for item in sorted(CHECKPOINTS_DIR.iterdir()):
        if item.is_file():
            size_mb = item.stat().st_size / (1024 * 1024)
            print(f"    {item.name:40s} {size_mb:>8.1f} MB")
        elif item.is_dir():
            print(f"    {item.name + '/':40s} (directory)")
    print()

    hf_size = sum(f.stat().st_size for f in HF_CACHE_DIR.rglob("*") if f.is_file())
    print(f"  HF cache size: {hf_size / (1024**3):.2f} GB")
    print()
    print("=" * 50)
    print("  Next steps:")
    print("=" * 50)
    print()
    print("  1. To deploy on another machine, copy these folders:")
    print(f"       {CHECKPOINTS_DIR}/")
    print(f"       {HF_CACHE_DIR}/")
    print()
    print("  2. Set your HF_TOKEN in a .env file:")
    print("       echo HF_TOKEN=hf_YOUR_TOKEN > .env")
    print()
    print("  3. Start the application:")
    print("       bash start.sh")
    print()


if __name__ == "__main__":
    main()
