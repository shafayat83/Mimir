"""
================================================================================
  ✦ MIMIR KAGGLE TPU v5e-8 AUTOMATED DEPLOYMENT & TRAINING RUNNER ✦
================================================================================
Automates pushing and monitoring Mimir's super-powerful AI training on
Google Cloud TPU v5e-8 via the Kaggle API.

Usage:
    python scripts/train_kaggle_tpu.py --push
    python scripts/train_kaggle_tpu.py --status
    python scripts/train_kaggle_tpu.py --download
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KAGGLE_DIR = PROJECT_ROOT / "kaggle" / "mimir-tpu-v5e-8-training"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


def setup_kaggle_auth():
    """Verify Kaggle authentication and credentials."""
    kaggle_json = PROJECT_ROOT / "kaggle.json"
    user_kaggle_dir = Path.home() / ".kaggle"
    user_kaggle_file = user_kaggle_dir / "kaggle.json"

    if kaggle_json.exists():
        user_kaggle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(kaggle_json, user_kaggle_file)
        try:
            os.chmod(user_kaggle_file, 0o600)
        except Exception:
            pass

    import kaggle
    api = kaggle.KaggleApi()
    api.authenticate()
    return api


def check_status(api, kernel_slug: str = "shafayat8/mimir-tpu-v5e-8-training"):
    """Check the live execution status of the Kaggle TPU kernel."""
    print(f"📡 Querying Kaggle TPU v5e-8 kernel: {kernel_slug}...")
    res = api.kernels_status(kernel_slug)
    status = str(getattr(res, "status", res))
    if "KernelWorkerStatus." in status:
        status = status.replace("KernelWorkerStatus.", "")
    failure_msg = getattr(res, "failure_message", None) or getattr(res, "failureMessage", None)

    print(f"[*] Live Status: {status}")
    if failure_msg:
        print(f"[!] Message: {failure_msg}")
    return status, failure_msg


def push_kernel(api, kernel_dir: Path):
    """Pushes the updated TPU v5e-8 training script to Kaggle."""
    print(f"\n🚀 Pushing TPU v5e-8 training code from {kernel_dir} to Kaggle...")
    meta_file = kernel_dir / "kernel-metadata.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"Metadata file missing: {meta_file}")

    with open(meta_file, "r") as f:
        meta = json.load(f)
    print(f"   • Kernel Title:   {meta.get('title')}")
    print(f"   • Slug ID:        {meta.get('id')}")
    print(f"   • Accelerator:    Google Cloud TPU v5e-8 ({meta.get('machine_shape')})")
    print(f"   • Python Script:  {meta.get('code_file')}")

    api.kernels_push(str(kernel_dir))
    print("✅ Successfully pushed kernel to Kaggle!")
    print(f"🔗 View online: https://www.kaggle.com/code/{meta.get('id')}\n")


def download_artifacts(api, kernel_slug: str = "shafayat8/mimir-tpu-v5e-8-training"):
    """Downloads trained checkpoint package and extracts into Mimir checkpoints/."""
    print(f"\n📦 Downloading TPU v5e-8 output artifacts for {kernel_slug}...")
    output_dir = PROJECT_ROOT / "kaggle" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    api.kernels_output(kernel_slug, path=str(output_dir))
    print(f"✅ Downloaded output to: {output_dir}")

    # Check for zip package
    zip_pkg = output_dir / "mimir_v5e_package.zip"
    if zip_pkg.exists():
        print(f"[+] Extracting {zip_pkg.name} to {CHECKPOINTS_DIR}...")
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_pkg, "r") as zf:
            zf.extractall(CHECKPOINTS_DIR)
        print("✨ Mimir Super-Powerful TPU v5e-8 Model is ready for local inference!")
    else:
        print(f"[*] Checkpoint files available in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Mimir Kaggle TPU v5e-8 Automation")
    parser.add_argument("--push", action="store_true", help="Push kernel and start TPU v5e-8 training")
    parser.add_argument("--status", action="store_true", help="Check live status on Kaggle")
    parser.add_argument("--download", action="store_true", help="Download trained model checkpoint")
    parser.add_argument("--monitor", action="store_true", help="Monitor until completion")
    args = parser.parse_args()

    api = setup_kaggle_auth()

    if args.push:
        push_kernel(api, KAGGLE_DIR)
        if args.monitor:
            print("[+] Monitoring TPU v5e-8 execution...")
            while True:
                time.sleep(15)
                status, msg = check_status(api)
                if status in ("COMPLETE", "ERROR", "FAILED"):
                    if status == "COMPLETE":
                        download_artifacts(api)
                    break
    elif args.download:
        download_artifacts(api)
    else:
        check_status(api)


if __name__ == "__main__":
    main()
