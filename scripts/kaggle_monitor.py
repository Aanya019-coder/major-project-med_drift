"""Monitor and download outputs from Kaggle GPU training jobs."""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure KAGGLE_API_TOKEN is loaded from ~/.kaggle/access_token if not in env
if not os.environ.get("KAGGLE_API_TOKEN"):
    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.exists():
        os.environ["KAGGLE_API_TOKEN"] = token_file.read_text().strip()

from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiDownloadKernelOutputRequest,
    ApiGetKernelSessionStatusRequest,
    KernelWorkerStatus,
)

USER_NAME = "aanyachaudhary"
JOBS = {
    "m1": {
        "slug": "meddriftguard-m1-qlora",
        "output_dir": PROJECT_ROOT / "results" / "train_m1" / "adapter",
        "zip_target": PROJECT_ROOT / "results" / "train_m1" / "meddriftguard_m1_adapter.zip",
    },
    "m2": {
        "slug": "meddriftguard-m2-triage",
        "output_dir": PROJECT_ROOT / "results" / "train_m2" / "model",
        "zip_target": PROJECT_ROOT / "results" / "train_m2" / "meddriftguard_m2_triage.zip",
    },
}


def get_status(client: KaggleClient, slug: str) -> tuple[str, str]:
    req = ApiGetKernelSessionStatusRequest()
    req.user_name = USER_NAME
    req.kernel_slug = slug
    status = client.kernels.kernels_api_client.get_kernel_session_status(req)
    return str(status.status), str(status.failure_message or "")


def download_outputs(client: KaggleClient, slug: str, dest_dir: Path) -> bool:
    print(f"Downloading outputs for {slug} to {dest_dir}...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir.parent / f"{slug}_output.zip"

    req = ApiDownloadKernelOutputRequest()
    req.user_name = USER_NAME
    req.kernel_slug = slug

    try:
        data = client.kernels.kernels_api_client.download_kernel_output_zip(req)
        with open(zip_path, "wb") as f:
            f.write(data)
        print(f"Saved output zip to {zip_path} ({zip_path.stat().st_size} bytes)")

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dest_dir)
        print(f"Extracted outputs to {dest_dir}")
        return True
    except Exception as e:
        print(f"Error downloading outputs for {slug}: {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Poll every 30 seconds until completed")
    parser.add_argument("--job", choices=["m1", "m2", "all"], default="all")
    args = parser.parse_args()

    client = KaggleClient()
    targets = [args.job] if args.job != "all" else ["m2", "m1"]

    while True:
        all_done = True
        print(f"\n--- Kaggle GPU Training Status [{time.strftime('%Y-%m-%d %H:%M:%S')}] ---")
        for key in targets:
            job = JOBS[key]
            status_str, failure = get_status(client, job["slug"])
            url = f"https://www.kaggle.com/code/{USER_NAME}/{job['slug']}"
            print(f"[{key.upper()}] {job['slug']}: {status_str}")
            print(f"     URL: {url}")
            if failure:
                print(f"     Failure: {failure}")

            if "COMPLETE" in status_str:
                download_outputs(client, job["slug"], job["output_dir"])
            elif "ERROR" in status_str or "FAIL" in status_str or "CANCEL" in status_str:
                print(f"     Job finished with error/cancelled state.")
            else:
                all_done = False

        if not args.watch or all_done:
            break

        time.sleep(30)


if __name__ == "__main__":
    main()
