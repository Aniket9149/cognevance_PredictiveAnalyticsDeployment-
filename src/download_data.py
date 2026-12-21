"""
Reproducible Dataset Downloader (Phase 1)
-----------------------------------------
Downloads the verified public IBM Telco Customer Churn dataset
(7,043 rows, 21 columns) into `data/raw/telco_customer_churn.csv`.
"""

from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "telco_customer_churn.csv"

DATASET_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def download_dataset(out_path: Path = RAW_PATH, force: bool = False) -> Path:
    """Fetch Telco Customer Churn CSV from a verified public mirror."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        rel = out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path
        print(f"Dataset already present at {rel} ({out_path.stat().st_size:,} bytes)")
        return out_path

    last_err: Exception | None = None
    for url in DATASET_URLS:
        try:
            print(f"Downloading dataset from {url} ...")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            rel = out_path.relative_to(PROJECT_ROOT) if out_path.is_relative_to(PROJECT_ROOT) else out_path
            print(f"Saved dataset to {rel} ({len(resp.content):,} bytes)")
            return out_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  Mirror failed ({exc}), trying next mirror...")

    raise RuntimeError(f"Failed to download dataset from all mirrors: {last_err}")


if __name__ == "__main__":
    download_dataset()
