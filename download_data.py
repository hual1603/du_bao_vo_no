"""
download_data.py - Tải tự động và kiểm chứng toàn vẹn bộ dữ liệu Đề 2.
Bộ dữ liệu: Default of Credit Card Clients (UCI Machine Learning Repository, ID 350)
Tác giả: I-Cheng Yeh & Che-hui Lien (2009) — Giấy phép CC BY 4.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

UCI_DATASET_ID = 350
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)
FILENAME_XLS = "default of credit card clients.xls"
EXPECTED_SHA256 = "4cd2b8c533ea16075de5d8869dc3cac5c3149a2045cf2f2364cfabc386094900"


def get_file_sha256(filepath: str) -> str:
    """Tính mã băm SHA-256 của tệp tin theo khối 64 KB."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def download_from_uci(dest_path: str) -> str:
    """Tải bộ dữ liệu UCI ID 350 từ đường dẫn chính thức hoặc fallback qua ucimlrepo."""
    dest_dir = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "default_credit_card_clients_uci.zip")

    try:
        print(f"Đang tải bộ dữ liệu UCI ID {UCI_DATASET_ID} từ: {UCI_ZIP_URL}")
        urllib.request.urlretrieve(UCI_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            xls_members = [
                m for m in zf.namelist() if m.lower().endswith((".xls", ".xlsx"))
            ]
            if not xls_members:
                raise FileNotFoundError(
                    "Không tìm thấy tệp .xls/.xlsx bên trong gói ZIP tải từ UCI."
                )
            member = xls_members[0]
            with zf.open(member) as src, open(dest_path, "wb") as dst:
                dst.write(src.read())
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print(f"Đã tải và giải nén thành công tệp dữ liệu tại: {dest_path}")
        return dest_path
    except Exception as exc_zip:
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print(f"Không tải được trực tiếp từ UCI ZIP ({exc_zip}). Thử ucimlrepo...")
        try:
            from ucimlrepo import fetch_ucirepo  # type: ignore

            dataset = fetch_ucirepo(id=UCI_DATASET_ID)
            df = dataset.data.original
            fallback_csv = os.path.splitext(dest_path)[0] + ".csv"
            df.to_csv(fallback_csv, index=False)
            print(
                f"Đã tải dữ liệu qua ucimlrepo (ID {UCI_DATASET_ID}) và lưu tại: {fallback_csv}"
            )
            return fallback_csv
        except Exception as exc_uci:
            raise RuntimeError(
                f"Không thể tải dữ liệu UCI ID {UCI_DATASET_ID}. "
                f"Lỗi ZIP: {exc_zip}; Lỗi ucimlrepo: {exc_uci}. "
                f"Vui lòng tải thủ công tại {UCI_PAGE_URL}."
            ) from exc_uci


def verify_or_download_data(
    dest_dir: str = ".",
    force_download: bool = False,
    metadata_path: str = os.path.join("tables", "data_metadata.json"),
) -> dict:
    """Kiểm tra sự tồn tại, tải (nếu thiếu) và kiểm chứng kích thước + SHA-256 của tệp dữ liệu."""
    project_root = os.path.dirname(os.path.abspath(__file__))
    search_paths = [
        os.path.join(dest_dir, FILENAME_XLS),
        FILENAME_XLS,
        os.path.join("data", FILENAME_XLS),
        os.path.join(project_root, FILENAME_XLS),
        os.path.join(project_root, "data", FILENAME_XLS),
    ]

    found_path = None
    if not force_download:
        for candidate in search_paths:
            if os.path.exists(candidate):
                found_path = candidate
                break

    if found_path is None:
        target_path = os.path.join(dest_dir, FILENAME_XLS)
        found_path = download_from_uci(target_path)
        download_dt = datetime.now().astimezone()
    else:
        mtime = os.path.getmtime(found_path)
        download_dt = datetime.fromtimestamp(mtime).astimezone()

    size_bytes = os.path.getsize(found_path)
    size_mb = size_bytes / (1024.0 * 1024.0)
    sha256 = get_file_sha256(found_path)
    sha256_match = sha256.lower() == EXPECTED_SHA256.lower()
    verified_dt = datetime.now().astimezone()

    metadata = {
        "dataset_name": "Default of Credit Card Clients",
        "uci_id": UCI_DATASET_ID,
        "license": "CC BY 4.0",
        "source_url": UCI_PAGE_URL,
        "zip_url": UCI_ZIP_URL,
        "filepath": os.path.abspath(found_path),
        "relative_path": os.path.relpath(os.path.abspath(found_path), project_root),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_mb, 4),
        "sha256": sha256,
        "expected_sha256": EXPECTED_SHA256,
        "sha256_match": bool(sha256_match),
        "file_timestamp": download_dt.isoformat(timespec="seconds"),
        "verified_at": verified_dt.isoformat(timespec="seconds"),
    }

    if metadata_path:
        meta_dir = os.path.dirname(os.path.abspath(metadata_path))
        os.makedirs(meta_dir, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Tệp dữ liệu: {metadata['relative_path']}")
    print(f" - Kích thước tệp : {size_bytes:,} bytes ({size_mb:.2f} MB)")
    print(f" - Mã băm SHA-256 : {sha256}")
    print(f" - Khớp SHA-256   : {'ĐẠT' if sha256_match else 'KHÔNG KHỚP'}")
    print(f" - Ngày tải/tệp   : {metadata['file_timestamp']}")
    print(f" - Ngày kiểm chứng: {metadata['verified_at']}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải và kiểm chứng SHA-256 bộ dữ liệu Default of Credit Card Clients (UCI ID 350)."
    )
    parser.add_argument(
        "--dest",
        default=".",
        help="Thư mục lưu tệp nếu cần tải mới (mặc định: thư mục hiện tại).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Buộc tải lại tệp từ UCI dù đã có sẵn trên đĩa.",
    )
    parser.add_argument(
        "--metadata",
        default=os.path.join("tables", "data_metadata.json"),
        help="Đường dẫn lưu tệp JSON siêu dữ liệu.",
    )
    args = parser.parse_args()
    verify_or_download_data(
        dest_dir=args.dest,
        force_download=args.force,
        metadata_path=args.metadata,
    )


if __name__ == "__main__":
    main()
