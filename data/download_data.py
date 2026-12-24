"""
data/download_data.py - Wrapper tương thích gọi tới module download_data.py ở thư mục gốc.
Bộ dữ liệu: Default of Credit Card Clients (UCI Machine Learning Repository, ID 350)
"""

from __future__ import annotations

import os
import sys

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from download_data import (  # noqa: E402, F401
    EXPECTED_SHA256,
    FILENAME_XLS,
    UCI_DATASET_ID,
    UCI_PAGE_URL,
    UCI_ZIP_URL,
    download_from_uci,
    get_file_sha256,
    main,
    verify_or_download_data,
)

UCI_URL = UCI_ZIP_URL

if __name__ == "__main__":
    main()
