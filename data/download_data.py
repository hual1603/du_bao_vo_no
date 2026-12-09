"""
data/download_data.py - Hướng dẫn tải và kiểm tra mã băm SHA-256 dữ liệu Đề 2
Bộ dữ liệu: Default of Credit Card Clients (UCI Machine Learning Repository, ID 350)
Tác giả: I-Cheng Yeh (2009)
"""

import os
import hashlib
import urllib.request

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
FILENAME_XLS = "default of credit card clients.xls"

def get_file_sha256(filepath):
    """Tính mã băm SHA-256 của tệp tin"""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def verify_or_download_data():
    search_paths = [
        FILENAME_XLS,
        os.path.join("data", FILENAME_XLS),
        os.path.join("..", FILENAME_XLS)
    ]
    found_path = None
    for p in search_paths:
        if os.path.exists(p):
            found_path = p
            break
            
    if found_path:
        size_bytes = os.path.getsize(found_path)
        sha256 = get_file_sha256(found_path)
        print(f"Đã tìm thấy tệp dữ liệu tại: {found_path}")
        print(f" - Kích thước tệp: {size_bytes} bytes ({size_bytes / (1024*1024):.2f} MB)")
        print(f" - Mã băm SHA-256: {sha256}")
        return found_path
    else:
        print(f"Chưa tìm thấy tệp '{FILENAME_XLS}'.")
        print(f"Vui lòng tải từ nguồn chính thức UCI:")
        print(f"URL: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients")
        print(f"hoặc đặt tệp '{FILENAME_XLS}' vào thư mục data/.")
        return None

if __name__ == "__main__":
    verify_or_download_data()
