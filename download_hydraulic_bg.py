"""后台下载 UCI 液压数据集（带指数退避重试 + 完整性校验）。

用法: python download_hydraulic_bg.py
成功解压后打印 DONE，失败持续重试（最多 20 次）。
"""
import os
import sys
import time
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests

URL = ("https://archive.ics.uci.edu/static/public/447/"
       "condition+monitoring+of+hydraulic+systems.zip")
ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data", "hydraulic")
ZIP = os.path.join(DATA_DIR, "hydraulic.zip")


def download_once() -> bool:
    os.makedirs(DATA_DIR, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
    tmp = ZIP + ".part"
    try:
        with requests.get(URL, stream=True, timeout=90, headers=headers) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(tmp, ZIP)
        return True
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] 失败: {type(e).__name__} {e}", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def verify_and_extract() -> bool:
    if not (os.path.isfile(ZIP) and zipfile.is_zipfile(ZIP)):
        return False
    try:
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(DATA_DIR)
        return True
    except Exception as e:
        print(f"解压失败: {e}", flush=True)
        return False


def main():
    for attempt in range(1, 21):
        if verify_and_extract():
            print("DONE", flush=True)
            return
        print(f"=== attempt {attempt}/20 ===", flush=True)
        ok = download_once()
        if ok and verify_and_extract():
            print("DONE", flush=True)
            return
        time.sleep(min(60, 5 * attempt))


if __name__ == "__main__":
    main()
