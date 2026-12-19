"""下载 CWRU 12k 驱动端轴承数据（10 类 × 4 负载 = 40 文件）到 data/cwru/。

零成本公开镜像：github.com/s-whynot/CWRU-dataset（raw.githubusercontent.com 直链）。
无需注册，全部 CPU 可跑。

主表 10 类设计（标准 CWRU 12k DE 配置）：
    normal（正常）
    B（滚动体/球）   × 3 直径（007/014/021 inch）
    IR（内圈）        × 3 直径
    OR（外圈 @6点）   × 3 直径
    → 共 10 类；负载 0/1/2/3 HP = 4 工况（域，因转速→基频不同，阶次域对齐的核心场景）

本地规范化命名：data/cwru/{pos}_{diam}_{hp}.mat（normal 为 normal_{hp}.mat），
供 load_cwru() 解析。
"""

from __future__ import annotations

import os
import urllib.parse

import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data", "cwru")
RAW = "https://raw.githubusercontent.com/s-whynot/CWRU-dataset/main/"

# (pos, diam, hp) -> 镜像内相对路径（pos: normal/B/IR/OR；diam: None/007/014/021；hp: 0..3）
FILES: dict[tuple, str] = {}

# 正常基线
for hp, num in [(0, 97), (1, 98), (2, 99), (3, 100)]:
    FILES[("normal", None, hp)] = f"Normal/{num}_Normal_{hp}.mat"

# 故障类：B / IR（无 @ 后缀）
for pos, base in [("B", {"007": 118, "014": 185, "021": 222}),
                  ("IR", {"007": 105, "014": 169, "021": 209})]:
    for diam, first in base.items():
        for hp in range(4):
            FILES[(pos, diam, hp)] = (
                f"12k_Drive_End_Bearing_Fault_Data/{pos}/{diam}/{first + hp}_{hp}.mat"
            )

# 故障类：OR 外圈（@6 点钟位置；014 直径文件名带 @6 后缀且无子目录）
FILES[("OR", "007", 0)] = "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/130@6_0.mat"
FILES[("OR", "007", 1)] = "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/131@6_1.mat"
FILES[("OR", "007", 2)] = "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/132@6_2.mat"
FILES[("OR", "007", 3)] = "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/133@6_3.mat"
FILES[("OR", "014", 0)] = "12k_Drive_End_Bearing_Fault_Data/OR/014/197@6_0.mat"
FILES[("OR", "014", 1)] = "12k_Drive_End_Bearing_Fault_Data/OR/014/198@6_1.mat"
FILES[("OR", "014", 2)] = "12k_Drive_End_Bearing_Fault_Data/OR/014/199@6_2.mat"
FILES[("OR", "014", 3)] = "12k_Drive_End_Bearing_Fault_Data/OR/014/200@6_3.mat"
FILES[("OR", "021", 0)] = "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/234_0.mat"
FILES[("OR", "021", 1)] = "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/235_1.mat"
FILES[("OR", "021", 2)] = "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/236_2.mat"
FILES[("OR", "021", 3)] = "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/237_3.mat"


def _local_name(pos: str, diam: str | None, hp: int) -> str:
    if pos == "normal":
        return f"normal_{hp}.mat"
    return f"{pos}_{diam}_{hp}.mat"


def _fetch_tree_sha_map() -> dict[str, str]:
    """用 GitHub API 拿仓库文件树 path -> blob sha（api.github.com 直连可用）。"""
    url = "https://api.github.com/repos/s-whynot/CWRU-dataset/git/trees/main?recursive=1"
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    tree = r.json().get("tree", [])
    return {t["path"]: t["sha"] for t in tree if t["type"] == "blob"}


def _download_blob(sha: str, timeout: int = 120) -> bytes:
    """用 git/blobs 接口按 sha 下载原始字节（raw.githubusercontent.com 直链不稳，改走 API）。"""
    url = f"https://api.github.com/repos/s-whynot/CWRU-dataset/git/blobs/{sha}"
    r = requests.get(url, timeout=timeout,
                     headers={"Accept": "application/vnd.github.raw+json",
                              "User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.content


def download(data_dir: str | None = None, timeout: int = 120) -> str:
    data_dir = data_dir or DATA_DIR
    os.makedirs(data_dir, exist_ok=True)

    sha_map = _fetch_tree_sha_map()
    missing = [rel for rel in FILES.values() if rel not in sha_map]
    if missing:
        raise RuntimeError(f"镜像缺少 {len(missing)} 个文件，如 {missing[:3]}")

    n_ok, n_skip, n_fail = 0, 0, 0
    for (pos, diam, hp), rel in FILES.items():
        dest = os.path.join(data_dir, _local_name(pos, diam, hp))
        if os.path.isfile(dest) and os.path.getsize(dest) > 10_000:
            n_skip += 1
            continue
        try:
            content = _download_blob(sha_map[rel], timeout=timeout)
            if len(content) < 10_000:
                raise ValueError(f"内容过小 {len(content)}B")
            with open(dest, "wb") as f:
                f.write(content)
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print(f"  [cwru] FAIL {_local_name(pos, diam, hp)}: {type(e).__name__} {str(e)[:80]}")

    print(f"[cwru] 下载完成：成功 {n_ok}，跳过 {n_skip}，失败 {n_fail} -> {data_dir}")
    if n_fail:
        raise RuntimeError(f"{n_fail} 个 CWRU 文件下载失败")
    return data_dir


if __name__ == "__main__":
    download()
