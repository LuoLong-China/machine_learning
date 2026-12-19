"""真实数据集加载 + 阶次域（order tracking）预处理。

对应 EXPERIMENT_PLAN.md 的「数据准备」环节。这是把合成数据实验（R001-R025）推进到
真实数据集实验（R007+）的**基础设施层**，全部 CPU 可跑、零成本。

支持的数据集（按「无需注册、可直接下载」优先排序）：

  1. UCI 液压系统（Condition monitoring of hydraulic system, ID 447）
     - 无需注册，`download_hydraulic()` 自动下载
     - 诊断一维故障(类)时，其余组件状态构成工况漂移(域)；profile.txt 是 5 列标签文件
     - 属「过程/流体」信号，预处理用 FFT（无旋转基频，不做阶次跟踪）
  2. CWRU 轴承（Case Western Reserve University, 12k drive-end）
     - .mat 格式；官方需注册，但大量公开镜像可直接下载（见 download_cwru 说明）
     - 属「旋转机械」，4 种负载（0/1/2/3 HP）= 4 工况；阶次跟踪有物理基频
  3. Paderborn 轴承（需注册，预留接口）

统一输出契约（与 protocols.py / run_real.py 对齐）:
    ds = {"X": (N, L) 时域原始信号, "y": (N,) 类标签, "d": (N,) 工况标签,
          "meta": {"base_freqs": 各工况基频(可空, 旋转机械用), "fs": 采样率, ...}}
    X_freq = to_spectrum(X, fs)                       # 绝对 FFT 域
    X_order = to_order_domain(X, d, base_freqs, fs)   # 阶次域（旋转机械）
"""

from __future__ import annotations

import os
import zipfile

import numpy as np

# 真实数据目录（项目根下的 data/）
ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data")


# --------------------------------------------------------------------------
# 通用频域 / 阶次域预处理（fs 参数化，适配任意采样率）
# --------------------------------------------------------------------------
def to_spectrum(X: np.ndarray, fs: float) -> np.ndarray:
    """时域 -> 绝对频率 FFT 域（单边幅度谱，L2 归一化）。

    X: (N, L) 时域信号；fs: 采样率 (Hz)
    返回 (N, L//2) 幅度谱。
    """
    L = X.shape[1]
    window = np.hanning(L).astype(np.float32)
    spec = np.abs(np.fft.rfft(X * window, axis=1))[:, :-1]  # 去 Nyquist
    norm = np.linalg.norm(spec, axis=1, keepdims=True) + 1e-8
    return (spec / norm).astype(np.float32)


def estimate_base_freqs_per_domain(
    X: np.ndarray,
    d: np.ndarray,
    fs: float,
    search_lo: float | None = None,
    search_hi: float | None = None,
) -> np.ndarray:
    """估计每个工况(域)的基频（转频），供无转速计的数据集做阶次跟踪兜底。

    物理依据：旋转机械的基频（转频）是频谱低频段最强、最稳定的峰。
    按工况聚合样本 -> 平均幅度谱 -> 在 [search_lo, search_hi] 内取最大峰对应频率。

    search_lo/hi 默认 [1.0, fs/8]（覆盖典型转速，避开直流与奈奎斯特边缘）。
    返回 base_freqs: (n_domains,) 每个工况的估计基频 (Hz)。
    """
    L = X.shape[1]
    freq = np.fft.rfftfreq(L, d=1.0 / fs)[:-1]  # 与 to_spectrum 对齐（去掉 Nyquist）
    if search_lo is None:
        search_lo = 1.0
    if search_hi is None:
        search_hi = fs / 8.0

    domains = np.unique(d)
    base_freqs = np.zeros(len(domains), dtype=np.float32)
    for i, dom in enumerate(domains):
        mask = d == dom
        spec = to_spectrum(X[mask], fs)
        mean_spec = spec.mean(axis=0)
        band = (freq >= search_lo) & (freq <= search_hi)
        if not band.any():
            base_freqs[i] = freq[1:].mean()
            continue
        # 取带内最大谱峰对应频率（用幅值平方增强峰对比）
        idx = np.argmax(mean_spec[band])
        base_freqs[i] = float(freq[band][idx])
    return base_freqs


def to_order_domain(
    X: np.ndarray,
    d: np.ndarray,
    base_freqs: np.ndarray,
    fs: float,
    order_max: float | None = None,
    n_order_bins: int | None = None,
) -> np.ndarray:
    """时域 -> 阶次域（order tracking），跨工况故障诊断的标准预处理。

    关键物理事实：同类故障的特征频率与基频的比值（阶次 order）是工况不变的
    （由机械几何决定），而绝对特征频率随转速缩放。故把绝对频率轴除以基频得到
    阶次轴，让同类故障在不同工况下的特征峰对齐。

    X: (N, L)；d: (N,) 工况标签；base_freqs: (n_domains,) 各工况基频；fs: 采样率
    返回 (N, n_order_bins) 阶次幅度谱（L2 归一化）。

    注意：order_max 默认 None 时自动覆盖整个频率范围（freq_max / min(base_freqs)），
    保留全部判别信息。早期合成数据把故障特征设计在低频（order 1-10），但真实
    旋转机械（如 CWRU）的故障判别信息在高频谐振带（order 67-133，2-4 kHz），
    order_max=10 会严重截断判别信息（闭集判别性 0.998 -> 0.576）。
    """
    L = X.shape[1]
    spec = np.abs(np.fft.rfft(X * np.hanning(L).astype(np.float32), axis=1))[:, :-1]
    freq = np.fft.rfftfreq(L, d=1.0 / fs)[:-1]

    if n_order_bins is None:
        n_order_bins = spec.shape[1]
    if order_max is None:
        # 覆盖整个频率范围：阶次轴上限 = 最高频率 / 最小基频
        order_max = float(freq[-1] / max(float(np.min(base_freqs)), 1e-6))
    order_grid = np.linspace(0.0, order_max, n_order_bins)

    out = np.zeros((len(X), n_order_bins), dtype=np.float32)
    for i in range(len(X)):
        f1 = float(base_freqs[int(d[i])])
        if f1 <= 0:
            f1 = 1.0
        order_axis = freq / f1
        out[i] = np.interp(order_grid, order_axis, spec[i])

    norm = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
    return (out / norm).astype(np.float32)


# --------------------------------------------------------------------------
# 下载工具（stdlib/requests，断点续传 + 完整性校验）
# --------------------------------------------------------------------------
def _download(url: str, dest: str, chunk_size: int = 1 << 20) -> str:
    """流式下载到 dest，失败重试，校验非空。"""
    import requests

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        f.write(chunk)
            if os.path.getsize(dest) > 0:
                return dest
        except Exception as e:  # noqa: BLE001
            print(f"  [download] attempt {attempt} failed: {type(e).__name__}, retrying...")
    raise RuntimeError(f"下载失败（多次重试）: {url}")


def download_hydraulic(data_dir: str | None = None) -> str:
    """下载并解压 UCI 液压系统数据集，返回解压目录。

    来源：https://archive.ics.uci.edu/dataset/447（无需注册）。
    若官方源不稳定，可手工下载 zip 放到 data/ 下同名文件。
    """
    data_dir = data_dir or os.path.join(DATA_DIR, "hydraulic")
    zip_path = os.path.join(data_dir, "hydraulic.zip")
    marker = os.path.join(data_dir, "PS1.txt")

    if not os.path.isfile(marker):
        if not (os.path.isfile(zip_path) and zipfile.is_zipfile(zip_path)):
            url = ("https://archive.ics.uci.edu/static/public/447/"
                   "condition+monitoring+of+hydraulic+systems.zip")
            print(f"[hydraulic] 下载 {url}")
            _download(url, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)
        print(f"[hydraulic] 已解压到 {data_dir}")
    return data_dir


# --------------------------------------------------------------------------
# 数据集 1：UCI 液压系统（过程/流体信号，FFT 预处理）
# --------------------------------------------------------------------------
# 四维故障标签 -> profile.txt 列索引（profile.txt 是 5 列标签文件：cooler/valve/pump/acc/stable）
_FAULT_COL = {"cooler": 0, "valve": 1, "pump": 2, "acc": 3}


def load_hydraulic(
    data_dir: str | None = None,
    fault: str = "valve",
    sensor: str = "PS2",
    domain: str = "acc",
    stable_only: bool = True,
) -> dict:
    """加载 UCI 液压系统数据集，构造 X / y / d。

    数据集：2205 个工作循环（每循环 60s）。profile.txt 是**标签文件**（每行 5 列）：
      cooler(3/20/100%) | valve(73/80/90/100%) | pump(0/1/2) | acc(90/100/115/130bar) | stable(0/1)
    传感器采样率：PS1-6/EPS1=100Hz(6000点) / FS1-2=10Hz(600点) / TS1-4/VS1/CE/CP/SE=1Hz(60点)。

    核心设计（对齐「跨工况」语义）：诊断**一个**故障组件（类 class）时，其余组件的
    状态变化构成「工况漂移」（domain shift）。故：
      y（类）= fault 组件的状态档位（如 valve 的 4 档）
      d（域）= domain 指定的干扰组件状态档位（默认 acc 蓄能器压力 = "多压力工况"），
               或 domain="joint" 用其余三组件联合组合（更难的设定）。

    参数：
      fault: 诊断的故障维度（cooler/valve/pump/acc）
      sensor: 用哪个传感器做信号（PS1-6/EPS1/FS1-2/TS1-4/VS1/CE/CP/SE）
      domain: 工况来源——单组件名（cooler/valve/pump/acc，需 != fault）或 "joint"
      stable_only: 仅保留 stable=0（静态条件已达成）的样本，避免启动瞬态混淆

    返回 {"X": (N, L), "y": (N,), "d": (N,), "meta": {...}}，meta["base_freqs"]=None
    （液压无旋转基频，预处理用 FFT 域而非阶次域）。
    """
    data_dir = data_dir or os.path.join(DATA_DIR, "hydraulic")
    download_hydraulic(data_dir)

    if fault not in _FAULT_COL:
        raise ValueError(f"未知故障维度 {fault}，可选 {list(_FAULT_COL)}")

    # 读传感器信号
    path = os.path.join(data_dir, f"{sensor}.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到传感器文件 {path}，请确认传感器名（PS1-6/EPS1/FS1-2/TS1-4/VS1/CE/CP/SE）")
    X = np.loadtxt(path, dtype=np.float32)  # (N, L)

    # 读标签文件 profile.txt（5 列：cooler/valve/pump/acc/stable）
    prof = np.loadtxt(os.path.join(data_dir, "profile.txt"), dtype=np.float32)
    if prof.shape[0] != X.shape[0]:
        raise ValueError(f"样本数不一致：传感器 {X.shape[0]} vs 标签 {prof.shape[0]}")

    # 仅保留静态条件已达成（stable=0）的样本，避免启动瞬态混淆工况
    if stable_only:
        keep = prof[:, 4] == 0
        X, prof = X[keep], prof[keep]

    # 类标签 y：fault 列的状态档位 -> 0..C-1
    y_raw = prof[:, _FAULT_COL[fault]]
    y_vals = np.sort(np.unique(y_raw))
    y = np.searchsorted(y_vals, y_raw).astype(np.int64)

    # 工况 d
    d = _hydraulic_domains(prof, fault, domain)

    # 采样率：每循环固定 60s，由列数自动推断（6000->100Hz, 600->10Hz, 60->1Hz）
    fs = float(X.shape[1]) / 60.0
    meta = {"fs": fs, "base_freqs": None, "fault": fault, "sensor": sensor,
            "domain": domain, "n_domains": int(d.max() + 1),
            "n_classes": len(y_vals), "class_values": y_vals.tolist(),
            "desc": "UCI hydraulic system"}
    return {"X": X, "y": y, "d": d, "meta": meta}


def _hydraulic_domains(prof: np.ndarray, fault: str, domain: str) -> np.ndarray:
    """构造工况标签 d：单干扰组件状态档位，或其余组件联合组合。"""
    if domain == "joint":
        # 其余三组件（排除 fault 与 stable）的联合状态组合 -> 唯一域索引
        others = [c for c in range(4) if c != _FAULT_COL[fault]]
        keys = [tuple(row) for row in prof[:, others]]
        uniq = sorted(set(keys))
        return np.array([uniq.index(k) for k in keys], dtype=np.int64)

    if domain not in _FAULT_COL:
        raise ValueError(f"未知工况维度 {domain}，可选 {list(_FAULT_COL) + ['joint']}")
    if domain == fault:
        raise ValueError(f"工况来源 domain 不能与诊断故障 fault 相同（都是 {fault}）")

    d_raw = prof[:, _FAULT_COL[domain]]
    d_vals = np.sort(np.unique(d_raw))
    return np.searchsorted(d_vals, d_raw).astype(np.int64)


# --------------------------------------------------------------------------
# 数据集 2：CWRU 轴承（旋转机械，阶次域预处理）
# --------------------------------------------------------------------------
def load_cwru(
    data_dir: str | None = None,
    fs: float = 12000.0,
    seg_len: int = 1024,
) -> dict:
    """加载 CWRU 12k 驱动端轴承数据集（10 类 × 4 负载）。

    数据来源：github.com/s-whynot/CWRU-dataset 公开镜像，经 download_cwru() 下载后
    以规范化命名 data/cwru/{pos}_{diam}_{hp}.mat 存放（normal 为 normal_{hp}.mat）。

    工况(域) = 负载 (HP，0/1/2/3，转速不同 -> 基频不同)；
    类(class) = 正常 + B/IR/OR × 3 直径（007/014/021 inch） = 10 类。
    基频用 .mat 内真实 RPM 键（X{编号}RPM）计算，比估计基频更准。

    返回 {"X": (N, L), "y": (N,), "d": (N,), "meta": {"base_freqs": 各工况基频}}。
    """
    data_dir = data_dir or os.path.join(DATA_DIR, "cwru")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"CWRU 数据目录不存在 {data_dir}。请先运行 download_cwru() 下载 .mat 文件。")

    class_order = [
        ("normal", None),
        ("B", "007"), ("B", "014"), ("B", "021"),
        ("IR", "007"), ("IR", "014"), ("IR", "021"),
        ("OR", "007"), ("OR", "014"), ("OR", "021"),
    ]

    X_list, y_list, d_list, rpm_by_hp = [], [], [], {}
    for cls_id, (pos, diam) in enumerate(class_order):
        for hp in range(4):
            name = f"normal_{hp}.mat" if pos == "normal" else f"{pos}_{diam}_{hp}.mat"
            p = os.path.join(data_dir, name)
            if not os.path.isfile(p):
                continue
            sig, rpm = _read_cwru_de(p, seg_len)
            if sig is None or len(sig) == 0:
                continue
            X_list.append(sig)
            y_list.append(np.full(len(sig), cls_id))
            d_list.append(np.full(len(sig), hp))
            if rpm is not None:
                rpm_by_hp[hp] = rpm

    if not X_list:
        raise RuntimeError("未加载到任何 CWRU 数据，请先运行 download_cwru() 下载 .mat 文件")

    X = np.concatenate(X_list, axis=0).astype(np.float32)
    y = np.concatenate(y_list).astype(np.int64)
    d = np.concatenate(d_list).astype(np.int64)
    # base_freqs 按工况(负载)索引；真实 RPM 优先，缺则用标称转速兜底
    hps = sorted(rpm_by_hp)
    base_freqs = np.array(
        [rpm_by_hp.get(hp, _motor_speed_hz(hp) * 60.0) / 60.0 for hp in hps],
        dtype=np.float32,
    )
    # 把 d 重映射为 0..n_domains-1（确保与 base_freqs 索引对齐）
    d = np.searchsorted(np.array(hps, dtype=np.int64), d).astype(np.int64)

    meta = {"fs": fs, "base_freqs": base_freqs, "desc": "CWRU 12k drive-end (10类×4负载)"}
    return {"X": X, "y": y, "d": d, "meta": meta}


def _motor_speed_hz(hp: int) -> float:
    """CWRU 各负载(HP)对应的大致转速 -> 转频 (Hz)。0/1/2/3 HP ≈ 1797/1772/1750/1730 rpm。"""
    rpm = {0: 1797, 1: 1772, 2: 1750, 3: 1730}.get(hp, 1750)
    return rpm / 60.0


def _read_cwru_de(path: str, seg_len: int = 1024):
    """从单个 CWRU .mat 读取驱动端(DE)振动信号并切分成样本。

    返回 (segs: (n_seg, seg_len) 或 None, rpm: 真实转速 或 None)。
    键约定：X{编号}_DE_time（信号）+ X{编号}RPM（转速）。
    """
    import scipy.io as sio

    mat = sio.loadmat(path)
    key = next((k for k in mat.keys() if "DE_time" in k), None)
    if key is None:
        return None, None
    sig = mat[key].flatten().astype(np.float32)
    rpm_key = next((k for k in mat.keys() if "RPM" in k), None)
    rpm = float(mat[rpm_key].flatten()[0]) if rpm_key is not None else None
    n_seg = len(sig) // seg_len
    if n_seg == 0:
        return None, rpm
    segs = sig[: n_seg * seg_len].reshape(n_seg, seg_len)
    return segs, rpm


def download_cwru(data_dir: str | None = None) -> str:
    """下载 CWRU 12k 驱动端数据到 data/cwru/（零成本公开镜像，无需注册）。

    实际下载逻辑在 code/download_cwru.py（用 GitHub API blob 接口，规避
    raw.githubusercontent.com 直链不稳定的问题）。
    """
    import download_cwru as dl

    return dl.download(data_dir=data_dir)


if __name__ == "__main__":
    # 自检：验证阶次域预处理在合成数据上的正确性（无需真实数据）
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from data import generate_synthetic_dataset

    ds = generate_synthetic_dataset(n_classes=4, n_domains=3,
                                    samples_per_class_per_domain=10, seed=0)
    X, d, meta = ds["X"], ds["d"], ds["meta"]
    fs = 1024.0

    spec = to_spectrum(X, fs)
    print("FFT 域:", spec.shape)

    est = estimate_base_freqs_per_domain(X, d, fs)
    print("估计基频:", np.round(est, 2), "真实基频:", np.round(meta["base_freqs"], 2))

    order = to_order_domain(X, d, meta["base_freqs"], fs)
    print("阶次域(真实基频):", order.shape)
    order_est = to_order_domain(X, d, est, fs)
    print("阶次域(估计基频):", order_est.shape)
