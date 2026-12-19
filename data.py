"""合成振动信号生成 + 频域预处理。

M0 阶段不依赖真实数据集（CWRU 等），用合成的旋转机械振动信号验证：
  1. 数据管线正确
  2. FFT 频域预处理正确
  3. 三套增量协议的划分逻辑正确（见 protocols.py）

合成信号模型（模仿旋转机械故障诊断的经典信号）:
  x(t) = sum_k A_k * sin(2*pi*f_k*t + phi_k)   [谐波]
       + fault_impulse(t)                       [故障冲击成分，仅故障类有]
       + noise                                    [高斯噪声]

"工况(domain)" 通过改变转速（进而改变基频 f1）与噪声水平来建模：
  不同工况 -> 不同基频 -> 频域特征分布偏移（这正是"跨工况漂移"的物理来源）。

"故障类别(class)" 通过不同的故障特征频率（如外圈/内圈/滚动体特征频率）与
不同冲击间隔来建模。
"""

from __future__ import annotations

import numpy as np

# 采样参数
SIGNAL_LEN = 1024          # 每个样本的时域点数
FS = 1024.0                # 采样率 (Hz)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_synthetic_dataset(
    n_classes: int = 10,
    n_domains: int = 4,
    samples_per_class_per_domain: int = 40,
    seed: int = 0,
) -> dict:
    """生成合成数据集。

    返回 dict:
      X:  shape (N, SIGNAL_LEN) 时域信号
      y:  shape (N,)            类别标签 0..n_classes-1
      d:  shape (N,)            工况(域)标签 0..n_domains-1
      meta: dict                记录工况->基频 的映射（供漂移可视化用）
    """
    rng = _rng(seed)
    X_list, y_list, d_list = [], [], []

    # 每个工况对应一个"基频"（转速相关）。工况编号越大，基频越高 -> 频域漂移。
    # 基频范围：15 ~ 45 Hz（跨工况差异显著）
    base_freqs = np.linspace(15.0, 45.0, n_domains)

    for d in range(n_domains):
        f1 = base_freqs[d]          # 基频（转频）
        for c in range(n_classes):
            # 每个类一个特征故障频率：基频的 (1.2 + 0.3*c) 倍，模拟不同故障特征阶次
            fault_order = 1.2 + 0.3 * c
            fault_freq = f1 * fault_order
            for _ in range(samples_per_class_per_domain):
                x = _synthesize_signal(rng, f1, fault_freq, is_fault=(c > 0))
                X_list.append(x)
                y_list.append(c)
                d_list.append(d)

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    d = np.array(d_list, dtype=np.int64)
    meta = {"base_freqs": base_freqs, "fault_orders": 1.2 + 0.3 * np.arange(n_classes)}
    return {"X": X, "y": y, "d": d, "meta": meta}


def _synthesize_signal(
    rng: np.random.Generator,
    f1: float,
    fault_freq: float,
    is_fault: bool,
    noise_std: float = 0.05,
    harmonic_scale: float = 1.0,
) -> np.ndarray:
    """生成单个时域信号样本。

    noise_std: 噪声标准差。受控漂移探针（R015）用它引入阶次域无法对齐的残余漂移。
    harmonic_scale: 谐波幅度缩放。真实工况漂移中传递函数随转速变化，谐波幅度分布
                    随之改变；阶次对齐只对齐频率轴、不对齐幅度，故这是阶次域无法
                    消除的残余漂移源（R015 探针的更强漂移）。
    """
    t = np.arange(SIGNAL_LEN) / FS

    # 谐波成分（转频 + 若干倍频）
    x = np.zeros(SIGNAL_LEN)
    for k, amp in enumerate([1.0, 0.5, 0.25, 0.12], start=1):
        x += amp * harmonic_scale * np.sin(2 * np.pi * f1 * k * t + rng.uniform(0, 2 * np.pi))

    # 故障冲击成分（仅故障类），用指数衰减冲击串模拟
    if is_fault:
        impulse_period = 1.0 / fault_freq
        t0 = rng.uniform(0, impulse_period)
        while t0 < SIGNAL_LEN / FS:
            idx = int(t0 * FS)
            if idx < SIGNAL_LEN:
                n = np.arange(idx, min(idx + 40, SIGNAL_LEN))
                x[n] += 3.0 * np.exp(-(n - idx) * 0.1) * np.sin(2 * np.pi * fault_freq * (n - idx) / FS)
            t0 += impulse_period

    # 高斯噪声（不同幅度的随机噪声）
    x += rng.normal(0, noise_std, SIGNAL_LEN)
    return x


def to_frequency_domain(X: np.ndarray) -> np.ndarray:
    """时域 -> 频域（单边幅度谱，含归一化）。

    输入 X: (N, SIGNAL_LEN)
    输出:   (N, FREQ_BINS)，其中 FREQ_BINS = SIGNAL_LEN // 2
    """
    # 加汉宁窗减少频谱泄漏
    window = np.hanning(SIGNAL_LEN).astype(np.float32)
    Xw = X * window
    spec = np.abs(np.fft.rfft(Xw, axis=1))          # (N, SIGNAL_LEN//2 + 1)
    spec = spec[:, :-1]                              # 去掉 Nyquist，取 SIGNAL_LEN//2 个 bin
    # 每样本 L2 归一化，避免幅度尺度影响分类
    norm = np.linalg.norm(spec, axis=1, keepdims=True) + 1e-8
    spec = spec / norm
    return spec.astype(np.float32)


def to_order_domain(
    X: np.ndarray,
    d: np.ndarray,
    base_freqs: np.ndarray,
    n_order_bins: int | None = None,
    order_max: float = 10.0,
) -> np.ndarray:
    """时域 -> 阶次域（order tracking），跨工况故障诊断的标准预处理。

    关键物理事实：同类故障的特征频率与转频（基频）的**比值**（阶次 order）是
    工况不变的（由机械几何决定），而绝对特征频率随转速缩放。故把绝对频率轴
    除以基频，得到阶次轴，让同类故障在不同工况下的特征峰对齐。

    输入 X: (N, SIGNAL_LEN)；d: (N,) 工况标签；base_freqs: (n_domains,) 各工况基频
    输出:   (N, n_order_bins)，阶次幅度谱（L2 归一化）
    """
    window = np.hanning(SIGNAL_LEN).astype(np.float32)
    Xw = X * window
    spec = np.abs(np.fft.rfft(Xw, axis=1))[:, :-1]  # (N, FREQ_BINS)
    freq_bins = np.arange(spec.shape[1]) * (FS / SIGNAL_LEN)  # 绝对频率轴 (Hz)

    if n_order_bins is None:
        n_order_bins = spec.shape[1]
    order_grid = np.linspace(0.0, order_max, n_order_bins)    # 统一阶次网格

    out = np.zeros((len(X), n_order_bins), dtype=np.float32)
    for i in range(len(X)):
        f1 = float(base_freqs[int(d[i])])
        order_axis = freq_bins / f1                          # 该样本的阶次轴
        out[i] = np.interp(order_grid, order_axis, spec[i])  # 重采样到统一阶次网格

    norm = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
    return (out / norm).astype(np.float32)


if __name__ == "__main__":
    ds = generate_synthetic_dataset(n_classes=4, n_domains=2, samples_per_class_per_domain=5, seed=0)
    print("X shape:", ds["X"].shape)
    print("y shape:", ds["y"].shape)
    print("d shape:", ds["d"].shape)
    print("base_freqs:", ds["meta"]["base_freqs"])
    spec = to_frequency_domain(ds["X"])
    print("freq-domain shape:", spec.shape)
    print("freq bins:", spec.shape[1])
