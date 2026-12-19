"""R033：CWRU 受控强转速漂移探针（真实信号 + 合成强漂移）。

动机（承接 R030-R032 的诚实结论）：
    CWRU 标准 4 负载的工况漂移太弱（转速仅 3.7% 差异），四难耦合不真实，
    UniCIL-FD 与 SCLIFD 持平（0.797 vs 0.802）。方法的 DA 模块在弱漂移下无收益。

本实验在**真实 CWRU 信号**上施加**受控强转速漂移**（重采样模拟转速比 1.0-1.45），
把跨工况漂移放大到 ~45%，复现真实工业的大范围工况变化，验证：
    1. C3：阶次域（order tracking）是 DA 有效性的物理前提——强漂移下阶次域的
       DA 边际增益（Full-SCLIFD）应显著大于 FFT 域；
    2. C1：强漂移下 UniCIL-FD 应显著优于 SCLIFD（无 DA 的工业 SOTA）。

设计：
    - 取 CWRU 0HP 负载（1797 rpm，基频 29.93 Hz）全部 10 类信号
    - 对每段信号做时间轴压缩 r 倍（转速 r 倍 -> 基频 r 倍），构造 4 个虚拟工况
      r in {1.0, 1.15, 1.30, 1.45}（基频 29.93 -> 43.40 Hz，漂移 45%）
    - Protocol-3 联合增量（每阶段 2 类 + 1 域），对比阶次域 vs FFT 域 × 6 方法

运行: python run_r033.py  （输出写入 results/r033_cwru_drift.md）
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from real_data import load_cwru, to_spectrum, to_order_domain
from protocols import protocol3_joint_incremental
from baselines import ALL_BASELINES
from unifd import ALL_MAIN
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting

RATIOS = (1.0, 1.15, 1.30, 1.45)   # 转速比（虚拟工况）
BASE_FREQ = 29.93                  # CWRU 0HP 基频（Hz）
SEEDS = (0, 1, 2)
EPOCHS = 40
N_TRAIN = 30
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "r033_cwru_drift.md")


def speed_shift(x: np.ndarray, r: float) -> np.ndarray:
    """转速 r 倍：时间轴压缩 r 倍 -> 基频/特征频率 r 倍。保持长度不变。

    物理：转速 r 倍后，同一物理过程在 1/r 时间内完成，故采样点对应原信号的
    时间坐标应乘以 r（y[n] = x(r·n/fs)），频率整体放大 r 倍。
    """
    L = len(x)
    t_orig = np.arange(L)
    t_new = np.arange(L) * r
    return np.interp(t_new, t_orig, x).astype(np.float32)


def load_strong_drift() -> dict:
    ds = load_cwru()
    X, y, d = ds["X"], ds["y"], ds["d"]
    mask = d == 0                      # 只用 0HP 负载
    X0, y0 = X[mask], y[mask]
    Xl, yl, dl = [], [], []
    for j, r in enumerate(RATIOS):
        Xj = np.stack([speed_shift(x, r) for x in X0])
        Xl.append(Xj); yl.append(y0); dl.append(np.full(len(y0), j))
    X = np.concatenate(Xl).astype(np.float32)
    y = np.concatenate(yl).astype(np.int64)
    d = np.concatenate(dl).astype(np.int64)
    base_freqs = np.array([BASE_FREQ * r for r in RATIOS], dtype=np.float32)
    return {"X": X, "y": y, "d": d, "meta": {"fs": 12000.0, "base_freqs": base_freqs}}


def split_train_test(ds, n_train, seed):
    X, y, d = ds["X"], ds["y"], ds["d"]
    rng = np.random.default_rng(seed)
    Xtr, ytr, dtr, Xte, yte, dte = [], [], [], [], [], []
    for dom in np.unique(d):
        for cls in np.unique(y):
            idx = np.where((d == dom) & (y == cls))[0]
            rng.shuffle(idx)
            n = min(n_train, len(idx) // 2)
            Xtr.append(X[idx[:n]]); ytr.append(y[idx[:n]]); dtr.append(d[idx[:n]])
            Xte.append(X[idx[n:]]); yte.append(y[idx[n:]]); dte.append(d[idx[n:]])
    cat = lambda a: np.concatenate(a, axis=0)  # noqa: E731
    return (cat(Xtr), cat(ytr), cat(dtr)), (cat(Xte), cat(yte), cat(dte))


def run_learner(learner, stream, Xte, yte, dte):
    seen_c, seen_d = set(), set()
    per_class_best = []
    for st in stream:
        seen_c |= set(np.unique(st["y"]).tolist())
        seen_d |= set(np.unique(st["d"]).tolist())
        learner.observe_stage(st["X"], st["y"], st["d"], 0, epochs=EPOCHS)
        mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
        if mask.sum() == 0:
            continue
        pred = learner.predict(Xte[mask])
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in np.unique(st["y"])})
    mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
    pred = learner.predict(Xte[mask])
    return (accuracy(yte[mask], pred), macro_f1(yte[mask], pred),
            forgetting(per_class_best, per_class_accuracy(yte[mask], pred)))


def run_domain(repr_mode: str):
    methods = {c.name: c for c in ALL_BASELINES + ALL_MAIN}
    agg = {n: [] for n in methods}
    for seed in SEEDS:
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        ds = load_strong_drift()
        (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(ds, N_TRAIN, seed)
        fs = ds["meta"]["fs"]; bf = ds["meta"]["base_freqs"]
        if repr_mode == "fft":
            Xtr_f = to_spectrum(Xtr, fs); Xte_f = to_spectrum(Xte, fs)
        else:
            Xtr_f = to_order_domain(Xtr, dtr, bf, fs)
            Xte_f = to_order_domain(Xte, dte, bf, fs)
        stream = protocol3_joint_incremental(Xtr_f, ytr, dtr, classes_per_stage=2,
                                             domains_per_stage=1, seed=seed)[0]
        feat_dim = Xtr_f.shape[1]
        n_cls = int(np.max(ytr)) + 1; n_dom = int(np.max(dtr)) + 1
        for name, mcls in methods.items():
            learner = mcls(feat_dim, n_cls, n_dom)
            acc, f1, fgt = run_learner(learner, stream, Xte_f, yte, dte)
            agg[name].append((acc, f1, fgt))
    return {n: np.array(v) for n, v in agg.items()}


def main():
    t0 = time.time()
    lines = []
    add = lambda s="": (lines.append(s), print(s))[1]

    add("# R033：CWRU 受控强转速漂移探针（真实信号 + 合成强漂移）")
    add()
    add(f"配置：CWRU 0HP 全部 10 类，转速比 {list(RATIOS)}（基频 29.93→{BASE_FREQ*RATIOS[-1]:.2f} Hz，"
        f"漂移 {int((RATIOS[-1]-1)*100)}%），Protocol-3（2 类+1 域/阶段），"
        f"seeds={SEEDS}，epochs={EPOCHS}")
    add()

    results = {}
    for repr_mode in ["fft", "order"]:
        results[repr_mode] = run_domain(repr_mode)
        add(f"=== {repr_mode.upper()} 域结果 ===")
        add(f"{'方法':<14}{'ACC':>14}{'宏F1':>14}{'遗忘率':>14}")
        for name, v in results[repr_mode].items():
            add(f"{name:<14}{v[:,0].mean():>12.3f}±{v[:,0].std():.3f}"
                f"{v[:,1].mean():>12.3f}±{v[:,1].std():.3f}"
                f"{v[:,2].mean():>12.3f}±{v[:,2].std():.3f}")
        add()

    # DA 边际增益（Full - SCLIFD）对比
    add("## C3 判定：阶次域 vs FFT 域的 DA 边际增益")
    add()
    for metric, idx in [("ACC", 0), ("宏F1", 1)]:
        fft_full = results["fft"]["UniCIL-FD"][:, idx].mean()
        fft_scl = results["fft"]["SCLIFD"][:, idx].mean()
        ord_full = results["order"]["UniCIL-FD"][:, idx].mean()
        ord_scl = results["order"]["SCLIFD"][:, idx].mean()
        fft_gain = fft_full - fft_scl
        ord_gain = ord_full - ord_scl
        add(f"- {metric}：FFT 域 DA 边际 {fft_gain:+.3f}（{fft_full:.3f} vs {fft_scl:.3f}），"
            f"阶次域 DA 边际 {ord_gain:+.3f}（{ord_full:.3f} vs {ord_scl:.3f}）")
    add()
    add(f"[harness] 耗时 {time.time() - t0:.1f}s")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[结果已写入] {OUT}")


if __name__ == "__main__":
    main()
