"""统一实验 harness：任意数据集 × 任意协议 × 任意方法，一套命令跑通。

这是把合成数据实验（run_r0xx.py 各写一份脚本）收敛为**一个可复用入口**的
基础设施层。CPU 可跑（--scale small），GPU 就绪（--scale full --device cuda）。

用法示例：
  # CPU 小规模端到端验证（合成数据，阶次域，Protocol-3，消融矩阵）
  python run_real.py --dataset synthetic --protocol 3 --representation order \
      --scale small --seeds 2 --epochs 20

  # 真实数据（CWRU，需先放入 data/cwru/ 下的 .mat）
  python run_real.py --dataset cwru --protocol 3 --representation order \
      --scale full --device cuda --seeds 3

  # 真实数据（UCI 液压，FFT 域，Protocol-3）
  python run_real.py --dataset hydraulic --protocol 3 --representation fft --scale small

统一接口：
  1. 加载数据集 -> {"X", "y", "d", "meta"}（real_data.load_* / data.generate_*）
  2. 预处理 -> 绝对 FFT 域 or 阶次域（real_data.to_spectrum / to_order_domain）
  3. 协议划分 -> protocols.protocol{1,2,3}_* 生成 stream
  4. 方法训练 -> baselines.ALL_BASELINES + unifd.ALL_MAIN
  5. 指标 -> metrics（ACC / 宏F1 / 遗忘率）
  6. 报告 -> 终端表格 + results/run_real_*.md
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from data import generate_synthetic_dataset
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import (
    protocol1_class_incremental,
    protocol2_domain_incremental,
    protocol3_joint_incremental,
)
from baselines import ALL_BASELINES
from unifd import ALL_MAIN

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# --------------------------------------------------------------------------
# 数据加载 + 预处理
# --------------------------------------------------------------------------
def _set_seed(seed: int):
    """固定 numpy/torch 随机种子，保证权重初始化与训练过程可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(name: str, scale: str, seed: int, sensor: str = "PS2", fault: str = "valve") -> dict:
    """加载数据集，返回 raw dict + 预处理后的 X + meta。"""
    if name == "synthetic":
        # 合成旋转机械数据：n_classes/n_domains 按 scale 缩放
        cfg = {"small": (6, 3, 30), "full": (10, 4, 40)}[scale]
        ds = generate_synthetic_dataset(
            n_classes=cfg[0], n_domains=cfg[1],
            samples_per_class_per_domain=cfg[2], seed=seed,
        )
        ds["meta"]["fs"] = 1024.0
        return ds
    if name == "cwru":
        from real_data import load_cwru
        return load_cwru()
    if name == "hydraulic":
        from real_data import load_hydraulic
        return load_hydraulic(sensor=sensor, fault=fault)
    raise ValueError(f"未知数据集 {name}（synthetic/cwru/hydraulic）")


def split_train_test(ds: dict, n_train_per_class: int, seed: int):
    """把每个 (域, 类) 组划分为 train/test，返回 (Xtr, ytr, dtr), (Xte, yte, dte)。"""
    X, y, d = ds["X"], ds["y"], ds["d"]
    rng = np.random.default_rng(seed)
    Xtr, ytr, dtr, Xte, yte, dte = [], [], [], [], [], []
    for dom in np.unique(d):
        for cls in np.unique(y):
            idx = np.where((d == dom) & (y == cls))[0]
            rng.shuffle(idx)
            n_tr = min(n_train_per_class, len(idx) // 2)
            tr, te = idx[:n_tr], idx[n_tr:]
            Xtr.append(X[tr]); ytr.append(y[tr]); dtr.append(d[tr])
            Xte.append(X[te]); yte.append(y[te]); dte.append(d[te])
    cat = lambda a: np.concatenate(a, axis=0)  # noqa: E731
    return (cat(Xtr), cat(ytr), cat(dtr)), (cat(Xte), cat(yte), cat(dte))


# --------------------------------------------------------------------------
# 训练 + 评估
# --------------------------------------------------------------------------
def build_stream(X, y, d, protocol: int, seed: int):
    if protocol == 1:
        return protocol1_class_incremental(X, y, d, seed=seed)[0]
    if protocol == 2:
        return protocol2_domain_incremental(X, y, d, seed=seed)[0]
    if protocol == 3:
        return protocol3_joint_incremental(X, y, d, classes_per_stage=2,
                                           domains_per_stage=1, seed=seed)[0]
    raise ValueError(f"未知协议 {protocol}（1/2/3）")


def run_learner(learner, stream, Xte, yte, dte):
    """训练一个 learner 并返回 (ACC, 宏F1, 遗忘率)。"""
    seen_c, seen_d = set(), set()
    per_class_best = []
    for stage_id, st in enumerate(stream):
        seen_c |= set(np.unique(st["y"]).tolist())
        seen_d |= set(np.unique(st["d"]).tolist())
        learner.observe_stage(st["X"], st["y"], st["d"], stage_id)
        mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
        if mask.sum() == 0:
            continue
        pred = learner.predict(Xte[mask])
        new_cls = set(np.unique(st["y"]).tolist())
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in new_cls})
    mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
    pred = learner.predict(Xte[mask])
    return (accuracy(yte[mask], pred), macro_f1(yte[mask], pred),
            forgetting(per_class_best, per_class_accuracy(yte[mask], pred)))


def get_methods(names):
    """按名称返回方法类列表。"""
    all_methods = {c.name: c for c in ALL_BASELINES + ALL_MAIN}
    if names is None:
        return list(all_methods.values())
    return [all_methods[n] for n in names]


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="UniCIL-FD 统一实验 harness")
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "cwru", "hydraulic"])
    ap.add_argument("--protocol", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--representation", default="order", choices=["fft", "order"])
    ap.add_argument("--scale", default="small", choices=["small", "full"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--methods", nargs="*", default=None,
                    help="方法子集，如 --methods Finetune SCLIFD UniCIL-FD")
    ap.add_argument("--n-train", type=int, default=30, help="每(域,类)训练样本数")
    ap.add_argument("--sensor", default="PS2", help="液压数据集传感器（PS1-6/EPS1/FS1-2/TS1-4/VS1 等）")
    ap.add_argument("--fault", default="valve", choices=["valve", "cooler", "pump", "acc"],
                    help="液压数据集诊断的故障维度")
    args = ap.parse_args()

    # 液压无旋转基频，阶次域不适用 -> 防御性退化为 FFT 域
    repr_mode = args.representation
    if args.dataset == "hydraulic" and repr_mode == "order":
        print("[harness] 注意：液压数据无旋转基频，order 表示自动退化为 fft")
        repr_mode = "fft"

    method_classes = get_methods(args.methods)
    print(f"[harness] dataset={args.dataset} protocol={args.protocol} "
          f"repr={repr_mode} scale={args.scale} seeds={args.seeds} "
          f"epochs={args.epochs} device={args.device} sensor={args.sensor} fault={args.fault}")
    print(f"[harness] methods = {[c.name for c in method_classes]}")
    t0 = time.time()

    # 每个 seed 跑一遍全方法
    agg = {c.name: [] for c in method_classes}
    for seed in range(args.seeds):
        _set_seed(seed)
        ds = load_dataset(args.dataset, args.scale, seed, sensor=args.sensor, fault=args.fault)
        (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(ds, args.n_train, seed)
        # 预处理 train/test
        base_freqs = ds["meta"].get("base_freqs")
        from real_data import to_spectrum, to_order_domain, estimate_base_freqs_per_domain
        fs = ds["meta"].get("fs", 1024.0)
        if repr_mode == "fft":
            Xtr_f = to_spectrum(Xtr, fs); Xte_f = to_spectrum(Xte, fs)
        else:
            bf = base_freqs if base_freqs is not None else estimate_base_freqs_per_domain(Xtr, dtr, fs)
            Xtr_f = to_order_domain(Xtr, dtr, bf, fs); Xte_f = to_order_domain(Xte, dte, bf, fs)

        stream = build_stream(Xtr_f, ytr, dtr, args.protocol, seed)
        feat_dim = Xtr_f.shape[1]
        n_cls = int(np.max(ytr)) + 1
        n_dom = int(np.max(dtr)) + 1

        for mcls in method_classes:
            learner = mcls(feat_dim, n_cls, n_dom)
            learner.observe_stage = _with_epochs(learner.observe_stage, args.epochs)
            acc, f1, fgt = run_learner(learner, stream, Xte_f, yte, dte)
            agg[mcls.name].append((acc, f1, fgt))
            print(f"  [seed {seed}] {mcls.name:12s} ACC={acc:.3f} F1={f1:.3f} FGT={fgt:.3f}")

    # 汇总
    print("\n" + "=" * 64)
    print(f"结果汇总（{args.dataset} / Protocol-{args.protocol} / {args.representation} / "
          f"{args.scale} / {args.seeds} seeds）")
    print("=" * 64)
    print(f"{'方法':<14}{'ACC':>14}{'宏F1':>14}{'遗忘率':>14}")
    for mcls in method_classes:
        name = mcls.name
        a = np.array([r[0] for r in agg[name]])
        f = np.array([r[1] for r in agg[name]])
        g = np.array([r[2] for r in agg[name]])
        print(f"{name:<14}{a.mean():>12.3f}±{a.std():.3f}"
              f"{f.mean():>12.3f}±{f.std():.3f}"
              f"{g.mean():>12.3f}±{g.std():.3f}")

    print(f"\n[harness] 耗时 {time.time() - t0:.1f}s")


def _with_epochs(fn, epochs):
    """给 learner.observe_stage 注入 epochs 参数（不依赖子类默认值）。"""
    def wrapper(X, y, d, stage_id):
        return fn(X, y, d, stage_id, epochs=epochs)
    return wrapper


if __name__ == "__main__":
    main()
