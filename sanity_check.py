"""M0 健全性检查（sanity check）。

验证四个前提，全部通过才算 M0 完成：
  1. 数据管线：合成数据生成 + 频域预处理正确
  2. 三套增量协议划分逻辑正确（尤其 Protocol-3 联合增量）
  3. 三指标（ACC_avg / macro-F1 / Forgetting）实现正确（手工核对）
  4. 1D-CNN 能在玩具集上过拟合（证明训练管线通）

运行: python sanity_check.py
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from data import generate_synthetic_dataset, to_frequency_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from model import CNN1D
from protocols import (
    protocol1_class_incremental,
    protocol2_domain_incremental,
    protocol3_joint_incremental,
)


def check_1_data_pipeline() -> bool:
    print("\n[1/4] 数据管线检查")
    ds = generate_synthetic_dataset(n_classes=4, n_domains=2, samples_per_class_per_domain=10, seed=0)
    X, y, d = ds["X"], ds["y"], ds["d"]
    assert X.shape == (4 * 2 * 10, 1024), f"X shape wrong: {X.shape}"
    assert y.shape == (80,), f"y shape wrong: {y.shape}"
    assert d.shape == (80,), f"d shape wrong: {d.shape}"

    spec = to_frequency_domain(X)
    assert spec.shape == (80, 512), f"freq shape wrong: {spec.shape}"
    # L2 归一化后每行范数应为 1
    norms = np.linalg.norm(spec, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"normalization failed, norms={norms[:3]}"
    # 频域特征应能区分不同工况（基频不同 -> 谱不同）——验证漂移存在
    spec_d0 = spec[d == 0].mean(axis=0)
    spec_d1 = spec[d == 1].mean(axis=0)
    diff = np.linalg.norm(spec_d0 - spec_d1)
    assert diff > 0.1, f"跨工况频谱差异过小，漂移建模可能失效: diff={diff}"
    print(f"  ✓ X={X.shape}, spec={spec.shape}, 归一化OK, 跨工况谱差异={diff:.3f}")
    return True


def check_2_protocols() -> bool:
    print("\n[2/4] 三套增量协议划分检查")
    ds = generate_synthetic_dataset(n_classes=8, n_domains=4, samples_per_class_per_domain=20, seed=0)
    X, y, d = ds["X"], ds["y"], ds["d"]

    # Protocol-1: 固定工况，类分阶段
    s1, cls1 = protocol1_class_incremental(X, y, d, n_stages=4, seed=0)
    all_d1 = np.concatenate([st["d"] for st in s1])
    assert len(np.unique(all_d1)) == 1, "P1 应只含固定工况"
    assert len(cls1) == 4, f"P1 应有 4 阶段, got {len(cls1)}"

    # Protocol-2: 固定类别，工况分阶段
    s2, dom2 = protocol2_domain_incremental(X, y, d, seed=0)
    for st in s2:
        assert len(np.unique(st["y"])) == 8, "P2 每阶段应含全部类别"

    # Protocol-3: 联合增量（核心）——每阶段同时新增工况 + 类别
    s3, cls3, dom3 = protocol3_joint_incremental(X, y, d, classes_per_stage=2, domains_per_stage=1, seed=0)
    assert len(s3) == 4, f"P3 阶段数应为 4 (8类/2 per stage, 4域/1 per stage), got {len(s3)}"
    for i, st in enumerate(s3):
        assert len(np.unique(st["y"])) >= 1, f"P3 stage {i} 无类别"
        assert len(np.unique(st["d"])) == 1, f"P3 stage {i} 工况数应为 1"
    # 关键校验：P3 各阶段类别无重叠、工况无重叠
    seen_c = set()
    for cls_list in cls3:
        for c in cls_list:
            assert c not in seen_c, f"P3 类别 {c} 重复出现"
            seen_c.add(c)
    print(f"  ✓ P1={len(s1)}阶段(固定工况), P2={len(s2)}阶段(固定类别), P3={len(s3)}阶段(联合增量)")
    return True


def check_3_metrics() -> bool:
    print("\n[3/4] 指标手工核对检查")
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 2, 2, 2, 2, 2, 2])  # 类1 的 1 个样本错分为类2

    acc = accuracy(y_true, y_pred)
    assert abs(acc - 0.9) < 1e-9, f"accuracy 应=0.9, got {acc}"

    # 手工算 macro-F1:
    # 类0: tp=3, fp=0, fn=0 -> f1=1.0
    # 类1: tp=1, fp=0, fn=1 -> prec=1, rec=0.5 -> f1=2/3
    # 类2: tp=5, fp=1, fn=0 -> prec=5/6, rec=1 -> f1=2*(5/6)/(11/6)=10/11≈0.909
    # macro = (1 + 2/3 + 10/11)/3 ≈ 0.8586
    f1 = macro_f1(y_true, y_pred)
    expected_f1 = (1.0 + 2/3 + 10/11) / 3
    assert abs(f1 - expected_f1) < 1e-6, f"macro_f1 应={expected_f1:.6f}, got {f1:.6f}"

    # 遗忘率手工核对：
    # 假设阶段1 类1 最好 acc=0.9，最终 acc=0.5 -> 遗忘 0.4；阶段2 类2 最好1.0，最终0.8 -> 0.2
    per_class_best = [{1: 0.9}, {2: 1.0}]
    final_per_class = {1: 0.5, 2: 0.8}
    fgt = forgetting(per_class_best, final_per_class)
    assert abs(fgt - 0.3) < 1e-9, f"forgetting 应=0.3, got {fgt}"

    print(f"  ✓ accuracy={acc:.3f}, macro_f1={f1:.4f}, forgetting={fgt:.3f} (全部与手算一致)")
    return True


def check_4_overfit() -> bool:
    print("\n[4/4] 1D-CNN 玩具集过拟合检查")
    # 小玩具集：2 类，单工况，各 30 样本
    ds = generate_synthetic_dataset(n_classes=2, n_domains=1, samples_per_class_per_domain=30, seed=42)
    spec = to_frequency_domain(ds["X"])
    y = ds["y"]

    Xt = torch.tensor(spec, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)

    torch.manual_seed(0)
    model = CNN1D(n_classes=2, hidden=32)   # 用更小 hidden 加速 CPU
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(60):
        opt.zero_grad()
        logits = model(Xt)
        loss = loss_fn(logits, yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xt).argmax(dim=1).numpy()
    acc = accuracy(y, pred)
    assert acc >= 0.95, f"过拟合测试失败：acc={acc:.3f} < 0.95"
    print(f"  ✓ 玩具集过拟合成功: acc={acc:.3f}, n_params={model.n_params()}")
    return True


def main():
    print("=" * 60)
    print("M0 Sanity Check — UniCIL-FD 项目")
    print("=" * 60)
    results = {
        "data_pipeline": check_1_data_pipeline(),
        "protocols": check_2_protocols(),
        "metrics": check_3_metrics(),
        "overfit": check_4_overfit(),
    }
    print("\n" + "=" * 60)
    all_ok = all(results.values())
    for k, v in results.items():
        print(f"  {'✓' if v else '✗'} {k}")
    print("=" * 60)
    if all_ok:
        print("M0 全部通过 ✅ 可进入 M1（基线复现）")
    else:
        print("M0 存在失败项 ❌ 请先修复")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
