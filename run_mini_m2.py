"""迷你 M2：在合成数据 Protocol-3 上跑通 UniCIL-FD 主方法，并做初步消融。

目的（现象验证 + 方法有效性验证，非论文级结果）：
  1. 验证 UniCIL-FD 统一框架在 Protocol-3 下是否显著优于最强基线（SCLIFD / CIL-EDA）
  2. 初步消融：仅 AF / 仅 DA / 仅 UB 单一维度方法在联合增量下是否崩坏，
     从而支撑"统一框架是解"的核心 claim（C1）

通过 UniCILFDLearner 的损失权重开关实现消融（共享同一骨干，公平对比）：
  - Full       : lam_af=1, lam_da=0.5, lam_ub 开
  - 仅 AF      : lam_af=1, lam_da=0  (≈ SCLIFD)
  - 仅 DA      : lam_af=0, lam_da=0.5 (≈ DANN，无回放)
  - 仅 UB      : lam_af=0, lam_da=0  (类平衡微调，无回放无域对齐)

运行: python run_mini_m2.py
"""

from __future__ import annotations

import numpy as np

from data import generate_synthetic_dataset, to_frequency_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import protocol3_joint_incremental
from baselines import SCLIFDLearner, CILEDALearner
from unifd import UniCILFDLearner


def split_train_test(X, y, d, n_domains, n_classes, samples_per_class, n_train):
    X = X.reshape(n_domains, n_classes, samples_per_class, -1)
    y = y.reshape(n_domains, n_classes, samples_per_class)
    d = d.reshape(n_domains, n_classes, samples_per_class)
    Xtr = X[:, :, :n_train].reshape(-1, X.shape[-1])
    ytr = y[:, :, :n_train].reshape(-1)
    dtr = d[:, :, :n_train].reshape(-1)
    Xte = X[:, :, n_train:].reshape(-1, X.shape[-1])
    yte = y[:, :, n_train:].reshape(-1)
    dte = d[:, :, n_train:].reshape(-1)
    return (Xtr, ytr, dtr), (Xte, yte, dte)


def run_learner(learner, stream, Xte_f, yte, dte):
    seen_c, seen_d = set(), set()
    per_class_best = []
    stage_accs = []

    for stage_id, st in enumerate(stream):
        seen_c |= set(np.unique(st["y"]).tolist())
        seen_d |= set(np.unique(st["d"]).tolist())
        learner.observe_stage(st["X"], st["y"], st["d"], stage_id)

        mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
        if mask.sum() == 0:
            stage_accs.append(np.nan)
            continue
        pred = learner.predict(Xte_f[mask])
        stage_accs.append(accuracy(yte[mask], pred))
        new_cls = set(np.unique(st["y"]).tolist())
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in new_cls})

    mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
    pred = learner.predict(Xte_f[mask])
    final_acc = accuracy(yte[mask], pred)
    final_f1 = macro_f1(yte[mask], pred)
    final_pca = per_class_accuracy(yte[mask], pred)
    fgt = forgetting(per_class_best, final_pca)
    return stage_accs, final_acc, final_f1, fgt


def main():
    n_classes, n_domains, samples_per_class = 8, 4, 40
    n_train = 30

    ds = generate_synthetic_dataset(
        n_classes=n_classes, n_domains=n_domains,
        samples_per_class_per_domain=samples_per_class, seed=42,
    )
    (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(
        ds["X"], ds["y"], ds["d"], n_domains, n_classes, samples_per_class, n_train,
    )
    Xtr_f = to_frequency_domain(Xtr)
    Xte_f = to_frequency_domain(Xte)

    stream, class_stages, domain_stages = protocol3_joint_incremental(
        Xtr_f, ytr, dtr, classes_per_stage=2, domains_per_stage=1, seed=0,
    )
    feat_dim = Xtr_f.shape[1]

    print("=" * 74)
    print(f"迷你 M2：UniCIL-FD 主方法 + 消融（Protocol-3 联合增量，{n_classes}类×{n_domains}工况，{len(stream)}阶段）")
    print("=" * 74)

    # (名称, learner 实例) — 用 UniCILFDLearner 的损失权重开关做消融
    # UB（余弦头 + 类平衡 CE）融合在 head 中，各配置共享；类均衡的合成数据下
    # 类平衡 CE 权重退化为 1，UB 的实际贡献需在真实长尾数据上单独验证。
    configs = [
        ("UniCIL-FD Full", UniCILFDLearner(feat_dim, n_classes, n_domains, lam_af=1.0, lam_da=0.5)),
        ("无 DA (AF+UB)", UniCILFDLearner(feat_dim, n_classes, n_domains, lam_af=1.0, lam_da=0.0)),
        ("无 AF (DA+UB)", UniCILFDLearner(feat_dim, n_classes, n_domains, lam_af=0.0, lam_da=0.5)),
        ("无 AF 无 DA (仅UB下界)", UniCILFDLearner(feat_dim, n_classes, n_domains, lam_af=0.0, lam_da=0.0)),
        # 对照：独立基线
        ("SCLIFD 基线", SCLIFDLearner(feat_dim, n_classes, n_domains)),
        ("CIL-EDA 基线", CILEDALearner(feat_dim, n_classes, n_domains)),
    ]

    results = {}
    for name, learner in configs:
        stage_accs, final_acc, final_f1, fgt = run_learner(learner, stream, Xte_f, yte, dte)
        results[name] = dict(stage_accs=stage_accs, final_acc=final_acc,
                             final_f1=final_f1, fgt=fgt)
        print(f"\n[{name}]")
        for i, a in enumerate(stage_accs):
            print(f"  stage {i}: ACC={a:.3f}")
        print(f"  -> 最终 ACC={final_acc:.3f}  macro-F1={final_f1:.3f}  Forgetting={fgt:.3f}")

    print("\n" + "=" * 74)
    print("汇总对比表（Protocol-3 联合增量）")
    print("=" * 74)
    print(f"{'方法':<18} {'最终ACC':>8} {'宏F1':>8} {'遗忘率':>8} {'阶段ACC轨迹'}")
    for name, r in results.items():
        traj = " ".join(f"{a:.2f}" for a in r["stage_accs"])
        print(f"{name:<18} {r['final_acc']:>8.3f} {r['final_f1']:>8.3f} {r['fgt']:>8.3f} {traj}")

    print("\n判定提示：")
    print("  - 若 UniCIL-FD Full 的最终ACC/宏F1 明显 > 所有单组件 + 基线 → 支撑 C1（统一框架是解）")
    print("  - 若 Full > 仅AF+仅DA 的增益（协同）→ 初步支撑 H3 协同增益")
    print("  - 若 仅AF/仅DA/仅UB 在联合增量下崩坏 → 再次确认四难耦合存在")


if __name__ == "__main__":
    main()
