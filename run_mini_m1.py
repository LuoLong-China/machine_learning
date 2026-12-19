"""迷你 M1：在合成数据 Protocol-3 联合增量设定下跑通基线。

目的（非论文级结果，而是现象验证）：
  在 Protocol-3（工况 + 故障类别同时演化）下，观察各基线的行为，
  验证"遗忘/漂移耦合"现象——单一维度方法（只抗遗忘 / 只做域适应）在联合
  设定下性能崩坏，从而为 UniCIL-FD 的统一框架提供动机证据。

运行: python run_mini_m1.py
"""

from __future__ import annotations

import numpy as np

from data import generate_synthetic_dataset, to_frequency_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import protocol3_joint_incremental
from baselines import FinetuneLearner, iCaRLLearner, DANNLearner, SCLIFDLearner, CILEDALearner


def split_train_test(X, y, d, n_domains, n_classes, samples_per_class, n_train):
    """按 (域, 类) 组合内划分 train/test。返回 (Xtr,ytr,dtr),(Xte,yte,dte)。"""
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


def run_learner(learner_cls, stream, Xte_f, yte, dte, feat_dim, n_classes, n_domains):
    """跑一个 learner，返回 (逐阶段ACC列表, 最终ACC, 最终F1, 遗忘率)。"""
    learner = learner_cls(feat_dim, n_classes, n_domains)
    seen_c, seen_d = set(), set()
    per_class_best = []      # list[dict]：每阶段新增类的刚学完 acc
    stage_accs = []

    for stage_id, st in enumerate(stream):
        seen_c |= set(np.unique(st["y"]).tolist())
        seen_d |= set(np.unique(st["d"]).tolist())

        learner.observe_stage(st["X"], st["y"], st["d"], stage_id)

        # 联合测试集：所有已见类 x 所有已见工况
        mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
        if mask.sum() == 0:
            stage_accs.append(np.nan)
            continue
        pred = learner.predict(Xte_f[mask])
        acc = accuracy(yte[mask], pred)
        stage_accs.append(acc)

        # 记录本阶段新增类的 acc（用于遗忘率）
        new_cls = set(np.unique(st["y"]).tolist())
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in new_cls})

    # 最终评估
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

    # 频域转换
    Xtr_f = to_frequency_domain(Xtr)
    Xte_f = to_frequency_domain(Xte)

    # Protocol-3 联合增量划分（核心设定）
    stream, class_stages, domain_stages = protocol3_joint_incremental(
        Xtr_f, ytr, dtr, classes_per_stage=2, domains_per_stage=1, seed=0,
    )

    feat_dim = Xtr_f.shape[1]
    print("=" * 70)
    print(f"迷你 M1：Protocol-3 联合增量（{n_classes}类 × {n_domains}工况，{len(stream)}阶段）")
    print(f"  每阶段新增 {len(class_stages[0])} 类 + {len(domain_stages[0])} 工况")
    print("=" * 70)

    learners = [FinetuneLearner, iCaRLLearner, DANNLearner, SCLIFDLearner, CILEDALearner]
    results = {}

    for lc in learners:
        stage_accs, final_acc, final_f1, fgt = run_learner(
            lc, stream, Xte_f, yte, dte, feat_dim, n_classes, n_domains,
        )
        results[lc.name] = dict(stage_accs=stage_accs, final_acc=final_acc,
                                final_f1=final_f1, fgt=fgt)
        print(f"\n[{lc.name}]")
        for i, a in enumerate(stage_accs):
            print(f"  stage {i}: ACC={a:.3f}")
        print(f"  -> 最终 ACC={final_acc:.3f}  macro-F1={final_f1:.3f}  Forgetting={fgt:.3f}")

    # 汇总表
    print("\n" + "=" * 70)
    print("汇总对比表（Protocol-3 联合增量）")
    print("=" * 70)
    print(f"{'方法':<10} {'最终ACC':>8} {'宏F1':>8} {'遗忘率':>8} {'阶段ACC轨迹'}")
    for name, r in results.items():
        traj = " ".join(f"{a:.2f}" for a in r["stage_accs"])
        print(f"{name:<10} {r['final_acc']:>8.3f} {r['final_f1']:>8.3f} {r['fgt']:>8.3f} {traj}")

    print("\n现象解读提示：")
    print("  - Finetune：无任何机制，遗忘最严重（下界）")
    print("  - DANN：只做域对齐无回放，抗遗忘差")
    print("  - iCaRL/SCLIFD：只抗遗忘无域对齐，跨工况漂移下性能受限")
    print("  - 若联合增量下单一维度方法均明显崩坏，即为 UniCIL-FD 统一框架的动机证据")


if __name__ == "__main__":
    main()
