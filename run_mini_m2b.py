"""迷你 M2b：阶次域（order tracking）对照实验。

验证一个关键假设（H_preproc）：
    跨工况漂移的本质是"绝对特征频率随工况缩放"，而阶次（order = 频率/基频）
    是工况不变的物理量。用绝对频率 FFT 时，域信息与类判别信息纠缠，DA 有害；
    用阶次域预处理后，域漂移被大幅消除，此时 DA 应恢复有益（或至少无害）。

对比：
  - 绝对频率 FFT 域：Finetune / SCLIFD / UniCIL-FD Full
  - 阶次域：         Finetune / SCLIFD / UniCIL-FD Full

运行: python run_mini_m2b.py
"""

from __future__ import annotations

import numpy as np

from data import generate_synthetic_dataset, to_frequency_domain, to_order_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import protocol3_joint_incremental
from baselines import FinetuneLearner, SCLIFDLearner, CILEDALearner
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
            stage_accs.append(np.nan); continue
        pred = learner.predict(Xte_f[mask])
        stage_accs.append(accuracy(yte[mask], pred))
        new_cls = set(np.unique(st["y"]).tolist())
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in new_cls})
    mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
    pred = learner.predict(Xte_f[mask])
    return (stage_accs, accuracy(yte[mask], pred), macro_f1(yte[mask], pred),
            forgetting(per_class_best, per_class_accuracy(yte[mask], pred)))


def run_domain_compare(label, Xtr_f, Xte_f, ytr, dtr, yte, dte):
    """在给定域表示下，跑 Finetune/SCLIFD/CIL-EDA/UniCIL-FD，返回结果 dict。"""
    stream, _, _ = protocol3_joint_incremental(
        Xtr_f, ytr, dtr, classes_per_stage=2, domains_per_stage=1, seed=0,
    )
    n_classes = int(ytr.max()) + 1
    n_domains = int(dtr.max()) + 1
    feat_dim = Xtr_f.shape[1]

    configs = [
        ("Finetune", lambda: FinetuneLearner(feat_dim, n_classes, n_domains)),
        ("SCLIFD", lambda: SCLIFDLearner(feat_dim, n_classes, n_domains)),
        ("CIL-EDA", lambda: CILEDALearner(feat_dim, n_classes, n_domains)),
        ("UniCIL-FD", lambda: UniCILFDLearner(feat_dim, n_classes, n_domains)),
    ]
    out = {}
    print(f"\n--- [{label}] ---")
    for name, factory in configs:
        stage_accs, acc, f1, fgt = run_learner(factory(), stream, Xte_f, yte, dte)
        out[name] = dict(acc=acc, f1=f1, fgt=fgt, traj=stage_accs)
        traj = " ".join(f"{a:.2f}" for a in stage_accs)
        print(f"  {name:<10} ACC={acc:.3f}  F1={f1:.3f}  Fgt={fgt:.3f}  [{traj}]")
    return out


def main():
    n_classes, n_domains, samples_per_class = 8, 4, 40
    n_train = 30

    ds = generate_synthetic_dataset(
        n_classes=n_classes, n_domains=n_domains,
        samples_per_class_per_domain=samples_per_class, seed=42,
    )
    base_freqs = ds["meta"]["base_freqs"]
    (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(
        ds["X"], ds["y"], ds["d"], n_domains, n_classes, samples_per_class, n_train,
    )

    print("=" * 74)
    print("迷你 M2b：阶次域 vs 绝对频率域 对照实验（Protocol-3）")
    print("=" * 74)

    # 绝对频率 FFT 域
    Xtr_f = to_frequency_domain(Xtr)
    Xte_f = to_frequency_domain(Xte)
    res_freq = run_domain_compare("绝对频率 FFT 域", Xtr_f, Xte_f, ytr, dtr, yte, dte)

    # 阶次域（order tracking）
    Xtr_o = to_order_domain(Xtr, dtr, base_freqs)
    Xte_o = to_order_domain(Xte, dte, base_freqs)
    res_order = run_domain_compare("阶次域 (order tracking)", Xtr_o, Xte_o, ytr, dtr, yte, dte)

    print("\n" + "=" * 74)
    print("汇总对比表（Protocol-3 联合增量，最终 ACC）")
    print("=" * 74)
    print(f"{'方法':<10} {'绝对FFT域':>10} {'阶次域':>10} {'阶次-FFT增益':>12}")
    for name in ["Finetune", "SCLIFD", "CIL-EDA", "UniCIL-FD"]:
        a = res_freq[name]["acc"]; b = res_order[name]["acc"]
        print(f"{name:<10} {a:>10.3f} {b:>10.3f} {b-a:>+12.3f}")

    print("\n假设判定：")
    print("  - 若所有方法在阶次域均显著提升 → 验证 H_preproc（漂移源于频率缩放，阶次不变）")
    print("  - 若 UniCIL-FD 在阶次域 > SCLIFD → DA 在去除主漂移后仍提供残差增益，支撑统一框架")


if __name__ == "__main__":
    main()
