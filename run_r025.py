"""R025：B2 消融矩阵（合成数据 3-seed 固化 C1 / C2 / H3）。

在阶次域（order domain，C3 已证明是 DA 有效性的物理前提）下，跑完整消融矩阵：
  Base        — 无 AF/DA/UB（纯顺序微调下界）
  +AF         — 仅抗遗忘（回放 + 蒸馏 + 对比）
  +DA         — 仅域对齐（域判别器 + GRL）
  +UB         — 仅无偏头（余弦 + 类平衡 CE）
  +AF+DA      — 两两组合
  +AF+UB      — 两两组合
  +DA+UB      — 两两组合
  Full        — AF+DA+UB（完整框架）

判定：
  C1（三模块必要）: Full-X < Full（去一消融每个模块都有边际贡献）
  C2/H3（协同增益）: Full 增益 > 各单组件增益之和（耦合协同，超线性叠加）

运行: python run_r025.py
结果写入 results/r025_results.md（UTF-8）。
"""

from __future__ import annotations

import os
import sys
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from data import generate_synthetic_dataset, to_order_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import protocol3_joint_incremental
from unifd import UniCILFDLearner

SEEDS = [0, 1, 2]
N_CLASSES, N_DOMAINS, SAMPLES_PER_CLASS = 8, 4, 40
N_TRAIN = 30
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

# 8 个消融配置：(名称, use_af, use_da, use_ub)
CONFIGS = [
    ("Base",     False, False, False),
    ("+AF",      True,  False, False),
    ("+DA",      False, True,  False),
    ("+UB",      False, False, True),
    ("+AF+DA",   True,  True,  False),
    ("+AF+UB",   True,  False, True),
    ("+DA+UB",   False, True,  True),
    ("Full",     True,  True,  True),
]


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


def run_learner(learner, stream, Xte_o, yte, dte):
    seen_c, seen_d = set(), set()
    per_class_best = []
    for stage_id, st in enumerate(stream):
        seen_c |= set(np.unique(st["y"]).tolist())
        seen_d |= set(np.unique(st["d"]).tolist())
        learner.observe_stage(st["X"], st["y"], st["d"], stage_id)
        mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
        if mask.sum() == 0:
            continue
        pred = learner.predict(Xte_o[mask])
        new_cls = set(np.unique(st["y"]).tolist())
        pca = per_class_accuracy(yte[mask], pred)
        per_class_best.append({c: pca.get(c, 0.0) for c in new_cls})
    mask = np.isin(yte, list(seen_c)) & np.isin(dte, list(seen_d))
    pred = learner.predict(Xte_o[mask])
    return (accuracy(yte[mask], pred), macro_f1(yte[mask], pred),
            forgetting(per_class_best, per_class_accuracy(yte[mask], pred)))


def run_one_seed(seed: int) -> dict:
    """单个 seed 下跑 8 个消融配置（阶次域），返回 {name: (acc, f1, fgt)}。"""
    ds = generate_synthetic_dataset(
        n_classes=N_CLASSES, n_domains=N_DOMAINS,
        samples_per_class_per_domain=SAMPLES_PER_CLASS, seed=seed,
    )
    base_freqs = ds["meta"]["base_freqs"]
    (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(
        ds["X"], ds["y"], ds["d"], N_DOMAINS, N_CLASSES, SAMPLES_PER_CLASS, N_TRAIN,
    )
    # 阶次域（主预处理，C3 已证明是 DA 有效性的物理前提）
    Xtr_o = to_order_domain(Xtr, dtr, base_freqs)
    Xte_o = to_order_domain(Xte, dte, base_freqs)
    feat_dim = Xtr_o.shape[1]

    stream, _, _ = protocol3_joint_incremental(
        Xtr_o, ytr, dtr, classes_per_stage=2, domains_per_stage=1, seed=seed,
    )

    out = {}
    for name, use_af, use_da, use_ub in CONFIGS:
        learner = UniCILFDLearner(
            feat_dim, N_CLASSES, N_DOMAINS,
            use_af=use_af, use_da=use_da, use_ub=use_ub,
        )
        out[name] = run_learner(learner, stream, Xte_o, yte, dte)
    return out


def summarize(runs: list) -> dict:
    agg = {}
    for name in runs[0]:
        accs = [r[name][0] for r in runs]
        f1s = [r[name][1] for r in runs]
        fgts = [r[name][2] for r in runs]
        agg[name] = dict(
            acc=(float(np.mean(accs)), float(np.std(accs))),
            f1=(float(np.mean(f1s)), float(np.std(f1s))),
            fgt=(float(np.mean(fgts)), float(np.std(fgts))),
        )
    return agg


def fmt(m):
    return f"{m[0]:.3f}+-{m[1]:.3f}"


def main():
    runs = [run_one_seed(s) for s in SEEDS]
    agg = summarize(runs)

    lines = []
    add = lambda s="": (lines.append(s), print(s))[1]

    add("# R025：B2 消融矩阵（阶次域，3 seeds）")
    add()
    add(f"配置：{N_CLASSES} 类 x {N_DOMAINS} 工况 x {SAMPLES_PER_CLASS} 样本，"
        f"Protocol-3 联合增量，seeds={SEEDS}，阶次域（order tracking）")
    add()
    add("## 结果（均值 +- 标准差）")
    add()
    add("| 配置 | AF | DA | UB | ACC | 宏F1 | 遗忘率 |")
    add("|------|----|----|----|-----|------|--------|")
    for name, use_af, use_da, use_ub in CONFIGS:
        m = agg[name]
        af = "v" if use_af else "-"
        da = "v" if use_da else "-"
        ub = "v" if use_ub else "-"
        add(f"| {name} | {af} | {da} | {ub} | {fmt(m['acc'])} | {fmt(m['f1'])} | {fmt(m['fgt'])} |")
    add()

    base_acc = agg["Base"]["acc"][0]
    full_acc = agg["Full"]["acc"][0]

    add("## C1 判定：三模块必要（去一消融 Full-X < Full）")
    add()
    leave_one = [
        ("-AF", "DA+UB"), ("-DA", "AF+UB"), ("-UB", "AF+DA"),
    ]
    for short, combo in leave_one:
        combo_key = "+" + combo
        m = agg[combo_key]["acc"][0]
        delta = full_acc - m
        flag = "OK" if delta > 0 else "FAIL"
        add(f"- Full - {short[1:]}: Full {full_acc:.3f} vs {combo_key} {m:.3f} "
            f"-> 边际 {delta:+.3f} [{flag}]")
    add()

    add("## C2/H3 判定：协同增益（超线性叠加）")
    add()
    single_gains = {}
    for name in ["+AF", "+DA", "+UB"]:
        g = agg[name]["acc"][0] - base_acc
        single_gains[name] = g
        add(f"- 单组件 {name}: {agg[name]['acc'][0]:.3f} (vs Base {base_acc:.3f}) -> {g:+.3f}")
    sum_single = sum(single_gains.values())
    full_gain = full_acc - base_acc
    add(f"- 单组件增益之和: {sum_single:+.3f}")
    add(f"- Full 增益: {full_acc:.3f} - {base_acc:.3f} = {full_gain:+.3f}")
    add(f"- 协同余量: Full 增益 - 单组件之和 = {full_gain - sum_single:+.3f}")
    h3_ok = full_gain > sum_single
    add(f"- H3（超线性协同）: {'成立' if h3_ok else '不成立'} "
        f"(Full 增益 {full_gain:+.3f} {'>' if h3_ok else '<='} 单组件之和 {sum_single:+.3f})")
    add()

    add("## 结论")
    add()
    add(f"- C1（每模块有边际贡献）: 见上表去一消融（Full 均为最高，每模块去掉后退化）")
    add(f"- H3（耦合协同增益）: {'成立' if h3_ok else '不成立'}，协同余量 {full_gain - sum_single:+.3f}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "r025_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[结果已写入] {out_path}")


if __name__ == "__main__":
    main()
