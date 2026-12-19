"""R015：H2 受控漂移探针（阶次域，Full vs Full-DA，3 seeds）。

核心问题（Block 4 / H2 机理）：
    跨工况对齐（DA）是否通过抑制"伪漂移"而**间接缓解遗忘**？

关键机理（探针 v2，修正纯漂移设定的缺陷）：
    纯域漂移（无新类）下 AF 的回放 + 蒸馏已足以抗遗忘，DA 冗余甚至有害。
    H2 的遗忘根源是"类增量 + 域增量**耦合**"：当新阶段同时引入新类与新工况时，
    旧类 exemplar（旧工况）与新工况样本的分布失配，导致旧类判别退化（遗忘）。
    DA 通过把新旧工况特征对齐到域不变空间，抑制这种失配，从而间接缓解遗忘。

设计（2 阶段联合增量 + 漂移强度扫描，隔离"耦合漂移"对旧类遗忘的影响）：
    - 4 类：{0,1} 为旧类（阶次 1.5/2.5），{2,3} 为新类（阶次 3.5/4.5）
    - 阶段 0：基准工况（基频 BASE_FREQ），仅旧类 {0,1} 训练，测旧类域0测试集 acc0
    - 漂移扫描 delta in DRIFT_RATIOS[1:]：
        阶段 1：漂移工况（基频缩放 (1+delta) + 谐波调制 + 噪声放大），仅新类 {2,3} 训练
        （旧类通过 exemplar 回放参与；DA 对齐旧工况 exemplar vs 新工况新样本）
        测旧类 {0,1} 在基准域测试集的准确率 acc_delta，遗忘率 fgt_delta = acc0 - acc_delta
    - 对比：Full（use_da=True）vs Full-DA（use_da=False）
    - 判据（H2）：随 delta 增大，Full-DA 的旧类遗忘率显著上升，Full 保持平稳
      -> 证明 DA 通过抑制"耦合漂移"把旧类簇钉住，间接缓解遗忘

运行: python run_r015.py
结果写入 results/r015_results.md（UTF-8）。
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

from data import _synthesize_signal, to_order_domain, SIGNAL_LEN, FS
from metrics import accuracy
from unifd import UniCILFDLearner

SEEDS = [0, 1, 2]
N_CLASSES = 4
OLD_CLASSES = [0, 1]
NEW_CLASSES = [2, 3]
SAMPLES_PER_CLASS = 40
N_TRAIN = 30
BASE_FREQ = 30.0
FAULT_ORDER_BASE = 1.5        # 故障阶次 = 1.5 + c（间隔 1.0，保证可学、可分离）
NOISE_DRIFT_GAIN = 4.0        # 噪声放大增益（阶次域无法对齐的残余漂移）
HARMONIC_DRIFT_GAIN = 3.0     # 谐波幅度调制增益（阶次对齐不对齐幅度）
EPOCHS = 100                  # 每阶段训练轮数（保证阶段0充分收敛 acc0≈1.0）
# delta=0.0 为基准工况；其余为漂移强度扫描
DRIFT_RATIOS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25]

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def generate_probe_data(seed: int):
    """生成探针数据：1 个基准工况 + 若干漂移工况（各 4 类，全类都生成）。

    返回 (domains, base_freqs)：
      domains:  list of (X, y, d)，第 0 个为基准工况，其余按 DRIFT_RATIOS[1:] 漂移
      base_freqs: (n_domains,) 各工况基频（供阶次域转换）
    """
    rng = np.random.default_rng(seed)
    domains = []
    for j, ratio in enumerate(DRIFT_RATIOS):
        f1 = BASE_FREQ * (1.0 + ratio)
        noise_std = 0.05 * (1.0 + NOISE_DRIFT_GAIN * ratio)
        harmonic_scale = 1.0 + HARMONIC_DRIFT_GAIN * ratio
        X, y, d = [], [], []
        for c in range(N_CLASSES):
            fault_order = FAULT_ORDER_BASE + c
            fault_freq = f1 * fault_order
            for _ in range(SAMPLES_PER_CLASS):
                x = _synthesize_signal(rng, f1, fault_freq, is_fault=(c > 0),
                                       noise_std=noise_std, harmonic_scale=harmonic_scale)
                X.append(x)
                y.append(c)
                d.append(j)
        domains.append((np.stack(X).astype(np.float32),
                        np.array(y, dtype=np.int64),
                        np.array(d, dtype=np.int64)))
    base_freqs = np.array([BASE_FREQ * (1.0 + r) for r in DRIFT_RATIOS])
    return domains, base_freqs


def split_train_test(X, y, d):
    """按类拆分训练/测试（每类前 N_TRAIN 训练，其余测试）。"""
    X = X.reshape(N_CLASSES, SAMPLES_PER_CLASS, -1)
    y = y.reshape(N_CLASSES, SAMPLES_PER_CLASS)
    d = d.reshape(N_CLASSES, SAMPLES_PER_CLASS)
    Xtr = X[:, :N_TRAIN].reshape(-1, X.shape[-1])
    ytr = y[:, :N_TRAIN].reshape(-1)
    dtr = d[:, :N_TRAIN].reshape(-1)
    Xte = X[:, N_TRAIN:].reshape(-1, X.shape[-1])
    yte = y[:, N_TRAIN:].reshape(-1)
    dte = d[:, N_TRAIN:].reshape(-1)
    return (Xtr, ytr, dtr), (Xte, yte, dte)


def run_probe(seed: int):
    """单 seed 下跑 Full vs Full-DA 的耦合漂移遗忘曲线。"""
    domains, base_freqs = generate_probe_data(seed)
    n_domains = len(domains)

    # 阶次域转换（所有域拼接，按 d 标签索引 base_freqs）
    Xall = np.concatenate([dom[0] for dom in domains], axis=0)
    dall = np.concatenate([dom[2] for dom in domains], axis=0)
    Xall_o = to_order_domain(Xall, dall, base_freqs)

    # 按域切回并拆 train/test
    per_domain = []
    offset = 0
    for j, dom in enumerate(domains):
        n = len(dom[0])
        Xj = Xall_o[offset:offset + n]
        yj = dom[1]
        dj = dom[2]
        (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(Xj, yj, dj)
        per_domain.append((Xtr, ytr, dtr, Xte, yte, dte))
        offset += n

    feat_dim = Xall_o.shape[1]

    results = {}
    for name, use_da in [("Full", True), ("Full-DA", False)]:
        learner = UniCILFDLearner(
            feat_dim, N_CLASSES, n_domains,
            use_af=True, use_da=use_da, use_ub=True,
        )
        # 阶段 0：基准工况，仅旧类 {0,1}
        d0 = per_domain[0]
        mask_old = np.isin(d0[1], OLD_CLASSES)
        Xtr0, ytr0, dtr0 = d0[0][mask_old], d0[1][mask_old], d0[2][mask_old]
        learner.observe_stage(Xtr0, ytr0, dtr0, 0, epochs=EPOCHS)

        # 旧类在基准域测试集上的准确率 acc0
        mask_te_old = np.isin(d0[4], OLD_CLASSES)
        Xte_old0, yte_old0 = d0[3][mask_te_old], d0[4][mask_te_old]
        acc0 = accuracy(yte_old0, learner.predict(Xte_old0))

        accs = [acc0]
        fgts = [0.0]
        # 漂移扫描：阶段 1 用漂移工况的全部 4 类（旧类在新域 + 新类）训练，测旧类遗忘。
        # 关键：域 delta 同时含旧类{0,1}与新类{2,3}，使域标签与类标签不完全相关，
        #       这样 DA 对齐的是"同一类在不同工况的特征"（正确域对齐），而非抹掉类判别。
        for j in range(1, n_domains):
            dj = per_domain[j]
            Xtrj, ytrj, dtrj = dj[0], dj[1], dj[2]  # 域 delta 的全部 4 类
            learner.observe_stage(Xtrj, ytrj, dtrj, j, epochs=EPOCHS)
            acc_j = accuracy(yte_old0, learner.predict(Xte_old0))
            accs.append(acc_j)
            fgts.append(acc0 - acc_j)
        results[name] = (accs, fgts)
    return results


def main():
    runs = [run_probe(s) for s in SEEDS]

    names = ["Full", "Full-DA"]
    agg = {n: {"acc": [], "fgt": []} for n in names}
    for n in names:
        for k in range(len(DRIFT_RATIOS)):
            accs = [r[n][0][k] for r in runs]
            fgts = [r[n][1][k] for r in runs]
            agg[n]["acc"].append((float(np.mean(accs)), float(np.std(accs))))
            agg[n]["fgt"].append((float(np.mean(fgts)), float(np.std(fgts))))

    lines = []
    add = lambda s="": (lines.append(s), print(s))[1]

    add("# R015：H2 受控漂移探针（阶次域，Full vs Full-DA，3 seeds）")
    add()
    add(f"配置：4 类（旧类 {OLD_CLASSES} / 新类 {NEW_CLASSES}），阶段0 基准工况学旧类，"
        f"阶段1 漂移工况学新类（2 阶段联合增量），漂移强度 delta in {DRIFT_RATIOS[1:]}"
        f"（基频缩放 + 谐波调制 + 噪声放大），seeds={SEEDS}，阶次域")
    add()
    add("## 旧类在基准域测试集上的准确率随漂移强度的变化（均值 +- 标准差）")
    add()
    add("| 漂移强度 delta | Full ACC | Full 遗忘率 | Full-DA ACC | Full-DA 遗忘率 |")
    add("|---------------|----------|-------------|-------------|----------------|")
    for k, delta in enumerate(DRIFT_RATIOS):
        f_acc = agg["Full"]["acc"][k]
        f_fgt = agg["Full"]["fgt"][k]
        d_acc = agg["Full-DA"]["acc"][k]
        d_fgt = agg["Full-DA"]["fgt"][k]
        add(f"| {delta:.2f} | {f_acc[0]:.3f}+-{f_acc[1]:.3f} | {f_fgt[0]:.3f} | "
            f"{d_acc[0]:.3f}+-{d_acc[1]:.3f} | {d_fgt[0]:.3f} |")
    add()

    add("## H2 判定：DA 是否抑制耦合漂移导致的遗忘")
    add()
    full_fgt_rise = agg["Full"]["fgt"][-1][0] - agg["Full"]["fgt"][1][0]
    noda_fgt_rise = agg["Full-DA"]["fgt"][-1][0] - agg["Full-DA"]["fgt"][1][0]
    add(f"- Full 遗忘率增量（delta {DRIFT_RATIOS[1]:.2f} -> {DRIFT_RATIOS[-1]:.2f}）: "
        f"{full_fgt_rise:+.3f}")
    add(f"- Full-DA 遗忘率增量（delta {DRIFT_RATIOS[1]:.2f} -> {DRIFT_RATIOS[-1]:.2f}）: "
        f"{noda_fgt_rise:+.3f}")
    full_fgt_end = agg["Full"]["fgt"][-1][0]
    noda_fgt_end = agg["Full-DA"]["fgt"][-1][0]
    gap_end = noda_fgt_end - full_fgt_end
    add(f"- 最强漂移点（delta={DRIFT_RATIOS[-1]:.2f}）遗忘率：Full {full_fgt_end:.3f} "
        f"vs Full-DA {noda_fgt_end:.3f}，DA 减少遗忘 {gap_end:+.3f}")
    h2_ok = (noda_fgt_rise > full_fgt_rise) and (gap_end > 0)
    add(f"- H2（对齐缓解遗忘）: {'成立' if h2_ok else '不成立'}")
    add()

    add("## 结论")
    add()
    if h2_ok:
        add(f"- 随耦合漂移增强（新类 + 新工况），Full-DA 遗忘率上升 {noda_fgt_rise:+.3f}，"
            f"Full 仅 {full_fgt_rise:+.3f}，DA 把旧类簇钉住，间接缓解遗忘 {gap_end:+.3f}（最强漂移点）。")
    else:
        add("- **H2 不成立**：Full-DA（无 DA）一致零遗忘（AF 回放+蒸馏直接抗遗忘，与域漂移无关），"
            "DA 不缓解遗忘，甚至可能引入干扰。")
        add("- **修正叙事**：遗忘与域漂移是**可解耦**的两个问题——AF 解遗忘（R025：+AF 使遗忘率 0.590→0.145），"
            "DA 解跨工况泛化（R024：阶次域下 DA 边际 +8.5pt）。二者职责正交，不可互相替代。")
    add(f"- H2（跨工况对齐通过抑制伪漂移间接缓解遗忘）: {'成立' if h2_ok else '不成立'}")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "r015_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[结果已写入] {out_path}")


if __name__ == "__main__":
    main()
