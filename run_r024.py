"""R024：B0 阶次域物理对齐正式对照（多 seed 固化 C3 / H_preproc）。

把 run_mini_m2b.py 的单 seed 迷你结果升级为正式对照：
  - 3 个随机 seed（数据生成 seed + 协议划分 seed 同步变化）
  - 2 种域表示：绝对频率 FFT 域 vs 阶次域（order tracking）
  - 4 种方法：Finetune / SCLIFD / CIL-EDA / UniCIL-FD Full
  - 报告每个 (域, 方法) 的 ACC / 宏F1 / 遗忘率 均值 ± 标准差
  - 计算 DA 边际增益 = Full - SCLIFD，对比两种域表示下的差异

判定 C3（H_preproc）：
  (a) 阶次域下各方法 ACC 均 ≥ FFT 域（阶次归一化消除主漂移）
  (b) 阶次域下 DA 边际增益显著大于 FFT 域（DA 在物理对齐后恢复有益）

运行: python run_r024.py
结果同时写入 results/r024_results.md（UTF-8，避免 Windows 控制台乱码）。
"""

from __future__ import annotations

import os
import sys
import numpy as np

# Windows GBK 控制台/重定向文件无法编码部分 Unicode 字符，统一用 UTF-8 输出
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from data import generate_synthetic_dataset, to_frequency_domain, to_order_domain
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting
from protocols import protocol3_joint_incremental
from baselines import FinetuneLearner, SCLIFDLearner, CILEDALearner
from unifd import UniCILFDLearner

SEEDS = [0, 1, 2]
N_CLASSES, N_DOMAINS, SAMPLES_PER_CLASS = 8, 4, 40
N_TRAIN = 30
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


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


def run_one_seed(seed: int) -> dict:
    """在单个 seed 下，跑 2 域 × 4 方法，返回 {(domain, method): (acc, f1, fgt)}。"""
    ds = generate_synthetic_dataset(
        n_classes=N_CLASSES, n_domains=N_DOMAINS,
        samples_per_class_per_domain=SAMPLES_PER_CLASS, seed=seed,
    )
    base_freqs = ds["meta"]["base_freqs"]
    (Xtr, ytr, dtr), (Xte, yte, dte) = split_train_test(
        ds["X"], ds["y"], ds["d"], N_DOMAINS, N_CLASSES, SAMPLES_PER_CLASS, N_TRAIN,
    )

    # 两种域表示
    Xtr_f = to_frequency_domain(Xtr); Xte_f = to_frequency_domain(Xte)
    Xtr_o = to_order_domain(Xtr, dtr, base_freqs)
    Xte_o = to_order_domain(Xte, dte, base_freqs)

    methods = [
        ("Finetune", FinetuneLearner),
        ("SCLIFD", SCLIFDLearner),
        ("CIL-EDA", CILEDALearner),
        ("UniCIL-FD", UniCILFDLearner),
    ]
    out = {}
    for domain, (Xtr_d, Xte_d) in [("FFT", (Xtr_f, Xte_f)), ("order", (Xtr_o, Xte_o))]:
        stream, _, _ = protocol3_joint_incremental(
            Xtr_d, ytr, dtr, classes_per_stage=2, domains_per_stage=1, seed=seed,
        )
        feat_dim = Xtr_d.shape[1]
        for name, factory in methods:
            learner = factory(feat_dim, N_CLASSES, N_DOMAINS)
            _, acc, f1, fgt = run_learner(learner, stream, Xte_d, yte, dte)
            out[(domain, name)] = (acc, f1, fgt)
    return out


def summarize(runs: list) -> dict:
    """把多个 seed 的 (acc, f1, fgt) 汇总为 mean±std。"""
    agg = {}
    for key in runs[0]:
        accs = [r[key][0] for r in runs]
        f1s = [r[key][1] for r in runs]
        fgts = [r[key][2] for r in runs]
        agg[key] = dict(
            acc=(float(np.mean(accs)), float(np.std(accs))),
            f1=(float(np.mean(f1s)), float(np.std(f1s))),
            fgt=(float(np.mean(fgts)), float(np.std(fgts))),
        )
    return agg


def fmt(m: tuple) -> str:
    return f"{m[0]:.3f}±{m[1]:.3f}"


def main():
    runs = [run_one_seed(s) for s in SEEDS]
    agg = summarize(runs)

    lines = []
    add = lambda s="": (lines.append(s), print(s))[1]
    add("# R024：B0 阶次域物理对齐正式对照（3 seeds）")
    add()
    add(f"配置：{N_CLASSES} 类 × {N_DOMAINS} 工况 × {SAMPLES_PER_CLASS} 样本，"
        f"Protocol-3 联合增量，seeds={SEEDS}")
    add()
    add("## 结果（均值 ± 标准差）")
    add()
    add("| 方法 | 域 | ACC | 宏F1 | 遗忘率 |")
    add("|------|-----|-----|------|--------|")
    order_methods = ["Finetune", "SCLIFD", "CIL-EDA", "UniCIL-FD"]
    for name in order_methods:
        for domain in ["FFT", "order"]:
            m = agg[(domain, name)]
            add(f"| {name} | {domain} | {fmt(m['acc'])} | {fmt(m['f1'])} | {fmt(m['fgt'])} |")
    add()
    add("## DA 边际增益（Full − SCLIFD，ACC）")
    add()
    add("| 域 | Full ACC | SCLIFD ACC | DA 边际增益 |")
    add("|-----|----------|-----------|-------------|")
    da_gain = {}
    for domain in ["FFT", "order"]:
        full = agg[(domain, "UniCIL-FD")]["acc"]
        sclifd = agg[(domain, "SCLIFD")]["acc"]
        gain = full[0] - sclifd[0]
        da_gain[domain] = gain
        add(f"| {domain} | {fmt(full)} | {fmt(sclifd)} | {gain:+.3f} |")
    add()
    add("## C3（H_preproc）判定")
    add()
    # (a) 阶次域各方法 ACC ≥ FFT 域
    a_ok = True
    for name in order_methods:
        acc_o = agg[("order", name)]["acc"][0]
        acc_f = agg[("FFT", name)]["acc"][0]
        flag = "✅" if acc_o >= acc_f else "❌"
        if acc_o < acc_f:
            a_ok = False
        add(f"- (a) {name}: 阶次域 {acc_o:.3f} vs FFT 域 {acc_f:.3f} {flag}")
    # (b) 阶次域 DA 增益 > FFT 域
    b_ok = da_gain["order"] > da_gain["FFT"]
    add(f"- (b) DA 边际增益: 阶次域 {da_gain['order']:+.3f} vs FFT 域 {da_gain['FFT']:+.3f} "
        f"{'✅' if b_ok else '❌'}")
    add()
    verdict = "成立" if (a_ok and b_ok) else ("部分成立" if b_ok else "不成立")
    add(f"**C3 判定：{verdict}**（a={'✅' if a_ok else '❌'} b={'✅' if b_ok else '❌'}）")
    add()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "r024_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[结果已写入] {out_path}")


if __name__ == "__main__":
    main()
