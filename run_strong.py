"""R034-R036：强耦合设定（真实 CWRU + 强转速漂移 + 残余漂移 + 少样本 + 长尾）。

动机（承接 R030-R033 的诚实结论）：
    CWRU 标准 4 负载的"四难耦合"不真实（转速漂移仅 3.7%、判别 0.998、足样本、
    温和长尾），导致 UniCIL-FD ≈ SCLIFD（0.797 vs 0.802）。R033 证明纯转速漂移
    被阶次域完全对齐（DA 只 +0.5pt），但 DA 价值在"残余漂移"（噪声/谐波/传感器
    差异，阶次域无法对齐）上。

本脚本在真实 CWRU 信号上构造**四难耦合真实的强耦合设定**：
    1. 强转速漂移：重采样模拟转速比 1.0-1.45（漂移 45%）
    2. 残余漂移：域相关噪声放大 + 频谱倾斜（阶次域无法对齐，DA 的价值所在）
    3. 少样本：故障类每(域,类)仅 5 个训练样本
    4. 长尾：正常类（class 0）每域 60 个训练样本（头部），故障类稀有（尾部）

三个实验（对应论文证据缺口）：
    R034 (main)     — 强耦合主表：6 方法在"四难耦合真实"设定下对比，验证 C1
    R035 (ablation) — 强耦合消融：Base/+AF/+DA/+UB/Full-AF/-DA/-UB/Full，验证 C1+C2
    R036 (residual) — 残余漂移探针：扫描残余漂移强度，DA 边际随之增长，验证 C3 后半

运行: python run_strong.py --mode all   （依次跑三个实验，写三个结果文件到 results/）
"""

from __future__ import annotations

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from real_data import load_cwru, to_spectrum, to_order_domain
from protocols import protocol3_joint_incremental
from baselines import ALL_BASELINES, FinetuneLearner
from unifd import UniCILFDLearner, ALL_MAIN
from metrics import accuracy, macro_f1, per_class_accuracy, forgetting

RATIOS = (1.0, 1.15, 1.30, 1.45)   # 转速比（虚拟工况）
BASE_FREQ = 29.93                  # CWRU 0HP 基频（Hz）
FS = 12000.0
SEEDS = (0, 1, 2)
EPOCHS = 40
N_NORMAL = 60                      # 正常类每域训练样本（长尾头部）
N_FAULT = 5                        # 故障类每域训练样本（少样本）

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


# --------------------------------------------------------------------------
# 漂移 / 残余漂移构造
# --------------------------------------------------------------------------
def speed_shift(x: np.ndarray, r: float) -> np.ndarray:
    """转速 r 倍：时间轴压缩 r 倍 -> 基频/特征频率 r 倍，长度不变。"""
    L = len(x)
    t_orig = np.arange(L)
    t_new = np.arange(L) * r
    return np.interp(t_new, t_orig, x).astype(np.float32)


def spectral_tilt(x: np.ndarray, alpha: float, fs: float = FS) -> np.ndarray:
    """频谱倾斜：|X(f)| *= (f/fmax)^alpha。alpha>0 强调高频，<0 强调低频。

    模拟不同工况下传递函数/传感器响应的差异——这是阶次对齐（只对齐频率轴）
    无法消除的残余漂移源。
    """
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    fmax = freqs[-1] + 1e-8
    spec = spec * np.power(freqs / fmax, alpha)
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def residual_drift(x: np.ndarray, noise_std: float, alpha: float, rng) -> np.ndarray:
    """对单样本施加残余漂移：频谱倾斜 + 域相关高斯噪声（幅度相对信号 std）。"""
    x = spectral_tilt(x, alpha)
    s = float(np.std(x)) + 1e-8
    x = x + rng.standard_normal(len(x)).astype(np.float32) * (noise_std * s)
    return x.astype(np.float32)


def load_strong_coupling(residual: float = 0.15, seed: int = 0) -> dict:
    """构造强耦合数据集：CWRU 0HP 10 类 -> 4 虚拟工况（强转速漂移 + 残余漂移）。

    residual: 残余漂移强度（0=纯转速漂移；越大，噪声/倾斜越强）。
    """
    rng = np.random.default_rng(seed)
    ds = load_cwru()
    X, y, d = ds["X"], ds["y"], ds["d"]
    mask = d == 0                      # 只用 0HP 负载（基频 29.93 Hz）
    X0, y0 = X[mask], y[mask]
    n_dom = len(RATIOS)
    noise_max = residual               # 最大噪声 std（相对信号 std）
    alpha_max = residual * 4.0         # 最大频谱倾斜指数
    Xl, yl, dl = [], [], []
    for j, r in enumerate(RATIOS):
        Xj = np.stack([speed_shift(x, r) for x in X0])
        nj = noise_max * j / max(1, n_dom - 1)
        aj = alpha_max * j / max(1, n_dom - 1)
        Xj = np.stack([residual_drift(x, nj, aj, rng) for x in Xj])
        Xl.append(Xj); yl.append(y0); dl.append(np.full(len(y0), j))
    X = np.concatenate(Xl).astype(np.float32)
    y = np.concatenate(yl).astype(np.int64)
    d = np.concatenate(dl).astype(np.int64)
    base_freqs = np.array([BASE_FREQ * r for r in RATIOS], dtype=np.float32)
    return {"X": X, "y": y, "d": d, "meta": {"fs": FS, "base_freqs": base_freqs}}


# --------------------------------------------------------------------------
# 少样本 + 长尾划分
# --------------------------------------------------------------------------
def split_fewshot_longtail(ds, n_normal, n_fault, seed):
    """少样本 + 长尾划分：正常类每域 n_normal，故障类每域 n_fault；测试集平衡。"""
    X, y, d = ds["X"], ds["y"], ds["d"]
    rng = np.random.default_rng(seed)
    Xtr, ytr, dtr, Xte, yte, dte = [], [], [], [], [], []
    for dom in np.unique(d):
        for cls in np.unique(y):
            idx = np.where((d == dom) & (y == cls))[0]
            rng.shuffle(idx)
            n_tr = n_normal if cls == 0 else n_fault
            n_tr = min(n_tr, max(1, len(idx) // 2))
            Xtr.append(X[idx[:n_tr]]); ytr.append(y[idx[:n_tr]]); dtr.append(d[idx[:n_tr]])
            Xte.append(X[idx[n_tr:]]); yte.append(y[idx[n_tr:]]); dte.append(d[idx[n_tr:]])
    cat = lambda a: np.concatenate(a, axis=0)  # noqa: E731
    return (cat(Xtr), cat(ytr), cat(dtr)), (cat(Xte), cat(yte), cat(dte))


# --------------------------------------------------------------------------
# 训练 + 评估
# --------------------------------------------------------------------------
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


def run_methods(method_classes, residual, seeds=SEEDS, repr_mode="order"):
    """在强耦合设定下跑一组方法，返回 {name: np.array(shape=(n_seed,3))}。"""
    agg = {c.name: [] for c in method_classes}
    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        ds = load_strong_coupling(residual=residual, seed=seed)
        (Xtr, ytr, dtr), (Xte, yte, dte) = split_fewshot_longtail(ds, N_NORMAL, N_FAULT, seed)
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
        for mcls in method_classes:
            learner = mcls(feat_dim, n_cls, n_dom)
            acc, f1, fgt = run_learner(learner, stream, Xte_f, yte, dte)
            agg[mcls.name].append((acc, f1, fgt))
            print(f"    [seed {seed}] {mcls.name:12s} ACC={acc:.3f} F1={f1:.3f} FGT={fgt:.3f}",
                  flush=True)
    return {n: np.array(v) for n, v in agg.items()}


def _fmt_table(results, title):
    lines = [title, ""]
    lines.append(f"{'方法':<12}{'ACC':>14}{'宏F1':>14}{'遗忘率':>14}")
    for name, v in results.items():
        lines.append(f"{name:<12}{v[:,0].mean():>12.3f}±{v[:,0].std():.3f}"
                     f"{v[:,1].mean():>12.3f}±{v[:,1].std():.3f}"
                     f"{v[:,2].mean():>12.3f}±{v[:,2].std():.3f}")
    return lines


# --------------------------------------------------------------------------
# R034：强耦合主表
# --------------------------------------------------------------------------
def r034_main():
    methods = {c.name: c for c in ALL_BASELINES + ALL_MAIN}
    order = ["Finetune", "iCaRL", "DANN", "SCLIFD", "CIL-EDA", "UniCIL-FD"]
    mcls_list = [methods[n] for n in order]
    print("[R034] 强耦合主表（order 域，residual=0.15）...")
    res = run_methods(mcls_list, residual=0.15)
    lines = ["# R034：强耦合主表（真实 CWRU + 强转速漂移 + 残余漂移 + 少样本 + 长尾）", ""]
    lines.append(f"**设定**：CWRU 0HP 10 类 × 4 虚拟工况（转速比 {list(RATIOS)}，漂移 45%），"
                 f"残余漂移强度 0.15（域相关噪声+频谱倾斜），少样本（故障类 {N_FAULT} 样本/域类），"
                 f"长尾（正常类 {N_NORMAL} 样本/域），Protocol-3（2类+1域/阶段），"
                 f"seeds={SEEDS}，epochs={EPOCHS}，阶次域。")
    lines += _fmt_table(res, "")
    lines.append("")
    lines.append("## C1 判定")
    u = res["UniCIL-FD"][:, 0].mean(); s = res["SCLIFD"][:, 0].mean()
    i = res["iCaRL"][:, 0].mean()
    lines.append(f"- UniCIL-FD ACC {u:.3f} vs SCLIFD {s:.3f}（DA 边际 {u-s:+.3f}）")
    lines.append(f"- UniCIL-FD ACC {u:.3f} vs iCaRL {i:.3f}（{u-i:+.3f}）")
    lines.append(f"- 遗忘率：UniCIL-FD {res['UniCIL-FD'][:,2].mean():.3f} "
                 f"vs SCLIFD {res['SCLIFD'][:,2].mean():.3f}")
    _write("r034_strong_main.md", lines)
    return res


# --------------------------------------------------------------------------
# R035：强耦合消融
# --------------------------------------------------------------------------
def _ablation_classes():
    def make(name, af, da, ub):
        def _init(self, feat_dim, n_cls, n_dom, _af=af, _da=da, _ub=ub):
            UniCILFDLearner.__init__(self, feat_dim, n_cls, n_dom,
                                     use_af=_af, use_da=_da, use_ub=_ub)
        return type(name, (UniCILFDLearner,), {"name": name, "__init__": _init})
    return {
        "Base": make("Base", False, False, False),
        "+AF": make("+AF", True, False, False),
        "+DA": make("+DA", False, True, False),
        "+UB": make("+UB", False, False, True),
        "Full-AF": make("Full-AF", False, True, True),
        "Full-DA": make("Full-DA", True, False, True),
        "Full-UB": make("Full-UB", True, True, False),
        "Full": make("Full", True, True, True),
    }


def r035_ablation():
    ab = _ablation_classes()
    order = ["Base", "+AF", "+DA", "+UB", "Full-AF", "Full-DA", "Full-UB", "Full"]
    mcls_list = [ab[n] for n in order]
    print("[R035] 强耦合消融矩阵...")
    res = run_methods(mcls_list, residual=0.15)
    lines = ["# R035：强耦合消融矩阵（真实 CWRU 强耦合设定）", ""]
    lines.append("**设定**：同 R034（强转速漂移 45% + 残余漂移 0.15 + 少样本 + 长尾，"
                 "Protocol-3，阶次域）。Base = 无 AF/DA/UB；+X = 单模块；Full−X = 去一消融。")
    lines += _fmt_table(res, "")
    lines.append("")
    lines.append("## 消融判定（C1 每模块必要 + C2 协同）")
    acc = {n: res[n][:, 0].mean() for n in order}
    full = acc["Full"]
    lines.append(f"- Full ACC {full:.3f}；去一消融：Full-AF {acc['Full-AF']:.3f}、"
                 f"Full-DA {acc['Full-DA']:.3f}、Full-UB {acc['Full-UB']:.3f}")
    lines.append(f"- 单组件：+AF {acc['+AF']:.3f}、+DA {acc['+DA']:.3f}、+UB {acc['+UB']:.3f}、"
                 f"Base {acc['Base']:.3f}")
    # 协同增益：Full - Base vs 单组件增益之和
    single_sum = (acc["+AF"] - acc["Base"]) + (acc["+DA"] - acc["Base"]) + (acc["+UB"] - acc["Base"])
    full_gain = full - acc["Base"]
    lines.append(f"- 单组件增益之和 {single_sum:+.3f} vs Full 增益 {full_gain:+.3f}，"
                 f"协同余量 {full_gain - single_sum:+.3f}")
    _write("r035_strong_ablation.md", lines)
    return res


# --------------------------------------------------------------------------
# R036：残余漂移探针（DA 边际随残余漂移增长）
# --------------------------------------------------------------------------
def r036_residual():
    from unifd import UniCILFDLearner  # noqa: F401
    methods = {
        "iCaRL": ALL_BASELINES[1],
        "SCLIFD": ALL_BASELINES[3],
        "UniCIL-FD": ALL_MAIN[0],
    }
    residual_levels = [0.0, 0.1, 0.2, 0.3]
    print("[R036] 残余漂移探针（扫描 residual ∈", residual_levels, "）...")
    lines = ["# R036：残余漂移探针（DA 边际随残余漂移强度增长）", ""]
    lines.append("**设定**：CWRU 0HP 10 类 × 4 虚拟工况（转速比 1.0-1.45），"
                 "扫描残余漂移强度 residual ∈ "
                 f"{residual_levels}，Protocol-3，阶次域，seeds={SEEDS}，epochs={EPOCHS}。")
    lines.append("")
    lines.append(f"{'residual':<10}{'iCaRL':>12}{'SCLIFD':>12}{'UniCIL-FD':>12}{'DA边际':>10}")
    summary = []
    for rv in residual_levels:
        res = run_methods(list(methods.values()), residual=rv)
        ic = res["iCaRL"][:, 0].mean()
        sc = res["SCLIFD"][:, 0].mean()
        un = res["UniCIL-FD"][:, 0].mean()
        da_margin = un - sc
        lines.append(f"{rv:<10}{ic:>12.3f}{sc:>12.3f}{un:>12.3f}{da_margin:>+10.3f}")
        summary.append((rv, ic, sc, un, da_margin))
    lines.append("")
    lines.append("## C3 后半判定：DA 边际应随残余漂移增强而增长")
    for rv, ic, sc, un, dm in summary:
        lines.append(f"- residual={rv}: DA 边际 {dm:+.3f}（UniCIL-FD {un:.3f} vs SCLIFD {sc:.3f}）")
    _write("r036_residual_scan.md", lines)
    return summary


def _write(fname, lines):
    path = os.path.join(RESULTS_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[结果已写入] {path}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if mode in ("main", "all"):
        r034_main()
    if mode in ("ablation", "all"):
        r035_ablation()
    if mode in ("residual", "all"):
        r036_residual()
    print(f"[harness] 总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
