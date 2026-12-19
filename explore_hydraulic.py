"""探索 UCI 液压数据集的四维故障组合结构，指导加载器的工况(d)设计。"""
import numpy as np

prof = np.loadtxt("data/hydraulic/profile.txt", dtype=np.float32)  # (2205, 5)
cols = ["cooler", "valve", "pump", "acc", "stable"]
n = len(prof)

print(f"总样本: {n}")
print(f"各列取值:")
for c, name in enumerate(cols):
    u, cnt = np.unique(prof[:, c], return_counts=True)
    print(f"  {name:8s}: {dict(zip(u.tolist(), cnt.tolist()))}")

# 对每个目标故障维度，看其他维度的组合数
for target in range(4):
    others = [c for c in range(4) if c != target]
    # 用其他三维的状态值编码成组合 key
    keys = [tuple(row) for row in prof[:, others]]
    unique_keys = sorted(set(keys))
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    y_vals = np.unique(prof[:, target])
    print(f"\n=== 诊断 {cols[target]} ({len(y_vals)}类 {y_vals.tolist()}) ===")
    print(f"  其他维度组合数: {len(unique_keys)} 种")
    print(f"  组合样本数分布: min={min(counts.values())} max={max(counts.values())} "
          f"median={int(np.median(list(counts.values())))}")
    # 每种组合里目标类的覆盖
    uncovered = 0
    for k in unique_keys:
        mask = np.array([tuple(r) == k for r in prof[:, others]])
        cls_in = np.unique(prof[mask, target])
        if len(cls_in) < len(y_vals):
            uncovered += 1
    print(f"  未覆盖全类的组合: {uncovered}/{len(unique_keys)}")

# stable flag 与各组件的关系
print("\n=== stable flag 分布 ===")
for c in range(4):
    for s in [0, 1]:
        mask = prof[:, 4] == s
        u, cnt = np.unique(prof[mask, c], return_counts=True)
        print(f"  {cols[c]} (stable={s}): n={mask.sum()}, {dict(zip(u.tolist(), cnt.tolist()))}")
