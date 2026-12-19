"""三套增量学习协议的数据划分逻辑。

这是整个项目最关键、最易错的部分（EXPERIMENT_PLAN.md 标注为 biggest bottleneck）。

三套协议对应三类现实场景：

  Protocol-1 纯类增量 (Class-Incremental):
      固定工况，故障类别分阶段增加。
      每阶段新增若干"故障类别"，所有阶段共享同一工况。

  Protocol-2 纯域增量 (Domain-Incremental):
      固定故障类别，工况分阶段切换。
      每阶段引入一个新的"工况"，故障类别不变。

  Protocol-3 联合增量 (Joint Incremental) — 本项目核心:
      工况与故障类别同时演化。
      每阶段同时引入 1 个新工况 + 若干新故障类。

统一输出格式（供训练循环消费）:
  stream = [
      { "X": ndarray, "y": ndarray, "d": ndarray },   # stage 0
      { "X": ndarray, "y": ndarray, "d": ndarray },   # stage 1
      ...
  ]
其中每个 stage 是"当前阶段新出现"的数据块。测试集为"所有已见类 x 所有已见工况"
的联合评估集（增量学习的标准评估方式）。
"""

from __future__ import annotations

import numpy as np


def _subset(X, y, d, cond) -> tuple:
    """按布尔条件取子集。"""
    return X[cond], y[cond], d[cond]


def protocol1_class_incremental(X, y, d, n_stages=None, seed=0):
    """Protocol-1：固定工况，类别分阶段增加。

    使用工况 0 作为固定工况；类别按顺序划分为 n_stages 个阶段。
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    classes = rng.permutation(classes)
    if n_stages is None:
        n_stages = max(1, len(classes) // 2)
    # 首阶段至少 2 类，其余尽量均分
    stage_class_lists = _split_into_stages(classes, n_stages)

    fixed_d = 0  # 固定工况
    stream = []
    for cls_list in stage_class_lists:
        cond = (d == fixed_d) & np.isin(y, cls_list)
        Xs, ys, ds = _subset(X, y, d, cond)
        stream.append({"X": Xs, "y": ys, "d": ds})
    return stream, stage_class_lists


def protocol2_domain_incremental(X, y, d, n_stages=None, seed=0):
    """Protocol-2：固定类别，工况分阶段切换。

    使用全部类别；工况按顺序逐个/分批引入。
    """
    domains = np.unique(d)
    if n_stages is None:
        n_stages = len(domains)
    domain_stages = _split_into_stages(domains, n_stages)

    stream = []
    for dom_list in domain_stages:
        cond = np.isin(d, dom_list)  # 全部类别
        Xs, ys, ds = _subset(X, y, d, cond)
        stream.append({"X": Xs, "y": ys, "d": ds})
    return stream, domain_stages


def protocol3_joint_incremental(X, y, d, classes_per_stage=2, domains_per_stage=1, seed=0):
    """Protocol-3（核心）：工况与类别同时演化。

    每阶段引入 `domains_per_stage` 个新工况 + `classes_per_stage` 个新类别。
    阶段数由 min(#domains / domains_per_stage, #classes / classes_per_stage) 决定，
    以"较短的一方"为准，保证每阶段两类维度都有新增。

    返回 stream（每阶段新数据块）。
    """
    rng = np.random.default_rng(seed)
    classes = rng.permutation(np.unique(y))
    domains = rng.permutation(np.unique(d))

    n_class_stages = max(1, len(classes) // classes_per_stage)
    n_domain_stages = max(1, len(domains) // domains_per_stage)
    n_stages = min(n_class_stages, n_domain_stages)

    class_stages = _split_into_stages(classes, n_stages)
    domain_stages = _split_into_stages(domains, n_stages)

    stream = []
    for cls_list, dom_list in zip(class_stages, domain_stages):
        cond = np.isin(y, cls_list) & np.isin(d, dom_list)
        Xs, ys, ds = _subset(X, y, d, cond)
        stream.append({"X": Xs, "y": ys, "d": ds})
    return stream, class_stages, domain_stages


def _split_into_stages(items: np.ndarray, n_stages: int) -> list:
    """把 items 尽量均分为 n_stages 个连续块。"""
    items = list(items)
    n = len(items)
    n_stages = max(1, min(n_stages, n))
    base, rem = divmod(n, n_stages)
    stages, idx = [], 0
    for i in range(n_stages):
        size = base + (1 if i < rem else 0)
        stages.append(items[idx:idx + size])
        idx += size
    return [s for s in stages if len(s) > 0]


def build_test_set(X, y, d, seen_classes, seen_domains):
    """构造联合评估测试集：所有已见类 x 所有已见工况。"""
    cond = np.isin(y, list(seen_classes)) & np.isin(d, list(seen_domains))
    return _subset(X, y, d, cond)


if __name__ == "__main__":
    from data import generate_synthetic_dataset
    ds = generate_synthetic_dataset(n_classes=8, n_domains=4, samples_per_class_per_domain=20, seed=0)
    X, y, d = ds["X"], ds["y"], ds["d"]

    print("=== Protocol-1 纯类增量 ===")
    s1, cls = protocol1_class_incremental(X, y, d, n_stages=4, seed=0)
    for i, st in enumerate(s1):
        print(f"  stage {i}: classes={np.unique(st['y']).tolist()}, domains={np.unique(st['d']).tolist()}, n={len(st['y'])}")

    print("=== Protocol-2 纯域增量 ===")
    s2, dom = protocol2_domain_incremental(X, y, d, seed=0)
    for i, st in enumerate(s2):
        print(f"  stage {i}: domains={np.unique(st['d']).tolist()}, n_classes={len(np.unique(st['y']))}, n={len(st['y'])}")

    print("=== Protocol-3 联合增量 ===")
    s3, cls3, dom3 = protocol3_joint_incremental(X, y, d, classes_per_stage=2, domains_per_stage=1, seed=0)
    for i, st in enumerate(s3):
        print(f"  stage {i}: classes={np.unique(st['y']).tolist()}, domains={np.unique(st['d']).tolist()}, n={len(st['y'])}")
