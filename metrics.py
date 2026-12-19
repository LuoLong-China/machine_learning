"""增量学习评估指标。

三指标（与 EXPERIMENT_PLAN.md 一致）：
  1. 平均准确率 (Average Accuracy, ACC_avg) — 训练结束后的当前测试集准确率
  2. 宏 F1 (macro-F1) — 长尾/不平衡下更诚实的指标
  3. 遗忘率 (Forgetting) — 对每个旧类，取"历史上最好准确率 - 最终准确率"，再平均
  4. 前向迁移 (Forward Transfer) — 可选，衡量旧知识对新类的正迁移

遗忘率 (Forgetting) 标准定义（Chaudhry et al.）:
  对每个已见任务 t（或类 c），记其在"刚学完时"的准确率为 a_t^best，
  最终（所有阶段结束后）的准确率为 a_t^final，
  遗忘率 = (1/T) * sum_t max(0, a_t^best - a_t^final)。
  数值越大表示遗忘越严重。
"""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """整体准确率。"""
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """宏 F1：对每个类计算 F1 再取平均（不按样本数加权，长尾下更公平）。"""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """每个类的准确率（用于遗忘率计算）。"""
    classes = np.unique(y_true)
    accs = {}
    for c in classes:
        mask = y_true == c
        accs[int(c)] = float(np.mean(y_pred[mask] == c)) if mask.any() else 0.0
    return accs


def forgetting(
    per_class_best: list,   # list[dict]，每个元素是"某阶段刚学完时"的 per-class acc
    final_per_class: dict,  # 最终 per-class acc
) -> float:
    """遗忘率。

    对每个阶段，取该阶段"新增类"在刚学完时的最好 acc，与最终 acc 比较。
    per_class_best[t] 记录的是 stage t 刚结束时，其新增类的准确率。
    """
    forget_sum = 0.0
    count = 0
    for t, best_dict in enumerate(per_class_best):
        for c, best_acc in best_dict.items():
            final_acc = final_per_class.get(c, 0.0)
            forget_sum += max(0.0, best_acc - final_acc)
            count += 1
    return forget_sum / count if count > 0 else 0.0


def forward_transfer(
    per_class_best: list,
    n_classes_seen_before: list,  # 每阶段开始前已见的类数量
) -> float:
    """前向迁移（简化版）：旧知识对新类的正迁移度量。

    这里用"新增类在刚学完时的 acc 相对随机基线(1/n_new)的提升"作为代理。
    这是一个简化的实现，正式论文中需更严谨定义。
    """
    gains = []
    for t, best_dict in enumerate(per_class_best):
        n_new = len(best_dict)
        if n_new == 0:
            continue
        baseline = 1.0 / n_new
        for best_acc in best_dict.values():
            gains.append(best_acc - baseline)
    return float(np.mean(gains)) if gains else 0.0


if __name__ == "__main__":
    # 手工核对：构造已知的预测结果
    y_true = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 2, 2, 2])  # 类1 有一个错分成类2
    print("accuracy =", accuracy(y_true, y_pred), "(期望 7/8 = 0.875)")
    print("macro_f1 =", macro_f1(y_true, y_pred))
    print("per_class =", per_class_accuracy(y_true, y_pred))
