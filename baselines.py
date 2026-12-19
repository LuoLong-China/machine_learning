"""M1 基线实现（简化版，用于在合成数据上验证"遗忘/漂移耦合"现象）。

注意：这是**验证现象的简化实现**，不是论文级精确复现。目的是在 Protocol-3
联合增量设定下观察：单一维度方法（只抗遗忘 / 只做域适应）如何崩坏，从而
为 UniCIL-FD 的统一框架提供动机证据。

实现的基线（对应 EXPERIMENT_PLAN.md 的 3 个基线家族 + 下界）：

  Finetune    — 下界：纯顺序微调，无任何机制
  iCaRL       — 家族1（增量学习）：exemplar 回放 + 知识蒸馏 + NCM 分类
  DANN        — 家族2（域适应）：梯度反转层 + 域判别器（只做域对齐，无回放）
  SCLIFD      — 家族1（工业增量SOTA）：余弦分类器 + 优先回放 + 蒸馏（简化）
  CIL-EDA     — 家族3（增量+域）：域对齐 + 增量（简化：域对抗 + 无回放）

统一接口：
  learner.observe_stage(X_freq, y, d, stage_id)  # 用当前阶段数据增量训练
  learner.predict(X_freq) -> pred_labels         # 推理
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Conv1DBlock


# --------------------------------------------------------------------------
# 网络组件
# --------------------------------------------------------------------------
class FeatExtractor(nn.Module):
    """特征提取器：1D-CNN 堆叠 + 全局平均池化。输出 (batch, feat_dim)。"""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            Conv1DBlock(1, hidden, kernel=7, pool=2),
            Conv1DBlock(hidden, hidden * 2, kernel=5, pool=2),
            Conv1DBlock(hidden * 2, hidden * 4, kernel=3, pool=2),
            Conv1DBlock(hidden * 4, hidden * 8, kernel=3, pool=2),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feat_dim = hidden * 8

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.gap(self.features(x)).flatten(1)


class DynamicHead(nn.Module):
    """可扩展分类头：权重按行对应类别，训练时只取前 n_seen 类。"""

    def __init__(self, feat_dim: int, max_classes: int, cosine: bool = False, scale: float = 16.0):
        super().__init__()
        self.cosine = cosine
        self.scale = scale
        self.W = nn.Parameter(torch.empty(max_classes, feat_dim))
        self.b = nn.Parameter(torch.zeros(max_classes))
        nn.init.kaiming_uniform_(self.W, a=np.sqrt(5))

    def forward(self, feat, n_seen):
        W = self.W[:n_seen]
        if self.cosine:
            return self.scale * F.normalize(feat, dim=1) @ F.normalize(W, dim=1).t()
        return feat @ W.t() + self.b[:n_seen]


class GradientReversal(torch.autograd.Function):
    """梯度反转层（GRL）。前向恒等，反向反转梯度。"""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grl(x, lam):
    return GradientReversal.apply(x, lam)


def proto_contrastive(feats, labels, tau=0.1):
    """类原型对比损失（SCLIFD 的对比项简化）：样本拉近自己类中心，推远其他类中心。"""
    feats = F.normalize(feats, dim=1)
    uniq = torch.unique(labels)
    centers = [feats[labels == c].mean(0) for c in uniq]
    centers = torch.stack(centers)          # (K, D)
    centers = F.normalize(centers, dim=1)
    logits = feats @ centers.t() / tau      # (N, K)
    label_to_idx = {int(c): i for i, c in enumerate(uniq.tolist())}
    target = torch.tensor([label_to_idx[int(l)] for l in labels.tolist()])
    return F.cross_entropy(logits, target)


def herding_select(feats: np.ndarray, k: int) -> list:
    """贪心 herding：选 k 个样本使已选均值逼近全量均值（exemplar 选择）。"""
    feats = torch.tensor(feats, dtype=torch.float32)
    mu = feats.mean(0)
    idxs = []
    running = torch.zeros_like(mu)
    for _ in range(min(k, len(feats))):
        best_i, best_score = -1, -1e18
        for i in range(len(feats)):
            if i in idxs:
                continue
            new_mean = (running * len(idxs) + feats[i]) / (len(idxs) + 1)
            score = -((new_mean - mu) ** 2).sum().item()
            if score > best_score:
                best_score, best_i = score, i
        idxs.append(best_i)
        running = (running * (len(idxs) - 1) + feats[best_i]) / len(idxs)
    return idxs


# --------------------------------------------------------------------------
# 基类
# --------------------------------------------------------------------------
class BaseLearner:
    name = "base"

    def __init__(self, feat_dim, n_classes_total, n_domains_total, hidden=32, cosine=False, lr=1e-3):
        self.extractor = FeatExtractor(hidden)
        # 使用 extractor 的真实输出维度（而非外部传入的频域 bin 数）
        self.feat_dim = self.extractor.feat_dim
        self.head = DynamicHead(self.feat_dim, n_classes_total, cosine=cosine)
        self.n_classes_total = n_classes_total
        self.n_domains_total = n_domains_total
        self.n_seen_classes = 0
        self.n_seen_domains = 0
        self.lr = lr
        params = list(self.extractor.parameters()) + list(self.head.parameters())
        self.opt = torch.optim.Adam(params, lr=lr)
        self.memory = {}   # class_id -> np.ndarray (M, freq_bins)

    # ---- 工具 ----
    def _xt(self, X):
        return torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)

    def _feats_np(self, X):
        """提取特征为 numpy（供 herding / NCM 使用）。"""
        self.extractor.eval()
        with torch.no_grad():
            f = self.extractor(self._xt(X))
        return f.numpy()

    def predict(self, X):
        self.extractor.eval()
        self.head.eval()
        with torch.no_grad():
            logits = self.head(self.extractor(self._xt(X)), self.n_seen_classes)
        return logits.argmax(1).numpy()


# --------------------------------------------------------------------------
# 下界：Finetune（纯顺序微调）
# --------------------------------------------------------------------------
class FinetuneLearner(BaseLearner):
    name = "Finetune"

    def observe_stage(self, X, y, d, stage_id, epochs=40):
        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)
        Xt, yt = self._xt(X), torch.tensor(y, dtype=torch.long)
        self.extractor.train(); self.head.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            logits = self.head(self.extractor(Xt), self.n_seen_classes)
            loss = F.cross_entropy(logits, yt)
            loss.backward()
            self.opt.step()


# --------------------------------------------------------------------------
# 家族1：iCaRL（回放 + 蒸馏 + NCM）
# --------------------------------------------------------------------------
class iCaRLLearner(BaseLearner):
    name = "iCaRL"

    def __init__(self, *args, memory_per_class=20, **kwargs):
        super().__init__(*args, cosine=False, **kwargs)
        self.memory_per_class = memory_per_class

    def observe_stage(self, X, y, d, stage_id, epochs=40):
        new_classes = sorted(set(np.asarray(y).tolist()))
        n_old = self.n_seen_classes

        # 旧模型在旧 exemplar 上的 logits（蒸馏 soft target）
        old_logits = {}
        if self.memory:
            self.extractor.eval(); self.head.eval()
            with torch.no_grad():
                for c, mem in self.memory.items():
                    f = self.extractor(self._xt(mem))
                    old_logits[c] = self.head(f, n_old).clone()

        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)

        # 训练数据 = 新类 + 旧 exemplar
        Xs, ys = [np.asarray(X)], [np.asarray(y)]
        for c, mem in self.memory.items():
            Xs.append(mem)
            ys.append(np.full(len(mem), c))
        Xtr = np.concatenate(Xs); ytr = np.concatenate(ys)
        Xt, yt = self._xt(Xtr), torch.tensor(ytr, dtype=torch.long)

        self.extractor.train(); self.head.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            feat = self.extractor(Xt)
            logits = self.head(feat, self.n_seen_classes)
            loss = F.cross_entropy(logits, yt)
            # 蒸馏旧类（只对旧类子集）
            if self.memory and n_old > 0:
                for c, mem in self.memory.items():
                    mem_t = self._xt(mem)
                    new_l = self.head(self.extractor(mem_t), self.n_seen_classes)[:, :n_old]
                    old_l = old_logits[c]
                    loss = loss + 0.5 * F.kl_div(
                        F.log_softmax(new_l / 2.0, dim=1),
                        F.softmax(old_l / 2.0, dim=1),
                        reduction="batchmean",
                    )
            loss.backward()
            self.opt.step()

        # 为新类选 exemplar
        feats = self._feats_np(np.asarray(X))
        for c in new_classes:
            mask = np.asarray(y) == c
            idxs = herding_select(feats[mask], self.memory_per_class)
            self.memory[int(c)] = np.asarray(X)[mask][idxs]

    def predict(self, X):
        # NCM：最近类均值分类（用 exemplar 均值做原型）
        f = self._feats_np(np.asarray(X))
        means = {}
        for c, mem in self.memory.items():
            means[c] = self._feats_np(mem).mean(0)
        preds = []
        for i in range(len(f)):
            best_c, best_d = -1, 1e18
            for c, m in means.items():
                dist = ((f[i] - m) ** 2).sum()
                if dist < best_d:
                    best_d, best_c = dist, c
            preds.append(best_c)
        return np.array(preds)


# --------------------------------------------------------------------------
# 家族2：DANN（梯度反转层 + 域判别器，无回放）
# --------------------------------------------------------------------------
class DANNLearner(BaseLearner):
    name = "DANN"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, cosine=False, **kwargs)
        self.disc = nn.Sequential(
            nn.Linear(self.feat_dim, 64), nn.ReLU(), nn.Linear(64, self.n_domains_total)
        )
        self.opt = torch.optim.Adam(
            list(self.extractor.parameters()) + list(self.head.parameters()) + list(self.disc.parameters()),
            lr=self.lr,
        )

    def observe_stage(self, X, y, d, stage_id, epochs=40, lam=0.5):
        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)
        Xt = self._xt(X)
        yt = torch.tensor(y, dtype=torch.long)
        dt = torch.tensor(d, dtype=torch.long)

        self.extractor.train(); self.head.train(); self.disc.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            feat = self.extractor(Xt)
            logits = self.head(feat, self.n_seen_classes)
            loss_cls = F.cross_entropy(logits, yt)
            # 域判别：GRL 反转特征梯度
            d_logits = self.disc(grl(feat, lam))[:, :self.n_seen_domains]
            loss_dom = F.cross_entropy(d_logits, dt)
            loss = loss_cls + lam * loss_dom
            loss.backward()
            self.opt.step()


# --------------------------------------------------------------------------
# 家族1（工业SOTA）：SCLIFD（余弦分类 + 回放 + 蒸馏 + 对比，简化）
# --------------------------------------------------------------------------
class SCLIFDLearner(BaseLearner):
    name = "SCLIFD"

    def __init__(self, *args, memory_per_class=20, **kwargs):
        super().__init__(*args, cosine=True, **kwargs)
        self.memory_per_class = memory_per_class

    def observe_stage(self, X, y, d, stage_id, epochs=40):
        new_classes = sorted(set(np.asarray(y).tolist()))
        n_old = self.n_seen_classes
        old_logits = {}
        if self.memory:
            self.extractor.eval(); self.head.eval()
            with torch.no_grad():
                for c, mem in self.memory.items():
                    f = self.extractor(self._xt(mem))
                    old_logits[c] = self.head(f, n_old).clone()

        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)

        Xs, ys = [np.asarray(X)], [np.asarray(y)]
        for c, mem in self.memory.items():
            Xs.append(mem)
            ys.append(np.full(len(mem), c))
        Xtr = np.concatenate(Xs); ytr = np.concatenate(ys)
        Xt, yt = self._xt(Xtr), torch.tensor(ytr, dtype=torch.long)

        self.extractor.train(); self.head.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            feat = self.extractor(Xt)
            logits = self.head(feat, self.n_seen_classes)
            loss = F.cross_entropy(logits, yt)
            loss = loss + 0.2 * proto_contrastive(feat, yt)   # 监督对比
            if self.memory and n_old > 0:
                for c, mem in self.memory.items():
                    mem_t = self._xt(mem)
                    new_l = self.head(self.extractor(mem_t), self.n_seen_classes)[:, :n_old]
                    old_l = old_logits[c]
                    loss = loss + 0.5 * F.kl_div(
                        F.log_softmax(new_l / 2.0, dim=1),
                        F.softmax(old_l / 2.0, dim=1),
                        reduction="batchmean",
                    )
            loss.backward()
            self.opt.step()

        feats = self._feats_np(np.asarray(X))
        for c in new_classes:
            mask = np.asarray(y) == c
            idxs = herding_select(feats[mask], self.memory_per_class)
            self.memory[int(c)] = np.asarray(X)[mask][idxs]


# --------------------------------------------------------------------------
# 家族3：CIL-EDA（域对齐 + 蒸馏，无回放，简化）
# --------------------------------------------------------------------------
class CILEDALearner(BaseLearner):
    name = "CIL-EDA"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, cosine=False, **kwargs)
        self.disc = nn.Sequential(
            nn.Linear(self.feat_dim, 64), nn.ReLU(), nn.Linear(64, self.n_domains_total)
        )
        self.opt = torch.optim.Adam(
            list(self.extractor.parameters()) + list(self.head.parameters()) + list(self.disc.parameters()),
            lr=self.lr,
        )

    def observe_stage(self, X, y, d, stage_id, epochs=40, lam=0.5):
        n_old = self.n_seen_classes
        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)

        Xt = self._xt(X)
        yt = torch.tensor(y, dtype=torch.long)
        dt = torch.tensor(d, dtype=torch.long)

        # 旧类蒸馏目标：直接用当前(旧)模型在旧数据上——简化：跳过显式旧样本，
        # 用域对抗 + 分类损失。真正复现需旧数据回放，这里只做域对齐+增量。
        self.extractor.train(); self.head.train(); self.disc.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            feat = self.extractor(Xt)
            logits = self.head(feat, self.n_seen_classes)
            loss = F.cross_entropy(logits, yt)
            d_logits = self.disc(grl(feat, lam))[:, :self.n_seen_domains]
            loss = loss + lam * F.cross_entropy(d_logits, dt)
            loss.backward()
            self.opt.step()


# --------------------------------------------------------------------------
ALL_BASELINES = [FinetuneLearner, iCaRLLearner, DANNLearner, SCLIFDLearner, CILEDALearner]
