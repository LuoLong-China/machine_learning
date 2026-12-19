"""UniCIL-FD 主方法：跨工况类增量故障诊断的统一抗遗忘与域对齐框架。

对应 EXPERIMENT_PLAN.md 的 M2 阶段。

核心思想（Method Thesis）：
    灾难性遗忘与分布偏移是一体两面——在联合增量（Protocol-3，工况+故障类同时
    演化）设定下，只抗遗忘（SCLIFD/iCaRL）会因跨工况漂移而失效，只做域对齐
    （DANN/CIL-EDA 无回放）会因遗忘而崩坏。UniCIL-FD 在统一框架内联合建模三件事：

      AF  — Anti-Forgetting（抗遗忘记忆）：exemplar 回放 + 知识蒸馏 + 原型对比
      DA  — Domain Alignment（跨工况域对齐）：域判别器 + 梯度反转，把不同工况
            的特征对齐到域不变空间（从而抑制"伪漂移"对旧类簇的扰动，间接缓解遗忘）
      UB  — Unbiased head（无偏决策头）：归一化（余弦）分类器 + 可学习类偏置 +
            类平衡重加权，处理长尾 + 少样本新类

统一损失：
    L = L_cls(类平衡) + λ_af * (L_kd + L_contrast) + λ_da * L_domain

关键实现点（v2 修复）：
    1. DA 的域判别器同时在"当前新样本 + 历史工况 exemplar"上训练——这是"跨工况"
       对齐的核心，否则 Protocol-3 每阶段单一工况下域对抗会退化。
    2. UB 用"余弦分类 + 可学习偏置 + 类平衡 CE"实现，不做 log 先验减法，
       避免蒸馏 soft target 前后不一致。

物理前提（H_preproc，M2 迷你实验 R022/R023 实证）：
    DA 只在**阶次域（order tracking）**下才有效。跨工况漂移的本质是绝对特征频率
    随工况（基频）缩放，而阶次（order = 频率/基频）是工况不变的物理量。在绝对频率
    FFT 域，域信息与类判别信息在绝对频率轴上纠缠，DA 退化（Full 仅 +3.2pt vs SCLIFD）；
    阶次域物理对齐消除主漂移后，DA 恢复有益（Full +11.3pt，F1 0.533 vs 0.401）。
    → 因此本方法假设输入已经是阶次域表示（见 data.to_order_domain），绝对 FFT 域
      仅作为 B0 对照使用。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import (
    BaseLearner,
    DynamicHead,
    herding_select,
    proto_contrastive,
    grl,
)


class UnbiasedHead(nn.Module):
    """UB 模块：归一化（余弦）分类头 + 可学习的类偏置。

    余弦分类抑制长尾多数类的幅度优势；可学习偏置 b 为少样本新类提供 logit
    补偿（随训练自适应学习）。推理与训练使用完全一致的变换，保证蒸馏一致。
    """

    def __init__(self, feat_dim: int, max_classes: int, scale: float = 16.0):
        super().__init__()
        self.scale = scale
        self.W = nn.Parameter(torch.empty(max_classes, feat_dim))
        self.b = nn.Parameter(torch.zeros(max_classes))
        nn.init.kaiming_uniform_(self.W, a=np.sqrt(5))

    def forward(self, feat, n_seen):
        W = self.W[:n_seen]
        logits = self.scale * F.normalize(feat, dim=1) @ F.normalize(W, dim=1).t()
        logits = logits + self.b[:n_seen]
        return logits


class UniCILFDLearner(BaseLearner):
    """UniCIL-FD 主方法：AF + DA + UB 三模块联合。"""

    name = "UniCIL-FD"

    def __init__(
        self,
        feat_dim,
        n_classes_total,
        n_domains_total,
        hidden=32,
        lr=1e-3,
        memory_per_class=20,
        lam_af=1.0,        # 抗遗忘项权重（蒸馏 + 对比）
        lam_da=0.5,        # 域对齐项权重
        lam_grl=0.5,       # 梯度反转强度
        use_af=True,       # 消融开关：抗遗忘模块（回放 + 蒸馏 + 对比）
        use_da=True,       # 消融开关：跨工况域对齐模块
        use_ub=True,       # 消融开关：无偏决策头（余弦 + 类平衡 CE）
    ):
        super().__init__(feat_dim, n_classes_total, n_domains_total, hidden=hidden, lr=lr)
        self.memory_per_class = memory_per_class
        self.lam_af = lam_af
        self.lam_da = lam_da
        self.lam_grl = lam_grl
        self.use_af = use_af
        self.use_da = use_da
        self.use_ub = use_ub

        # UB 模块：归一化分类头；关闭 UB 时退化为普通（非余弦）分类头
        if use_ub:
            self.head = UnbiasedHead(self.feat_dim, n_classes_total)
        else:
            self.head = DynamicHead(self.feat_dim, n_classes_total, cosine=False)

        # DA 模块：域判别器
        self.disc = nn.Sequential(
            nn.Linear(self.feat_dim, 64), nn.ReLU(), nn.Linear(64, n_domains_total)
        )

        # 类频率计数（UB 类平衡 CE 用）
        self.class_counts = np.ones(n_classes_total, dtype=np.float32)

        # 回放 memory 存 (X, y, d)，保留域标签供 DA 跨工况对齐
        self.memory = {}   # class_id -> {"X": ndarray, "d": ndarray}

        self.opt = torch.optim.Adam(
            list(self.extractor.parameters())
            + list(self.head.parameters())
            + list(self.disc.parameters()),
            lr=lr,
        )

    # ---- 类平衡 CE（UB 长尾重加权）----
    def _class_balanced_ce(self, logits, y):
        n_seen = logits.shape[1]
        counts = self.class_counts[:n_seen].copy()
        weights = 1.0 / counts
        weights = weights / weights.mean()
        w = torch.tensor(weights, dtype=torch.float32)
        return F.cross_entropy(logits, torch.tensor(np.asarray(y), dtype=torch.long), weight=w)

    def observe_stage(self, X, y, d, stage_id, epochs=40):
        X = np.asarray(X); y = np.asarray(y); d = np.asarray(d)
        new_classes = sorted(set(y.tolist()))
        n_old = self.n_seen_classes

        # 更新累计类计数（UB 先验）
        for c in new_classes:
            self.class_counts[c] += int((y == c).sum())

        # 旧模型在旧 exemplar 上的 logits（蒸馏 soft target）
        old_logits = {}
        if self.memory and n_old > 0:
            self.extractor.eval()
            with torch.no_grad():
                for c, mem in self.memory.items():
                    f = self.extractor(self._xt(mem["X"]))
                    old_logits[c] = self.head(f, n_old).clone()

        self.n_seen_classes = max(self.n_seen_classes, int(np.max(y)) + 1)
        self.n_seen_domains = max(self.n_seen_domains, int(np.max(d)) + 1)

        # 训练数据 = 新样本（含域标签）+ 旧 exemplar（含历史域标签）
        Xs, ys, ds = [X], [y], [d]
        for c, mem in self.memory.items():
            Xs.append(mem["X"])
            ys.append(np.full(len(mem["X"]), c))
            ds.append(mem["d"])
        Xtr = np.concatenate(Xs)
        ytr = np.concatenate(ys)
        dtr = np.concatenate(ds)

        Xt = self._xt(Xtr)
        yt = torch.tensor(ytr, dtype=torch.long)
        dt = torch.tensor(dtr, dtype=torch.long)

        self.extractor.train(); self.head.train(); self.disc.train()
        for _ in range(epochs):
            self.opt.zero_grad()
            feat = self.extractor(Xt)
            logits = self.head(feat, self.n_seen_classes)

            # L_cls：类平衡 CE（UB 重加权）；关闭 UB 时退化为标准 CE
            if self.use_ub:
                loss = self._class_balanced_ce(logits, ytr)
            else:
                loss = F.cross_entropy(logits, yt)

            # L_af：蒸馏旧类 + 原型对比（关闭 AF 时无回放、无蒸馏、无对比）
            if self.use_af and self.memory and n_old > 0:
                for c, mem in self.memory.items():
                    mem_t = self._xt(mem["X"])
                    new_l = self.head(self.extractor(mem_t), self.n_seen_classes)[:, :n_old]
                    old_l = old_logits[c]
                    loss = loss + self.lam_af * 0.5 * F.kl_div(
                        F.log_softmax(new_l / 2.0, dim=1),
                        F.softmax(old_l / 2.0, dim=1),
                        reduction="batchmean",
                    )
                loss = loss + self.lam_af * 0.2 * proto_contrastive(feat, yt)

            # L_da：域对抗对齐——用"新样本 + 历史工况 exemplar"共同对齐
            # （跨工况对齐的核心：当前新工况 vs 历史工况的域不变特征）
            if self.use_da and self.lam_da > 0 and len(np.unique(dtr)) > 1:
                d_logits = self.disc(grl(feat, self.lam_grl))[:, :self.n_seen_domains]
                loss = loss + self.lam_da * F.cross_entropy(d_logits, dt)

            loss.backward()
            self.opt.step()

        # 为新类选 exemplar（AF herding），同时保存域标签（关闭 AF 时跳过）
        if self.use_af:
            feats = self._feats_np(X)
            for c in new_classes:
                mask = y == c
                idxs = herding_select(feats[mask], self.memory_per_class)
                self.memory[int(c)] = {"X": X[mask][idxs], "d": d[mask][idxs]}

    def predict(self, X):
        self.extractor.eval(); self.head.eval()
        with torch.no_grad():
            f = self.extractor(self._xt(X))
            logits = self.head(f, self.n_seen_classes)
        return logits.argmax(1).numpy()


ALL_MAIN = [UniCILFDLearner]
