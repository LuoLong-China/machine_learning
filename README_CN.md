# UniCIL-FD：跨工况类增量故障诊断代码

本目录包含论文 **"跨工况类增量故障诊断的统一抗遗忘与域对齐框架"（UniCIL-FD）** 的全部实验代码。

UniCIL-FD 在统一框架内联合建模三件事，用于解决 **Protocol-3 联合增量**（工况与故障类别**同时**演化）设定下"遗忘与漂移耦合"的难题：

| 模块 | 全称 | 作用 |
|------|------|------|
| **AF** | Anti-Forgetting（抗遗忘） | exemplar 回放 + 知识蒸馏 + 原型对比 |
| **DA** | Domain Alignment（域对齐） | 域判别器 + 梯度反转，将不同工况特征对齐到域不变空间 |
| **UB** | Unbiased head（无偏决策头） | 余弦分类器 + 可学习类偏置 + 类平衡权重 |

统一损失：`L = L_cls + λ_af·(L_kd + L_contrast) + λ_da·L_domain`

---

## 环境依赖

- Python 3.8+
- `numpy`、`torch`（核心）
- `requests`（数据下载脚本需要）
- `scipy`（加载 CWRU `.mat` 文件需要）

```bash
pip install numpy torch requests scipy
```

---

## 目录结构

| 文件 | 说明 |
|------|------|
| `data.py` | 合成旋转机械振动信号生成 + 频域预处理（FFT / 阶次域） |
| `real_data.py` | 真实数据集加载（CWRU 轴承、UCI 液压）+ 阶次域（order tracking）预处理 |
| `protocols.py` | 三套增量学习协议的数据划分逻辑（类增量 / 域增量 / 联合增量） |
| `metrics.py` | 评估指标（ACC_avg / macro-F1 / Forgetting / Forward Transfer） |
| `model.py` | 轻量 1D-CNN 主干网络（ResNet-18 风格，~1-2M 参数，CPU 可跑） |
| `baselines.py` | 基线实现：Finetune / iCaRL / DANN / SCLIFD / CIL-EDA |
| `unifd.py` | 主方法 UniCIL-FD（AF + DA + UB 统一框架） |
| `sanity_check.py` | M0 健全性检查（数据管道 / 协议 / 指标 / CNN 过拟合） |
| `run_mini_m1.py` | M1：合成数据 Protocol-3 下基线行为验证 |
| `run_mini_m2.py` | M2：主方法有效性 + 初步消融 |
| `run_mini_m2b.py` | M2b：阶次域（order tracking）对照实验 |
| `run_r015.py` | R015：漂移强度探针（DA 间接缓解遗忘，H2） |
| `run_r024.py` | R024：阶次域 vs FFT 域正式对照（H_preproc / C3） |
| `run_r025.py` | R025：8 组消融矩阵（C1 / C2 / H3） |
| `run_r033.py` | R033：CWRU 强转速漂移探针 |
| `run_strong.py` | R034-R036：强耦合真实设置（主表 / 消融 / 残差漂移） |
| `run_real.py` | 统一实验 harness（命令行入口，任意数据集 × 协议 × 方法） |
| `download_cwru.py` | 下载 CWRU 12k 驱动端轴承数据（10 类 × 4 负载） |
| `download_hydraulic_bg.py` | 后台下载 UCI 液压系统数据集 |
| `explore_hydraulic.py` | 探索 UCI 液压数据集四维故障组合结构 |

---

## 快速开始

### 1. 健全性检查（M0，全 CPU）

```bash
python sanity_check.py
```

通过即验证：数据管道正确、三套协议划分正确、三个指标实现正确、1D-CNN 能在玩具集上过拟合。

### 2. 合成数据实验（无需下载任何数据）

```bash
python run_mini_m1.py     # 基线行为验证
python run_mini_m2.py     # 主方法有效性 + 初步消融
python run_mini_m2b.py    # 阶次域对照
python run_r015.py        # 漂移强度探针
python run_r024.py        # 阶次域 vs FFT 域正式对照（3 seed）
python run_r025.py        # 8 组消融矩阵（3 seed）
```

结果写入 `../results/*.md`（相对本目录的上级 `results/`）。

### 3. 真实数据实验

**CWRU 轴承数据**（需先下载）：

```bash
python download_cwru.py   # 下载到 ../data/cwru/
python run_r033.py        # 强转速漂移探针
python run_strong.py --mode all   # R034-R036 强耦合设置
```

**UCI 液压数据**（需先下载）：

```bash
python download_hydraulic_bg.py   # 下载到 ../data/hydraulic/
```

### 4. 统一实验入口（`run_real.py`）

任意数据集 × 协议 × 域表示 × 方法，一行命令跑通：

```bash
# 合成数据，Protocol-3，阶次域，小规模端到端验证
python run_real.py --dataset synthetic --protocol 3 --representation order \
    --scale small --seeds 2 --epochs 20

# CWRU 真实数据（先放好 ../data/cwru/*.mat）
python run_real.py --dataset cwru --protocol 3 --representation order \
    --scale full --device cuda --seeds 3

# UCI 液压数据，FFT 域，Protocol-3
python run_real.py --dataset hydraulic --protocol 3 --representation fft --scale small
```

---

## 数据说明

| 数据集 | 类型 | 类别 | 工况（域） | 获取方式 |
|--------|------|------|-----------|----------|
| Synthetic | 合成旋转机械振动 | 10 类故障 | 4 工况（转速/噪声建模漂移） | 代码内生成，无需下载 |
| CWRU | 真实轴承振动 | 10 类（正常 + 滚动体/内圈/外圈 × 3 直径） | 4 负载（0/1/2/3 HP） | `download_cwru.py` |
| UCI 液压 | 真实液压系统 | 4 维故障组合 | 其余组件状态构成域漂移 | `download_hydraulic_bg.py` |

CWRU 采用零成本公开镜像（`github.com/s-whynot/CWRU-dataset`），无需注册；UCI 液压数据可直接从 UCI ML Repository 下载。

---

## 结果文件

所有实验脚本将结果以 UTF-8 写入 `../results/` 目录下的 Markdown 文件（避免 Windows 控制台 GBK 乱码）。论文中所有数值（ACC / macro-F1 / Forgetting 及其 3-seed 均值±标准差）均来自这些结果文件。
