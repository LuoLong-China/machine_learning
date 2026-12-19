# UniCIL-FD: Unified Class-Incremental Learning for Fault Diagnosis under Cross-Condition Drift

This repository contains the reproducible code for the paper **"Unifying Anti-Forgetting and Domain Alignment for Cross-Condition Class-Incremental Fault Diagnosis"**. The paper was generated with ARIS (Auto Research in Sleep) and formatted with the official CVPR 2026 LaTeX template.

Industrial fault diagnosis is a non-stationary data stream in which four difficulties occur together: new fault classes appear incrementally, operating conditions drift, the class distribution is long-tailed, and newly emerging faults are few-shot. Existing work usually handles only pairs of these problems. UniCIL-FD models all four jointly.

## Method

| Module | Full name | Role |
|---|---|---|
| **AF** | Anti-Forgetting memory | Exemplar replay + knowledge distillation + prototype contrast |
| **DA** | Domain Alignment | Domain discriminator with gradient reversal across operating conditions |
| **UB** | Unbiased decision head | Cosine classifier + learnable class bias + class-balanced loss |

A physical preprocessing stage, **order-domain alignment** (order tracking), removes the dominant speed-induced drift before learning. The unified objective is:

```
L = L_cls + lambda_af * (L_kd + L_contrast) + lambda_da * L_domain
```

Three incremental protocols are provided: class-only (P1), domain-only (P2), and joint class+domain (P3, the core setting).

## Requirements

- Python 3.8+
- `numpy`, `torch` (core)
- `requests` (dataset download scripts)
- `scipy` (loading CWRU `.mat` files)

Install with:

```bash
pip install -r requirements.txt
```

## Repository layout

| File | Description |
|---|---|
| `data.py` | Synthetic rotating-machinery signal generator + FFT / order-domain preprocessing |
| `real_data.py` | Real dataset loading (CWRU bearing, UCI hydraulic) + order tracking |
| `protocols.py` | Data splits for the three incremental protocols |
| `metrics.py` | Evaluation: average ACC, macro-F1, forgetting, forward transfer |
| `model.py` | Lightweight 1D-CNN backbone (CPU-friendly) |
| `baselines.py` | Finetune, iCaRL, DANN, SCLIFD, CIL-EDA |
| `unifd.py` | Proposed UniCIL-FD (AF + DA + UB) |
| `sanity_check.py` | M0 sanity checks for data, protocols, metrics and the CNN |
| `run_mini_m1.py` | M1: baseline behaviour on synthetic Protocol-3 |
| `run_mini_m2.py` | M2: main method effectiveness and preliminary ablation |
| `run_mini_m2b.py` | M2b: order-domain versus FFT-domain comparison |
| `run_r015.py` | R015: drift-strength probe |
| `run_r024.py` | R024: formal order-domain versus FFT-domain comparison (3 seeds) |
| `run_r025.py` | R025: 8-group ablation matrix (3 seeds) |
| `run_r033.py` | R033: strong speed-drift probe on CWRU |
| `run_strong.py` | R034-R036: strong-coupling real-data setting (main table, ablation, residual drift) |
| `run_real.py` | Unified harness: any dataset x protocol x representation x method |
| `download_cwru.py` | Download the CWRU 12k drive-end bearing dataset (10 classes x 4 loads) |
| `download_hydraulic_bg.py` | Download the UCI hydraulic condition-monitoring dataset |
| `explore_hydraulic.py` | Explore the UCI hydraulic fault-combination structure |
| `README_CN.md` | Chinese version of this README |
| `results/` | Markdown result files that contain all numbers reported in the paper |

## Quick start

### 0. Sanity check

```bash
python sanity_check.py
```

This verifies the data pipeline, protocol splits, metrics and that the 1D-CNN can overfit a toy set.

### 1. Synthetic experiments (no data download required)

```bash
python run_mini_m1.py
python run_mini_m2.py
python run_mini_m2b.py
python run_r015.py
python run_r024.py
python run_r025.py
```

### 2. Real-data experiments

```bash
python download_cwru.py            # downloads into ../data/cwru/
python run_r033.py                 # strong speed-drift probe
python run_strong.py --mode all    # strong-coupling main results and ablations
```

For the UCI hydraulic dataset:

```bash
python download_hydraulic_bg.py    # downloads into ../data/hydraulic/
```

### 3. Unified harness

```bash
# Synthetic, Protocol-3, order domain, small-scale check
python run_real.py --dataset synthetic --protocol 3 --representation order \
    --scale small --seeds 2 --epochs 20

# CWRU real data (place ../data/cwru/*.mat first)
python run_real.py --dataset cwru --protocol 3 --representation order \
    --scale full --device cuda --seeds 3

# UCI hydraulic, FFT domain, Protocol-3
python run_real.py --dataset hydraulic --protocol 3 --representation fft --scale small
```

All scripts write UTF-8 Markdown results into `../results/` relative to the code directory. The `results/` folder included here is a copy of those files.

## Data

| Dataset | Type | Classes | Conditions | Acquisition |
|---|---|---|---|---|
| Synthetic | Simulated vibration | 10 fault classes | 4 conditions | Generated in `data.py`, no download |
| CWRU | Real bearing vibration | 10 (normal + ball / inner / outer race x 3 diameters) | 4 loads (0/1/2/3 HP) | `download_cwru.py` (public mirror, no registration) |
| UCI hydraulic | Real hydraulic system | 4-dimensional fault combinations | Component states form domain drift | `download_hydraulic_bg.py` |

## Results

On the strong-coupling CWRU setting (Protocol-3, 3 seeds, order domain), UniCIL-FD reaches **0.739 average accuracy**, compared with SCLIFD (0.707) and iCaRL (0.687), with the lowest forgetting among replay-based methods. Full tables, ablations and the controlled synthetic benchmark are in `results/` and in the accompanying PDF.

## Citation

If you use this code, please refer to the accompanying paper:

> Luolong. *Unifying Anti-Forgetting and Domain Alignment for Cross-Condition Class-Incremental Fault Diagnosis*. Coursework paper formatted with the CVPR 2026 author kit, 2026.

## Notes

The experiments are CPU-scale and use a lightweight 1D-CNN. Large datasets are not included in this repository; use the download scripts. Log files, compiled Python caches and LaTeX intermediate files are intentionally omitted.
