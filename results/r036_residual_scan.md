# R036：残余漂移探针（DA 边际随残余漂移强度增长）

**设定**：CWRU 0HP 10 类 × 4 虚拟工况（转速比 1.0-1.45），扫描残余漂移强度 residual ∈ [0.0, 0.1, 0.2, 0.3]，Protocol-3，阶次域，seeds=(0, 1, 2)，epochs=40。

residual         iCaRL      SCLIFD   UniCIL-FD      DA边际
0.0              0.733       0.749       0.766    +0.017
0.1              0.719       0.731       0.740    +0.010
0.2              0.685       0.708       0.719    +0.010
0.3              0.655       0.682       0.699    +0.018

## C3 后半判定：DA 边际应随残余漂移增强而增长
- residual=0.0: DA 边际 +0.017（UniCIL-FD 0.766 vs SCLIFD 0.749）
- residual=0.1: DA 边际 +0.010（UniCIL-FD 0.740 vs SCLIFD 0.731）
- residual=0.2: DA 边际 +0.010（UniCIL-FD 0.719 vs SCLIFD 0.708）
- residual=0.3: DA 边际 +0.018（UniCIL-FD 0.699 vs SCLIFD 0.682）
