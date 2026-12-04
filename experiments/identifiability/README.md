# 可辨识性检查：对抗 flow 准则只约束边缘分布

两个最小数值实验，检验 CAFM 与 CAMF 的判别器能否看见“保持边缘分布、但不是真实速度/flow map”的误差。
数据为二维各向同性高斯 x ~ N(0, 0.25 I)，此时每个时刻的边缘 p_t 都是各向同性高斯，真实速度和 flow map 都有闭式解。

| 脚本 | 对比的生成器 | 结果（判别器最优损失；常数判别器 = 2） |
|---|---|---|
| `check_cafm_identifiability.py` | 精确速度 / 速度 + 旋转场 / 速度 + 径向误差 | 2.0000 / **2.0000** / 1.5994 |
| `check_camf_identifiability.py` | 精确 flow map / 旋转后的 map / 径向缩放错误的 map | 2.0000 / **2.0003** / 1.7775 |

旋转误差在 flow matching 损失下和径向误差一样大（0.817 vs 0.822），但它满足 ∇·(p_t e) = 0（CAFM）或 T#p_t = p_r（CAMF），
所以判别器完全看不见、生成器也得不到梯度。

对应的结论（推导要点）：
- CAFM：若 ∇·(p_t (G − v_t)) = 0，则 L_D = E[a²] + E[(a − s)²] + 2 + E[∇Dᵀ Σ ∇D] + λ_cp E[D²] ≥ 2，
  常数判别器取到最小，G 的梯度为零。可辨识的只是连续性方程（边缘概率路径），不是速度场本身。
- CAMF / AFM：若 T_{t→r}#p_t = p_r，则 E[A_real] = E[A_fake]，L_D = E[A_real²] + E[A_fake²] + 2 ≥ 2，同样只辨识推前分布。

运行：`python check_cafm_identifiability.py`、`python check_camf_identifiability.py`（CPU 几分钟）。
