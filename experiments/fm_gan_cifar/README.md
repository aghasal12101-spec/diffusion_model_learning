# 阶段 1：CIFAR-10 上的 flow map × GAN

在真实图像上比较判别器给 flow map 打分的方式（详见 `../fm_gan_toy/README.md` 的二维版本）。

## 起点：现成的预训练模型

torchcfm 官方发布的 CIFAR-10 I-CFM 模型（Tong et al., 400k 步 EMA 权重，UNet 约 36M 参数），
[下载链接](https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/cfm_cifar10_weights_step_400000.pt)。
选 I-CFM（独立配对）而不是 OT-CFM，是因为区间准则和速度准则用的是独立配对的条件路径，两者要一致。

时间方向：torchcfm 里 s = 0 是噪声；本项目统一用 t = 0 是数据，所以老师速度为 v(z, t) = −v_cfm(z, 1 − t)。

`CFMFlowMap` 在预训练 UNet 的时间嵌入上加一路 (t − r) 的嵌入，最后一层零初始化：
初始时 u(z, r, t) = v_teacher(z, t)，一步采样就是一次 Euler（会得到灰色的平均图像）。

## 流程

| 阶段 | 做什么 | 时长（A100，估计） |
|---|---|---|
| 测速 | `train.py --benchmark` 测各阶段 steps/s，据此定步数 | 5 分钟 |
| 老师参照线 | `evaluate.py --ckpt teacher`：Euler 1/2/4/8 步的 FID | 10 分钟 |
| 阶段 A | MeanFlow 蒸馏：目标速度用老师的边缘速度（`--target teacher`），即 Eulerian（AYF-EMD 式）flow map 蒸馏 | 约 8 小时 |
| λ 扫描（可选） | onestep、interval × λ ∈ {0.1, 0.5, 2} 短训练 | 约 3 小时 |
| 阶段 B | 从阶段 A 的 EMA 出发，MeanFlow 蒸馏 + λ × 对抗损失；none / onestep / interval（预算够加 endpoint、velocity），步数相同 | 每个约 1.5 小时 |
| 评估 | FID-10k（clean-fid，CIFAR-10 训练集统计），NFE 1/2/4/8；同一组噪声 | 每个约 5 分钟 |

最方便的方式：在 Colab 打开 [colab_stage1.ipynb](https://colab.research.google.com/github/aghasal12101-spec/diffusion_model_learning/blob/claude/vigilant-archimedes-yp29we/experiments/fm_gan_cifar/colab_stage1.ipynb)，按单元顺序运行。检查点保存在 Google Drive，掉线后重新运行同一单元即可续训。

## 文件

- `models.py`：自己的 UNet（备用）、时间条件判别器 `TimeDisc`、预训练模型包装 `CFMVelocity` / `CFMFlowMap`
- `train.py`：阶段 A / B，五种准则，断点续训、`--max_hours`、`--benchmark`
- `evaluate.py`：FID 与样本图（`--ckpt teacher` 评估老师本身）
- `summarize.py`：汇总表、FID–NFE 曲线、相对 none 的差值图

## 注意

- 只训练一个种子；结论看相对 none 的变化，必要时再加种子。
- FID-10k 相对 FID-50k 偏高，只用于比较；最终数字可以对最好的几个检查点再跑 `--n 50000`。
- bf16 自动混合精度下做 JVP，若出现 NaN，加 `--no_amp` 重跑。
