# 阶段 0：二维玩具实验 —— 判别器该给 flow map 的什么打分？

## 问题

在一个 MeanFlow 式的 flow map 上分别加入四种对抗准则，比较哪种能补上 1 步质量、同时不破坏多步：

| 变体 | 来源 | 判别器比较什么 | 作用在哪些 (r, t) |
|---|---|---|---|
| `none` | 对照 | 不加判别器，只多训同样步数 | — |
| `onestep` | AYF 的对抗微调 | 一步样本 vs 数据，RpGAN + R1/R2 | 只有 (0, 1) |
| `endpoint` | AFM | 跳跃端点 D(ẑ_r, r) vs 独立插值的 D(z_r', r)，RpGAN + R1/R2 | 任意区间 |
| `velocity` | CAFM | 势函数 D 沿 (v, 1) 的方向导数（JVP），最小二乘 | 只训练对角 u(z, t, t) |
| `interval` | CAMF | (D(z_t, t) − D(z_r, r)) / (t − r)，真实路径 vs 预测跳跃，最小二乘 | 任意区间 |

记号：z_t = (1 − t)x + tε，t = 0 是数据；flow map 预测区间平均速度 u(z_t, r, t)，跳跃 ẑ_r = z_t − (t − r)u。

流程：阶段 A 只用 MeanFlow 损失训练（所有变体共用同一个起点）；阶段 B 从同一个检查点出发，各自加上 λ × 对抗损失，训练相同步数。

## 指标

- `precision`：落在某个模式 0.3 以内的样本比例。一步模型在模式之间拉出的“桥”会直接拉低它。
- `modes`：8 个模式里被采到的个数（看模式坍缩）。
- `w2`：与 2000 个真实样本的精确 W₂（匈牙利匹配）。`mmd`：多尺度 RBF MMD。
- `grad_vs_interval`：对抗损失对 u 的梯度范数随区间长度 t − r 的变化，检验“端点准则在短区间上信号消失”。

## 在 Colab 上运行

最简单：直接打开笔记本 [colab_toy2d.ipynb](https://colab.research.google.com/github/aghasal12101-spec/diffusion_model_learning/blob/claude/vigilant-archimedes-yp29we/experiments/fm_gan_toy/colab_toy2d.ipynb)，运行时选 A100，点“全部运行”。它会自动拉取最新代码、跑实验、画图，并下载 `results.zip`。

手动方式：

1. 新建笔记本，运行时类型选 A100。
2. 把 `toy2d.py` 和 `plot.py` 上传到左侧“文件”面板（或放进 Google Drive 后挂载）。
3. 运行：

```bash
!python toy2d.py --device cuda --seeds 0,1,2 --steps_a 20000 --steps_b 5000 --out results
```

```bash
!python plot.py results
```

结果在 `results/`：`samples.png`、`metrics.png`、`grad_interval.png`、`summary.md`、`results.json`。

## 建议的后续实验

1. 对抗权重扫描：`--lam 0.03`、`0.1`、`0.3`，每个设置 3 个种子。
2. 判别器更新次数：`--n_d 1`、`2`、`4`。
3. 换更难的数据：`--data checker`。
4. 只看最有希望的一两个变体，再加长阶段 B。

每次只改一个变量。结果写进一张表：变体 × NFE 的 precision 和 W₂，均值 ± 标准差。
