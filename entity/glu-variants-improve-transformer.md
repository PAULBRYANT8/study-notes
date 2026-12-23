---
title: GLU Variants Improve Transformer
type: entity
created: 2026-07-27
updated: 2026-12-22
tags: [transformer, GLU, GEGLU, SwiGLU, FFN, 激活函数, 论文]
sources:
  - "[[2026-07-27-glu-variants-improve-transformer]]"
  - https://arxiv.org/abs/2002.05202
---

在这组 T5 Base 实验中，**把前馈层改成两路投影相乘，比单独把 ReLU 换成 GELU 或 Swish 更有说服力**。在主要矩阵参数量相同的条件下，完整预训练后 GEGLU 的留出集对数困惑度最低，SwiGLU 紧随其后。下游任务各有赢家，无法从这一张表选出通用最优结构。[第 2 页表 1](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=2) · [第 3 页表 2](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3) · [第 4 页表 3–4](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=4)

Noam Shazeer（Google），*GLU Variants Improve Transformer*，2020 年，arXiv:2002.05202v1，5 页。[首页](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=1) · [[2026-07-27-glu-variants-improve-transformer|原文存档与版本]]

## 摘要全译

门控线性单元（Gated Linear Units，GLU）由两个线性投影逐元素相乘构成，其中一个投影先经过 sigmoid 函数。用其他非线性函数，甚至线性函数替代 sigmoid，就能得到 GLU 的不同变体。我们在 Transformer 序列到序列模型的前馈子层中测试了这些变体，发现其中一些比常用的 ReLU 或 GELU 激活函数带来了更好的模型质量。[第 1 页摘要](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=1)

## 把问题拆成两个可以比较的改动

输入 $x$ 是某一位置的行向量，维度为 $d$。沿用 T5 的无偏置写法，普通前馈网络（FFN）与门控 FFN 分别为

$$
\begin{aligned}
\mathrm{FFN}_{\text{普通}}(x)&=\phi(xW_1)W_2,\\
\mathrm{FFN}_{\text{门控}}(x)&=\bigl(\phi(xW)\odot xV\bigr)W_2.
\end{aligned}
$$

**第一问，单独换激活函数有用吗？** 普通网络只有一条向上投影，拿 ReLU、GELU 和 Swish 比较即可。**第二问，增加一条内容分支会怎样？** 保留门分支的激活，把它的输出逐通道乘到 $xV$ 上，再投影回 $d$ 维。两式的 $W_2$ 都负责降维，但输入宽度不同。[第 1 页式 1–4](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=1) · [第 2 页式 5–6](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=2)

| 变体 | 门分支 $\phi(z)$ | 它能说明什么 |
|---|---|---|
| GLU | $\sigma(z)$ | sigmoid 将门值约束在 0 与 1 之间 |
| Bilinear | $z$ | 即使两个分支都线性，相乘也会引入二次项 |
| ReGLU | $\max(0,z)$ | 负门值被截断，正门值可超过 1 |
| GEGLU | $z\Phi(z)$ | $\Phi$ 是标准正态累积分布函数 |
| SwiGLU | $z\sigma(z)$ | 本实验 Swish 的 $\beta=1$，即 SiLU |

**算例。** 对一个 token，若 $xW=[-1,2]$，$xV=[3,-4]$，则 ReGLU 在输出投影前得到 $[0,2]\odot[3,-4]=[0,-8]$。第二通道放大了内容分支的负值。把所有门都理解为概率会误读这个结果。

### 为什么中间维度从 3072 缩到 2048

令普通 FFN 宽度为 $h_0$，门控宽度为 $h$。普通 FFN 有两块矩阵，门控 FFN 有三块。按[第 2 页 §3.1](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=2) 的尺寸计算，匹配参数量要求

$$
2dh_0=3dh,\qquad h=\frac{2}{3}h_0,\qquad
2\times768\times3072=3\times768\times2048=4{,}718{,}592.
$$

若不缩宽，参数量会增加 50%。设 $T$ 为 token 数，一次乘加计两个 FLOPs，两种结构的主要矩阵乘法分别约为 $4Tdh_0$ 和 $6Tdh$。匹配这两项后，激活、逐元素乘法、中间结果读写和内核启动的成本仍然可能不同。

## 实验一：同一预训练预算下，哪种改动起作用

编码器和解码器各 12 层，模型维度 768，注意力 12 头，每头的键、值维度均为 64。预训练在 C4 上补回被删去的文本片段。每批 128 个样本，输入长度 512、输出长度 114。使用 Adafactor、反平方根学习率调度，最后 10% 的训练步线性衰减，预训练不用 dropout。[第 2 页 §3.1](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=2) · [第 3 页 §3.2](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3)

下表按[第 2 页表 1](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=2) 整理。留出集对数困惑度（log-perplexity）越低越好。短程每个结构训练四次，括号沿用原表的运行间波动值。最后一列据原表相减，负值表示改善。

| FFN | 65,536 步 | 524,288 步 | 长程值减去 ReLU |
|---|---:|---:|---:|
| ReLU | 1.997 (0.005) | 1.677 | 0 |
| GELU | 1.983 (0.005) | 1.679 | +0.002 |
| Swish | 1.994 (0.003) | 1.683 | +0.006 |
| GLU | 1.982 (0.006) | 1.663 | −0.014 |
| Bilinear | 1.960 (0.005) | 1.648 | −0.029 |
| GEGLU | **1.942 (0.004)** | **1.633** | **−0.044** |
| SwiGLU | 1.944 (0.010) | 1.636 | −0.041 |
| ReGLU | 1.953 (0.003) | 1.645 | −0.032 |

**最值得读的三组对照。** 普通 GELU 在短程优于 ReLU，到长程时优势消失。GEGLU 相对普通 GELU 降低 $1.679-1.633=0.046$，SwiGLU 相对普通 Swish 降低 $1.683-1.636=0.047$。Bilinear 没有门激活也优于 ReLU。这组结构对照支持继续研究乘法交互，但宽度也随结构改变，论文没有把每个因素的贡献完全隔离，更没有证明为何某种门一定更好。[第 3 页结论](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3)

## 实验二：预训练最优能否预测下游最优

每个完整预训练模型只做一次联合微调。SQuAD、GLUE、SuperGLUE 按样本数混合，训练 131,072 步，学习率 $10^{-3}$，每步约 65,536 个输入 token。冻结嵌入矩阵，在层输出、FFN 隐层和注意力权重处使用 0.1 的 dropout。各任务分别从保存的检查点里选开发集最佳成绩，不保证来自同一个检查点。[第 3 页 §3.3](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3)

| 开发集指标，越高越好 | ReLU | GEGLU | SwiGLU | 该项最高值 | 证据 |
|---|---:|---:|---:|---|---|
| GLUE 平均分 | 83.80 | 84.12 | 84.36 | ReGLU 84.67 | [表 2](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3) |
| SuperGLUE 平均分 | 72.76 | 73.96 | 74.56 | SwiGLU 74.56 | [表 3](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=4) |
| SQuAD v1.1 精确匹配率 | 83.18 | 83.55 | 83.42 | Bilinear 83.82 | [表 4](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=4) |
| SQuAD v1.1 F1 | 90.87 | 91.12 | 91.03 | ReGLU 91.18 | [表 4](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=4) |

一个反例是普通 GLU 的 SQuAD F1 为 90.69，低于 ReLU 的 90.87。表底的标准差来自 Raffel 等人的既有结果，不能当成本次各变体的置信区间。原 T5 还使用了不同的预训练 dropout 和微调方式，跨论文差异不能归因给单一层结构。[第 3 页脚注 3](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3) · [第 4 页表 4](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=4)

## PyTorch 实现与昇腾 NPU 验证

### 先检查通道顺序和反向结果

对 $X\in\mathbb{R}^{B\times S\times d}$，论文写法下 $W,V$ 都是 $[d,h]$，$W_2$ 是 $[h,d]$。若 $B=2,S=4,d=768,h=2048$，两条分支及逐元素乘积均为 $[2,4,2048]$，最终输出为 $[2,4,768]$。PyTorch 线性层的权重按输出、输入的顺序存放，因而打包两块输入投影权重时要沿第 0 维拼接。

下面缩小尺寸验证 SwiGLU 的两种写法。前向输出与同一标量目标对输入及三块权重的梯度都要一致。

```python
import torch
import torch.nn.functional as F

torch.manual_seed(7)
def leaf(*shape):
    return torch.randn(*shape, dtype=torch.float64, requires_grad=True)

x, w, v, down = leaf(2, 4, 6), leaf(8, 6), leaf(8, 6), leaf(6, 8)
ref = F.linear(F.silu(F.linear(x, w)) * F.linear(x, v), down)
gate, value = F.linear(x, torch.cat([w, v], dim=0)).chunk(2, dim=-1)
packed = F.linear(F.silu(gate) * value, down)
torch.testing.assert_close(ref, packed)
inputs = (x, w, v, down)
for a, b in zip(torch.autograd.grad(ref.sum(), inputs),
                torch.autograd.grad(packed.sum(), inputs)):
    torch.testing.assert_close(a, b)
```

本地 CPU 已在 PyTorch 2.14.0a0+git85c173c、float64 下通过这组断言，输出形状为 $[2,4,6]$。代码每次显式拼权重，适合验算。测性能时应单独计入或避免反复拼接的代价。把两次输入投影合成一次矩阵乘，与把 SiLU 和乘法融合成一个内核，是两个独立优化。

### 张量并行时如何避免把门乘错

令输入在 $p$ 张卡复制，把 $W,V$ 沿中间通道切成匹配分片，同时切分 $W_2$ 的输入维。第 $r$ 张卡得到

$$
Y^{(r)}=\bigl(\phi(XW^{(r)})\odot XV^{(r)}\bigr)W_2^{(r)},
\qquad Y=\sum_{r=1}^{p}Y^{(r)}.
$$

当 $p=2,h=2048$ 时，每卡的两块上投影各负责 1024 个通道，得到 $[B,S,768]$ 的部分输出。需要各卡持有完整输出时，可进行求和 All-Reduce。若权重先排成整块 $[W,V]$ 再沿通道简单二等分，一张卡会只拿到门，另一张只拿到内容。应先分片再按卡打包。这里推导的是前向，完整反向还需核对输入梯度通信。参见 [[tensor-parallel]]、[[colwise-parallel]]、[[rowwise-parallel]]。

## 复现边界与自测

论文脚注只给出 32 核 TPUv2 集群约 0.15 秒一步，没有各变体的独立计时、峰值内存或 NPU 对照。复现实验应固定数据顺序、预算和种子，先重做短程多次训练，再看长程排名是否稳定。[第 3 页脚注 2](../raw/2026-07-27-glu-variants-improve-transformer.pdf#page=3)

（推测）在昇腾上，打包投影可能减少启动开销，也可能因布局转换而抵消收益。建议固定形状、精度与并行度，分别测分开投影、预打包投影、预打包加激活融合。先比输出和梯度误差，再预热、同步计时并检查临时内存、转置与通信等待。论文没有提供这三组测量。

> [!question]- 为什么长程 1.633 和 1.636 不足以判定 GEGLU 总胜过 SwiGLU？
> 两者只差 0.003，完整训练缺少同等的多次运行统计，且下游 SuperGLUE 排名反转。应按目标任务复测。

> [!question]- 输入宽度不变，改成三矩阵结构后还保留 3072 个中间单元，会发生什么？
> 矩阵参数从 $2dh_0$ 变成 $3dh_0$，增加 50%。这样比较会把容量变化混入结构效应。

相关应用见 [[llama-3-herd]] 的稠密模型和 [[deepseekmoe]] 的专家层。两者的整体训练结果不能替代本文的 FFN 结构对照。
