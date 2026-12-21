---
title: "DeepSeekMoE 与 MoEBlaze：专家切细以后，如何减少路由开销"
type: comparison
created: 2026-12-21
updated: 2026-12-21
tags: [论文, MoE, 专家路由, 训练优化]
sources:
  - "[[raw/2026-07-30-deepseekmoe]]"
  - "[[raw/2026-12-01-moeblaze]]"
---

设计新模型时，想在给定计算量下提高专家分工和任务表现，可以参考 [[deepseekmoe|DeepSeekMoE]]。已有模型在训练时因路由副本和中间激活占用过多显存，可以评估 [[moeblaze|MoEBlaze]]。两种方法可以在同一层中配合，论文没有给出联合实验。

## 专家切细后，为什么计算量相近，搬运量却可能增加？

以 DeepSeekMoE 的 2B 消融为例。GShard 从 16 个专家中选 2 个。将每个专家的中间宽度缩到四分之一后，每个 token 经过 1 个共享专家和 7 个路由专家。激活的 FFN 总宽度仍相当于 $8/4=2$ 个标准专家，但每个路由专家读入的 token 向量仍有 $d$ 个元素。[第 5 页图 2](../raw/2026-07-30-deepseekmoe.pdf#page=5) · [第 12 页图 3](../raw/2026-07-30-deepseekmoe.pdf#page=12)

**工程推导。** 对 $L$ 个 token，若共享分支单算，且每次路由都复制完整输入，那么单个路由缓冲区会从 $2Ld$ 增至 $7Ld$ 个元素，变成原来的 $7/2=3.5$ 倍。MoEBlaze 用索引记录每个专家应读哪些行，计算时再取数。这个倍数只描述假设实现中的单个缓冲区，无法直接推算整卡峰值或跨卡通信。[第 3 页图 1](../raw/2026-12-01-moeblaze.pdf#page=3) · [第 4 页 §3](../raw/2026-12-01-moeblaze.pdf#page=4)

## 哪些数据能回答手头的问题？

| 决策 | 论文中的对照 | 能支持的判断 |
|---|---|---|
| 是否值得改专家结构？ | 同训 100B token，每 2K token 均为 4.3T FLOPs。GShard 2B → DeepSeekMoE 2B，Pile 损失 1.867 → 1.808，TriviaQA 精确匹配率 10.2% → 16.6%。[表 1，第 10 页](../raw/2026-07-30-deepseekmoe.pdf#page=10) | 这组计算预算下质量提高。表中没有训练耗时。 |
| 替换单层实现能省多少？ | 单张 H100，SwiGLU，128k 个 token，128 个专家选 4 个，输入输出维度均为 256。MegaBlocks → MoEBlaze，前向加反向 22.5 → 7.7 ms，保存激活 7,675 → 1,766 MB。[表 2，第 10 页](../raw/2026-12-01-moeblaze.pdf#page=10) | 这组形状的单层时间和激活量下降。计时排除优化器，未测整模型质量。 |
| 只换分发算法够吗？ | 512k 个 token 的 SwiGLU 消融中，固定 Triton 与激活检查点，128 个专家选 4 个，排序换成哈希后 290 → 287 ms、6,934 → 6,918 MB。[表 5，第 11 页](../raw/2026-12-01-moeblaze.pdf#page=11) | 该组单改分发的收益有限。表 2 的 512k 行写作 28.7 ms，与消融表计时不同，应在各表内比较。 |

DeepSeekMoE 16B 的 40.5% 是相对稠密 DeepSeek 7B 的 FLOPs 比值。MoEBlaze 的加速比来自替换单个 MoE 层实现。基线、工作量和单位都不同，不能把两者相乘来估计训练成本。[DeepSeekMoE 第 17 页表 3](../raw/2026-07-30-deepseekmoe.pdf#page=17) · [MoEBlaze 第 8 页 §6.2](../raw/2026-12-01-moeblaze.pdf#page=8)

## 怎么验证组合是否有效？

用 DeepSeekMoE 16B 做试验时，保留两个共享专家，路由分支按 64 选 6。MoEBlaze 表 3 中名称相近的 DeepSeek V3 用的是 256 选 8，且只测分发。[第 15 页 §5.1.2](../raw/2026-07-30-deepseekmoe.pdf#page=15) · [第 10 页表 3](../raw/2026-12-01-moeblaze.pdf#page=10)

建议固定输入、权重、路由结果和精度，对照显式重排与按需读取，先核对输出和梯度，再分别记录分发、专家计算、归并耗时和整卡峰值。最后恢复真实路由，比较相同批量下的整步吞吐与验证损失。跨设备部署还需单测 All-to-All。MoEBlaze 的八卡图展示的是全分片数据并行，不能代替专家并行测试。[第 11 页图 7 与 §8](../raw/2026-12-01-moeblaze.pdf#page=11)
