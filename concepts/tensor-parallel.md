---
title: Tensor Parallel (TP)
type: concept
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, 分布式, dtensor, 张量并行]
sources:
  - "[[2026-07-26-pytorch-tp-source]]"
  - "[[2026-12-23-pytorch-distributed-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L5-L13
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L14-L31
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L83-L119
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L294-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L385-L423
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L30-L95
---

Tensor Parallel（张量并行，TP）把单个算子的计算分配到多卡。常见做法是切分权重矩阵，激活可保持分片或按需归约、收集。

和 [[context-parallel]] 的对照：CP 沿序列维切分激活，参数在 CP 维上复制。TP 可切分权重，激活按需重分布。两者正交，可叠加。详见 [[tp-vs-cp-sharding]]。

## 核心思路

以两层 MLP 为例，令 $W_1$、$W_2$ 为 `nn.Linear` 存储权重的转置，忽略偏置时 $Y=\operatorname{act}(XW_1)W_2$。

这里写的是两矩阵普通 FFN；它的三矩阵门控变体、`2/3` 中间维度匹配方法与 T5 实验结果见 [[glu-variants-improve-transformer]]。

- `W1` 按**列**切（[[colwise-parallel]]）→ 每卡得到一段 hidden，激活函数逐元素所以无需通信
- `W2` 按**行**切（[[rowwise-parallel]]）→ 每卡先得到部分和，默认用 all-reduce 得到复制输出

关键在于 colwise 的输出布局（`Shard(-1)`）恰好就是 rowwise 需要的输入布局（`Shard(-1)`），逐元素激活可以直接在本地分片上计算。在输入已复制、布局按上述方式衔接且最终输出要求复制的前向示例中，末尾需要一次 all-reduce；若第二层请求沿序列维分片的输出，可改用 reduce-scatter，详见 [[sequence-parallel]]。反向和参数初始化另计。注意力中也常用列切 QKV 投影、行切输出投影，前提是 Q 头和 KV 头的分配能与本地算子衔接。

## PyTorch 的实现分层

1. **底层**：DTensor 的 placement 系统（`Shard` / `Replicate` / `Partial`）表达切分状态，`redistribute()` 依据源和目标布局选择本地操作或集合通信 → [[dtensor-placement]]
2. **策略**：`ParallelStyle` 的子类声明"这个模块的参数怎么切、输入输出什么布局" → [[tp-module-sharding]]
3. **应用**：`parallelize_module(module, mesh, plan)` 按 FQN 把策略贴到子模块上
4. **编译期优化**：Inductor 的 async TP pass 在满足匹配与后端条件时融合通信与 matmul → [[micro-pipeline-tp]]

## 内置策略与配套接口

| 策略 | 用途 |
|---|---|
| [[colwise-parallel]] | Linear 切输出特征，Embedding 切嵌入维，默认输出布局为 `Shard(-1)` |
| [[rowwise-parallel]] | Linear 切输入特征，Embedding 切词表，默认归约为 `Replicate()` |
| [[sequence-parallel]] | LayerNorm/Dropout/RMSNorm，参数复制、激活按序列维切 |
| [[prepare-module-input-output]] | 不改参数，只在边界处调整张量布局 |
| [[loss-parallel]] | 在同一上下文内对类别分片计算交叉熵并反向传播 |

## 接口范围与版本

[[2026-12-23-pytorch-distributed-source|PyTorch 2.17.0a0（1b239e6a4a8）]] 的 `parallel/__init__.py` 公开导出上述接口，[同一提交的 TP 文档](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L5-L13) 明确标为实验性，接口可能变化。CP 的 `context_parallel` 从 `torch.distributed.tensor.experimental` 导出，`_context_parallel_shard` 则位于私有子包。

## 约束

- `parallelize_module` 的接口约定使用一维 DeviceMesh，多维 mesh 先取 `mesh["tp"]`。`loss_parallel` 可使用多维 mesh，其中恰好一个 mesh 维切分类别维，多维时只支持 `sum` 或 `none`，详见 [[loss-parallel]]。
- Colwise/Rowwise 只支持 `nn.Linear` 和 `nn.Embedding`，其他模块 `NotImplementedError`
- SequenceParallel 用 `DTensor.from_local(..., run_check=False)` 包装复制参数，各 rank 必须已有相同初值。普通 Tensor 输入也应已沿序列维分片，传入完整序列不会自动切开。
