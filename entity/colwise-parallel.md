---
title: ColwiseParallel
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, linear, embedding]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L46-L176
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L251-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_embedding_ops.py#L45-L53
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L554-L567
---

`ColwiseParallel` 把 `nn.Linear` / `nn.Embedding` 的权重按**输出维度**（列）切开，输入要求完整复制，输出天然按最后一维分片。

实现见 PyTorch `2.17.0a0`（`1b239e6a4a8`）的 `torch/distributed/tensor/parallel/style.py:46-184`。

## 切法

| 模块 | 参数 | placement |
|---|---|---|
| `nn.Linear` | weight **和 bias** | `Shard(0)` |
| `nn.Embedding` | weight | `Shard(1)` |

`nn.Linear.weight` 的存储形状是 `(out_features, in_features)`，前向按 $Y=XW^{\mathsf T}+b$ 计算。所以**存储上切 dim 0 = 数学上切列**。名字"colwise"说的是数学视角，代码写的是存储视角。

bias 形状是 `(out_features,)`，跟着输出维一起切，不需要额外处理。[[rowwise-parallel]] 则保留复制的 bias。两种策略重建参数时均显式传递原来的 `requires_grad`。

例如 `weight` 的存储形状为 `[8,4]`，两个 rank 各拿 `[4,4]` 权重和长度 4 的 bias。给定相同的 `[B,S,4]` 输入，两个 rank 各输出 `[B,S,4]`，按最后一维拼接才得到全局 `[B,S,8]`。

## 布局

| | 默认值 | 说明 |
|---|---|---|
| `input_layouts` | `Replicate()` | 声明进来的张量是完整的 |
| `desired_input_layouts` | `Replicate()` | 策略固定的目标布局 |
| `output_layouts` | `Shard(-1)` | 每卡持有输出的一段 |
| `use_local_output` | `True` | 默认返回普通 Tensor |

`desired_input_layouts` 恒为 `Replicate()`——colwise 的数学要求就是每卡都要看到完整输入。在多卡 TP 组内，对于按声明实际分片的普通 Tensor，`input_layouts=Shard(...)` 会在 forward 前引入一次 `all_gather`。输入已是 DTensor 时，钩子仍按声明和目标是否相同来决定是否调用 `redistribute`，不能依赖它纠正错误声明。

## 为什么它和 Rowwise 配对

colwise 输出是 `Shard(-1)`，而 [[rowwise-parallel]] 用于 Linear 时的 `desired_input_layouts` 也是 `Shard(-1)`。在输入已复制、均匀分片、逐点激活保持分片、最终输出要复制的两层 MLP 前向中，两层之间无需集合通信，末尾只需一次归约。

docstring 里专门提醒：输出默认分片，如果下游算子对形状敏感（比如不是紧接着 RowwiseParallel），要么改 `output_layouts`，要么调整算子去适应分片后的尺寸。

## 约束

- 只支持 `nn.Linear` 和 `nn.Embedding`，其他类型抛 `NotImplementedError`
- `use_local_output=True` 调用 `to_local()`，按默认输出布局只保留本地分片，不会自动聚合完整输出。若输出接 [[loss-parallel]]，设 `use_local_output=False` 让词表分片布局随 DTensor 传递。
- 若各 rank 本地分片大小不一，普通 Tensor 经默认 `from_local` 重新包装时将按均匀分片推算全局形状。此时宜保留 DTensor 和原始全局形状。

## 相关

- 配对使用：[[rowwise-parallel]]，对比见 [[colwise-vs-rowwise-parallel]]
- 上层机制：[[tp-module-sharding]]
