---
title: RowwiseParallel
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, linear, embedding]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L220-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_matrix_ops.py#L175-L226
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_matrix_ops.py#L294-L301
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1827-L1846
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1887-L1902
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_embedding_ops.py#L45-L53
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1993-L2052
---

`RowwiseParallel` 对 Linear 按输入特征切权重和激活，对 Embedding 按词表切权重并要求完整索引。两者的局部结果都需要归约才能得到完整输出。

实现见 PyTorch `2.17.0a0`（`1b239e6a4a8`）的 `torch/distributed/tensor/parallel/style.py:187-337`。

## 切法

| 模块 | 参数 | placement |
|---|---|---|
| `nn.Linear` | weight | `Shard(1)` |
| `nn.Linear` | bias | **`Replicate()`** |
| `nn.Embedding` | weight | `Shard(0)` |

同样是存储视角与数学视角的错位：`weight` 存储形状 `(out, in)`，切 dim 1 就是切 `in`，转置后的 $W^{\mathsf T}$ 变成 `Shard(0)`，即按行切。

**bias 的复制与计算顺序需要区分。** Rowwise Linear 将 bias 注册为 `Replicate()`。数学上 $Y=\sum_i X_i W_i^{\mathsf T}+b$，最终 bias 必须只贡献一次；如果各 rank 先加完整 bias 再对部分结果求和，就会错误地得到 $p b$。在 `addmm` 采用收缩维分片策略时，`_matrix_ops.py` 为偏置和输出选用 `Partial("sum")`。`Partial._partition_value` 将浮点或复数的复制偏置除以并行度 $p$，于是每个局部结果只加 $b/p$，求和后得到一份 $b$。

对整数或布尔张量，通用的 `Partial("sum")` 分配逻辑让组内坐标 0 保留原值，其他位置取零。

例如两卡均分 `Linear(8, 4)`，每卡持有 `[4,4]` 的权重和 `[B,S,4]` 的输入分片。两份局部结果形状均为 `[B,S,4]`，需逐元素相加才得到完整的 4 个输出通道。沿最后一维拼接会得到错误的 8 个通道。

## 布局

| | 默认值 | 说明 |
|---|---|---|
| `input_layouts` | `Shard(-1)` | 声明进来的张量已按最后一维切好 |
| `desired_input_layouts` | Linear → `Shard(-1)`；Embedding → `Replicate()` | 在 `_apply` 里按模块类型动态设置 |
| `output_layouts` | `Replicate()` | 触发 all_reduce |
| `use_local_output` | `True` | 在目标布局上调用 `to_local()` |

`desired_input_layouts` 是唯一一个随模块类型变化的——这是它和 [[colwise-parallel]] 结构上最大的不同。Embedding 需要完整的索引张量（每个 rank 都要拿全部索引去查自己那段词表），Linear 需要分片的激活。

## 输出归约由 output_layouts 决定

以 TP 组内多卡、算子输出为待求和的局部结果为例，输出钩子按目标布局调用 `redistribute`。

- `output_layouts=Replicate()`（默认）→ `all_reduce`，结果在各 rank 复制
- `output_layouts=Shard(1)` → `reduce_scatter`，结果按指定维度分片

后者可配合 [[sequence-parallel]]：若下一层沿序列维切分，可考虑直接 reduce-scatter 到对应布局。例如把 `[B,S,D]` 沿序列维均匀切给 $p$ 个 rank，本地输出变成 `[B,S/p,D]`。本地元素数为完整输出的 $1/p$，不能据此推出通信字节数也是 all-reduce 的 $1/p$。实际代价取决于算法、拓扑和数据类型。

## Embedding 的特殊性

rowwise 切 embedding 是按**词表维**切：每个 rank 只有一段词表。查表时不属于本地分片的索引必须被 mask 掉，输出置零，再按目标布局做 all-reduce 或 reduce-scatter。模块输入钩子要求复制索引，随后 `embedding_strategy` 为索引和输出分配同一个 `_MaskPartial` 实例，使查表和归约共享掩码，见 [[dtensor-placement]]。

## 约束

- 只支持 `nn.Linear` 和 `nn.Embedding`
- `_apply` 用 `functools.partial` 绑定当前的目标布局元组，后续重新赋值不会改写旧钩子。若普通 Tensor 形式的 Embedding 索引已完整复制，应显式指定 `input_layouts=Replicate()`，避免默认按分片解释并再次收集。

## 相关

- 配对使用：[[colwise-parallel]]，对比见 [[colwise-vs-rowwise-parallel]]
- 上层机制：[[tp-module-sharding]]
