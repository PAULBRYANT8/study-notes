---
title: DTensor Placement（Shard / Replicate / Partial）
type: concept
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, dtensor, 分布式, 集合通信]
sources:
  - "[[2026-07-26-pytorch-tp-source]]"
  - "[[2026-12-23-pytorch-distributed-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L737-L815
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L277-L333
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L636-L661
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L823-L866
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1791-L1908
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1993-L2052
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_redistribute.py#L1807-L1905
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_collective_utils.py#L108-L130
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_redistribute.py#L119-L178
---

Placement 描述一个全局张量在 DeviceMesh 的某一维上**怎么分布**。它是 [[tensor-parallel]] 和 [[context-parallel]] 共同的底座——两者还各自规定模块边界、序列重排与通信方式。

以下按 [[2026-12-23-pytorch-distributed-source|PyTorch 2.17.0a0（1b239e6a4a8）]] 核对。`placement_types.py` 中的类继承自 C++ 类型，Python 层还实现了分片、填充、掩码和归约逻辑。

## 三种基本 placement

| Placement | 含义 | 本地张量与全局的关系 |
|---|---|---|
| `Shard(dim)` | 沿张量第 `dim` 维切开 | 固定其他 mesh 坐标，按该维 rank 顺序拼接，恢复切分前的张量 |
| `Replicate()` | 该 mesh 维上各 rank 持有相同副本 | 其他 mesh 维仍可分片 |
| `Partial(reduce_op)` | 每个 rank 持有**待归约的部分值** | 归约（默认 sum）得全局 |

以 [[rowwise-parallel]] 的 Linear 为例，各卡在收缩维上计算局部乘积，得到待求和的 `Partial("sum")`。模块的输出钩子默认将它归约成 `Replicate()`，也可以请求分片输出。

`Shard` 采用 `torch.chunk` 的分段方式，并为缺少的尾部 rank 补空张量。例如长度 5 分到 4 个 rank，实际长度依次为 `[2, 2, 1, 0]`。当前 `_select_split_tensor` 对符号索引且不填充的路径也把起止位置截到维度上界，最后一段取 `[5:5]`。后续算子能否接受空分片要单独判断。

## redistribute 与集合通信的映射

下表描述同一 DeviceMesh 的一个维度上，多个 rank 间常见的前向布局转换。多维 mesh 的规划器可能合并或分解通信。

| 转换 | 实现方式 |
|---|---|
| `Partial` → `Replicate` | `all_reduce` |
| `Partial` → `Shard` | `reduce_scatter` |
| `Shard` → `Replicate` | `all_gather` |
| `Shard(i)` → `Shard(j)` | 当 i、j 不同时通常用 all-to-all 直接交换分片 |
| `Replicate` → `Shard` | 本地切片，**无通信** |
| `Shard(dim)` → `Partial("sum")` | 显式请求时，在本地把分片写到对应偏移，其余位置补零，**无通信** |

读 `parallelize_plan` 时，先比较相邻模块所需的布局，再查实际执行分支。例如普通 CPU mesh 在未启用 LocalTensor 模式时，`shard_dim_alltoall` 走 all-gather 加本地切片的回退路径。

### 分片怎样直接变为部分和

[[2026-07-26-pytorch-tp-source|7 月快照]] 对应的公开 `redistribute` 入口会拒绝新引入 `Partial`。8 月的[提交 `415aeeb0e81`](https://github.com/pytorch/pytorch/commit/415aeeb0e81) 放开了普通 `Shard` 到 `Partial("sum")` 的转换。

以两卡持有 `[1, 2, 3]` 和 `[4, 5]` 为例。执行 `x.redistribute(placements=[Partial("sum")])` 后，两卡分别持有 `[1, 2, 3, 0, 0]` 和 `[0, 0, 0, 4, 5]`。这一步不通信，但每卡需分配长度 5 的张量。随后若调用 `full_tensor()`，仍需归约才能拿到完整值。

把 `Replicate()` 直接改为 `Partial("sum")`，或从普通 `Shard` 改为 `Partial("avg")`，仍会被入口检查拒绝。已有的 `Partial` 可以保持不变。对应的[重分布测试](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_redistribute.py#L119-L178) 分别检查了通信次数、完整值还原、梯度和不支持的归约类型。

Partial 到 Shard 的输出只保留本地分片，可配合 [[sequence-parallel]] 减少复制的激活；通信流量不能简单等同于输出大小，需考虑集合算法与统计口径。

## Partial 的线性性

```python
# reduce_ops that distribute over addition, enabling per-input linearity
# for bilinear ops like mm: reduce_op(A_i @ B) = reduce_op(A_i) @ B
LINEAR_REDUCE_OPS = ("sum", "avg")
ALL_REDUCE_OPS = ("sum", "avg", "min", "max", "product")
```

只有 `sum` 和 `avg` 对加法满足分配律，因此只有它们允许把归约**推迟到 matmul 之后**——这是一个操作数已复制时的线性性质。Rowwise Linear 的两个输入都沿收缩维分片，局部乘积求和则直接来自分块矩阵乘法。`min`/`max`/`product` 可以 allreduce，但不能穿过 matmul。

除了算子产生和上面的显式重分布，`DTensor.from_local` 可标注已有的局部贡献。若从一个完整张量出发，[`distribute_tensor` 的 Partial 分支](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L1087-L1096) 会先按复制语义准备数据，再调用 `_partition_value`。对 `sum`，浮点或复数值除以组大小，整数和布尔值则由该 mesh 维坐标为 0 的 rank 保留原值，其他成员置零，避免真除法改变 dtype 或损失大整数精度。这里的内部操作与公开 `redistribute` 的入口限制要分开看。

## 两个特殊变体

**`_MaskPartial`**（`placement_types.py:1941`）——为 rowwise 切分的 embedding 设计。词表按行切开后，每个 rank 只有一段词表，需要先把不属于本地分片的索引 mask 掉、把剩下的索引减去偏移，查完表把非本地项置零，再按目标布局做 all-reduce 或 reduce-scatter。归约路径会在应用掩码后调用 `release_mask()`。

**`_StridedShard`**（`placement_types.py:823`）——可表示同一张量维度上的非默认分片顺序。例如 mesh 为 `(dp, tp)`，FSDP2 + TP 按先 TP 后 DP 切分，顺序与默认的先 DP 后 TP 相反。

## 与 CP 的联系

[[cp-sequence-sharding]] 中，普通张量 buffer 在本地按需重排后，经 `distribute_tensor(...).to_local()` 返回本地张量。`src_data_rank=None` 表示每个 rank 使用自己的输入，调用方要保证输入内容与位置约定一致。SDPA 钩子可以再次包装成 DTensor。TP 的分布式参数保留 DTensor，激活是否转回本地张量由各策略的 `use_local_output` 决定。
