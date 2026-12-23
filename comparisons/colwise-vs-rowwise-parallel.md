---
title: ColwiseParallel vs RowwiseParallel
type: comparison
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, linear]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L83-L176
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L220-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_matrix_ops.py#L175-L226
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_matrix_ops.py#L294-L301
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L1887-L1890
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_ops/_embedding_ops.py#L45-L53
---

在常见 MLP 布局中，先 colwise 后 rowwise 能让中间分片自然衔接；实际通信取决于输入、输出布局和算子，单独使用也可能适合具体模型。

以下按 PyTorch `2.17.0a0`（`1b239e6a4a8`）对比 [[colwise-parallel]] 和 [[rowwise-parallel]]。

## 对比

| | ColwiseParallel | RowwiseParallel |
|---|---|---|
| Linear weight | `Shard(0)` | `Shard(1)` |
| Linear bias | `Shard(0)`（跟着切） | **`Replicate()`** |
| Embedding weight | `Shard(1)` | `Shard(0)`（词表维） |
| Linear 的数学含义 | 切输出维 | 切输入维 |
| `input_layouts` 默认 | `Replicate()` | `Shard(-1)` |
| `desired_input_layouts` | 固定为 `Replicate()` | Linear `Shard(-1)`；Embedding `Replicate()` |
| `output_layouts` 默认 | `Shard(-1)` | `Replicate()` |
| 算子自然输出 | 末维分片 | Linear 为 `Partial`，Embedding 为 `_MaskPartial` |
| 取得默认输出的归约 | 无 | all-reduce，改成分片输出时通常为 reduce-scatter |
| `use_local_output` | `True` | `True` |

`use_local_output=True` 会在重分布后调用 `to_local()`。默认情况下，Colwise 返回普通局部分片，Rowwise 返回普通复制张量。

## 一种常见的配对

假设一维 TP 组中有多个 rank，中间特征均匀切分，两层均采用默认布局。以下只计算 MLP 前向中的集合通信，图中标的是逻辑布局。

```
x (Replicate)
  ──Colwise(w1)──►  Shard(-1)        无通信
  ──activation──►   Shard(-1)        逐元素，无通信
  ──Rowwise(w2)──►  Partial          无通信
  ──redistribute──► Replicate        ← 唯一一次 allreduce
```

Colwise 的输出布局 `Shard(-1)` 恰好等于 Rowwise 的 `desired_input_layouts`，默认衔接处无需重分布。若把完整输入误标为局部分片，默认钩子也不会替你修正。

若改变顺序，是否需要归约或 gather 取决于前后布局及目标输出，不能只根据策略顺序断定通信次数翻倍。

## 三个不对称的地方

**bias 的处理不同。** Colwise 把 bias 随输出维切分；Rowwise 的 bias 采用复制布局。具体算子须保证最终 bias 只贡献一次：如果各 rank 先加完整 bias 再求和，则会错误地得到多倍 bias。当 `addmm` 选用收缩维分片策略时，输出与计算用的偏置均取 `Partial("sum")`。对浮点或复数偏置，每个 rank 使用 $b/p$，跨 $p$ 个 rank 求和后只得到一份 $b$。

**两种 Embedding 都需要复制索引。** Colwise embedding 要求输入 `Replicate()`（切的是 embedding 维，索引要完整）；Rowwise embedding 也要求 `Replicate()`（切的是词表维，每卡拿全部索引查自己那段）。真正的差别是 Rowwise 的 `desired_input_layouts` 会随模块类型在 `_apply` 里动态改写，Colwise 固定为复制布局。

**Rowwise embedding 用的不是普通 Partial。** 词表切分需要 mask 掉不在本地分片的索引，走 `_MaskPartial`（见 [[dtensor-placement]]）。

## 复用 RowwiseParallel 实例

`RowwiseParallel._apply` 会按模块类型重设实例的 `desired_input_layouts`，但注册输入钩子时用 `functools.partial` 绑定了当时的布局元组。后续调用重新赋值不会改写已注册钩子的参数。应按实际输入分别设置 `input_layouts`，已复制的普通 Embedding 索引应传 `RowwiseParallel(input_layouts=Replicate())`，否则默认按末维分片包装并再次收集。
