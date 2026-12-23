---
title: SequenceParallel
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, layernorm, 显存]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L340-L364
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L379-L432
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L554-L567
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/parameter.py#L42-L67
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1336-L1421
---

`SequenceParallel` 是处理 LayerNorm、Dropout 和兼容 RMSNorm 的 TP 策略。**参数采用复制布局，激活沿序列维切分**，每个 rank 只需保存相应的序列片段。

实现见 PyTorch `2.17.0a0`（`1b239e6a4a8`）的 `torch/distributed/tensor/parallel/style.py:340-440`。出自论文 [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)。

## 解决什么问题

常见 TP 配置下，前一层 Rowwise 将输出归约为 `Replicate`，LayerNorm 沿用这份复制布局——于是每张卡都要存一份完整的 `(batch, seq, hidden)`。序列一长，这部分 activation 就成了显存大头，而且它是纯冗余的。

SequenceParallel 让这些层可以处理按序列维分片的输入。与 [[rowwise-parallel]] 的 `Shard(1)` 输出衔接时，可减少这些层中完整复制的 activation；其他模块或后续布局转换是否仍需要完整副本，取决于具体链路。

**通信与显存的权衡**：在常见环形集合通信模型和合适的布局衔接下，一次 all-reduce 可与 reduce-scatter 加 all-gather 作理论字节量比较，序列分片可减少部分层的复制激活。实际通信算法、额外布局转换和重叠情况不同，不能据此保证总通信量或耗时下降。

## 行为

| | 值 |
|---|---|
| `sequence_dim` | 默认 `1`，即 `(batch, seq, hidden)` |
| 参数 | `Replicate()` |
| 输入 | 重分布到 `Shard(sequence_dim)` |
| 输出 | 兼容算子保持 `Shard(sequence_dim)`，输出钩子不额外重分布 |
| `use_local_output` | **`False`**（与 Colwise/Rowwise 相反） |

输入处理分两种情况：传进来是 `DTensor` 且布局不对 → `redistribute`；传进来是普通 `Tensor` → **假定已经切好**，直接 `from_local` 打标签，不校验。

当输出交给 [[colwise-parallel]] 时，可显式设置 `ColwiseParallel(input_layouts=Shard(1))`，或在上层容器用 [[prepare-module-input-output]] 先转成复制布局。即使输入是 DTensor，Colwise 的钩子仍按声明决定是否重分布。

## 参数复制用的是 from_local，不是 distribute_tensor

```python
# simple replication with fixed ones_ init from LayerNorm/RMSNorm, which allow
# us to simply just use from_local
replicated_param = torch.nn.Parameter(
    DTensor.from_local(param, device_mesh, [Replicate()], run_check=False)
)
```

此处 `run_check=False` 不会在 rank 间广播或校验参数值。LayerNorm 的默认权重为 1、偏置为 0，通常各卡天然相同。自定义初始化或加载检查点后也必须保证一致。若一个 rank 的权重全为 1，另一个全为 2，声明为 `Replicate()` 仍会让各自的序列片段使用不同的缩放值。

**冻结参数要复查。** `style.py:396-399` 构造 `nn.Parameter` 时没有传入原参数的 `requires_grad`，而 `torch/nn/parameter.py:51-67` 默认设为 `True`。先冻结再应用这一策略可能重新启用梯度，应在并行化后核对冻结标记。Colwise 和 Rowwise 则显式保留原值。

## 支持的模块

`nn.LayerNorm`、`nn.Dropout`，以及 RMSNorm 的 Python 实现。必须保证归一化维度不包含切开的序列维，例如对 `[B,S,H]` 使用 `nn.LayerNorm(H)`。若改为 `nn.LayerNorm((S,H))`，每个位置依赖整段序列，不能按上述局部计算推断通信量。

## 与 CP 的区别

两者都沿序列维切 activation，但目的完全不同：

- SequenceParallel 在 TP 组上切分激活，作用范围是 norm/dropout 这类层，进入需要复制输入的 Colwise Linear 前通常要 all_gather
- [[context-parallel]] 是**独立的并行维度**，本地 Q 保持序列分片，跨分片依赖可通过 ring attention 或聚合全量 KV 处理

详见 [[tp-vs-cp-sharding]]。

## 相关

- 配合使用：[[rowwise-parallel]]（output_layouts 改 `Shard(1)`）、[[prepare-module-input-output]]
- 上层机制：[[tp-module-sharding]]
