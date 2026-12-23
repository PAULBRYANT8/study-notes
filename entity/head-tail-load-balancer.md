---
title: _HeadTailLoadBalancer
type: entity
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 负载均衡]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L87-L173
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L475-L483
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L401-L406
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1475-L1484
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1602-L1614
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L766-L796
---

`_HeadTailLoadBalancer` 把序列切成 `2 * world_size` 个等长块，让每个 rank 各拿一个靠前的块和一个对称靠后的块。上下文管理器满足条件时默认使用它，`_context_parallel_shard` 则需显式传入。

对应 [[2026-12-23-pytorch-distributed-source]]，PyTorch `2.17.0a0` 的实现位于 `_load_balancer.py:87-173`，默认工厂位于 `:475-483`。

## 问题

因果掩码下，Q 在序列越靠后需要算的 KV 越多。按原始顺序等分给 2 个 rank，掩码矩阵的 1 的个数是这样分的：

```
        [1, 0, 0, 0, 0, 0, 0, 0]
        [1, 1, 0, 0, 0, 0, 0, 0]
        [1, 1, 1, 0, 0, 0, 0, 0]   rank 0   ← 10 个 1
        [1, 1, 1, 1, 0, 0, 0, 0]
        ------------------------
        [1, 1, 1, 1, 1, 0, 0, 0]
        [1, 1, 1, 1, 1, 1, 0, 0]   rank 1   ← 26 个 1
        [1, 1, 1, 1, 1, 1, 1, 0]
        [1, 1, 1, 1, 1, 1, 1, 1]
```

按有效 QK 对数估算，rank 1 的工作量是 rank 0 的 2.6 倍，实际耗时还受内核实现影响。

## 算法

配对第 `r` 块和第 `2*world_size - 1 - r` 块：

```python
chunk_size = seq_length // (world_size * 2)
indices = torch.arange(seq_length).view(world_size * 2, chunk_size)
head_idx = torch.arange(world_size)
tail_idx = 2 * world_size - 1 - head_idx
paired = torch.stack([indices[head_idx], indices[tail_idx]], dim=1)
all_indices = paired.reshape(1, -1)  # batch 内共享一行索引
```

`seq_length=8, world_size=2` 时，唯一一行是 `[0, 1, 6, 7, 2, 3, 4, 5]`：rank 0 拿 `{0,1,6,7}`，rank 1 拿 `{2,3,4,5}`。重排后掩码矩阵每个 rank 各 18 个 1，完全均衡。

> 已核对 `_load_balancer.py:132-173`。docstring 示例为 `[0, 7, 1, 6, 2, 5, 3, 4]`，代码按整块拼接，实际索引行是 `[0, 1, 6, 7, 2, 3, 4, 5]`。

**为什么块内顺序也重要？** 序列长 8、两个 rank 时，rank 0 的代码输出是 `[0, 1, 6, 7]`。若改成相同位置集合但顺序不同的 `[0, 7, 1, 6]`，仍对本地 Q/K 使用普通下三角掩码，原位置 7 的 Q 只能看到局部前两项 0 和 7，却遗漏本应可见的位置 1 和 6。位置集合和可见对数统计相同，并不说明它们可沿用同一种局部掩码和半块处理逻辑直接互换。

**均衡的量（数学推导）**：令序列长度为 $L$、rank 数为 $W$，小块长度 $c=L/(2W)$。在标准单文档因果掩码下，每个头位置和对称尾位置的可见 K 数之和为 $L+1$，每个 rank 的可见 QK 对数为 $c(L+1)=L(L+1)/(2W)$。例如 $L=8$、$W=2$ 时各为 18；这不代表 kernel 或端到端耗时一定相等。

## 约束

- `seq_length % (world_size * 2) == 0`，否则 `AssertionError`
- 返回形状固定为 `(1, seq_len)`——batch 内所有样本用同一套重排（因为只依赖序列长度）
- SDPA 的 `_templated_ring_attention` 在 `is_causal=False` 且启用均衡时抛 `RuntimeError`。FlexAttention 可按原掩码重建可见性，但对其他掩码形状不保证精确均衡

## 默认启用条件

```python
def _create_default_load_balancer(seq_length, world_size, device):
    if _cp_options.enable_load_balance and seq_length % (world_size * 2) == 0:
        return _HeadTailLoadBalancer(seq_length, world_size, device)
    else:
        return None
```

`context_parallel` 根据第一个 buffer 的序列长度调用此工厂。如果条件不满足，直接按原顺序切分。显式创建 HeadTail 时，整除检查发生在生成索引阶段。

## 相关

- 变体：[[per-document-head-tail-load-balancer]]
- 对比：[[cp-load-balancers]]
- 重排之后怎么用：[[ring-attention]]
