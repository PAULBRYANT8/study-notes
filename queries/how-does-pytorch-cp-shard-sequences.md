---
title: PyTorch 的 CP 是怎么切分序列的？
type: query
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 分片]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/__init__.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/__init__.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_attention.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L162-L178
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1074-L1182
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1185-L1328
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1336-L1519
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1541-L1716
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L153-L189
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L574-L611
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L631-L655
---

**PyTorch CP 对普通张量先按需重排序列，再按 `torch.chunk` 语义连续分片。** 长度可被 `world_size` 整除时，每个 rank 拿到等长的一段。使用重排时，注意力掩码和输出还原都要与位置映射一致。

以下以 [[2026-12-23-pytorch-distributed-source]] 的 PyTorch `2.17.0a0`（`1b239e6a4a8`）为准。[[2026-07-25-pytorch-cp-source]] 保留较早版本的摘录。

## 切分示例

设 `q, k, v` 是每个 rank 上内容相同、形状为 `[B,H,S,D]` 且无需梯度的普通输入张量，`mesh` 是一维 CP mesh。以下只演示切分和还原，要求 `S` 能被 `2 * mesh.size()` 整除。

```python
from torch.distributed.tensor.experimental._context_parallel import (
    _HeadTailLoadBalancer,
    _context_parallel_shard,
    context_parallel_unshard,
)

lb = _HeadTailLoadBalancer(q.size(2), mesh.size(), q.device)
q_local, k_local, v_local = _context_parallel_shard(
    mesh, [q, k, v], [2, 2, 2], load_balancer=lb
)
(q_restored,) = context_parallel_unshard(
    mesh, [q_local], [2], load_balancer=lb
)
```

在 mesh 和分片维度固定时，负载均衡器用 `_generate_indices()` 决定各 rank 分到哪些原始位置。`_LoadBalancer` 文档中的 “Sharding contract” 要求索引采用 **rank-major** 布局，即按 rank 顺序拼接各自的位置列表。详见 [[cp-sequence-sharding]]。

## 为什么要重排

标准因果掩码下，越靠后的 Q 能看到越多的 K。把 8 个查询位置连续等分给两卡，前后两段分别有 10 和 26 个有效 QK 对。头尾配对可以让两段各有 18 对。实际耗时还取决于内核能跳过多少被遮挡的计算。三种策略见 [[cp-load-balancers]]。

## 源码入口

下表的行号都指 `torch/distributed/tensor/experimental/_context_parallel/` 中的文件。上一级目录的 `_attention.py` 仅负责兼容旧导入。

| 环节 | 关键行为 | 源码 |
|---|---|---|
| 入口 | `_context_parallel_shard` 返回分片，`context_parallel` 在上下文内原地切分 | `_attention.py:1442`、`:1541` |
| 均衡 | 生成按 rank 排列的索引或其逆排列 | `_load_balancer.py:87-472` |
| 普通张量 | 可选重排，随后 `distribute_tensor(..., [Shard(seq_dim)], src_data_rank=None).to_local()` | `_attention.py:1074-1182` |
| FlexAttention 掩码 | `_create_cp_block_mask` 重建局部 Q 对全局 KV 的掩码 | `_attention.py:1185-1328` |
| 注意力 | SDPA 逐块计算，FlexAttention 的前置钩子收集全量 KV | `_attention.py:317-488`、`:1366-1397` |
| 还原 | `context_parallel_unshard` 先聚合张量，再按需逆排 | `_attention.py:1636-1716` |

切分不会自动替换 attention 模块。模块路径用 `parallelize_module` 注册 `_ContextParallel`，其中 SDPA 还需启用 CP 分派器。SDPA 输入钩子把本地张量包装为 DTensor，输出钩子再转回本地张量。具体区别见 [[context-parallel]] 和 [[tp-vs-cp-sharding]]。

## 值得记住的三个坑

1. **自定义重排时，shard 和 unshard 应传入相同策略。** `_context_parallel_shard` 会隐式改写全局 `_cp_options.enable_load_balance`，`context_parallel_unshard` 在没传参时又去读它。错配可能静默错序，也可能触发形状检查。
2. **两个入口的默认行为不同。** `_context_parallel_shard` 不传均衡器即关闭重排。上下文管理器在均衡开关开启且总长度可被 `2 * world_size` 整除时自动使用 HeadTail。显式传入 HeadTail 时，长度不符合要求会在生成索引时报错。
3. **一个 `BlockMask` 仍占用一个 `seq_dims` 位置。** 该位置的数值会被忽略。新实现保留原掩码的 Q、KV 块大小，检查 `Q_LEN % (world_size * Q_BLOCK_SIZE) == 0`。PTRR 另要求两个块大小相同。

## 一个从重排到还原的例子

按 [[head-tail-load-balancer]] 的索引规则推导，长度 8、两 rank 的重排索引为 `[0,1,6,7,2,3,4,5]`。在重排后的序列中连续切成前四项和后四项，rank 0 对应原位置 `[0,1,6,7]`，rank 1 对应 `[2,3,4,5]`。因此“连续切分”说的是重排后的排列，不等于各 rank 持有原始序列的连续位置。

按 rank 顺序拼接后仍是重排顺序。这个例子的逆排列为 `[0,1,4,5,6,7,2,3]`，用它对聚合结果再索引就能恢复原序列。重排决定位置归属，还必须配合正确的因果或文档掩码，不能单凭重排保证任意 attention 语义。

## 相关

[[context-parallel]] · [[cp-sequence-sharding]] · [[ring-attention]] · [[cp-load-balancers]] · [[allgather-vs-alltoall-kv-rotation]]
