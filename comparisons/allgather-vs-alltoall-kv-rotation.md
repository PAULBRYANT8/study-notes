---
title: CP 中 KV 轮转：allgather vs all-to-all
type: comparison
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 集合通信, 显存]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L242-L314
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L427-L448
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L520-L537
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L635-L658
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1366-L1397
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1719-L1744
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_cp_custom_ops.py#L8-L50
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L198-L219
---

[[ring-attention]] 首轮用本地 KV，后续轮次按环形顺序访问远端分片，PyTorch 提供两种实现，用**显存换通信次数**，默认是 allgather。

在 [[2026-12-23-pytorch-distributed-source]] 对应的 PyTorch `2.17.0a0` 中，私有子包 `torch.distributed.tensor.experimental._context_parallel` 导出 `set_rotate_method`。调用 `set_rotate_method("allgather")` 或 `set_rotate_method("alltoall")` 可切换 SDPA 的 KV 交换方式。

## 对比

| | `_AllToAllRotater` | `_AllGatherRotater`（默认） |
|---|---|---|
| 前向 KV 交换次数（多 rank） | 除末轮外每轮一次，共 `world_size - 1` 次 | **只有第一步一次** |
| 反向重新交换 KV | 同前向，共 `world_size - 1` 次 | 新建 rotater，重新聚合一次 |
| 反向 dK/dV | `world_size` 次环形转发 | 同样执行 `world_size` 次环形转发 |
| rotater 接收缓存 | 1 份 KV 分片 | **全量 KV** |
| 原语 | `permute_tensor(dsts=[1..n-1, 0])` | `all_gather_single(gather_dim=0)` |
| 潜在重叠窗口 | 各次发起后、下次取数前 | 首次发起后、首次取数前 |

表中次数按一次 SDPA 前向和对应反向的逻辑集合通信调用统计。令 CP 组大小为 $W>1$，选 all-to-all 时，前向和反向共 $2(W-1)+W=3W-2$ 次。`test_attention.py:198-219` 在未编译的 all-to-all 分支检查这一计数。选 allgather 时，按源码推导为两次 KV all-gather 和 $W$ 次梯度转发，另行还原输出的通信不计入表内。

## 实现差异

**all-to-all** 是真正的环形轮转，每个 rank 把当前 buffer 发给下一个 rank：

```python
dsts = list(range(1, size)) + [0]
self._buffer = ft_c.permute_tensor(curr_buffer, dsts, self._pg)
```

**allgather** 在第一次调用 `exchange_buffers` 时发起聚合。调用发生在首轮本地 SDPA 之前，下一轮取数时才等待完成。后续每次 `exchange_buffers` 只递增轮次计数。这里的 `gather_dim=0` 是拼接后的一维 KV buffer 的维度。

`next_buffer` 用 `rank - self._idx` 索引全量缓存的等长分片，负数下标会绕回，等价于 `(rank - i) % world_size`。例如四卡时，rank 1 从首轮开始依次使用来源为 `1, 0, 3, 2` 的 KV。两种实现都保持这一次序，才能与因果分支的判断一致。

## 怎么选

**默认 allgather** 需要同时缓存全量 KV。两卡时两种方案都只发起一次前向 KV 通信，超过两卡时 allgather 的调用次数更少。KV 本身也是激活，其占用取决于序列长度、KV 头数、头维度和数据类型。

**KV 大到装不下时换 all-to-all**：比如 KV head 数多、或 CP 与其他并行叠加导致单卡预算紧张。代价是通信次数线性增长，但有机会和当步 SDPA 计算重叠，实际开销未必线性上升。

需要注意 allgather 的缓存开销与本地分片之比会随 `world_size` 增大：全量 KV 的大小是本地分片的 `world_size` 倍。若固定全局序列长度，全量 KV 的大小不随 CP 规模变化。

表格比较的是 rotater 接收缓存。总峰值还受输入、拼接 buffer、输出、工作区、反向保存张量及其生命周期影响。通信与计算的实际重叠程度需要在目标设备测量。

## FlexAttention 单独聚合 K 和 V

`_ContextParallel.flex_input_fn` 保留本地 Q，调用 `flex_cp_allgather` 沿序列维分别对 K、V 执行一次 all-gather。其反向沿同一维分别对 dK、dV 执行求和的 reduce-scatter。该路径没有 SDPA 的逐块循环，也不受 `set_rotate_method` 控制。局部 Q 对全局 KV 的位置映射见 [[cp-sequence-sharding]]。
