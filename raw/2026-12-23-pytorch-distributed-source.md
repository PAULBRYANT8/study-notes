---
title: PyTorch 2.17.0a0 本地源码快照索引（DTensor、TP 与 CP）
type: raw
created: 2026-12-23
updated: 2026-12-23
tags: [pytorch, dtensor, tensor-parallel, context-parallel, 源码]
sources:
  - https://github.com/pytorch/pytorch/tree/1b239e6a4a811e274c936efae0c6902c534a4757
  - "[[2026-07-25-pytorch-cp-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
---

2026-12-23 从本地 PyTorch 仓库的 Git 对象读取下列文件。下方行号和摘录固定到同一个提交，旧快照保留在 [[2026-07-25-pytorch-cp-source]] 和 [[2026-07-26-pytorch-tp-source]]。

```text
1b239e6a4a811e274c936efae0c6902c534a4757
2026-12-23 06:18:07 +0000
[inductor] fix cpu codegen for flex attention (#208464)
version.txt = 2.17.0a0
```

## 源码定位

| 模块 | 文件与行号 |
|---|---|
| TP 接口状态 | [`docs/source/distributed/tensor.parallel.md:5–13`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L5-L13) |
| 按模块应用策略 | [`torch/distributed/tensor/parallel/api.py:75–141`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L75-L141) |
| 列切和行切 | [`torch/distributed/tensor/parallel/style.py:83–329`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L83-L329) |
| 序列并行及输入输出策略 | [`torch/distributed/tensor/parallel/style.py:340–824`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L340-L824) |
| 分片交叉熵的反向 | [`torch/distributed/tensor/parallel/loss.py:451–518`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L451-L518) |
| Inductor 通信融合 | [`torch/_inductor/fx_passes/micro_pipeline_tp.py:1354–1388`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L1354-L1388) |
| DTensor 布局转换 | [`torch/distributed/tensor/_api.py:737–815`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L737-L815) |
| DTensor 分片与补零 | [`torch/distributed/tensor/placement_types.py:616–661`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L616-L661) |
| DTensor 重分布执行分支 | [`torch/distributed/tensor/_redistribute.py:1807–1905`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_redistribute.py#L1807-L1905) |
| CP 普通张量与掩码 | [`torch/distributed/tensor/experimental/_context_parallel/_attention.py:1110–1182`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1110-L1182) |
| CP 局部掩码 | [`torch/distributed/tensor/experimental/_context_parallel/_attention.py:1232–1326`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1232-L1326) |
| CP 切分入口 | [`torch/distributed/tensor/experimental/_context_parallel/_attention.py:1442–1519`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1442-L1519) |
| CP 三种负载均衡策略及默认工厂 | [`torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py:87–483`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L87-L483) |
| 分片转部分和的测试 | [`test/distributed/tensor/test_redistribute.py:119–178`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_redistribute.py#L119-L178) |
| 交叉熵测试 | [`test/distributed/tensor/parallel/test_tp_examples.py:517–563`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/parallel/test_tp_examples.py#L517-L563) |
| 非方形掩码块测试 | [`test/distributed/tensor/test_attention.py:631–655`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L631-L655) |

## 关键源码摘录

[`torch/distributed/tensor/_api.py:745–752`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L745-L752)

```text
        6. ``Shard(dim)`` -> ``Partial("sum")``: local zero-filling. This
           explicit-only conversion materializes a global-shape local tensor
           on every rank and does not communicate.

        Of conversions to ``Partial``, this public API supports only
        ``Shard(dim)`` -> ``Partial("sum")``. Each rank places its local shard
        at the corresponding offset in a zero-filled logical-shape tensor, so
        summing across ranks reconstructs the original logical tensor.
```

[`torch/distributed/tensor/parallel/loss.py:491–495`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L491-L495)

```python
        grad_input_t = grad_input.movedim(channel_dim, -1)
        intermidate_shape = grad_input_t.shape
        grad_input_2d = grad_input_t.reshape(-1, x.shape[channel_dim])
        grad_input_2d[arange_1d, masked_safe_target] = grad_update
        grad_input = grad_input_2d.view(intermidate_shape).movedim(-1, channel_dim)
```

[`torch/distributed/tensor/experimental/_context_parallel/_attention.py:1232–1237`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1232-L1237)

```python
    q_block_size = BLOCK_SIZE[0]
    if Q_LEN % (device_mesh.size() * q_block_size) != 0:
        raise NotImplementedError(
            f"Q_LEN {Q_LEN} is not divisible by CP mesh world size {device_mesh.size()} * "
            f"Q_BLOCK_SIZE {q_block_size}. This is not supported yet. "
        )
```

[`torch/distributed/tensor/experimental/_context_parallel/_attention.py:1491–1499`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1491-L1499)

```python
    # Treat BlockMask as an atomic leaf. A BlockMask carries one seq_dim entry.
    # Callers such as TorchTitan's graph_trainer register BlockMask as a pytree
    # node so make_fx can trace through the mask; without is_leaf that
    # registration would make tree_flatten explode each BlockMask into its
    # component tensors and break the seq_dims count match below.
    flat_buffers, spec = tree_flatten(
        buffers, is_leaf=lambda x: isinstance(x, BlockMask)
    )
    flat_seq_dims, _ = tree_flatten(seq_dims)
```
