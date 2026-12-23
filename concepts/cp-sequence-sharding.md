---
title: CP 序列切分流程
type: concept
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 分片, dtensor]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1074-L1182
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1185-L1328
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1399-L1434
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1442-L1519
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1636-L1716
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L162-L178
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L631-L655
---

PyTorch CP 对普通张量**先按需重排，再沿序列维连续分片**。对 FlexAttention 的 `BlockMask`，它重建局部 Q 对全局 KV 的掩码。

在 [[2026-12-23-pytorch-distributed-source]] 对应的 `2.17.0a0`（`1b239e6a4a8`）中，`context_parallel` 和 `_context_parallel_shard` 共用 `_context_parallel_buffers`（`_attention.py:1074-1182`）。只有后者的输入容器支持 `BlockMask`。

## 普通张量的切分流程

### 1. 生成重排索引

```python
load_balance_indices = load_balancer._generate_indices() if load_balancer else None
```

形状必须是 `(1, seq_len)`（batch 内策略一致）或 `(B, seq_len)`（batch 内不同）。`load_balancer is None` 表示不重排，直接分片。

### 2. 重排

按 `seq_dim` 分两条路径：

- **`seq_dim == 0`**（形如 `[seq_len]` 或 `[seq_len, ...]`）：`torch.index_select(buffer, 0, indices[0])`
- **`seq_dim > 0`**：把 `(B, seq_len)` 的索引 unsqueeze 到与 buffer 同维、expand 到同形，然后 `torch.gather(buffer, seq_dim, indices)`

`seq_dim == 0` 时，代码把数据 batch 数视为 1，多行索引会触发 `ValueError`。`seq_dim > 0` 时默认第 0 维是 batch，单行索引会扩展到整个 batch，多行索引的行数必须等于 batch 大小。

### 3. 切分

```python
distribute_tensor(buffer, mesh, [Shard(seq_dim)], src_data_rank=None).to_local()
```

借 [[dtensor-placement]] 的 `Shard` 切分后立即 `to_local()`，此处返回本地张量。`src_data_rank=None` 表示各 rank 从自己的完整输入切片，不先广播。因此各 rank 要使用一致的输入和重排策略，本地设备检查无法验证这一点。后续 SDPA 的 `sdpa_input_fn` 仍可用 `DTensor.from_local` 包装输入，`sdpa_output_fn` 再转回本地张量。

## BlockMask 如何重建

在 `_context_parallel_shard` 中，`tree_flatten` 始终把一个 `BlockMask` 当作一个叶子。即使调用方为追踪注册了它的 pytree 展开规则，`seq_dims` 仍只需给这个掩码留一个位置。该位置的数值不参与切分。例如 `[q, k, v, block_mask]` 可配 `[2, 2, 2, 2]`，其中 Q/K/V 的形状为 `[B,H,S,D]`。

`_create_cp_block_mask`（`_attention.py:1185-1328`）沿用输入的 `BLOCK_SIZE=(Q_BLOCK_SIZE, KV_BLOCK_SIZE)`，先检查 `Q_LEN % (world_size * Q_BLOCK_SIZE) == 0`。若不成立则抛出 `NotImplementedError`。[[2026-07-25-pytorch-cp-source]] 对应版本曾在 CP 内部改用默认块大小，当前实现已保留自定义块大小。

以 `test_cp_flex_attention_preserves_block_size` 为例，两卡、Q 和 KV 均长 512、块大小 `(256, 128)`，不做重排时每卡只保留一行 Q 块，掩码的列维仍对应四个 KV 块，是否可见取决于原始因果掩码。这个测试没有启用 [[ptrr-load-balancer]]，后者仍要求 Q 和 KV 的块大小相等。

重建时，先将 rank $r$ 上的局部 Q 位置 $i$ 映射为 $rL_{\mathrm{local}}+i$，其中 $L_{\mathrm{local}}$ 是本地 Q 长度。聚合后的 KV 位置 $j$ 已是全局下标，无需再加偏移。若重排表为 $P$，原始 `mask_mod` 接收到的位置为 $P[rL_{\mathrm{local}}+i]$ 和 $P[j]$。没有重排时直接使用这两个全局下标。

所有样本共用一行索引时，掩码子图改用 `squeeze(0)` 去掉单例 batch 维，避免功能化 `make_fx` 追踪把常量索引捕获为 `FunctionalTensor`，导致后续 Inductor 重新追踪失败。普通张量的 `seq_dim == 0` 分支仍用 `indices[0]`。

## Sharding contract

这是整套设计的核心约定，写在 `_LoadBalancer` 的 docstring 里：

> 重排之后 CP 用 `Shard(seq_dim)` 切分，遵循 `torch.chunk` 语义——序列被切成 world_size 段**连续等长**的块，第 r 块归 rank r。因此 `rearrange_idx` 的布局必须让每个连续块自身是均衡的，即**按 rank 聚集（rank-major）**，不能按任何其他轴（比如 document）交错。

上述等长约定以序列长度可被 rank 数整除为前提。`Shard` 本身允许末尾分片较短甚至为空，但这不保证环形传输或还原支持不等长分片。均衡器通过 `_generate_indices()` 决定每个连续分片对应哪些原始位置。

commit `53db8cca157` 修的就是违反这条约定的 bug：per-document 均衡器原本按 document-major 排布，导致切割线落在文档中间，文档长度不齐时负载失衡。

## 还原与全局状态

`context_parallel_unshard`（`_attention.py:1636-1716`）处理张量列表。它先用 `all_gather_single` 沿各自的序列维按 rank 拼接，再用均衡器的 `_generate_indices(restore=True)` 逐样本逆排。对单行排列 $P$，逆排列是 $P$ 的 `argsort`。没有重排时只需聚合。

**切分和还原应使用相同的均衡策略。** `_context_parallel_shard` 会按是否显式传入均衡器改写全局 `_cp_options.enable_load_balance`，调用结束后不恢复。还原时若省略均衡器，代码会根据全局开关和推算的总长度尝试创建默认 HeadTail。它无法推断自定义重排，可能静默错序或触发形状错误。上下文管理器 `context_parallel` 退出时则恢复原来的均衡开关。

**共享位置向量要注意 batch 维。** 切分允许一维 `[S]` 张量使用 `seq_dim=0`，但有重排时，还原代码逐个访问 `unsharded_b[i]` 并沿 `dim - 1` 逆排，假设第 0 维是 batch。若需要逆排共享位置向量，可先改为 `[1,S]` 并按 `seq_dim=1` 处理。

## 相关

- 重排索引怎么算：[[cp-load-balancers]]
- 切完之后 attention 怎么算：[[ring-attention]]
- 上层概念：[[context-parallel]]
