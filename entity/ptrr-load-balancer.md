---
title: _PTRRLoadBalancer
type: entity
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 负载均衡, flex-attention, 调度]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L300-L472
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1232-L1237
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1303-L1328
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/attention/flex_attention.py#L512
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L631-L655
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L662-L725
---

`_PTRRLoadBalancer`（Processing-Time based Round-Robin）在 FlexAttention 中**从 `BlockMask` 估算每个 Q 块的工作量**，再把 Q 块分给各 rank。它不要求标准三角掩码。

对应 [[2026-12-23-pytorch-distributed-source]]，PyTorch `2.17.0a0` 的实现位于 `_load_balancer.py:300-472`。

## 和头尾配对的本质区别

[[head-tail-load-balancer]] 和 [[per-document-head-tail-load-balancer]] 都是**解析式**的——预设掩码是因果三角形，据此推出对称配对能均衡。掩码换成滑窗、前缀 LM 或自定义稀疏形状后，头尾配对不再保证均衡。

PTRR 是**基于块数估算**的：把每个 Q 块要算的 KV 块数当作任务的处理时间，然后做一次贪心调度，不关心掩码为什么长这样。

## 计算量从哪来

```python
non_sparse_kv_num_blocks = (
    kv_num_blocks + full_kv_num_blocks
    if full_kv_num_blocks is not None else kv_num_blocks
)
```

`BlockMask` 里 `kv_num_blocks` 是部分掩码的块数、`full_kv_num_blocks` 是全满的块数，分开统计时二者相加就是该 Q 块行的非空 KV 块数。若未单列全满块，则只取 `kv_num_blocks`。形状 `(B, H, Q_BLK)`，要求 `H == 1`（各 head 掩码一致）。

## PTRR 调度

`ptrr_scheduling(process_time, group_size)` 是个静态方法，本质是**蛇形（boustrophedon）分配**：

```python
num_tasks = process_time.size(0)
_, sorted_desc = torch.sort(process_time, descending=True, stable=True)
sorted_desc_reversed = torch.flip(sorted_desc.view(-1, group_size), dims=[1]).view(-1)
tasks_in_group = torch.where(
    torch.arange(num_tasks, device=process_time.device) // group_size % 2 == 0,
    sorted_desc,               # 偶数轮：正序
    sorted_desc_reversed,      # 奇数轮：逆序
)
tasks_in_group = tasks_in_group.view(-1, group_size).transpose(0, 1)
```

按处理时间降序排好后，每 `group_size` 个任务为一轮，偶数轮正着发、奇数轮倒着发。一轮中拿到最重任务的组，下一轮拿该轮最轻的任务。这个启发式算法不根据各组当前累计负载重新排序，也不保证最优。

docstring 里的例子：16 个任务分 4 组，各组估算负载总和为 45 / 45 / 43 / 47，接近但不完全相等。

最后将每组的块编号升序排列，便于查看掩码。组内排序不改变每个 rank 分到的块集合。

## 块索引展开成 token 索引

`torch.vmap` 对每个样本分别调度。将结果从 `(B, world_size, blocks_per_rank)` 展平成 `(B, num_blocks)` 后，再把块编号展开成序列位置。

```python
indices = torch.arange(
    q_blk_size * ptrr_indices.size(1), device=ptrr_indices.device
).view(-1, q_blk_size)
indices = indices[ptrr_indices].view(B, -1)
```

请求 `restore=True` 时，代码对每行 token 索引做 `argsort`，得到逆排列。

## 约束

- **仅 flex_attention**，因为要 `BlockMask`
- `num_tasks % group_size == 0`，即 Q 块数必须被 world_size 整除，否则 `NotImplementedError`
- `q_blk_size == kv_blk_size`，否则 `AssertionError`（源码注明 "for now only support"）
- `BlockMask` 按接口约定，形状须为 `(B, 1, seq_len, seq_len)` 或 `(1, 1, seq_len, seq_len)`
- 调度单位是输入掩码的 Q 块。默认块大小为 128 个 token，实际取值来自 `block_mask.BLOCK_SIZE`

**CP 重建掩码和 PTRR 调度的条件不同。** 例如两卡、全局 Q 长 512 时，`BLOCK_SIZE=(256, 128)` 可以通过 [[cp-sequence-sharding]] 的掩码重建检查。但 PTRR 需要用同一组块编号重排 Q 和 KV，会在 `_load_balancer.py:459-461` 拒绝这组不相等的块大小。

## 工作量代理与调度示例

本笔记展示的 `kv_num_blocks + full_kv_num_blocks` 是根据 BlockMask 统计的块数代理，不是设备实测耗时。一个部分掩码块和一个全满块在该加法中各计一次；块数相同不保证实际耗时相同。具体分支见 `_load_balancer.py:434-472`。

**根据本笔记调度代码的示意推导**：四个 Q 块、四个 KV 块的代理负载为 `[4,3,2,1]`，分给两个 rank，按降序蛇形分配可得到 rank 0 的块 0、3 和 rank 1 的块 1、2，各自代理和为 5。若每块恰为 128 token，rank 0 对应 token `[0,128)` 和 `[384,512)`，rank 1 对应 `[128,384)`；最终索引仍需按 rank 聚集，才能配合后续连续分片。这里的 5 不是毫秒数或性能保证。

## 相关

- 对比：[[cp-load-balancers]]
- 上游概念：[[context-parallel]]
