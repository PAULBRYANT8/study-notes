---
title: _PerDocumentHeadTailLoadBalancer
type: entity
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 负载均衡, 文档掩码]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L176-L297
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L451-L480
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1259-L1328
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L662-L692
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L800-L837
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L1252-L1314
---

`_PerDocumentHeadTailLoadBalancer` 把 [[head-tail-load-balancer]] 的头尾配对**在每篇文档内部**各做一遍，用于多文档打包（document packing）场景。

对应 [[2026-12-23-pytorch-distributed-source]]，PyTorch `2.17.0a0` 的实现位于 `_load_balancer.py:176-297`。

## 适用场景

训练时把多篇短文档拼进一条序列，掩码是分块对角的 document causal mask——每篇文档内部因果，文档之间互不可见：

```
[1, 0, 0, 0 | 0 0 0 0 ...]   doc 0 (len 4)
[1, 1, 0, 0 | ...        ]
[1, 1, 1, 0 | ...        ]
[1, 1, 1, 1 | ...        ]
[0 0 0 0 | 1, 0, ...     ]   doc 1 (len 8)
...
```

全局头尾配对可能跨越文档。文档长度不同时，两块的计算量不再保证互补。

## 算法

对每篇文档独立切成 `2 * world_size` 块并配对，得到 `(world_size, 2 * chunk_length)`——第 r 行是 rank r 在这篇文档里的头块+尾块。然后：

```python
indices_tensor = torch.cat(per_doc_rank_chunks, dim=1).reshape(-1)
```

**沿 dim=1 拼接**是关键：这样所有文档的 rank r 那一行拼在一起，flatten 后是 rank-major 布局，连续切分时 rank r 恰好拿到**每篇文档的头尾片段**。

构造函数接收 `seq_length_per_doc: list[list[int]]`，外层是样本，内层列出该样本中每篇文档的长度。例如令 `lengths = [4, 8]`，传入 `seq_length_per_doc=[lengths]` 即可让整个 batch 共用这两篇文档的长度。`_generate_indices()` 将各行索引堆叠为 `(B, seq_len)`，因此不同样本的总长度必须相同。只传一行时可供整个 batch 共用。

历史提交 `53db8cca157`（#189902）修正了按文档依次展开的布局。[[cp-sequence-sharding]] 在重排后连续切分，若索引先按文档分组，分片边界可能落在某篇文档中间。

## 约束

- **每篇文档**的长度都要能被 `2 * world_size` 整除，不只是总长度。短文档在这里很容易踩线
- 按可见 QK 对数精确均衡的推导针对文档内标准因果、文档间互不可见的掩码
- 多头场景要求各 head 掩码一致

## 混合长度示例与掩码边界

**推导**：两个 rank 打包长度分别为 4 和 8 的文档，全局位置分别为 `[0,1,2,3]` 和 `[4,5,6,7,8,9,10,11]`。每篇文档独立头尾配对后，rank-major 排列为 `[0,3,4,5,10,11, 1,2,6,7,8,9]`。连续切成两份后，每个 rank 从两篇文档分别取得 2、4 个位置；按各文档内的标准因果关系计算，每个 rank 的可见 QK 对数均为 $5+18=23$。

若把同样的逐文档结果按 document-major 排为 `[0,3,1,2,4,5,10,11,6,7,8,9]`，再每 6 个位置切一份，两个 rank 的可见对数分别为 13 和 33。这是索引层的示意。源码的 `test_mixed_length_documents_are_balanced` 另用长度 4 和 12 的两篇文档，断言两个 rank 各有 44 对。

**重排只决定位置归属。** FlexAttention 还需提供包含文档边界的掩码，`_create_cp_block_mask` 将 Q 和 KV 映射回原位置后调用原 `mask_mod`。该版本的 SDPA 环形分支按整个本地分片的前后两半处理，仅设 `is_causal=True` 无法隔离多篇文档。

`test_context_parallel_shard_per_document_balance` 检查切分后的可见对数。当前 `test_cp_flex_attention_document_mask` 比较输出和梯度时覆盖无均衡、全局 HeadTail 和 PTRR，未列入此逐文档策略。上面的短序列示例用于核对排列，实际 FlexAttention 还要满足 Q 块整除条件。

## 相关

- 基础版本：[[head-tail-load-balancer]]
- 对比：[[cp-load-balancers]]
- 同场景的另一选择：[[ptrr-load-balancer]]（flex_attention 时更通用）
