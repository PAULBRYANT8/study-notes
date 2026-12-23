---
title: CP 三种负载均衡策略对比
type: comparison
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, 负载均衡]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L12-L84
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L155-L173
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L253-L297
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L343-L372
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L435-L483
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L401-L472
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1232-L1237
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L631-L725
---

单文档因果掩码可用 [[head-tail-load-balancer]]。多文档打包可配合文档掩码使用 [[per-document-head-tail-load-balancer]]。FlexAttention 还可用 [[ptrr-load-balancer]] 按掩码块数估算负载。

[[2026-12-23-pytorch-distributed-source]] 对应的 PyTorch `2.17.0a0` 中，三者都实现 `_LoadBalancer._generate_indices(restore=False)`，返回 `(1, seq_len)` 或 `(B, seq_len)` 的重排索引，被 [[cp-sequence-sharding]] 统一消费。

## 对比

设 $W$ 为 CP 组大小，$L$ 为总序列长度，$L_d$ 为文档 $d$ 的长度。三种均衡器均要求各 head 共用掩码，PTRR 的输入掩码应只有一个 head 维切片（`H=1`）。

| | HeadTail | PerDocumentHeadTail | PTRR |
|---|---|---|---|
| 原理 | 解析式：头尾对称配对 | 解析式：每文档内配对 | 估算式：按 BlockMask 块数估算工作量后调度 |
| 适用掩码 | 标准单文档因果 | 文档块对角因果 | 满足下列条件的自定义 BlockMask |
| 后端 | SDPA + flex | flex 配合文档掩码 | **仅 flex_attention** |
| 分配单位 | 长度为 $L/(2W)$ 的头尾块 | 文档内长度为 $L_d/(2W)$ 的头尾块 | Q 块，取输入掩码的块大小 |
| 索引生成条件 | $L$ 可被 $2W$ 整除 | **每篇文档**的 $L_d$ 可被 $2W$ 整除 | Q 块数可被 $W$ 整除，且 Q、KV 块大小相等 |
| 均衡质量 | 精确（因果下恰好互补） | 精确（每文档内） | 近似（贪心，docstring 示例 45/45/43/47） |
| 是否默认 | `context_parallel` 满足条件时 | 否，须显式传入 | 否，须显式传入 |
| 索引 batch 维 | 恒为 1 | 1 或 B | 1 或 B |

## 选择顺序

1. **先看入口。** `_context_parallel_shard` 不传均衡器就关闭重排。上下文管理器 `context_parallel` 仅在开关开启且总长度满足要求时自动选择 HeadTail，否则默认工厂返回 `None`。
2. **再看掩码。** 标准因果可用 HeadTail。文档打包且每篇长度都满足条件时，可逐文档配对。若文档长度不满足，或使用滑窗、前缀 LM 等掩码，FlexAttention 可考虑 PTRR 或不重排。
3. **最后检查后端。** SDPA 环形路径启用均衡时要求 `is_causal=True`，按整个本地分片的前后两半处理，无法靠该开关表示文档隔离。FlexAttention 通过 `mask_mod` 表达可见性，需另行检查块大小。

前两种策略精确均衡的是相应因果掩码下的可见 QK 对数。PTRR 尝试均衡非空 KV 块数，可能恰好平分，也可能留下差距。两种计数都不能直接预测耗时。

## 通过一层检查，仍可能在下一层失败

- 两卡、总长 128，HeadTail 的长度条件成立。若使用默认 Q 块大小 128，局部 Q 只有 64 个位置，无法组成完整块。重建掩码时 `_create_cp_block_mask` 抛出 `NotImplementedError`。若改用 PTRR，全局只有一个 Q 块，调度时就会因无法平分给两卡而报错。
- 两卡、总长 512，`BLOCK_SIZE=(256, 128)` 时，每卡恰好一个 Q 块。无均衡时可保留该块大小并重建局部掩码，但 PTRR 还要求 Q 和 KV 块大小一致，会抛出 `AssertionError`。

前者对应 `test_attention.py:694-725` 的短序列测试，后者的无均衡路径见 `test_cp_flex_attention_preserves_block_size`。
