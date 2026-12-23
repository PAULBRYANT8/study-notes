---
title: Context Parallel (CP)
type: concept
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, 分布式, 长序列, attention]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/__init__.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/__init__.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L401-L406
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1166-L1237
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1336-L1434
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1442-L1632
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L475-L483
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L153-L189
---

Context Parallel（上下文并行，CP）是**沿序列维度**切分张量的并行方式：每个 rank 持有一部分序列位置，attention 通过 rank 间交换 KV 来补全全局依赖。

它解决的是长序列训练时激活值显存爆炸的问题。和其他并行方式的切分轴不同：DP 切 batch、[[tensor-parallel]] 切权重、PP 切层，CP 切的是 sequence。逐项对照见 [[tp-vs-cp-sharding]]。

## 为什么 attention 特殊

常见 Transformer 中，按隐藏维归一化的 LayerNorm、逐 token MLP 和逐点激活可在本地计算。attention 的每个 Q 则需要访问掩码允许的 KV，其中可能包含远端分片。SDPA 路径按环形顺序逐块计算，可先 all-gather 也可逐轮转发。flex 路径直接收集全量 KV，见 [[ring-attention]]。

## PyTorch 的两种入口

本文按 [[2026-12-23-pytorch-distributed-source]] 中的 PyTorch `2.17.0a0`（`1b239e6a4a8`）说明。`torch.distributed.tensor.experimental` 顶层公开导出的 CP 入口是 `context_parallel`，文档将它标为 prototype。其余接口从私有子包 `experimental._context_parallel` 导入。

| | 上下文管理器 `context_parallel` | 模块包装 `_ContextParallel` |
|---|---|---|
| 切分 | 原地切分 `buffers`，用 `buffer_seq_dims` 指定维度 | `_context_parallel_shard(mesh, buffers, seq_dims, load_balancer=None)` 返回分片 |
| 均衡 | 开关开启且总长可被 `2 * world_size` 整除时选择 HeadTail | 需显式传均衡器，否则关闭均衡 |
| 注意力 | 临时替换 `F.scaled_dot_product_attention` 并启用 CP 分派 | `parallelize_module` 注册 SDPA 或 FlexAttention 钩子 |
| 还原 | 退出时恢复原始输入，跳过 `no_restore_buffers` 指定的项 | 如需完整输出，用 `context_parallel_unshard` 聚合和逆排张量 |

上下文管理器适合模型输入等普通张量，不能传 `nn.Parameter`。进入上下文前缓存的 SDPA 函数引用可能绕过替换。退出时恢复的是预先保存的输入副本，计算产生的分片输出仍需单独处理。

模块路径中，`_context_parallel_shard` 会设置 `MODULE_WRAPPER` 模式，但只负责切数据。源码测试在 SDPA 前另调 `_enable_context_parallel_dispatcher()`，完成前向和所需反向后再调 `_disable_context_parallel_dispatcher()`。FlexAttention 的前置钩子直接收集 K、V，调用模型时还要传入匹配的局部 `BlockMask`。具体位置见 [[how-does-pytorch-cp-shard-sequences]]。

## 全局配置

`_cp_options`（`_ContextParallelOptions` 的单例）：

| 字段 | 默认值 | 含义 |
|---|---|---|
| `convert_to_f32` | `True` | 合并输出、logsumexp 和累积梯度时使用 FP32，减小舍入误差 |
| `enable_load_balance` | `True` | 是否做重排 |
| `rotate_method` | `ALL_GATHER` | KV 轮转方式，见 [[allgather-vs-alltoall-kv-rotation]] |

`enable_load_balance` 的初值不能用来判断本次调用会不会重排。两种入口会修改全局配置，详见 [[cp-sequence-sharding]]。

## 约束与显存边界

- [[cp-load-balancers]] 区分按整条序列、逐文档和按 Q 块调度的整除条件。均衡索引没有 head 维，各 head 共用同一位置排列。
- [[ring-attention]] 的因果模式要求本地 Q、K 序列长度相同。若启用负载均衡却设置 `is_causal=False`，SDPA 环形路径抛出 `RuntimeError`。
- FlexAttention 重建局部掩码时保留输入的 `(Q_BLOCK_SIZE, KV_BLOCK_SIZE)`。全局 Q 长度必须能被 `world_size * Q_BLOCK_SIZE` 整除，[[ptrr-load-balancer]] 另要求两个块大小相等。

变长文档打包时，各 rank 即使分到同样多的 token，面对的因果注意力工作量也可能不同。[[wlb-llm|WLB-LLM]] 将逐文档切分与微批次打包一起评估，图 12 对比了不同粒度的切分策略。

**形状推导**：假设 Q/K/V 初始均为 `[B,H,512,D]`，两 rank 平分序列，本地 Q 为 `[B,H,256,D]`。若采用 [[allgather-vs-alltoall-kv-rotation]] 所述的 flex 全量 KV 路径，聚合后的 K/V 为 `[B,H,512,D]`。所以输入按序列分片，不意味着 attention 的全部中间缓存按两卡等比例缩小；实际峰值内存需要测量。
