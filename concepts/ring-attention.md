---
title: Ring Attention（PyTorch CP 实现）
type: concept
created: 2026-07-25
updated: 2026-12-23
tags: [pytorch, context-parallel, attention, sdpa]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L83-L100
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L139-L229
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L253-L314
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L317-L488
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L491-L665
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L927-L956
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L122-L168
---

Ring attention 是 CP 下计算 attention 的方法：Q 固定在本地，按环形顺序访问 world_size 份 KV（含本地），对未被跳过的分片计算局部 SDPA，用 logsumexp 增量合并成全局结果。

[[2026-12-23-pytorch-distributed-source]] 对应的 PyTorch `2.17.0a0` 在 `_attention.py:317-488` 实现 `_templated_ring_attention`。分派表（`:927-956`）让 Flash、memory-efficient 和 cuDNN 三种 SDPA 后端传入各自的 `op`，共用同一套循环。

## 前向主循环（伪代码）

```python
rotater = _create_rotater(group, 2)

for i in range(size):
    if i > 0:
        next_kv = rotater.next_buffer()          # 取出本轮需要的 KV 分片
        key   = next_kv[: key.numel()].reshape(key.shape)
        value = next_kv[key.numel() :].reshape(value.shape)

    if i < (size - 1):
        next_kv = torch.cat([key.flatten(), value.flatten()])
        rotater.exchange_buffers(next_kv)        # 环形转发，或首次 all-gather 后复用缓存

    behavior = _is_causal_behavior(rank, size, i, is_causal)
    if behavior == _CausalBehavior.SKIP:
        continue
    # 根据下文的分块逻辑选择 q、k、v、partial
    out, logsumexp, *rest = op(q, k, v, is_causal=behavior.value, **kwargs)
    sdpa_merger.step(out, logsumexp, partial)
```

K 和 V 拼成一个扁平 buffer，一次交换同时传输二者。默认实现只在首次交换时发起 all-gather，后续从缓存取分片。另一种实现每次把当前 KV 转发给下一个 rank，见 [[allgather-vs-alltoall-kv-rotation]]。

`key`/`value` 在循环前强制 `.contiguous()`，源码 TODO 注明：不做的话 loss 曲线会坏掉，原因未查明（SDPA 本身没这个要求）。

## 因果掩码下的三种块行为

先检查输入。因果模式要求本地 Q、K 的序列长度相同，非因果模式必须关闭均衡。通过检查后，`_is_causal_behavior()` 从上到下按首个命中条件决定第 $i$ 轮的行为。

| 条件 | 行为 |
|---|---|
| `is_causal == False` | `NOT_IS_CAUSAL`，全算 |
| `i == 0` | `IS_CAUSAL`，本地 QKV，带因果掩码 |
| `(rank - i) % world_size < rank` 或启用负载均衡 | `NOT_IS_CAUSAL`，选出的子块无需三角掩码 |
| 其余 | `SKIP`，整块被掩掉，直接 `continue` |

标准因果且未均衡时，rank 0 只计算首轮，最后一个 rank 每轮都要计算。**跳过 SDPA 不会省掉该轮 KV 交换**，因为取数和安排下轮交换发生在 `SKIP` 判断之前。

启用 HeadTail 后，每个 rank 同时持有头块和尾块，对每份远端 KV 都有部分计算要做。此时不会命中 `SKIP`，而是缩小送入 SDPA 的子块。

## 负载均衡下的分块计算

启用 head-tail 均衡后，本地 q/k/v 各自包含**两个对称的块**（头块 + 尾块），拼在一起以便单次 SDPA 调用。循环里据此三分支：

```python
if i == 0 or (not enable_load_balance or not is_causal):
    q, k, v, partial = query, key, value, False        # 本地全部 Q 与本轮全部 KV
elif i <= rank:
    ROUND_ROBIN_CYCLE = 2
    q, k, v, partial = query, key.chunk(2, dim=2)[0], value.chunk(2, dim=2)[0], False
else:
    q, k, v, partial = query.chunk(2, dim=2)[1], key, value, True
```

- `0 < i <= rank`：转来的 KV 只有前半块（头块）被需要，后半块（尾块）在因果序上靠后，丢弃
- `i > rank`：本地 Q 只有后半块（尾块）需要这批 KV，前半块用不上；因为只更新了输出的一部分，`partial=True`

`partial` 传给 `_SDPAMerger`，它用 `_partial_update()` 只把结果写回输出张量对应的那半块。

以长度 8、两 rank 为例，rank 0 的位置是 `[0,1,6,7]`，rank 1 是 `[2,3,4,5]`。首轮各算本地因果注意力。下一轮 rank 0 只算尾部 Q `[6,7]` 对远端全部 KV 的 $2\times4$ 子问题，rank 1 用本地全部 Q 对远端头部 KV `[0,1]` 算 $4\times2$。这两个子问题内部都无需三角掩码。该分支依赖头尾块的布局，不能直接套用任意重排。

## Softmax 合并与反向

`_SDPAMerger` 用每行的 logsumexp 恢复各块归一化权重。设已有结果为 $(O_a,\ell_a)$，新块为 $(O_b,\ell_b)$，则合并公式为

$$
\ell=\log(e^{\ell_a}+e^{\ell_b}),\qquad
O=e^{\ell_a-\ell}O_a+e^{\ell_b-\ell}O_b.
$$

实现用 `sigmoid` 和 `logsigmoid` 的等价形式，避免直接对大数取指数。默认 `convert_to_f32=True`，先把输出和 logsumexp 转成 FP32 合并，最后转回对应数据类型。

反向中，dQ 在本地累加，dK/dV 随对应的 KV 分片累积各 rank 的贡献，并多转最后一跳回到原属 rank。dK/dV 固定使用 `ALL_TO_ALL`，不受 KV 轮转选项影响。

## 相关

- KV 怎么转：[[allgather-vs-alltoall-kv-rotation]]
- 为什么需要头尾配对：[[head-tail-load-balancer]]
- 输入怎么切：[[cp-sequence-sharding]]
- flex_attention 走的是另一条路（allgather 全量 KV，不轮转），见 [[context-parallel]]
