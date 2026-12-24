---
title: Ring Attention 的 KV 视图与分块 SDPA 合并验证（CPU）
type: raw
created: 2026-12-23
updated: 2026-12-23
tags: [pytorch, context-parallel, attention, sdpa, 验证]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L139-L229
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L427-L439
  - https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html
---

2026-12-23 在 CPU 上用 PyTorch `2.12.0+cu130` 验证了 KV 的存储共享关系，并对照一次性 SDPA 检查四块 KV 的全部 24 种合并顺序。以下保留验证脚本和标准输出，解读见 [[ring-attention]]。

输入采用单批、单头，每块两个位置，头维度为 2。实验关闭掩码和 dropout，全程使用 FP64，以便观察舍入误差。脚本模拟了源码快照中完整 Q 行的合并公式。它没有调用分布式后端，也没有复现默认 FP32 合并、HeadTail 部分更新或多卡性能。

## 验证脚本

```python
from itertools import permutations
from math import sqrt

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

torch.set_num_threads(1)
print(torch.__version__)


def storage(t):
    return t.untyped_storage().data_ptr()


def block(rows):
    return torch.tensor(rows, dtype=torch.float64).reshape(1, 1, 2, 2)


q = block([[sqrt(2), 0], [0, sqrt(2)]])
keys = [block(x) for x in (
    [[0, 1], [0, -1]], [[1, 0], [0, 1]],
    [[-1, 1], [1, -1]], [[0, 2], [1, 0]],
)]
values = [block(x) for x in (
    [[4, 4], [8, 8]], [[10, 0], [0, 20]],
    [[3, 4], [2, 7]], [[1, 3], [9, 1]],
)]

packed = [torch.cat([k.flatten(), v.flatten()]) for k, v in zip(keys, values)]
k, v = keys[1], values[1]
assert storage(k.flatten()) == storage(k)
assert storage(k.transpose(-2, -1).flatten()) != storage(k)
assert storage(packed[1]) not in (storage(k), storage(v))

# 按 rank 顺序在 CPU 上构造与 all-gather 输出布局相同的张量。
buf = torch.cat(packed)
parts = buf.chunk(4)
print("offsets", [p.storage_offset() for p in parts])
blocks = []
for j, p in enumerate(parts):
    kj = p[:k.numel()].reshape_as(k)
    vj = p[k.numel():].reshape_as(v)
    assert storage(kj) == storage(vj) == storage(buf)
    assert torch.equal(kj, keys[j]) and torch.equal(vj, values[j])
    scores = (q @ kj.transpose(-2, -1)) / sqrt(q.size(-1))
    blocks.append((sdpa(q, kj, vj), scores.logsumexp(dim=-1, keepdim=True)))


def merge(order, trace=False):
    out, lse = blocks[order[0]]
    for i, j in enumerate(order):
        if i:
            new_out, new_lse = blocks[j]
            out = out - torch.sigmoid(new_lse - lse) * (out - new_out)
            lse = lse - torch.nn.functional.logsigmoid(lse - new_lse)
        if trace:
            print(j, [round(x, 4) for x in out[0, 0, 0].tolist()])
    return out


ref = sdpa(q, torch.cat(keys, dim=2), torch.cat(values, dim=2))
merge((1, 0, 3, 2), trace=True)
errors = [(merge(order) - ref).abs().max().item() for order in permutations(range(4))]
print("orders", len(errors), "max_abs_error", max(errors))
assert max(errors) < 1e-12
```

## 标准输出

```text
2.12.0+cu130
offsets [0, 8, 16, 24]
1 [7.3106, 5.3788]
0 [6.8522, 5.5961]
3 [6.8507, 3.997]
2 [5.6847, 4.649]
orders 24 max_abs_error 1.7763568394002505e-15
```
