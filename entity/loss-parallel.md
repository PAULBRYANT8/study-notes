---
title: loss_parallel
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, 损失函数, 显存]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L30-L118
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L126-L168
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L197-L221
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L305-L346
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L360-L408
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L464-L518
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/parallel/test_tp_examples.py#L517-L563
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/parallel/test_tp_examples.py#L761-L784
---

`loss_parallel()` 是个 context manager，让 cross entropy 在 **logits 按词表维分片**的状态下直接计算，不必先 all_gather 成完整 logits。

PyTorch `2.17.0a0`（`1b239e6a4a8`）在 `torch/distributed/tensor/parallel/loss.py:30-118` 定义该上下文。

## 解决什么问题

若输出头把词表均分到 $p$ 个 rank，给定 $T$ 个待分类位置、词表大小 $V$，每个 rank 只持有 `[T,V/p]` logits。先 all-gather 再算损失会把本地 logits 增至 `[T,V]`。`loss_parallel` 在分片上直接算交叉熵，跨 TP 组归约的是每个位置的统计量和目标类别项。

## 用法

```python
import torch.nn.functional as F
from torch.distributed.tensor.parallel import (
    ColwiseParallel, loss_parallel, parallelize_module,
)

# 一维 TP mesh。head 是 Linear(H, V)，只在初始化时并行化一次。
# hidden 为各 rank 相同的 [B,S,H]，target 是已对齐、复制的 [B,S] 类别索引。
head = parallelize_module(head, tp_mesh, ColwiseParallel(use_local_output=False))
logits = head(hidden).flatten(0, 1)  # 全局 [B*S,V]，沿第 1 维分片的 DTensor
with loss_parallel():
    loss = F.cross_entropy(logits, target.flatten())
    loss.backward()
```

`ColwiseParallel` 默认返回本地 Tensor，这里显式保留 DTensor。批量交叉熵把第 1 维解释为类别维，不能直接把 `[B,S,V]` 当作 `[B,V,S]`。也可把 logits 转置为 `[B,V,S]`、保留 `[B,S]` 目标，并核对转换后的 placement。**反向也必须在上下文内执行。**

## 输入约定

- `input`：DTensor，在**恰好一个** mesh 维上按 class 维分片
- `target`：类别索引（不支持类别概率）。布局由 input 推导——TP 那维的 `Shard(class_dim)` 换成 `Replicate()`，其余 `Shard(d)` 中 `d > class_dim` 的下移一位（因为输出少了 class 这一维）
- `weight`：如果给，假定已复制
- `label_smoothing`：**不支持**

`loss_parallel` 支持多维 mesh。切 class 维的那个 mesh 维被当作 "TP" 维，**可以在任意位置**，不必是最后一维。其余 mesh 维只能是其他张量维的 `Shard` 或 `Replicate`。例如 `[B,V,S]` 的布局为 `(Shard(2), Shard(1))` 时，目标 `[B,S]` 应为 `(Shard(1), Replicate())`。

普通 `torch.Tensor` 的 target 只在推导出的布局全是 `Replicate` 时才接受。例如二维 mesh 的输入布局为 `(Replicate(), Shard(1))` 时，二维 logits 的 target 也在两维上复制。若推导出的布局含分片，必须显式传 DTensor，避免歧义。

## 返回值布局随 reduction 变化

| `reduction` | 返回 |
|---|---|
| `"none"` | 逐样本 loss，继承 target 的布局 |
| `"sum"` | 标量；TP 维 `Replicate`，其余 `Shard` 维为 `Partial("sum")`（跨 rank 归约推迟到物化时），`Replicate` 维保持 `Replicate` |
| `"mean"` | **仅支持 1-D mesh**，返回完全复制的 DTensor |

一维 mesh 下，三种归约方式返回的 DTensor 都是复制布局。

多维 mesh 下即使非 TP 维都复制，默认 `mean` 也会触发 `NotImplementedError`。若目标沿样本或序列分片，可用 `sum`，再将非 TP 分片维的局部和归约为全局和。按有效目标数求均值，带类别权重时改用有效目标对应权重之和。分母排除 `ignore_index`，并避免对复制维重复计数。对 `Partial` 只调用 `to_local()` 取得的是局部值，完整结果可用 `full_tensor()` 物化。

## 每个 token 一组归一化统计

典型的一维 TP、各卡 logits 非空、按词表维分片的前向有三次 all-reduce。

1. `_log_softmax` 对每行最大值做 MAX，再对减去最大值后的指数和做 SUM。两组统计量均为 `[T,1]`。
2. 负对数似然用 `_MaskPartial` 将目标索引映射到本地词表，屏蔽不属于本地的项，再用一次 SUM 得到每个位置的目标类别项。

反向合并 NLL 与 log-softmax 的梯度计算，保留 logits 的类别分片。该提交的 `test_tp_examples.py:517-563` 断言上述前向三次通信、损失自身反向零次通信。测试范围不含输出头的参数或输入梯度通信。

## 与 7 月源码相比，哪些输入值得重测

- **BF16 输入**。`_log_softmax` 在 `half_to_float=True` 时接受 FP16 和 BF16。这个分支的检查不能用来推断所有路径都以 FP32 输出。
- **四维输入**。以 `[N,C,H,W]` 为例，旧反向用 `transpose(1, -1)` 得到 `[N,W,H,C]`，与目标按 `[N,H,W]` 展平后的顺序可能错位。当前用 `movedim(1, -1)` 得到 `[N,H,W,C]`，保留空间位置的相对顺序。
- **类别权重和 `ignore_index` 同时使用**。例如标签为 `-100` 时，先把忽略位置临时换成安全索引 0 再查权重，随后按原标签把该位置的梯度置零，避免用 `-100` 访问权重。

后两项见[反向实现](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/loss.py#L464-L518) 和[相应测试](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/parallel/test_tp_examples.py#L517-L563)。测试特意取不相等的空间尺寸 `6 × 5`，并把第一个目标设为 `-100`。

## 相关

- 上游：[[colwise-parallel]]（输出层按 vocab 切）
- 概念：[[tensor-parallel]]
