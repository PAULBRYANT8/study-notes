---
title: PrepareModuleInput / Output / InputOutput
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, 布局, hook]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L489-L547
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L549-L595
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L646-L707
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L778-L807
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L554-L567
---

这三个 `ParallelStyle` **不切任何参数**，只在模块边界处把张量转成 DTensor 并调整布局。用于把 [[colwise-parallel]] / [[rowwise-parallel]] / [[sequence-parallel]] 拼接起来的地方。

PyTorch `2.17.0a0`（`1b239e6a4a8`）的 `torch/distributed/tensor/parallel/style.py` 中，Input 位于 443–605 行，Output 位于 608–715 行，InputOutput 位于 718–824 行。

## 为什么需要它们

Colwise/Rowwise 只管自己那一层的输入输出。但真实模型里，模块的边界往往在**上层容器**上——比如整个 `TransformerBlock` 收到 `Shard(1)` 的输入，需要在进 attention 之前 all_gather 成 `Replicate`。可以在容器上注册布局钩子，内部各层仍按各自的策略切权重。

## PrepareModuleInput

| 参数 | 说明 |
|---|---|
| `input_layouts` | 声明每个位置参数当前的布局，非张量或不需要转换的位置填 `None` |
| `desired_input_layouts` | 目标布局，长度必须与上面一致 |
| `input_kwarg_layouts` | 关键字参数版本，dict |
| `desired_input_kwarg_layouts` | 同上 |
| `use_local_output` | 默认 `False` |

```python
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import PrepareModuleInput

# 模块实际以 module(x, mask, positions) 形式调用，只转换第一个位置参数
prepare = PrepareModuleInput(
    input_layouts=(Shard(1), None, None),
    desired_input_layouts=(Replicate(), None, None),
)
```

构造时若给了 `input_layouts`，就要给等长的 `desired_input_layouts`，否则触发 `AssertionError`。调用时实际位置参数个数与已声明的布局数不符会抛出 `ValueError`。`None` 表示让该参数原样通过。省略整组位置布局时，所有位置参数都原样通过。

指定 `input_kwarg_layouts` 才会注册 `with_kwargs=True` 的前置钩子。两份关键字布局字典会检查长度，实际转换时按名字查找。等长不保证键名相同，未声明的参数会原样通过。

## PrepareModuleOutput

`output_layouts` 和 `desired_output_layouts` 均必填且等长。后置钩子按顶层元组逐项处理，非元组视为单个返回值，不递归展开列表或字典。若只有一项，返回该项本身。当前布局为 `None` 的位置直接保留原值。

## PrepareModuleInputOutput

两者的组合，省掉在 plan 里为同一个模块写两条目。内部就是依次 `_apply` 两个 style。

## 值得注意的点

**`input_layouts` 只声明已有分布。** 走的是 `DTensor.from_local(..., run_check=False)`——只贴标签，不校验实际数据是否真的那样分布。声明错了不保证会在声明处被发现，可能造成错误结果或后续异常。布局声明和目标不同时会调用 `redistribute`，是否通信取决于实际转换。

**输入和输出已经是 DTensor 时，钩子不会校验实际布局。** 输入分支按 `desired_layout is not None and input_layout != desired_layout` 判断，输出分支按 `out_layout != desired_out_layout` 判断。若把分片 DTensor 的当前和目标布局都写成 `Replicate()`，钩子不会主动收集分片。

普通 Tensor 也需要正确声明。若两个 rank 各有完整的 8 个序列位置，却都按 `Shard(1)` 包装，默认按均匀分片推得的全局序列长度将是 16，随后收集会产生重复的位置。

**三个类的默认值不同。** `PrepareModuleInput` 的 `use_local_output=False`，`PrepareModuleOutput` 的 `use_local_output=True`。组合类分别用 `use_local_input=False` 和 `use_local_output=True` 控制两个阶段。

## 相关

- 上层机制：[[tp-module-sharding]]
- 布局与通信的对应：[[dtensor-placement]]
