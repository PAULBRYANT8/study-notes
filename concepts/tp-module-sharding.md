---
title: TP 模块切分机制
type: concept
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, dtensor, 模块]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L7-L16
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L14-L31
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L75-L146
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L31-L43
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L83-L176
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L220-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L385-L432
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L523-L547
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L981-L987
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L1168-L1186
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L1297-L1304
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_api.py#L1324-L1405
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1336-L1365
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1442-L1458
---

TP 的切分是**声明式**的：用 `parallelize_module(module, mesh, plan)` 把 `ParallelStyle` 按模块 FQN 贴上去，各策略按需切参数、调整输入或输出布局。

PyTorch `2.17.0a0`（`1b239e6a4a8`）文档将 TP API 标为实验性。`parallelize_module` 的文档约定传入一维 DeviceMesh，多维网格通常先取 `mesh["tp"]`。入口本身没有统一检查 `ndim`。省略 `device_mesh` 时需有当前 mesh 上下文。

对照 [[cp-sequence-sharding]]，`_context_parallel_shard` 直接返回按序列切开的 buffer，而 CP 的模块适配也可以使用下述策略接口。

## ParallelStyle 契约

```python
class ParallelStyle(ABC):
    src_data_rank: int | None = 0

    @abstractmethod
    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module: ...
```

接口只要求实现 `_apply`。[[context-parallel]] 的 `_ContextParallel` 也是 `ParallelStyle` 的子类，可挂接相应的注意力钩子。

Colwise、Rowwise 和 SequenceParallel 调用 `distribute_module()`，依次传入参数分布、输入处理和输出处理三个回调。

```python
distribute_module(
    module,
    device_mesh,
    partition_fn,       # 怎么切参数
    input_fn,           # forward 前调整输入布局
    output_fn,          # forward 后调整输出布局
)
```

`partition_fn(name, submodule, mesh)` 在应用计划时逐个子模块执行。每次回调结束后，该子模块中尚未转换的普通参数和 buffer 会按复制布局分布。`input_fn(module, inputs, mesh)` 与 `output_fn(module, outputs, mesh)` 分别在前向前后调用。普通 DTensor 路径会防止对同一模块重复调用 `distribute_module`，重叠的通配符计划可能触发 `RuntimeError`。

[[prepare-module-input-output]] 只注册前置或后置钩子，不调用 `distribute_module`，因此不改变参数布局。

## 三段式布局协议

Colwise 和 Rowwise 内部维护三组 placement：

| 字段 | 含义 |
|---|---|
| `input_layouts` | **声明**进来的张量当前是什么布局（用于 `from_local` 打标签，不产生通信） |
| `desired_input_layouts` | 算子实际需要的布局，与 `input_layouts` 不同则 `redistribute`（是否通信取决于转换类型） |
| `output_layouts` | 期望输出成什么布局，与算子自然产出不同则 `redistribute` |

`DTensor.from_local(..., run_check=False)` 依赖普通 Tensor 的实际分布符合声明。输入已经是 DTensor 时，Colwise 和 Rowwise 仍按声明与目标是否不同决定是否调用 `redistribute`。若两项都写成复制布局，实际传入的分片 DTensor 可能跳过所需的收集。输出钩子则比较实际 `outputs.placements` 与目标布局。

`desired_input_layouts` 通常是策略写死的（colwise 恒为 `Replicate()`），只有 [[rowwise-parallel]] 会根据模块类型在 `_apply` 里动态设置。

## 参数切分

Colwise 和 Rowwise 通过 `distribute_tensor(param, mesh, [placement], src_data_rank=...)` 分布参数，保留原有 `requires_grad`，包成 `nn.Parameter` 后 `register_parameter` 换掉原参数。**参数从此是 DTensor**，优化器、checkpoint 都要能处理。

[[sequence-parallel]] 用 `DTensor.from_local(..., [Replicate()], run_check=False)` 包装现有参数，不广播。自定义初始化或加载检查点时需确保各 rank 数值一致。这里重建 `nn.Parameter` 没有显式传递原来的冻结标记，并行化后应复查 `requires_grad`。

## src_data_rank

`parallelize_module(..., src_data_rank=0)`（默认）：对调用 `distribute_tensor` 的策略，以对应 mesh 维的组内 rank 0 的参数为准，scatter/broadcast 给其他 rank，保持单卡语义——各卡随机初始化不同也没关系。

传 `None` 时，`distribute_tensor` 在各 rank 使用本地数据，省去该参数的 scatter 或 broadcast。若输入是完整权重，先保证各卡副本一致，再由各卡切取自己的部分。已经切好的本地分片不能当作完整参数再次切分。

直接传入 style 时，`parallelize_module` 会在 `_apply` 前将该参数写入 style。该版本的字典计划中，普通子模块递归会传递此参数，空字符串键的递归调用却未转传，因而会用默认值 0（`api.py:88-96,127-140`）。需要给当前模块显式指定非默认源时，可直接传 style。

## FQN 匹配

plan 的 key 是模块路径，**支持 fnmatch 通配符**：

```python
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel, RowwiseParallel, SequenceParallel, parallelize_module,
)

# 路径示例，假设 model.layers 中每个 block 都有 norm 和两层 MLP。
# norm 接收沿序列维均匀切分的输入，激活函数逐点计算。

parallelize_module(model, tp_mesh, {
    "layers.*.norm": SequenceParallel(),
    "layers.*.mlp.w1": ColwiseParallel(input_layouts=Shard(1)),
    "layers.*.mlp.w2": RowwiseParallel(output_layouts=Shard(1), use_local_output=False),
})
```

匹配逻辑按 `.` 逐级递归，每级用 `fnmatch(child_name, token)`。空字符串 key `""` 表示应用到当前模块自身。

**某条目在某级匹配不上会 warning 然后跳过该条目。** 改了模型结构后，部分 plan 可能失效而其他条目仍生效；警告容易被淹没在日志里。

## 组合出一个 Transformer 层

另一个例子是按完整注意力头均匀切分 Q/K/V，假设每卡的头数和 reshape 已适配本地分片。下面只列 TP 前向中的布局转换，省略其他维度及反向通信。

```
输入 Shard(1)  ──SequenceParallel──►  Shard(1)
               ──容器输入钩子将序列分片转成复制──►  Replicate    [all_gather]
               ──ColwiseParallel(wq/wk/wv)──►  Shard(-1)                [无通信]
               ──attention──►  Shard(-1)
               ──wo 采用 RowwiseParallel(output_layouts=Shard(1))──►  Shard(1)  [reduce_scatter]
```

衔接处布局一致时无需额外重分布，不一致就查 [[dtensor-placement]] 的映射表。

## 相关

- 两种基本切法的对比：[[colwise-vs-rowwise-parallel]]
- 编译期把这些通信和 matmul 融合：[[micro-pipeline-tp]]
