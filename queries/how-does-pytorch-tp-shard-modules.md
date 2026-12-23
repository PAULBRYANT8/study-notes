---
title: PyTorch 的 TP 是怎么切分模块的？
type: query
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, 分片]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L7-L16
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/version.txt#L1
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/__init__.py#L15-L25
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L14-L31
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/api.py#L75-L146
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L83-L176
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L220-L329
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L385-L432
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L523-L547
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/_redistribute.py#L1796-L1858
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L941-L946
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L1198-L1206
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/config.py#L1581
---

**结论：TP 是声明式的——`parallelize_module` 按 FQN 把 `ParallelStyle` 挂到子模块上，不同策略按需分布参数并注册布局钩子。DTensor 根据具体转换决定是否通信。**

以下按 PyTorch `2.17.0a0`（`1b239e6a4a8`）说明。`torch.distributed.tensor.parallel` 的 `__all__` 公开导出 9 个符号，文档明确标注 TP API 处于实验阶段。

## 一句话流程

以 Colwise 和 Rowwise 为例，参数分布发生在应用计划时，张量布局钩子在前向时生效。

```text
parallelize_module(model, tp_mesh, {"layers.*.w1": ColwiseParallel()})
  └─► style._apply(submodule, mesh)
        └─► distribute_module(module, mesh, partition_fn, input_fn, output_fn)
              ├─ partition_fn: distribute_tensor(param, mesh, [Shard(d)]) → nn.Parameter
              ├─ input_fn:  from_local(声明) + redistribute(到 desired)   ← 按需通信
              └─ output_fn: redistribute(到 output_layouts)               ← 按需通信
```

先检查计划命中哪些模块和参数如何分布，再核对输入、算子自然输出和目标布局，最后查 [[dtensor-placement]] 并用实际运行记录验证通信。只看层间布局会漏掉参数初始化、层内归约和反向传播。详见 [[tp-module-sharding]]。

## 核心切法

| | weight | 输入要求 | 输出 |
|---|---|---|---|
| [[colwise-parallel]] | `Shard(0)`（Linear） | `Replicate` | `Shard(-1)`，无需归约 |
| [[rowwise-parallel]] | `Shard(1)`（Linear） | `Shard(-1)` | `Partial` → allreduce/reduce_scatter |

存储视角和数学视角是错位的：`nn.Linear.weight` 形状 `(out, in)` 前向使用 $W^{\mathsf T}$，所以存储切 dim 0 = 数学切列。

当输入、分片及输出布局满足常见 MLP 配对条件时，中间可无需重分布，前向输出通常需要一次归约；这不等于整个训练过程只有一次通信。见 [[colwise-vs-rowwise-parallel]]。

## 分层回答

| 层 | 做什么 | 关键代码 |
|---|---|---|
| 底层 | placement 表达布局，redistribute 推导通信 | `placement_types.py`、`_redistribute.py:1796-1858` |
| 策略 | 声明参数切法 + 输入输出布局 | `parallel/style.py` |
| 应用 | FQN 匹配 + 递归下发 | `parallel/api.py:75-146` |
| 编译 | 通信与 matmul 融合流水 | [[micro-pipeline-tp]] |

## 值得记住的坑

1. **FQN 按层级匹配。** 某一级未命中会警告并跳过该项，其他条目仍可能生效。空键 `""` 应用到当前模块，该递归分支没有转传 `src_data_rank`，会退回默认值 0。
2. **布局声明需要和数据一致。** `from_local(run_check=False)` 不检查分布。对已有 DTensor，Colwise、Rowwise 与 PrepareModuleInput 仍依赖声明和目标的比较决定是否重分布，声明错误可能让必要的转换被跳过。
3. **[[sequence-parallel]] 用 `from_local` 声明参数已复制。** 它不会替各 rank 同步参数值。该路径重建 `nn.Parameter` 时采用默认的 `requires_grad=True`，冻结参数需复查。
4. **`RowwiseParallel._apply` 会写实例属性**，但已注册的钩子通过 `functools.partial` 绑定当时的布局，后续重新赋值不会覆盖旧钩子。
5. **`parallelize_module` 的文档约定一维 mesh。** 多维网格通常传 `mesh["tp"]` 子网格。入口没有统一的维数检查。`loss_parallel` 另有多维 mesh 支持。
6. **async TP 默认关闭。** `_micro_pipeline_tp` 是 Inductor 内部开关。融合要求组内启用 Symmetric Memory，还会检查通信配置、依赖关系和 scaled matmul 的缩放方式。

## 与 CP 的关系

TP 通常切分权重，CP 切分序列位置。TP 可将激活转回本地张量，CP 的 SDPA 钩子也会使用 DTensor。标准因果掩码下，连续等长的 CP 分片仍可能负载不均。详见 [[tp-vs-cp-sharding]]。

## 相关

[[tensor-parallel]] · [[tp-module-sharding]] · [[dtensor-placement]] · [[colwise-vs-rowwise-parallel]] · [[loss-parallel]] · [[prepare-module-input-output]]
