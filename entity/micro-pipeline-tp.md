---
title: micro_pipeline_tp（async TP）
type: entity
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, inductor, 通信重叠, symm-mem]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-07-26-pytorch-tp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/config.py#L1581
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/post_grad.py#L542-L543
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L75-L104
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L270-L278
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L312-L321
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L591-L596
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L825-L899
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L941-L964
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L1084-L1153
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L1198-L1206
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/fx_passes/micro_pipeline_tp.py#L1318-L1388
---

`micro_pipeline_tp_pass` 是 Inductor 的 post-grad FX 优化，用融合算子替换符合条件的集合通信与矩阵乘，尝试按块重叠通信和计算，常称为 async TP。

PyTorch `2.17.0a0`（`1b239e6a4a8`）的入口位于 `torch/_inductor/fx_passes/micro_pipeline_tp.py:1376-1388`，调用点为 `torch/_inductor/fx_passes/post_grad.py:542-543`。

## 解决什么问题

在 [[tensor-parallel]] 未分块且串行执行的路径上，`all_gather` 必须全部完成才能开始 matmul，`matmul` 必须全部完成才能 `reduce_scatter`。当没有其他独立计算可调度时，这些依赖可能让计算单元等待。

async TP 可将匹配模式拆成流水：先 all_gather 第一块 → 边算第一块的 matmul 边 gather 第二块 → 以此类推。它有机会重叠通信与计算，但实际隐藏比例需测量。

## 匹配的两个模式

| 模式 | 融合成 |
|---|---|
| `all_gather` → `matmul` | `torch.ops.symm_mem.fused_all_gather_matmul` |
| `matmul` → `reduce_scatter` | `torch.ops.symm_mem.fused_matmul_reduce_scatter` |

匹配 `aten._scaled_mm.default` 时有对应的 scaled 变体，分别是 `fused_all_gather_scaled_matmul`、`fused_scaled_matmul_reduce_scatter`。

例如 [[sequence-parallel]] 分片激活进入需要复制输入的 [[colwise-parallel]] 前，可能出现第一种模式。[[rowwise-parallel]] 把部分和转成序列分片时可能出现第二种模式。是否融合取决于编译后的图，模块名称本身不足以判断。

## 入口逻辑

内部开关 `torch._inductor.config._micro_pipeline_tp` 默认为 `False`（`config.py:1581`）。打开后，post-grad 阶段按以下顺序工作。

```text
micro_pipeline_tp_pass(graph)
  ├─ _get_micro_pipeline_tp_patterns(graph)
  │    ├─ find_all_gather_patterns / find_reduce_scatter_patterns
  │    └─ 若开启简单重排，过滤预计能被独立计算覆盖的通信
  ├─ 两组候选都为空时记录 warning
  ├─ 对每个 all-gather 候选调用 fuse_all_gather_matmul
  └─ 对每个 reduce-scatter 候选调用 fuse_matmul_reduce_scatter
```

`reorder_for_compute_comm_overlap` 开启时，`_get_unexposed_collectives` 用启发式估计简单重排能掩盖哪些通信。当前只把 `aten.mm.default` 视为计算密集型候选，每个可重叠的矩阵乘最多匹配一次通信。这里没有测量实际运行时间。

## 哪些候选会被跳过

- **通信配置。** 匹配阶段会跳过带有非 `None` 的单次集合通信 `config` 的节点，融合算子无法传递该配置。
- **进程组。** 两条融合路径都要求 `is_symm_mem_enabled_for_group(group_name)` 为真。检查位于第 941 行和第 1198 行，未启用时直接返回。
- **all-gather 的消费者。** 合格的矩阵乘须同类，其他操作数不能依赖本次聚合结果。沿末维聚合时，本地末维长度小于 1024、存在额外消费者或采用 scaled matmul 都会阻止融合。该阈值不适用于所有聚合轴。
- **reduce-scatter 的生产者。** 若待分散的输入还有匹配子图外的其他消费者，或矩阵乘的参数依赖本次等待结果，就跳过融合。沿末维分散时不支持 scaled matmul。
- **缩放方式。** `_scaled_mm` 要求 `scale_result=None`，并要求 A、B 同为 `TensorWise` 或同为 `RowWise`。多个 scaled matmul 共用一次 all-gather 时，还要共用同一个 A 缩放节点和相同的缩放类型。

符合条件后，pass 可根据张量元数据插入 `force_stride_order` 调整布局。all-gather 路径只在聚合轴不是末维且存在 `val` 元数据时插入该操作。

## 如何解读候选为空的日志

两组列表在模式查找和可选过滤后同时为空才触发入口 warning。列表非空也可能在进程组或矩阵乘检查中被跳过，此时不会触发这条 warning。新版 reduce-scatter 找不到合格生产者时用 `log.debug` 记录。验证时可查看优化后的图里是否有目标 `symm_mem` 算子，再用目标设备上的时间线核对重叠与收益。

## 相关

- 被优化的对象：[[tp-module-sharding]] 里布局衔接处产生的通信
- 通信从哪来：[[dtensor-placement]]
