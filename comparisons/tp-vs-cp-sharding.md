---
title: TP 切分 vs CP 切分
type: comparison
created: 2026-07-26
updated: 2026-12-23
tags: [pytorch, tensor-parallel, context-parallel, 分布式]
sources:
  - "[[2026-07-26-pytorch-tp-source]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - "[[2026-12-23-pytorch-distributed-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/distributed/tensor.parallel.md#L5-L13
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/parallel/style.py#L147-L160
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1161-L1176
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1442-L1519
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/placement_types.py#L823-L867
---

常见的 TP 沿特征维分摊算子计算，CP 沿**序列维**切分激活。两者正交，可以叠在同一个模型的不同 mesh 维上。TP 常用模块策略切分参数，CP 的普通张量切分返回本地分片，attention 也能通过模块钩子接入。

各自详见 [[tensor-parallel]] 和 [[context-parallel]]。

## 对比

| | TP | CP |
|---|---|---|
| 切什么 | 权重矩阵 | activation 的序列维 |
| 参数 | 视策略而定，Linear 权重可分片，Norm 参数可复制 | 只看 CP 维时复制，仍可叠加 TP 或 FSDP |
| 激活 | 按 placement 在算子间流转 | Q 保持分片，KV 可临时聚合 |
| 切分粒度 | 模块（`nn.Linear` / `nn.Embedding`） | 张量 buffer |
| 谁决定分配 | `ParallelStyle` 声明布局 | 按序列维连续分片，可先用负载均衡器重排 |
| 应用方式 | `parallelize_module(m, mesh, plan)` 挂 hook | `_context_parallel_shard(mesh, buffers, dims)` 直接返回分片 |
| DTensor 的角色 | 分布式参数保持 DTensor，激活可转回本地 | 切分后取本地张量，SDPA 可再次使用 DTensor |
| 主要通信 | allreduce / reduce_scatter / all_gather（层边界） | KV 环形轮转或 allgather（attention 内部） |
| 负载均衡 | 等分且计算相同时算量均衡 | 标准因果掩码下，连续等分可能导致负载倾斜 |
| 省什么 | 参数显存 + 激活显存 | 激活显存（长序列） |
| 扩展瓶颈 | 通信、矩阵规模和拓扑 | 序列长度、负载与通信 |
| API 成熟度 | 公开导出的 TP 接口仍标为实验性 | `context_parallel` 在 experimental 下，`_context_parallel_shard` 为私有接口 |

## 标准因果掩码为何会引入负载差异

TP 切分权重矩阵时，若维度可等分且每份执行的计算相同，理论算量可相等；这不保证设备耗时严格相等。

CP 沿序列切分。以长度 8 的标准因果注意力为例，两卡各取连续四行，前四行有 $1+2+3+4=10$ 个有效 QK 对，后四行有 $5+6+7+8=26$ 个。**2.6 倍是有效元素数之比**，实际耗时取决于内核如何跳过掩码遮挡的区域、通信和调度。切分前可用适配掩码的重排策略缓解倾斜，见 [[cp-sequence-sharding]] 和 [[cp-load-balancers]]。

非因果全注意力中，各行可见的 KV 数相同，不存在这种三角掩码造成的倾斜。

## SequenceParallel 不是 CP

名字容易混淆。[[sequence-parallel]] 是 TP 的组成部分，常用于 LayerNorm、Dropout 等各序列位置可独立处理的层，接入常规 Colwise Linear 前通常要 all_gather 回 `Replicate`。在这种常见组合中，attention 仍按 head 做 TP。

CP 则是让 attention 本身跨卡工作，通过 [[ring-attention]] 或聚合 KV 让本地 Q 访问掩码允许的远端位置。

更直接的判断是看 attention 的 Q 是否沿该并行维切分。能否容纳某个序列长度还取决于参数、激活、KV 缓存与临时工作区的峰值。

## 组合使用

下例假设进程组已初始化，`dp`、`cp`、`tp` 的乘积等于进程数，并已准备好模型、TP 方案和同一 CP 组内一致的输入。不同 DP 副本可以处理不同样本。这里只展示 mesh 选择与切分，仍需把局部输入交给支持 CP 的注意力实现。

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import parallelize_module
from torch.distributed.tensor.experimental._context_parallel import _context_parallel_shard

mesh = init_device_mesh("cuda", (dp, cp, tp), mesh_dim_names=("dp", "cp", "tp"))
parallelize_module(model, mesh["tp"], plan)      # 传入一维 TP 子网格
local_buffers = _context_parallel_shard(mesh["cp"], buffers, dims)
```

`_context_parallel_shard` 默认不重排。普通张量使用 `src_data_rank=None` 做本地切分。若传入 FlexAttention 的 `BlockMask`，每个掩码仍需在 `dims` 中占一项，局部掩码按实际 Q、KV 块大小重建。Q 长度须能被 CP 组大小与 Q 块大小的乘积整除。

叠加时同一个张量维度可能被两个 mesh 维切（比如 FSDP 和 TP 都切 dim 0），若分片顺序不同于 mesh 默认顺序，可用 `_StridedShard` 表示，见 [[dtensor-placement]]。

## 相同的地方

切分 Linear 权重和普通序列 buffer 都会用到 `distribute_tensor` 和 `Shard(dim)`。前者默认以组内 rank 0 的参数为源，后者显式传入 `src_data_rank=None`，各 rank 从各自的本地输入中取片。布局转换见 [[dtensor-placement]]。

版本依据为 [[2026-12-23-pytorch-distributed-source|PyTorch 2.17.0a0（1b239e6a4a8）]]。多文档重排的动机见 [`_load_balancer.py` 第 268–274 行](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L268-L274)。
