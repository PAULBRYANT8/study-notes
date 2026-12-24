---
title: Ring Attention（PyTorch CP 实现）
type: concept
created: 2026-07-25
updated: 2026-12-24
tags: [pytorch, context-parallel, attention, sdpa]
sources:
  - "[[2026-12-23-pytorch-distributed-source]]"
  - "[[2026-12-23-ring-attention-checks]]"
  - "[[2026-07-25-pytorch-cp-source]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L70-L110
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L139-L229
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L253-L314
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L317-L488
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L491-L665
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L927-L956
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/test/distributed/tensor/test_attention.py#L122-L168
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/_functional_collectives.py#L110-L144
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/distributed/_functional_collectives.py#L283-L330
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/native/TensorShape.cpp#L1990-L2037
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/native/cuda/Shape.cu#L1047-L1174
  - https://docs.pytorch.org/tutorials/unstable/context_parallel.html
  - https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html
  - https://docs.pytorch.org/docs/2.9/tensor_view.html
  - https://docs.pytorch.org/docs/2.9/generated/torch.flatten.html
  - https://docs.pytorch.org/docs/2.9/generated/torch.chunk.html
  - https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html
  - https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html
---

Ring Attention 在 [[context-parallel|上下文并行（CP）]] 中让每个 rank 固定自己的 Q，按环形顺序访问各份 KV，用 logsumexp 逐块合并，得到**本地 Q 对所有可见 KV 的完整注意力输出**。每个 rank 只负责自己那部分输出行。

本文以 [[2026-12-23-pytorch-distributed-source]] 中的 PyTorch `2.17.0a0`（`1b239e6a4a8`）为准。**环形顺序决定每轮用哪块 KV，通信方式决定这块数据何时到达。** 多卡前向默认发起一次 KV all-gather，后续轮次读本地缓存。若选逐轮转发，则除末轮外每轮向相邻 rank 发送一块 KV。

[[#本地 SDPA 算了什么|本地计算]] · [[#K 和 V 为什么要打包|打包与拷贝]] · [[#首次 all-gather 后，数据在哪里|缓存和轮转]] · [[#为什么先发起通信，首轮本地计算就有机会与它重叠？|通信重叠]] · [[#既然全量 KV 会占显存，为什么还要切分|分片与显存]] · [[#Softmax 合并与反向|合并与反向]]

## 本地 SDPA 算了什么

SDPA（Scaled Dot-Product Attention，缩放点积注意力）先用查询 Q 和键 K 算出匹配分数，再按归一化后的权重对值 V 加权求和。只看一个样本的一个注意力头，使用默认缩放并关闭 dropout。设有 $L_q$ 个查询、$L_k$ 个键，Q 和 K 的每个向量有 $d_k$ 个分量。

$$
S=\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}+M,\qquad
P_{ij}=\frac{\exp S_{ij}}{\sum_{t=1}^{L_k}\exp S_{it}},\qquad
O=PV.
$$

1. **用点积打分并缩放**。$QK^{\mathsf{T}}$ 的每一行对应一个查询，每一列对应一个键。若各分量独立、零均值且单位方差，点积的标准差为 $\sqrt{d_k}$。除以它能减小头维度对分数尺度的影响，避免 softmax 权重过于集中。
2. **应用掩码并逐行归一化**。这里的加性掩码 $M$ 在允许的位置取 0，在禁止的位置取 $-\infty$。每个查询在所有可见键之间分配权重，因果掩码使未来位置的权重为 0。
3. **对 V 加权求和**。每一行权重与 V 相乘，得到该查询的输出。若 V 的头维度为 $d_v$，输出形状就是 $L_q\times d_v$。融合内核可以分块计算，无需在显存中保存完整的分数矩阵。

以四卡中的 rank 1 为例，记 `KV1` 为它自己持有的 K 和 V。**首轮本地 SDPA** 只用 `Q1, K1, V1`，无需等待其余三卡。以下用一个查询行演算，先关闭因果掩码和负载均衡。

$$
q=(\sqrt{2},0),\qquad
K_1=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad
V_1=\begin{bmatrix}10&0\\0&20\end{bmatrix}.
$$

缩放后分数是 $(1,0)$，权重为 $(e,1)/(e+1)\approx(0.7311,0.2689)$，局部输出约为 $(7.3106,5.3788)$。这个分母 $e+1$ 只包含本地两个键。收到其他块后，还要把它们对分母的贡献算进去，见[[#Softmax 合并与反向|同一查询的合并例子]]。

[公开的 SDPA 接口](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) 返回输出张量。这里的 `op` 是更底层的算子，额外返回逐行 logsumexp 等信息。`_attention.py:927-956` 把 Flash、memory-efficient 和 cuDNN 三种后端接到同一个 `_templated_ring_attention` 前向循环。

## 前向主循环（伪代码）

```python
key, value = key.contiguous(), value.contiguous()
rotater = _create_rotater(group, 2)
sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=2)

for i in range(size):
    if i > 0:
        kv_block = rotater.next_buffer()         # 需要远端 KV 时再等通信结果
        n = key.numel()
        key = kv_block[:n].reshape(key.shape)
        value = kv_block[n:].reshape(value.shape)

    if i < (size - 1):
        packed = torch.cat([key.flatten(), value.flatten()])
        rotater.exchange_buffers(packed)         # 默认仅首次发起 all-gather

    behavior = _is_causal_behavior(rank, size, i, is_causal)
    if behavior == _CausalBehavior.SKIP:
        continue
    # 根据下文的分块逻辑选择 q、k、v、partial
    out, logsumexp, *rest = op(q, k, v, is_causal=behavior.value, **kwargs)
    sdpa_merger.step(out, logsumexp, partial)

output, lse = sdpa_merger.results()
```

## K 和 V 为什么要打包

**分别传 K 和 V 需要各调用一次 all-gather，打包后只调用一次。** 这样有机会节省一次通信启动开销。在数据类型不变时，需要跨卡取得的 KV 有效字节数相同。一次集合通信内部仍可分多步传输，本地打包也有开销，最终是否提速要实测。

### 能直接传四维 K 吗？为什么还要 flatten？

可以。假设四个 rank 的 K 形状都是 `[B, H, L, D]`，依次为批大小、头数、本地序列长度和头维度。直接调用 `all_gather_single(K, gather_dim=0, group=group)`，结果形状为 `[4*B, H, L, D]`。沿第 0 维分成四块就能取回各 rank 的 K。以 [NCCL 的 AllGather 接口](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html) 为例，通信库使用收发缓冲区地址、元素数和数据类型等参数，无需理解哪个维度代表序列。

**展平让打包和拆包都只涉及一个维度。** `n = key.numel()` 就是 K 和 V 的分界点，哪怕两者的形状不同，也能分别按原形状恢复。下面仍用上文的两行 K 和 V，省略大小为 1 的批次和头数维度。

```text
K1.flatten()     [1 0 0 1]
V1.flatten()     [10 0 0 20]
torch.cat        [1 0 0 1 | 10 0 0 20]
kv_block[:4]     [1 0 0 1]
kv_block[4:]     [10 0 0 20]
```

| 操作 | 此处发生了什么 | 数据搬运 |
|---|---|---|
| `contiguous()` | 让 K、V 具有默认连续布局 | 已连续时复用，否则复制 |
| `flatten()` | 将各自的形状改为一维，方便按元素数切片 | 此处是视图 |
| `torch.cat(...)` | 把 K、V 依次写进一块新的通信缓冲区 | 普通 eager 执行会复制 |
| `all_gather_single(...)` | 从 CP 组所有 rank 收集各自的缓冲区 | 产生跨卡通信和全量接收结果 |
| `chunk`、基础切片、`reshape` | 找到来源 rank，拆开 K、V 并恢复形状 | 在此布局下均可共享接收结果的存储 |

**去掉 `flatten()` 能省下一次拷贝吗？** 这里的 K、V 已连续，展平只需创建视图。即使两者形状相同，改用 `torch.cat([key, value], dim=0)` 并相应调整拆包逻辑，也只能省去展平的元数据操作，仍然要把 K、V 写入拼接结果。

视图（view）与原张量共享底层存储（storage）。形状 `shape` 给出各维长度，步长 `stride` 表示沿某个维度前进一步要跨过多少个元素，`storage_offset()` 表示首元素相对存储起点的偏移。

例如，连续的 `[2, 3]` 张量可将步长从 `(3, 1)` 改为 `(1,)`，展平成 `[6]`。对它先转置再展平，访问顺序会从 `1,2,3,4,5,6` 变成 `1,4,2,5,3,6`，无法用单一步长描述，因而要复制。判断有无搬运要看布局是否兼容以及算子的实现。参见 [PyTorch 视图说明](https://docs.pytorch.org/docs/2.9/tensor_view.html) 和 [flatten 的返回规则](https://docs.pytorch.org/docs/2.9/generated/torch.flatten.html)。

源码 `_attention.py:415-419` 在循环前显式调用 `contiguous()`。注释记录了去掉这一步后 loss 曲线异常，具体原因仍待查明，不能据此推断所有 SDPA 都要求输入连续。

### cat 后是虚拟地址连续，还是物理地址连续？

这里的 `cat` 将数据写进**新的连续一维张量**，原 K、V 可以分别位于两处。若元素大小是 $b$ 字节，拼接结果中的 V 从 `packed.data_ptr()` 之后 $nb$ 字节处开始。以 CUDA 为例，设备看到连续的虚拟地址，底层物理页可以不相邻。`is_contiguous()` 检查的是张量布局，无法判断物理页是否相邻。见 [CUDA 虚拟内存管理](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html)。

## 首次 all-gather 后，数据在哪里

四卡时，每个 rank 的 `_aggregated_buffer` 都按来源 rank 排列，包含自己的那一份。Q 留在本地。以 rank 1 为例，首轮直接读取原来的 `K1, V1`，后续才读聚合结果。

```text
聚合结果       [ K0 V0 | K1 V1 | K2 V2 | K3 V3 ]
chunk(4) 下标      0       1       2       3
负数下标          -4      -3      -2      -1
```

**缓存只在这次前向循环内复用。** 每次调用 `_templated_ring_attention` 都会新建 rotater。下一层、下一次前向以及对应反向都要各自取得 KV。它与自回归推理中跨生成步骤复用的 KV cache 用途不同。

### chunk 如何取出一块？会释放其他块吗？

`x.chunk(chunks, dim=0)` 沿指定维度尝试分成 `chunks` 块，返回由视图组成的元组。例如 `torch.arange(12).chunk(4)[1]` 取到元素 `3, 4, 5`，偏移是 3 个元素。各块的 `data_ptr()` 指向各自的首元素，`untyped_storage().data_ptr()` 则指向相同的底层存储起点。不能整除时，末块可能较短，实际块数也可能少于请求数，见 [torch.chunk](https://docs.pytorch.org/docs/2.9/generated/torch.chunk.html)。

`dim` 决定沿哪个轴切。对一个 `[4, 4]` 矩阵，`chunk(2, dim=0)` 给出上下两块 `[2, 4]`，`chunk(2, dim=1)` 给出左右两块 `[4, 2]`。后者仍是视图，但相邻两行之间保留原矩阵的步长，可能不连续。

这里每份打包后的 KV 等长，`kv_block = self._aggregated_buffer.chunk(4)[-1]` 选中 `[K3 V3]`。随后再用 `[:n]` 和 `[n:]` 拆开 K3、V3。**取一个视图不会缩小全量缓存**。下文的 `key.chunk(2, dim=2)` 则作用在恢复形状后的 `[B, H, L, D]` 上，沿序列维区分头尾两个子块。

### 为什么 rank 1 按 KV1、KV0、KV3、KV2 的顺序计算？

逐轮转发时，发送方向是 `0 → 1 → 2 → 3 → 0`。rank 1 每次都从 rank 0 接收，而 rank 0 上轮收到的又来自 rank 3。设本地编号为 $r$，CP 组大小为 $W$，第 $i$ 轮所用 KV 的原始来源为 $(r-i)\bmod W$。默认 all-gather 沿用相同顺序，通过 `rank - self._idx` 的负数索引回绕。

| 轮次 $i$ | rank 1 的数据来源 | 本轮计算（非因果） | 本轮 `cat` | 新发起 KV all-gather |
|---|---|---|---|---|
| 0 | 本地原始 KV1 | Q1 对 KV1 | 是 | 是 |
| 1 | 缓存下标 `0` | Q1 对 KV0 | 是 | 否 |
| 2 | 缓存下标 `-1` | Q1 对 KV3 | 是 | 否 |
| 3 | 缓存下标 `-2` | Q1 对 KV2 | 否 | 否 |

**四卡前向中，普通 eager 模式执行三次 `cat`，只发起一次 KV all-gather。** `_attention.py:436-439` 在调用 `exchange_buffers` 之前就完成了打包。`:285-291` 发现缓存已有值后只递增计数，后两次拼出的数据没有再发送。编译后这些本地写入是否保留，需要检查生成代码或设备时间线。

这个顺序来自通信设计。对无掩码、无 dropout 的注意力，只要每块恰好参与一次并正确合并，数学上可以换序，浮点舍入则可能变化。此处的因果判断和 HeadTail 分支都从轮次推断来源，若只改缓存下标，可能用错掩码或选错子块。

### 为什么先发起通信，首轮本地计算就有机会与它重叠？

`_AllGatherRotater` 在首轮 `op` 之前提交 all-gather。通信读取拼好的本地 KV，本地 SDPA 读取已经就绪的 `Q1, K1, V1`。二者都不依赖对方的输出。直到第 1 轮 `next_buffer()` 要取远端 KV 时，才通过 `_maybe_wait` 建立等待依赖。

假设通信耗时 5 ms、本地 SDPA 耗时 3 ms，忽略打包、合并和资源竞争。下表只计算这两项完成所需时间，数字用于示意。

| 调度方式 | 0–3 ms | 3–5 ms | 5–8 ms | 总耗时 |
|---|---|---|---|---|
| 先等通信结束 | 通信 | 通信 | 本地 SDPA | 8 ms |
| 异步提交，理想重叠 | 通信和本地 SDPA 同时执行 | 等通信剩余 2 ms | 已可计算下一块 | 5 ms |

在该版本的 eager 路径中，`gather_dim=0` 可以返回 `AsyncCollectiveTensor`。CUDA 上等待可通过流间同步实现，编译模式还受图调度影响。源码调用顺序只说明存在重叠机会。要确认收益，应在目标设备的 profiling 时间线上对照通信与 SDPA 内核的起止时间、等待间隔和总耗时。参见 [PyTorch CP 教程](https://docs.pytorch.org/tutorials/unstable/context_parallel.html) 和 [[communication-and-parallelism#拓扑和重叠|通信与计算重叠]]。

## 既然全量 KV 会占显存，为什么还要切分

**CP 分配的是要计算的输出行。** 在全注意力中，每个查询行需要访问全部键值，但每张卡只计算自己持有的查询行。把序列切成四份后，rank 1 负责 `Q1` 对 `KV0, KV1, KV2, KV3` 的计算，其余三份查询由其他卡负责。输出仍按序列分片，逐 token 的投影、归一化和 FFN 也可以只处理本地 token。输入怎么分见 [[cp-sequence-sharding]]。

以 BF16、批大小 1、序列长度 32,768、每头 128 维为例。使用分组查询注意力（GQA），32 个 Q 头共享 8 个 KV 头，通信时保留 8 个 KV 头。只考虑四路 CP，按序列等分，无因果掩码、无负载均衡。每卡持有 8,192 个位置，本地 K 和 V 的形状都是 `[1, 8, 8192, 128]`，各占 16 MiB。

| 每卡关注的量 | 计算方法 | 结果 |
|---|---|---|
| 本地 Q | $1\times32\times8192\times128\times2$ 字节 | 64 MiB |
| 原始 K 和 V 合计 | $2\times1\times8\times8192\times128\times2$ 字节 | 32 MiB |
| 从其他三卡获取的 KV 有效数据 | $3\times32$ MiB | 96 MiB |
| all-gather 输出缓冲区（含自己） | $4\times32$ MiB | 128 MiB |
| 逐轮转发的一块接收缓冲区 | $1\times32$ MiB | 32 MiB |

96 MiB 是远端数据量，已经包含在 128 MiB 的接收结果里，两者不能相加。原始分片、打包张量、输出和工作区还可能同时存活，表中任何一行都不能单独代表峰值显存。固定全局序列长度时，增加 CP 规模也不会缩小全量 KV 缓存。若这部分成为瓶颈，可考虑 [[allgather-vs-alltoall-kv-rotation|逐轮转发]]，代价是本例的前向 KV 集合通信从一次变成三次。

**收齐后还要分块算吗？** 若已把 K、V 整理成正确的序列布局，并为本地 Q 配好全局位置对应的掩码，数学上可以用本地 Q 对全量 KV 一次计算。当前实现保留分块，能提前算本地块、按因果关系跳过无效块，并与逐轮转发共用主循环。每头负责的逻辑打分范围仍是 $8192\times32768$，约为整条序列的四分之一。分块本身不会释放已聚合的 KV。

## 因果掩码下的三种块行为

先检查输入。因果模式要求本地 Q、K 的序列长度相同，非因果模式必须关闭均衡。通过检查后，`_is_causal_behavior()` 从上到下按首个命中条件决定第 $i$ 轮的行为。

| 条件 | 行为 |
|---|---|
| `is_causal == False` | `NOT_IS_CAUSAL`，全算 |
| `i == 0` | `IS_CAUSAL`，本地 QKV，带因果掩码 |
| `(rank - i) % world_size < rank` 或启用负载均衡 | `NOT_IS_CAUSAL`，选出的子块无需三角掩码 |
| 其余 | `SKIP`，整块被掩掉，直接 `continue` |

标准因果且按原序列连续分片时，rank 0 只计算首轮，最后一个 rank 每轮都要计算。上例的 rank 1 对 KV1 做因果注意力，对 KV0 全算，跳过来自未来位置的 KV3 和 KV2。**跳过 SDPA 并不减少这里的通信量**，因为默认路径已经收齐 KV，逐轮转发路径也会在判断 `SKIP` 前安排所需的下一次交换。

启用 [[head-tail-load-balancer|HeadTail]] 后，每个 rank 同时持有头块和尾块，对每份远端 KV 都有部分计算要做。此时不会命中 `SKIP`，循环会缩小送入 SDPA 的子块。

## 负载均衡下的分块计算

启用 HeadTail 后，本地 Q、K、V 各自包含两个对称的块。首轮把头块和尾块一起送入 SDPA，之后按来源选择需要的部分。

```python
if i == 0 or (not enable_load_balance or not is_causal):
    q, k, v, partial = query, key, value, False        # 本地全部 Q 与本轮全部 KV
elif i <= rank:
    ROUND_ROBIN_CYCLE = 2
    q, k, v, partial = query, key.chunk(2, dim=2)[0], value.chunk(2, dim=2)[0], False
else:
    q, k, v, partial = query.chunk(2, dim=2)[1], key, value, True
```

- `0 < i <= rank` 时，来源 rank 较小。本地全部 Q 只需要远端 KV 的头块。尾块在因果序上靠后，本轮不参与计算。
- `i > rank` 时，来源 rank 较大。只有本地 Q 的尾块需要这批 KV，只更新对应的一半输出，故 `partial=True`。

`partial` 传给 `_SDPAMerger`，它用 `_partial_update()` 只把结果写回输出张量对应的那半块。

以长度 8、两 rank 为例，rank 0 的位置是 `[0,1,6,7]`，rank 1 是 `[2,3,4,5]`。首轮各算本地因果注意力。下一轮 rank 0 只算尾部 Q `[6,7]` 对远端全部 KV 的 $2\times4$ 子问题，rank 1 用本地全部 Q 对远端头部 KV `[0,1]` 算 $4\times2$。这两个子问题内部都无需三角掩码。该分支依赖头尾块的布局，不能直接套用任意重排。

## Softmax 合并与反向

### 每块都单独做了 softmax，为什么还可以合并？

对同一个查询行，设块 $a$ 中第 $j$ 个键的缩放、掩码后分数为 $s_j$。令 $Z_a=\sum_{j\in a}e^{s_j}$，局部输出为 $O_a=\sum_{j\in a}e^{s_j}v_j/Z_a$。把两个分母非零的块合起来，只需恢复各自的加权和，再除以总分母。

$$
O=\frac{Z_a O_a+Z_b O_b}{Z_a+Z_b}.
$$

接着看开头的查询行。KV1 的分母为 $e+1$，输出约为 $(7.3106,5.3788)$。若 KV0 的分数为 $(0,0)$，两个 V 向量为 $(4,4)$、$(8,8)$，则分母是 2，输出是 $(6,6)$。按分母加权后得到约 $(6.8522,5.5961)$。直接对两个局部输出取平均会把分母的差异丢掉。

`_SDPAMerger` 使用每行的 logsumexp，即 $\ell_a=\log Z_a$。设已有结果为 $(O_a,\ell_a)$，新块为 $(O_b,\ell_b)$，合并公式为

$$
\ell=\log(e^{\ell_a}+e^{\ell_b}),\qquad
O=e^{\ell_a-\ell}O_a+e^{\ell_b-\ell}O_b.
$$

实现用 `sigmoid` 和 `logsigmoid` 的等价形式，避免直接对大数取指数。默认 `convert_to_f32=True`，先把输出和 logsumexp 转成 FP32 合并，最后转回对应数据类型。

[[2026-12-23-ring-attention-checks|四块 KV 的 CPU 验证]] 给出了完整输入、代码和输出。该例用 FP64 比较全部 24 种合并顺序与一次性 SDPA，最大绝对误差约为 $1.78\times10^{-15}$。这个数值只描述该算例的舍入差异，不代表默认精度下的误差上限。

### 反向还需要通信吗？

需要。`_attention.py:520-537` 为反向新建 KV rotater，默认会再做一次 KV all-gather。dQ 在本地累加，dK/dV 随对应的 KV 分片累积各 rank 的贡献，并多转最后一跳回到原属 rank。dK/dV 固定使用 `ALL_TO_ALL`，不受 KV 轮转选项影响。

## 相关

- [[allgather-vs-alltoall-kv-rotation]] 对照两种 KV 交换方式的前向与反向通信次数。
- [[head-tail-load-balancer]] 说明头尾配对为什么能均衡因果注意力的计算量。
- [[how-does-pytorch-cp-shard-sequences]] 追踪序列从切分到还原的流程。
- [[context-parallel]] 还介绍了 FlexAttention 路径。它分别聚合 K、V，不使用上述 SDPA 轮转循环。
