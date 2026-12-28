# PyTorch 上下文并行怎样切序列，又怎样防止查询看到未来？

**PyTorch 的上下文并行（CP）把查询位置分给不同的 rank。每个 rank 保留自己的查询 Q，分轮取用各处的键和值（KV），算完自己负责的输出行。** 以原序列的位置 12 为例，它被分给 rank 1。四轮计算里有三轮关闭了块内因果掩码，最后它仍然恰好看见位置 0 到 12，每个位置一次。

依据 [[2026-07-25-pytorch-cp-source|7 月 25 日源码存档]]，版本为 PyTorch `2.14.0a0`，提交 `a07d9d50489`。下文的“存档行号”从文件第一行计数。存档只摘录了部分函数，文中标为“源码补查”的链接指向同一提交的完整实现。所有小规模数字均由算例推导。

## 1. 位置 12 为什么分到 rank 1？

设一条序列长 16，位置从 0 编到 15，CP 组里有 4 个进程，分别记为 rank 0 到 3。以普通张量 `[B,H,16,D]` 为例，沿序列维 `seq_dim=2` 切分，每个 rank 得到 `[B,H,4,D]`。批大小、注意力头数和每头的维度都不变。

假设每个 rank 起初持有相同的完整输入。采用 HeadTail 首尾配对时，先把序列切成 8 个小块，每块 2 个位置。第 $r$ 个 rank 取第 $r$ 块和第 $7-r$ 块。于是 rank 1 取第 1 块 `[2,3]` 和第 6 块 `[12,13]`。

| rank | 直接连续切分时的原位置 | 首尾配对后的原位置 | 直接切分的有效 QK 对数 | 首尾配对的有效 QK 对数 |
|---|---|---|---:|---:|
| 0 | `[0,1,2,3]` | `[0,1,14,15]` | 10 | 34 |
| 1 | `[4,5,6,7]` | **`[2,3,12,13]`** | 26 | 34 |
| 2 | `[8,9,10,11]` | `[4,5,10,11]` | 42 | 34 |
| 3 | `[12,13,14,15]` | `[6,7,8,9]` | 58 | 34 |
| 合计 | 16 个位置 | 16 个位置 | 136 | 136 |

**代码里有两次不同的“切”。** 均衡器把位置编号临时分成 8 块来生成索引。它按上表第三列从上到下串起 4 行，让同一 rank 的位置彼此相邻，这种排列叫 rank-major。随后 `distribute_tensor` 按 `Shard(seq_dim)` 把重排后的张量连续切成 4 份，`.to_local()` 取回本 rank 的一份。位置 3 和 12 在原文中相隔很远，在新排列里紧挨着。

存档第 51–58 行规定分片顺序，第 64–82 行生成索引，第 88–92 行实际分片。源码补查见[索引怎样应用到张量上](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1101-L1165)。显式使用 HeadTail 要求序列长能被 CP 组大小的两倍整除。例如长度 12 能分给 4 个 rank，却分不成 8 个等长小块，这个均衡器会抛出 `AssertionError`。

## 2. 每个 rank 都拿 4 个位置，工作量为什么不同？

只看一个注意力头，使用包含当前位置的稠密因果注意力。原位置 $q$ 可以看见从 0 到 $q$ 的所有 K，因此贡献 $q+1$ 个有效 QK 对。直接切分时，rank 0 只有 $1+2+3+4=10$ 对，rank 3 有 $13+14+15+16=58$ 对。

首尾配对让原位置 $q$ 和 $15-q$ 落在同一个 rank。两者合计 $(q+1)+(16-q)=17$ 对。每个 rank 分到两对这样的互补位置，所以都有 34 对。以 rank 1 为例，四行分别需要 $3+4+13+14=34$ 对。

**重排改变了谁来算，总数仍是 136。** 这张表数的是掩码允许的查询和键的组合。内核怎样处理被掩蔽的部分、KV 传输暴露出多少等待时间、临时缓冲区多大，都需要另外测量。不能用 $58/34$ 预测加速比。

## 3. 三轮关闭块内因果掩码，位置 12 会看到未来吗？

**不会。关键在于先挑出本轮要算的 Q 和 KV，再决定这一小块是否需要三角掩码。** 存档第 98–111 行只给出后一个判断。要知道位置 14 有没有参加运算，还要补查[主循环怎样切片并调用注意力算子](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L429-L484)。

rank 1 固定持有查询 `[2,3,12,13]`。第 0 轮直接使用本地 KV，判断函数在计算源 rank 前就返回。后续第 $i$ 轮的源 rank 为 $(1-i)\bmod 4$。四轮依次取用原属 rank 1、0、3、2 的 KV。表中 Q、K、V 的编号都是原序列位置。

| 轮次 | 源 rank | 本轮参与计算的 Q | 送入算子的 K 和 V | 位置 12 实际看见的 K |
|---|---:|---|---|---|
| 0 | 1 | `[2,3,12,13]` | `[2,3,12,13]`，加三角掩码 | `[2,3,12]` |
| 1 | 0 | `[2,3,12,13]` | 只取前半段 `[0,1]` | `[0,1]` |
| 2 | 3 | 只取后半段 `[12,13]` | `[6,7,8,9]` | `[6,7,8,9]` |
| 3 | 2 | 只取后半段 `[12,13]` | `[4,5,10,11]` | `[4,5,10,11]` |

第 0 轮，本地位置按原序递增。三角掩码挡住了 12 后面的 13。第 1 轮，rank 0 的完整 KV 是 `[0,1,14,15]`。代码在调用算子前就切掉了 14、15，剩下的 0、1 对所有本地查询都合法。第 2、3 轮则反过来，只让 12、13 参与计算，避免位置 2、3 看到未来。

沿最后一列数一遍，位置 12 共看见 $3+2+4+4=13$ 个键。排序后正好是 0 到 12。再看位置 2，它只在前两轮参与，恰好看见 2、0、1。**`NOT_IS_CAUSAL` 表示这一小块里的所有配对都合法。全局因果性由切片和首轮掩码共同保证。**

还可以按轮次核对 rank 1 的工作量。第 0 轮是一个四行的下三角，共 $1+2+3+4=10$ 对。第 1 轮有 $4\times2=8$ 对，后两轮各有 $2\times4=8$ 对。合计 $10+8+8+8=34$ 对，和第 2 节按查询位置计算的结果一致。

每轮计算局部 softmax 时只用了这一块的键，各块的归一化分母通常不同。PyTorch 用每块的 logsumexp 记录归一化信息，按权重[合并这些输出](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L151-L201)。后两轮只更新后半段查询。把四个局部输出直接平均会丢掉分母的差异。

### 关掉均衡会怎样？跳过计算还需要等数据吗？

| rank 1 的配置 | 第 0 轮，源 1 | 第 1 轮，源 0 | 第 2 轮，源 3 | 第 3 轮，源 2 |
|---|---|---|---|---|
| 直接切分，查询 4–7 | `IS_CAUSAL` | `NOT_IS_CAUSAL` | `SKIP` | `SKIP` |
| 首尾配对，查询 2、3、12、13 | `IS_CAUSAL` | `NOT_IS_CAUSAL` | `NOT_IS_CAUSAL` | `NOT_IS_CAUSAL` |

直接切分时，最后两块 KV 全在查询 4–7 的未来，所以可跳过整块。首尾配对后，查询 12、13 还需要那两块。两行虽然都在看 rank 1，它负责的原位置已经变了。

**每轮要等自己需要的 KV 可用。** 第 0 轮可以先用本地数据计算。后续轮次先取缓存，再判断是否跳过本轮计算。这个版本[默认使用 AllGather](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L70-L80)，一次发起聚合，后续从结果里取块。选择逐轮转发时，非末轮的交换也在 `SKIP` 判断之前发起。因此看见 `SKIP` 只能确定本轮省去了注意力计算，无法据此扣掉一次传输。源码补查见[两种通信实现](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L253-L314)和[等待、交换、判断的顺序](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L429-L449)。

还有一个容易误读的分支。单独调用 `_is_causal_behavior` 时，非因果输入总会返回 `NOT_IS_CAUSAL`。但[上层函数检查输入](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L401-L406)时会拒绝“非因果且启用均衡”的组合，根本进不了这四轮。

## 4. 算完之后，怎样把位置 12 放回去？

把第一张表第三列按 rank 拼成排列 $P$。原位置 12 在 rank 1 的本地偏移为 2，在拼接后的偏移为 $1\times4+2=6$。所以 `P[6] == 12`，反过来 `argsort(P)[12] == 6`。

```text
重排索引 P     0  1 14 15   2  3 12 13   4  5 10 11   6  7  8  9
逆排列         0  1  4  5   8  9 12 13  14 15 10 11   6  7  2  3
```

每个 rank 已经算完自己的输出行。如果下游需要完整原序，`context_parallel_unshard` 先沿序列维聚合各 rank 的结果，再用逆排列取值。这样就把拼接结果第 6 项放回原序列第 12 项。**单个 rank 即使知道所有索引，也无法凭空补齐另外 12 行输出。**

存档第 79–82 行展示了 `argsort`，第 42 行只给出恢复函数的位置。源码补查见[生成逆索引、聚合和恢复](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1650-L1698)。这里的聚合用于拼回输出，与第 3 节取用 KV 的通信分属两个环节。

## 5. 两篇文档打包后，为什么要先按 rank 拼接？

换成 2 个 rank，把长度 4 和 8 的两篇文档打包，第二篇从全局位置 4 开始。假设文档之间互不可见，每篇内部做包含自身的因果注意力。两篇分别做首尾配对，第一篇分出 `[0,3]` 和 `[1,2]`，第二篇分出 `[4,5,10,11]` 和 `[6,7,8,9]`。

| 展平后每 6 项切一份 | rank 0 拿到的原位置 | rank 1 拿到的原位置 | 两边的有效 QK 对数 |
|---|---|---|---|
| 先凑齐同一 rank 的两篇片段 | `[0,3,4,5,10,11]` | `[1,2,6,7,8,9]` | 23、23 |
| 先拼完一整篇，再拼下一篇 | `[0,3,1,2,4,5]` | `[10,11,6,7,8,9]` | 13、33 |

第二篇从头计数，位置 4 只看见自己。第一种排法下，rank 0 的工作量是 $(1+4)+(1+2+7+8)=23$。第二种排法让 rank 0 拿走整篇短文和长文开头两行，只剩 $(1+2+3+4)+(1+2)=13$ 对。即使两边行数相同，切错地方仍会破坏均衡。

这是存档第 132–138 行所说的布局问题。源码补查见[逐篇检查长度并沿列拼接](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L260-L297)。每篇长度都要能被 4 整除。文档隔离要靠相应的掩码保证，仅靠位置重排无法隔离两篇文档。此例沿用 [[per-document-head-tail-load-balancer]]，不能把上一节单篇的两半切法直接套到多篇输入上。

## 6. 读源码时先核对这两个入口

- **显式切分。** 存档第 114–126 行显示，`_context_parallel_shard` 会把全局调度模式设为 `MODULE_WRAPPER`，并按 `load_balancer is not None` 写入全局均衡开关。省略均衡器会关闭均衡。
- **上下文管理器。** 源码补查显示，[旧入口](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L1580-L1598)会调用[默认策略工厂](https://github.com/pytorch/pytorch/blob/a07d9d5048965617e6b5aa27947846221b6c3f5f/torch/distributed/tensor/experimental/_context_parallel/_load_balancer.py#L475-L483)。只有全局开关开启且序列长度满足整除要求，工厂才返回 HeadTail。恢复时若省略均衡器，也会调用这个工厂。自定义重排时，切分和恢复最好显式传入同一策略。

> [!question]- 自测 · 如果长度是 12、CP 组有 4 个 rank，结果一定会报错吗？
> 要看入口。显式使用 HeadTail 会在生成索引时失败，因为 12 不能被 8 整除。默认工厂会返回 `None`，不做首尾重排。普通张量连续分片仍能让每个 rank 分到 3 个位置。

> [!example]- 用 Python 复算四轮可见位置
> 下面模拟索引和切片，可直接用 Python 3 运行。逐行比较排序后的键列表，能同时发现漏算、重复和未来位置泄漏。它不执行多卡通信或注意力内核。
>
> ```python
> blocks = [list(range(i, i + 2)) for i in range(0, 16, 2)]
> shards = [blocks[r] + blocks[7-r] for r in range(4)]
> seen = [[] for _ in range(16)]
> for r, queries in enumerate(shards):
>     for i in range(4):
>         keys = shards[(r-i) % 4]
>         if i == 0:
>             for j, q in enumerate(queries):
>                 seen[q].extend(keys[:j+1])
>         elif i <= r:
>             for q in queries:
>                 seen[q].extend(keys[:2])
>         else:
>             for q in queries[2:]:
>                 seen[q].extend(keys)
> assert all(sorted(seen[q]) == list(range(q+1)) for q in range(16))
> print(seen[12])  # [2, 3, 12, 0, 1, 6, 7, 8, 9, 4, 5, 10, 11]
> ```

对照阅读可看 [[how-does-pytorch-cp-shard-sequences|原总结]]、[[pytorch-cp-review-comparison|两版差异与匿名复核记录]]。进一步查阅 [[ring-attention|分块 softmax 与通信]] 和 [[cp-load-balancers|三种负载均衡策略]]。
