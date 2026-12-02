---
title: "MoEBlaze：减少专家路由和中间激活产生的显存流量"
type: entity
created: 2026-12-01
updated: 2026-12-02
tags: [论文, MoE]
sources:
  - "[[raw/2026-12-01-moeblaze]]"
  - https://proceedings.mlsys.org/paper_files/paper/2026/hash/9032e5c9ec394ce768a2fa9bdc56af6c-Abstract-Conference.html
---

MoEBlaze 优化的是 MoE 层把 token 分给专家、执行前馈网络、再把结果合回 token 的过程。假设输入有 $L$ 个 token，隐藏维度为 $d$，每个 token 选 $k$ 个专家。如果先把激活按专家重排并复制，单个路由缓冲区就需要 $Lkd$ 个元素。路由其实只指定“哪个 token 由哪个专家处理”，可以先保留整数索引，在矩阵乘真正用到激活时再读取相应行。[图 1](../raw/2026-12-01-moeblaze.pdf#page=3)

## 两个方向的索引各解决什么问题？

按专家排列的 token ID 列表长度为 $Lk$，另用 $E+1$ 个偏移量标记 $E$ 个专家在列表中的起止位置。每个专家因此能直接找到属于自己的输入行。反过来，按 token 记录选中的专家及其结果在紧凑列表中的位置，使输出端能找到同一 token 的 $k$ 路结果，按门控权重合并。以图 2 的 token 0 为例，它由专家 2、3 处理，对应紧凑列表的下标 5、7。保存这两个位置，合并时就可以回访两行结果，免去保存两份完整输入激活。[图 2](../raw/2026-12-01-moeblaze.pdf#page=5)

构建索引也有代价。若将所有“专家 ID、token ID”对做全局排序，就会多轮读写显存。论文先建立临时的 token–专家标记矩阵；各专家按列计数，对计数取前缀和得到专家的起点，再以分块扫描得到每个 token 在该专家内部的偏移。两种偏移相加就是唯一的写入位置，多个线程可并行写入紧凑索引，无需争抢同一个计数器。临时矩阵仍需 $O(LE)$ 空间，作者举例按每格一字节、200 万 token、100 个专家估算约 200 MB，用完即可释放。[§4.2 的索引构建](../raw/2026-12-01-moeblaze.pdf#page=6)

## SwiGLU 的前向保存什么、反向重算什么？

SwiGLU 同时需要 $A=XW_1$ 和 $B=XW_2$，再计算 $Y=\mathrm{SiLU}(A)\odot B$。融合内核按专家索引从原张量读一次输入，供两个投影共用，在寄存器或共享内存里完成逐元素门控。按算法 1 的保存列表，反向可用 $A$、$B$ 和 $Y$，其中 $Y$ 用于末次投影的权重梯度。前向无需为 $\mathrm{SiLU}(A)$ 再保留一份完整张量，反向从 $A$ 重算即可。这样把便宜的逐元素运算换成更少的全局显存访问；两条分支对输入的梯度也可分块汇总。[§5.2](../raw/2026-12-01-moeblaze.pdf#page=7) · [算法 1](../raw/2026-12-01-moeblaze.pdf#page=8)

## 实验测量的是哪一段？

主要基线是 MegaBlocks，主实验在单张 H100 上测一个 MoE 层的前向加反向，计时排除优化器更新，激活空间通过 PyTorch 保存张量钩子统计。SwiGLU 的 conf3 采用输入维度 1024、16 个专家、top-4、批量 32、序列长 2048；图 5 约从 40,000 MB 降至 10,000 MB。该数字衡量保存的激活，不能直接换算整模型最大规模。表 3 的 100 万 token 分发微基准也展示了差异：Qwen3 配置从 5.1 ms 降至 2.1 ms，Mixtral 配置从 1.9 ms 降至 1.4 ms，收益随专家数及 top-k 改变。[表 1](../raw/2026-12-01-moeblaze.pdf#page=8) · [图 5](../raw/2026-12-01-moeblaze.pdf#page=9) · [表 3](../raw/2026-12-01-moeblaze.pdf#page=10)

即时收集的输入行不连续。作者在约 40 万 token 的微基准上测得，相比单独执行连续输入的 GEMM，收集增加约 30% 开销；全层节省来自省掉重排张量及其访存。分布式实验展示了最多 8 卡的 FSDP，专家并行中跨节点的 All-to-All 与本地分发内核如何融合仍列为后续工作。[§7.3](../raw/2026-12-01-moeblaze.pdf#page=10) · [图 7 与 §8](../raw/2026-12-01-moeblaze.pdf#page=11)

原文：[[raw/2026-12-01-moeblaze|MoEBlaze: Breaking the Memory Wall for Efficient MoE Training on Modern GPUs]]（MLSys 2026）。相关笔记：[[deepseekmoe]]、[[glu-variants-improve-transformer]]、[[dp-fsdp-zero-ep-parallelism]]。
