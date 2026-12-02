---
title: "Zorse：混用不同 GPU 时怎样安排流水线与 ZeRO 分片"
type: entity
created: 2026-12-01
updated: 2026-12-02
tags: [论文, 异构训练]
sources:
  - "[[raw/2026-12-01-zorse]]"
  - https://proceedings.mlsys.org/paper_files/paper/2026/hash/bfa6dd59c1d7f7c785909f9ff7cffe67-Abstract-Conference.html
---

Zorse 将带高速互联的一组 GPU 用于数据并行（DP），让不同组通过流水线并行（PP）交换激活和梯度。异构集群里，快卡未必有成比例的大显存。如果直接给快卡更多层，它可能先耗尽显存；如果把参数完全分片，又会因同一组权重随每个微批次反复收集而消耗带宽。

## 怎样让一次参数收集服务多个微批次？

图 3 的 20 层模型分给三组 GPU，各组分别承担 8、4、8 层。每组拆成四个 ministage，所以第一组每个 ministage 有两层，第二组只有一层。以第一组的第一个 ministage 为例，它连续让三个微批次经过第 1–2 层，这组权重可以一直留在显存。之后才轮到该组的下一个 ministage；反向按相反次序进行。GPU 只需容纳当前和正在预取的下一组 ministage 参数，未用部分可以放在主机内存。[图 3](../raw/2026-12-01-zorse.pdf#page=4)

设该设备组分到 $L$ 层，一轮有 $M$ 个微批次。按表 1 的比较口径，PP+ZeRO-3 每层每微批次需在前、反向各收集一次，即 $2LM$ 次 AllGather。Zorse 按 ministage 集中执行，把次数降至 $2L$；PP+ZeRO-2 的收集次数是 $L$，代价是整段参数需要驻留。每个 ministage 完成所有微批次反向后就启动该部分的梯度同步和优化器更新，更新完立即释放梯度，还能与下一段反向重叠。集中执行前向会拉长层边界激活存活期，因此系统同时对层内激活重算，对层边界激活做 CPU 卸载和预取。[表 1](../raw/2026-12-01-zorse.pdf#page=4) · [图 4](../raw/2026-12-01-zorse.pdf#page=5)

## 怎样分组和分层？

设备按带宽构成加权图，规划器先对多个组数尝试近似最小割，把带宽高的链路尽量留在组内，用来做参数和梯度集合通信。随后按各组实测的层处理速率总和分配层数，再枚举微批大小和每组 ministage 数，用耗时模型与显存上限筛选。相邻阶段的 GPU 数可以不同。比如图 5 把一个区域的 1 卡和 2 卡节点合成三卡阶段，再接另一区域的四卡阶段；组间重排微批次，较快设备可以多承担一些样本。这样跨区域的慢链路主要承担阶段边界的数据传输。[图 5](../raw/2026-12-01-zorse.pdf#page=5) · [图 6](../raw/2026-12-01-zorse.pdf#page=6)

## 吞吐提高的条件

在 4 张 H100 与 16 张 A100 组成的集群 A 上，Llama 7B 的 Zorse 与 TorchTitan-Het 分别为 4,371 和 4,224 TFLOP/s，差距较小。到 Llama 65B，后者已显存不足，Zorse、HexiScale 和 Cephalo 分别为 5,239、2,049、1,938 TFLOP/s。随着显存压力增大，按算力均分工作、又能让参数及时换出的收益才显现。论文还在同构设备上单独改变 ministage 数：最大交错程度可减少约 40% 显存占用，同时损失约 20% 吞吐。分得更细会增加流水线开销，只有因此避免溢出、或能给快卡分配更合理的层数时，这项代价才可能被抵消。主机也要有空间存放参数与边界激活，且 CPU–GPU 带宽需足以覆盖预取。[图 9](../raw/2026-12-01-zorse.pdf#page=10)

为何还要记录利用率？跨两个 AWS 区域的 128 卡集群 C 上，Llama 33B 的 Zorse 达到 1,549 TFLOP/s，约为仍能运行的 Cephalo 的两倍；但该配置的硬件 FLOPS 利用率仅为 15.44%，明显低于同一集群跑 7B 的 39.24%。即使新方案比对照组快，受慢链路、每卡容量和气泡限制，仍可能有相当多的理论算力未能转化成吞吐。[表 3](../raw/2026-12-01-zorse.pdf#page=9)

原文：[[raw/2026-12-01-zorse|Zorse: Optimizing LLM Training Efficiency on Heterogeneous GPU Clusters]]（MLSys 2026）。相关笔记：[[hexiscale]]、[[pipeline-parallel]]、[[dp-fsdp-zero-ep-parallelism]]。
