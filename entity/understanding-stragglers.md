---
title: "Understanding Stragglers：用反事实分析估算慢节点拖累了多少训练时间"
type: entity
created: 2026-12-01
updated: 2026-12-02
tags: [论文, 性能诊断]
sources:
  - "[[raw/2026-12-01-understanding-stragglers]]"
  - https://www.usenix.org/conference/osdi25/presentation/lin-jinkun
---

这项研究估算一个慢节点究竟让整个训练作业多跑了多久。同步训练中，最先算完的 GPU 往往在集合通信里等待最久。给它换网卡可能毫无收益，因为真正拖慢训练的是另一个尚未算完的 rank。作者把同一份生产轨迹重放两次，改变特定操作的耗时，观察延迟如何沿依赖关系传播到整步结束。

## 怎样重建没有掉队者的一步

样本来自字节跳动 2024 年 1 至 5 月的 3,079 个预训练作业，每个作业至少使用 128 张 GPU。采集器默认抽取 10% 的训练步，记录各微批次在各流水线阶段的前向、反向、点对点收发、参数聚合和梯度同步，给不同机器的时间戳对时。对于一次通信，各方最晚的启动时间到本 rank 完成之间的时长用于估算传输时间。早到的 rank 等待同伴的时间由模拟器重新计算。[表 1 的采样粒度与通信分类](../raw/2026-12-01-understanding-stragglers.pdf#page=5)

模拟器保持同一执行流中的先后关系，也保持跨流、跨 rank 的约束。以一个中间流水线阶段为例，收到上游激活才能算前向，计算结束才能向下游发送。独立的通信与计算可以重叠。在要均衡的同类操作中，作者用平均计算时长模拟总工作量的重新分配，用传输时长中位数降低少数网络长尾对通信基准的影响。所有前驱就绪后才启动操作，由此生成新的完成时间。分别只均衡几个 worker、一个流水线阶段或所有操作，就能比较各自能挽回多少时间。[图 2 的跨流依赖](../raw/2026-12-01-understanding-stragglers.pdf#page=6)

## 哪些掉队值得处理

用原始时长重放得到 $T$，全部均衡得到 $T_{\mathrm{ideal}}$。降速比为 $S=T/T_{\mathrm{ideal}}$，独占设备时可节约的 GPU 时数占比为 $1-1/S$。约 42.5% 的被分析作业比理想情形慢至少 10%。合计 GPU 时数的估算损失为 10.4%。在慢作业中，只把最慢的 3% worker 调到理想速度，能解释一半以上延迟的作业仅占 1.7%。把调查优先级放在单机健康度上，会遗漏许多由工作分配导致的问题。[图 3 的资源浪费分布](../raw/2026-12-01-understanding-stragglers.pdf#page=7) · [图 6 的局部修复实验](../raw/2026-12-01-understanding-stragglers.pdf#page=8)

**流水线末段。** 一个四阶段作业每段都分了九层 Transformer，但末段还要计算词表 logits，仅这项计算的耗时就超过一个普通层的九倍。末段前向时长达到平均阶段的 2.07 倍。人工调整层数后，作业加速 9.9%，而整层迁移的粒度仍限制了进一步均衡。[第 5.2 节的实测与图 7](../raw/2026-12-01-understanding-stragglers.pdf#page=9)

**长序列。** 设同一微批次中各序列长度为 $s_i$。总 token 数相同，注意力计算量仍随 $\sum_i s_i^2$ 变化。一条 32K 序列和三十二条 1K 序列的这一项相差 32 倍，慢 rank 还会随采到的样本改变。作者按预测计算量在数据并行 rank 之间贪心分配序列，再在各 rank 内按总长度组微批次。在一个最大长度为 32K 的作业上，吞吐提高 23.9%，作者也指出此举可能增加部分 rank 的显存需求。[图 8、9 的微批次轨迹](../raw/2026-12-01-understanding-stragglers.pdf#page=10) · [第 5.3 节的重分配实验](../raw/2026-12-01-understanding-stragglers.pdf#page=11)

估算的边界来自观测粒度。数据加载等 CPU 操作没有完整进入轨迹。若一整个张量并行组总被内部某张卡拖慢，微批次之间也可能没有可供比较的快样本。筛除反复重启、轨迹不足或重放误差过大的作业后，分析覆盖所记录作业的 38.2%、GPU 时数的 56.4%。[第 7 节的样本筛选](../raw/2026-12-01-understanding-stragglers.pdf#page=13)

原文：[[raw/2026-12-01-understanding-stragglers|Understanding Stragglers in Large Model Training Using What-if Analysis]]（OSDI 2025）。相关笔记：[[megascale]]、[[wlb-llm]]。
