---
title: "Understanding Stragglers：用反事实分析估算慢节点拖累了多少训练时间"
type: entity
created: 2026-12-01
updated: 2026-12-22
tags: [论文, 性能诊断]
sources:
  - "[[raw/2026-12-01-understanding-stragglers]]"
  - https://www.usenix.org/conference/osdi25/presentation/lin-jinkun
---

在字节跳动筛选后的 3079 个大模型预训练作业中，作者通过轨迹重放估算，约 42.5% 的作业因掉队者慢了至少 10%，总计浪费了 10.4% 的已分配 GPU 时数。只有 1.7% 的慢作业能靠修正最慢的 3% worker 挽回一半以上的延迟。排查时应先区分哪个进程在等、哪个操作让它等，再决定换机器还是改负载分配。[第 4 页§3.1](../raw/2026-12-01-understanding-stragglers.pdf#page=4) · [第 7 页图 3](../raw/2026-12-01-understanding-stragglers.pdf#page=7) · [第 8 页图 6](../raw/2026-12-01-understanding-stragglers.pdf#page=8) · [第 9 页§5.1](../raw/2026-12-01-understanding-stragglers.pdf#page=9)

**论文信息**　Jinkun Lin、Ziheng Jiang、Zuquan Song、Sida Zhao、Menghan Yu、Zhanghan Wang、Chenyuan Wang、Zuocheng Shi、Xiang Shi、Wei Jia、Zherui Liu、Shuguang Wang、Haibin Lin、Xin Liu、Aurojit Panda、Jinyang Li，[[raw/2026-12-01-understanding-stragglers|Understanding Stragglers in Large Model Training Using What-if Analysis]]，OSDI 2025 会议版。PDF 第 1 页是会议封面，第 2 页开始正文。本文所有页码按 PDF 物理页标注。[第 1 页封面](../raw/2026-12-01-understanding-stragglers.pdf#page=1) · [第 2 页正文首页](../raw/2026-12-01-understanding-stragglers.pdf#page=2)

## 摘要全译

大语言模型（LLM）训练是当今要求最苛刻的分布式计算任务之一，通常需要数千张 GPU，并在机器之间频繁同步。这种负载模式使训练容易受到掉队者（stragglers）的影响，少数运行较慢的工作进程就可能让训练停滞。我们在字节跳动发现，掉队现象并不总能简单地归因于硬件故障，也可能源自多种复杂因素。本工作利用从字节跳动大语言模型训练集群收集的五个月轨迹，对大语言模型训练中的掉队问题展开全面研究。核心方法是反事实分析（what-if analysis），即模拟完全没有掉队者的场景，并与实际情况比较。我们用这一方法研究以下问题。（一）掉队者多频繁地影响训练作业，对作业性能有何影响？（二）掉队现象是否呈现时间或空间规律？（三）哪些因素可能是产生掉队者的根本原因？[第 2 页摘要](../raw/2026-12-01-understanding-stragglers.pdf#page=2)

## 怎样重建没有掉队者的一步

### 先把等待与实际传输分开

论文使用 2024 年 1 月 1 日至 5 月 31 日的生产轨迹，只纳入至少 128 张 GPU 的预训练作业，含稠密、MoE、长短上下文模型。单作业内分配同类 GPU，作业在运行期间独占这些设备。服务器每台 8 卡，集群使用三层 Clos 网络，作者说明专用训练网络留有充足余量。因此本文的通信结论依赖这套环境。[第 4 页§3.1](../raw/2026-12-01-understanding-stragglers.pdf#page=4)

定制 Megatron-LM 的 NDTimeline 默认采样 10% 的训练步，周期性校准跨机时钟。按训练步、微批次、流水线并行（PP）rank 和数据并行（DP）rank 记录前反向计算、前反向收发、参数 AllGather 和梯度 ReduceScatter。一次计算记录覆盖多个 GPU 内核。[第 5 页表 1](../raw/2026-12-01-understanding-stragglers.pdf#page=5)

若同一集合通信或点对点配对的参与者集合为 $G$，rank $i$ 的启动与结束时间为 $s_i,e_i$，则估计传输时长 $d_i=e_i-\max_{j\in G}s_j$。提前到达者的等待由新时间线重算。[第 5 页§3.2](../raw/2026-12-01-understanding-stragglers.pdf#page=5)

**算例。** 两张卡在 2 ms 和 8 ms 进入集合通信，都在 11 ms 完成。第一张卡记录了 9 ms，但估计传输只占 3 ms，另 6 ms 是等待。若只因它的通信区间更长就更换其网卡，可能完全没有改善。应回溯第二张卡为何到 8 ms 才就绪。

### 按依赖重放与局部修复

1. **估计理想操作时长。** 对同类、可比的计算操作取均值，模拟总计算量在各进程之间重分配。对数据量相同的通信操作取传输时长中位数，减少网卡或交换机长尾事件对基准的影响。[第 6 页§3.2](../raw/2026-12-01-understanding-stragglers.pdf#page=6)
2. **重放依赖。** 同一执行流按次序运行，跨流遵守先收后算、先算后发。首个微批次前向依赖参数聚合，末个微批次反向之后才能发起梯度同步。操作在所有前驱完成时启动，通信要等所有参与方都启动后再加各自的传输时长。允许独立计算与通信重叠。[第 6 页图 2](../raw/2026-12-01-understanding-stragglers.pdf#page=6) · [第 7 页§3.2 续](../raw/2026-12-01-understanding-stragglers.pdf#page=7)
3. **选定反事实。** 保持全部原始时长重放得到 $T$，全部均衡得到 $T_{\rm ideal}$。若研究某类操作单独造成的损失，保留该类的原时长、均衡其余操作。若研究修好一组 worker 能省多少，则只替换这组操作的时长，其他保持原样，得到 $T_{\rm ideal}^{W}$。两种实验所问的问题不同。[第 7 页式 1–3](../raw/2026-12-01-understanding-stragglers.pdf#page=7) · [第 8 页式 4](../raw/2026-12-01-understanding-stragglers.pdf#page=8) · [第 9 页式 5](../raw/2026-12-01-understanding-stragglers.pdf#page=9)

$$
S=\frac{T}{T_{\rm ideal}},\qquad
R=1-\frac{1}{S},\qquad
M_W=\frac{T-T_{\rm ideal}^{W}}{T-T_{\rm ideal}}.
$$

$S$ 是慢了多少倍，$R$ 是独占同一批 GPU 时可节省的已用 GPU 时数占比，$M_W$ 是只修复集合 $W$ 能挽回的额外耗时比例。若 $T=120$ 秒、$T_{\rm ideal}=100$ 秒、局部修复后为 110 秒，作业比理想状态慢 20%，已用资源中可节省约 16.7%，该局部修复可挽回一半延迟。多个修复可能改变关键路径，贡献比例不能简单相加。

## 实验清单

### 生产轨迹中的分布和归因

| 研究问题 | 样本、对照或判据 | 结果与证据 |
|---|---|---|
| 掉队有多普遍 | 对每个作业比较原始与全部均衡的重放时间 | 约 42.5% 的作业慢至少 10%。作业资源浪费率的 P50、P90、P99 为 7.8%、21.3%、45.0%，汇总 GPU 时数的浪费率为 10.4%。两种统计的分母不同。[第 3 页§1](../raw/2026-12-01-understanding-stragglers.pdf#page=3) · [第 7 页图 3](../raw/2026-12-01-understanding-stragglers.pdf#page=7) |
| 是少数尖峰还是持续拖慢 | 每个慢作业随机选 15 步，将单步降速比除以该作业总体降速比 | P50、P90、P99 为 1.00、1.06、1.26。多数步与作业总体减速接近。这里的 1.06 并非相对理想步骤仅慢 6%。[第 7 页图 4](../raw/2026-12-01-understanding-stragglers.pdf#page=7) |
| 哪类操作影响大 | 每次只让一类操作保留原时长，其他均衡。PP 配对的收发合看 | 该集群主要受前反向计算拖累，PP 通信比 DP 通信略突出，原因之一是预热、排空阶段的收发难以被覆盖。作业规模与降速未呈明显正相关，不能据此断言规模无关。[第 8 页图 5、§4.3–4.4](../raw/2026-12-01-understanding-stragglers.pdf#page=8) |
| 只修少数进程是否有效 | 先按单个 worker 的影响排序，再修排名前 3% 的集合。大作业用所属 DP、PP 两组降速的较小值近似，模拟次数由二者乘积降为二者之和 | 只有 1.7% 的慢作业能挽回超过一半延迟。但问题 worker 主导的作业降速比为 3.04，文中给出的平均值为 1.28，低频故障仍可能很严重。[第 8 页图 6](../raw/2026-12-01-understanding-stragglers.pdf#page=8) · [第 9 页式 5、§5.1](../raw/2026-12-01-understanding-stragglers.pdf#page=9) |
| 是否卡在最后一个 PP 阶段 | 仅均衡最后一段，未采用 PP 的 21.1% 作业将该项贡献记为 0 | 正文称有 39.3% 的作业可因此挽回至少一半延迟。**(存疑：图 7 标注 50% 处的累计概率为 0.636，按补集得到严格超过一半者约 36.4%。正文使用大于等于，未给出恰为 50% 的样本数，不能确认差异来源。)** [第 9 页图 7、§5.2](../raw/2026-12-01-understanding-stragglers.pdf#page=9) |
| 长上下文为何容易掉队 | 用同一微批次前反向耗时的 Pearson 相关系数作代理，经验阈值为 0.9。PP 度至少 3 时选第二阶段，否则选第一阶段，并按脚注排除嵌入干扰 | 21.4% 的慢作业被判为可能受序列长度不均影响，平均降速比 1.34。图 12 中较长上下文组总体更慢。这是相关性筛查，未对每个作业做因果干预。[第 10 页图 8–10、脚注 4](../raw/2026-12-01-understanding-stragglers.pdf#page=10) · [第 11 页图 11–12](../raw/2026-12-01-understanding-stragglers.pdf#page=11) |

### 有实际干预的案例

**末段计算量。** 一个四阶段作业每段各有九层 Transformer，但末段还要计算词表 logits，仅此项就超过普通层耗时的九倍。末段前向、反向时间分别为阶段均值的 2.07 倍和 1.41 倍。人工调整层数后，作业加速 9.9%，末段前向仍为其他阶段的 1.55 倍。整层迁移的粒度限制了能达到的均衡程度。[第 9 页§5.2](../raw/2026-12-01-understanding-stragglers.pdf#page=9) · [第 10 页§5.2 续](../raw/2026-12-01-understanding-stragglers.pdf#page=10)

**长序列。** 对按文档独立计算注意力的微批次，长度为 $s_i$ 的序列贡献的二次项合计约为 $\sum_i s_i^2$。同为 32K token，一条 32K 与三十二条 1K 的二次项比为 $(32K)^2/[32(1K)^2]=32$，不代表整步时间相差 32 倍。图 9 的代表作业验证了该量与微批次耗时的关系。作者按长度降序，用线性模型估计负载并贪心地跨 DP rank 重排序列，以 PyTorch 分布式 KVStore 交换，再在每个 rank 内按总长度组成微批次。一个最长 32K 的作业实测吞吐提高 23.9%，代价是部分 rank 的显存需求可能上升，且 PP 内部气泡仍在。[第 10 页图 9–10](../raw/2026-12-01-understanding-stragglers.pdf#page=10) · [第 11 页§5.3、脚注 5](../raw/2026-12-01-understanding-stragglers.pdf#page=11)

**Python 垃圾回收（GC）。** 不同进程在不同训练步暂停，前向内核发射受阻，慢进程于是轮换出现。作者在一个 128 个 DP rank 的作业中改成每 500 步统一回收，报告性能改善 12.6%。间隔太短会频繁停顿，过长可能内存耗尽。这个参数需逐作业调整，作者没有默认开启。后期停顿变长可能与内存泄漏有关，原文只作推测。[第 11 页图 13、§5.4](../raw/2026-12-01-understanding-stragglers.pdf#page=11) · [第 12 页§5.4 续](../raw/2026-12-01-understanding-stragglers.pdf#page=12)

**两类较少见的问题。** 部分作业在重跑时观察到频繁的显存段分配和释放，与 PyTorch CUDA 分配器碎片相关。另有 MoE 作业的 ReduceScatter 阻挡无关内核启动，增大 CUDA_DEVICE_MAX_CONNECTIONS 后情况缓解。共享硬件队列造成伪依赖是作者假设，未确认唯一根因。两者均无全样本收益量化。[第 12 页§5.5](../raw/2026-12-01-understanding-stragglers.pdf#page=12)

### 估计值怎样得到验证

- **原轨迹回放。** 模拟与实际平均单步耗时偏差的中位数为 1.3%，P90 为 5.5%。CPU 数据加载、长序列填充等启动延迟未完整建模，作者剔除约 5% 误差阈值以上的轨迹。(存疑：§3.3 写大于等于 5%，§6 与 §7 写大于 5%。) [第 7 页§3.3](../raw/2026-12-01-understanding-stragglers.pdf#page=7) · [第 12 页§6](../raw/2026-12-01-understanding-stragglers.pdf#page=12) · [第 13 页§7](../raw/2026-12-01-understanding-stragglers.pdf#page=13)
- **人为注入慢进程。** DP、PP、TP 度均为 4，CP 度为 1。在全局 rank 0 上用后台进程周期性运行 $10K\times10K$ 矩阵乘，改变发射间隔。三档实际降速比 1.16、1.40、2.03，对应模拟 1.21、1.42、1.98。它检验了这类计算干扰，未覆盖所有网络与主机故障。[第 12 页§6](../raw/2026-12-01-understanding-stragglers.pdf#page=12) · [第 13 页§6 续](../raw/2026-12-01-understanding-stragglers.pdf#page=13)
- **线上应用。** SMon 用 DP、PP 坐标绘制作业及单步热图。部署首月辅助定位三例故障机器、一例序列长度不均、一例流水线分层不均。原文没有提供报警准确率或完整的误报统计。[第 13 页图 14、§8](../raw/2026-12-01-understanding-stragglers.pdf#page=13) · [第 14 页§8 续](../raw/2026-12-01-understanding-stragglers.pdf#page=14)

## 证据局限与复现要点

去掉重启超过 15 次的作业、无法有效重放的作业以及高误差轨迹后，分析只覆盖所记录作业的 38.2% 和 GPU 时数的 56.4%。若 TP 或 CP 组内一直有一张卡拖慢全部微批次，其他微批次也没有可用的快参照，均衡重放会低估损失。文中没有给出跨所有作业统一的模型规模、精度和批量，不能将总体比例套到某个指定配置。[第 13 页§7](../raw/2026-12-01-understanding-stragglers.pdf#page=13)

复现优先保留步号、微批次号、并行组、流、通信对应关系和跨机时钟偏移。先验证原轨迹的重放误差，再比较单类保留、局部修复、全部修复三种重放。作业降速阈值在 §4.2 写成 $S>1.1$、§5 写成 $S\ge1.1$，复算时应明确边界。[第 7 页§4.2](../raw/2026-12-01-understanding-stragglers.pdf#page=7) · [第 8 页§5](../raw/2026-12-01-understanding-stragglers.pdf#page=8)

### PyTorch 与昇腾 NPU 验证设想

(推测) 在 PyTorch 与昇腾 NPU 的独立测试作业中，分组改变末段工作量、序列长度分布和主机 GC 时机，每次只改一项。将 HCCL 集合通信的各 rank 就绪时刻与完成时刻配对，和主机发射时间线对齐。对比实际移除干扰后的单步收益与反事实预测，若二者差距大，补采数据加载、图编译、设备流等待和内存分配事件。这里没有昇腾实测数据。

## 自测

1. **显示通信最慢的 rank 是不是故障源？** 未必。它可能最早到达，通信区间包含了等待其余 rank 的时间。先看最晚启动者的前驱操作。
2. **作业降速比为 1.25，可节省多少原有 GPU 时数？** 在独占且卡数不变时为 $1-1/1.25=20\%$。25% 是相对理想耗时多出的比例。

相关笔记见 [[megascale]]、[[wlb-llm]] 和 [[charon]]。WLB-LLM 提供了微批次均衡的另一种设计，Charon 则从候选配置出发预测执行时间线。
