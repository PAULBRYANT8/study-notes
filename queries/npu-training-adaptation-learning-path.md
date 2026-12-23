---
title: NPU 训练适配方向要具备哪些知识，怎么学？
type: query
created: 2026-07-26
updated: 2026-12-23
tags: [ascend, npu, 训练适配, 学习路线, 职业规划]
sources:
  - 个人规划，无外部材料。技术栈细节（工具名、组件名）以当前 CANN / torch_npu 版本官方文档为准
---

**结论：这个岗位的护城河不是"会用某个框架"，而是能在一次训练异常里，从 Python 调用栈一路定位到某个 AI Core 上的算子实现、或某一次集合通信——即跨层定位能力。因此学习路线不能按"学完 A 再学 B"组织，而应该先把整条链路打通到能跑一个最小闭环，再按 精度 → 性能 → 硬件 三轮向下加深。**

(推测) 工具和文档会逐步降低用 torch_npu 跑通模型的门槛。我的学习重点是遇到异常时，能判断先查哪一层、拿什么证据验证。

---

## 一、先看清岗位的能力模型

整个技术栈自上而下是这样的，每一层你需要达到的程度并不一样：

| 层 | 代表物 | 你需要的程度 | 不达标的后果 |
|---|---|---|---|
| 模型 / 训练脚本 | Megatron-LM、MindSpeed、HF Trainer | 读懂、能改并行配置 | 分不清是模型写法问题还是后端问题，反复甩锅 |
| 框架 | PyTorch dispatcher、autograd、内存分配器 | **精通，这是主场** | 只能照着已有 patch 抄，遇到新算子束手无策 |
| 图 / 编译 | TorchAir、GE、torch.compile | 能看懂图、能定位融合引入的差异 | 图模式一开就崩，只能退回单算子模式牺牲性能 |
| 算子库 | aclnn、ATB、Ascend C 手写算子 | 能读、能改、能写简单的 | 遇到"算子不支持/精度不对"就卡死 |
| 通信 | HCCL、集合通信算法 | 能读拓扑配置、能拆通信耗时 | 大集群一上规模就查不出瓶颈 |
| 运行时 | AscendCL、stream/event、device 管理 | 知道下发模型和同步语义 | 看不出 host bound，误判成算子慢 |
| 硬件 | DaVinci Cube/Vector、内存层级 | 知道数据怎么流，能估 roofline 上限 | 不知道优化的天花板在哪，白干 |

从这张表里抽出来的**三个核心能力**，是真正稀缺、也是决定你在这行能走多远的：

1. **精度定位**——GPU 上对的，NPU 上不对，找到是哪一层、哪一个算子、什么原因。
2. **性能定位**——同一个模型 NPU 比 GPU 慢 30%，说清楚是算子慢、通信慢、下发慢还是内存问题。
3. **迁移设计**——来一个新模型结构或新并行策略，能提前判断在 Ascend 上要改哪些地方、风险在哪。

后面所有的学习安排，都是为了这三件事服务。

---

## 二、前置检查（缺了先补，控制在两周内）

不要跳过这一节。下面任何一项明显欠缺，后面的主线都会走得很痛苦：

- **Linux + 调试**：[[linux-debugging-for-npu-adaptation]] 整理了 gdb 看 core dump、pdb、`perf top`、`strace`、dmesg 和分层排障流程。遇到没有 Python traceback 的崩溃时，需要能看原生调用栈。
- **C++（读 > 写）**：[[cpp-reading-for-pytorch-backends]] 整理了模板、RAII、智能指针、宏展开以及从 schema/注册追到设备 kernel 的方法。目标是能读懂 ATen 和 torch_npu 的 C++ 层，不要求你写出漂亮的现代 C++。
- **Python 进阶**：[[python-advanced-mechanisms-for-pytorch]] 整理了装饰器、上下文管理器、`__torch_function__` / `__torch_dispatch__` 一类的钩子机制，以及 C 扩展是怎么被调用的。
- **Python 环境与依赖**：[[pip-requirements-file-format]] 速查 requirements 文件的逐行语法、pip 选项、拆分引用和环境变量写法。
- **深度学习基础的"数值"部分**：[[deep-learning-training-numerics]] 整理了反向传播的链式结构、混合精度（fp16/bf16 的表示范围与舍入）、loss scale 为什么存在、优化器状态占多少显存。**这部分薄的话，精度问题永远查不明白。**
- **一点数值分析常识**：[[floating-point-error-analysis]] 整理了浮点加法不满足结合律、误差如何累积、相对误差和绝对误差什么时候各自失效，以及如何设计跨设备比较容差。

自测题：说得出 bf16 相比 fp16 牺牲了什么、换来了什么，以及为什么用 bf16 训练往往可以不开 loss scale。答不上来就先补这块。

---

## 三、主线一：PyTorch 内部机制（0–3 个月，最高优先级）

**为什么排第一**：许多框架适配从 PyTorch 的扩展点进入，根因也可能在算子、运行时或驱动里。不理解扩展点，你做的每一件事都是照猫画虎。

### 要掌握的清单

| 主题 | 具体要弄清的问题 |
|---|---|
| dispatcher | DispatchKey 是什么、优先级怎么排、`PrivateUse1` 为什么是 NPU 的落脚点、fallback 机制怎么触发 |
| 算子注册 | `native_functions.yaml` 的 schema 语法、`TORCH_LIBRARY_IMPL` 怎么把实现挂上去、结构化算子（structured kernel）与普通算子的差别 |
| autograd | `derivatives.yaml`、`autograd::Function` 自定义反向、AOTAutograd 在 compile 路径上做了什么 |
| 内存 | caching allocator 的分配/复用策略、显存碎片怎么产生、`empty_cache` 什么时候有用什么时候是掩耳盗铃 |
| 流与同步 | stream 语义、event、读取设备数据何时触发同步（如 `.item()`、阻塞式 `.cpu()` 或打印数值）。只判断 shape 的断言通常无需读取设备数据 |
| torch_npu 结构 | 一个 aten 算子如何被转译到 aclnn 调用、format 转换在哪里发生、哪些算子走了 fallback |

### 动手项目（这两个做完，torch_npu 就不再是黑盒）

1. **在 CPU 上实现一个假后端**：以 CPU 内存模拟 `PrivateUse1` 设备。先验证设备注册、分配和 CPU 与目标设备之间的往返拷贝，再测试两个同设备矩阵的 `mm`。最后打开 `requires_grad`，对标量损失做反向并与 CPU 梯度对照。只注册 `add`、`mm` 和 `empty` 不足以保证 `.to()` 和反向链路可用，还要按实际调用检查拷贝、视图、设备守卫及反向所需算子。参考 [PyTorch PrivateUse1 后端集成教程](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)。
2. **给 torch_npu 补一个算子适配**：找一个当前 fallback 到 CPU 或未实现的算子，把它接到对应的 aclnn 接口上，写好测试对齐 CPU 结果。哪怕是很小的算子，走一遍完整流程（注册 → 实现 → 测精度 → 测性能）的价值极大。

### 验收标准

能不看资料回答：

- `a @ b` 从 Python 到 NPU kernel 中间经过哪几层，每层做了什么变换？
- 某个算子在 NPU 上没实现，运行时会发生什么？怎么查出是哪些算子在 fallback？
- 为什么有些 NPU 训练脚本里 `print(loss)` 会显著拖慢速度？

---

## 四、主线二：分布式训练（3–6 个月）

本库已有的 [[tensor-parallel]]、[[context-parallel]]、[[dtensor-placement]] 就是这条线的底座，**先把这些笔记吃透，不要另起炉灶**。

### 并行策略

| 策略 | 切什么 | 必须弄清的点 |
|---|---|---|
| DP / DDP | 数据 | 梯度 bucket、通信与反向的重叠 |
| ZeRO / FSDP | 优化器状态 → 梯度 → 参数 | [[dp-fsdp-zero-ep-parallelism\|ZeRO 各阶段及 FSDP 的参数聚合与分片时机]] |
| TP | 权重矩阵 | [[colwise-vs-rowwise-parallel]] 何时配对能省去中间通信；[[loss-parallel]] |
| SP | norm/dropout 的激活 | [[sequence-parallel]]，省的是冗余激活显存 |
| PP | 层 | [[pipeline-parallel]]：1F1B、interleaved 调度、气泡率、stage contract |
| CP | 序列维 | [[cp-sequence-sharding]]、[[ring-attention]]、因果掩码为什么会让等长分片负载不均（[[tp-vs-cp-sharding]]） |
| EP / MoE | 专家 | alltoall 的通信量、负载不均、容量因子 |

### 通信

- 原语语义：allreduce / reduce_scatter / allgather / alltoall / broadcast，以及 DTensor placement 到通信的映射（[[dtensor-placement]] 已经整理了）。
- 算法：ring 与 tree 的带宽项和延迟项分别怎么随规模变化，什么规模下该换。
- **HCCL 与 NCCL 的差异**——这是 NPU 适配岗必须拿下的差异点：拓扑感知方式、算法选择、超时与重试行为、环境变量、以及 rank 编排文件的组织形式。（具体的变量名和配置格式以当前 CANN 版本文档为准，版本间有变动，此处不写死。）

### 动手项目

1. 单机多卡跑通一个 7B 量级的 Megatron / MindSpeed 配置，然后**逐个维度改并行度**（TP 从 1 到 8、开关 SP、开关重计算），每次记录显存峰值和吞吐，画成表。这张表比读十篇博客有用。
2. 手写一个 ring allreduce。设 $N$ 个 rank 的输入各为 $S$ 字节，等分后依次做 ReduceScatter 和 AllGather。每个阶段有 $N-1$ 轮，每轮每个 rank 发送 $S/N$ 字节，所以每个 rank 合计发送 $2(N-1)S/N$ 字节，另接收等量数据。若单轮启动延迟为 $\alpha$、单向有效带宽为 $B$，收发可重叠，忽略归约计算和拥塞，则耗时近似为 $2(N-1)\alpha+2(N-1)S/(NB)$。
3. 在独立的两进程测试中设置有限超时，让一个 rank 跳过一次集合通信。记录各 rank 最后进入的操作和通信组，验证超时后能清理测试进程。

### 验收标准

给定模型规模 + 集群拓扑 + 显存容量，能算出：显存占用估算、每步通信量、推荐的并行切法，并说出为什么不选另外几种。

---

## 五、主线三：Ascend 软硬件栈（与主线二并行推进）

### 分层认知

可从 torch_npu、MindSpeed 等框架适配层向下追踪。单算子执行关注 aclnn 和自定义算子，图执行关注 TorchAir、GE 等后端，跨卡集合通信另看 HCCL。它们都涉及运行时、驱动和设备资源，实际调用路径取决于配置，不必逐层穿过所有组件。

### 硬件关键概念

- **Cube、Vector 与 Scalar** 分别承担矩阵运算、向量运算和标量控制等工作。耦合与分离架构的组织方式不同，后者的矩阵核、向量核可由各自的 Scalar 单元调度。Cube 空闲还可能源于访存、形状、主机下发或通信等待。参见 [Ascend C 的硬件架构说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)。
- **数据搬运**：典型矩阵路径从 GM 经 L1 把输入送到 L0A、L0B，用 L0C 存放累加结果。向量路径常在 GM 与 UB 之间搬运，UB 并非 L0C 的固定下一级。具体通路以目标芯片为准，结合 [[accelerator-architecture|算术强度和带宽]] 判断瓶颈。
- **静态 shape 友好**。动态 shape 会带来额外的编译/分档代价，这直接影响你在框架侧的设计选择（比如是否要做 padding 分桶）。
- **数据格式**：除了常见的 ND 布局，还有面向 Cube 的内部格式。格式转换是隐性开销大户，profiling 里经常能看到一堆 transdata 类算子。

### 图模式 vs 单算子模式

这是 NPU 适配的一个核心权衡，必须能讲清楚：单算子（eager）模式下发开销大但灵活、易调试；图模式（TorchAir / GE）有机会通过融合和批量下发减少开销，也可能付出编译、重编译和回退成本。比较时分开统计首步和稳态。**你要能判断一个模型该走哪条路，以及走图模式后精度出现差异时怎么二分。**

### 动手项目

1. 用 Ascend C 写一个 elementwise 算子（比如 gelu 或 add），完整做一遍 tiling 和 double buffer，接到 PyTorch 自定义算子上，和现成的 aclnn 版本对比性能与精度。**目的不是造轮子，是让"算子里面发生了什么"变成具体的东西。**
2. 拿一个真实模型跑 profiling，统计 Cube 类和 Vector 类算子的耗时占比，找出 top 5 耗时算子并解释为什么是它们。

### 验收标准

能解释：为什么某模型换了个 norm 实现后 NPU 利用率掉了 15%；为什么某些算子在 GPU 上无所谓、在 NPU 上却成了瓶颈。

---

## 六、专题 A：精度问题（适配岗最高价值的能力）

遇到 GPU 与 NPU 结果不一致，先固定输入、权重、精度和计算路径，必要时借助小规模高精度参考判定偏差来自哪一侧。

### 标准流程

1. **先判性质**：能否稳定复现？是否随机？固定种子和数据顺序，暂时关闭 dropout 或复用同一份 mask。在支持的环境中启用[确定性算法](https://docs.pytorch.org/docs/2.10/notes/randomness.html)，记录不支持的算子。随机的和稳定的，后面走完全不同的路。
2. **缩小规模**：能不能用 2 层模型、batch=1、seq=128 复现？若异常依赖特定并行组、长序列、编译路径或训练步数，缩小规模时要保留这些触发条件。
3. **逐层对比**：同一份权重和输入分别喂给 GPU 和 NPU，逐 module dump 输出比对，找到第一个偏离超阈值的层。（CANN 侧有现成的精度比对工具链，具体工具名和用法以你当前版本为准——未核实，不写死。工具不可用时，手写 forward hook dump 也完全够用。）
4. **单算子复现**：定位到层之后，把那个算子单独拎出来，用相同输入在两个平台上对比。
5. **归因**。

### 归因表

| 现象 | 优先怀疑 |
|---|---|
| 相对误差在 1e-3 量级且随层数缓慢累积 | 检查归约顺序、累加精度和近零参考值。单凭 1e-3 不能排除错误，需结合 [[floating-point-error-analysis\|绝对与相对容差]] |
| 某一层输出突然差几个数量级 | 算子实现差异或真 bug（越界、未初始化内存） |
| 出现 inf / nan，且从某一步开始 | 溢出：fp16 范围、loss scale、softmax 未做 max 减法 |
| 单卡对、多卡错 | 通信（归约顺序、算法）、或权重初始化未同步 |
| 前向对、反向错 | 反向算子的实现或注册问题、重计算路径不一致 |
| 每次运行结果都不同 | 随机数生成器行为不一致（dropout、init）、非确定性算子 |
| 开图模式错、关图模式对 | 融合算子的数值行为差异、常量折叠 |
| 精度模式开关一改结果就变 | 核对实际累加 dtype、算子选择与配置承诺，再与高精度参考比较 |

**关键判断习惯**：不要只盯 loss 曲线。看梯度范数、看每层输出的相对误差分布、看权重更新量。loss 曲线是最迟钝的指标，等它出问题，根因已经被淹没了几百步。

---

## 七、专题 B：性能优化

原则：**先测再改，先定上限再谈优化。** 不知道 roofline 上限就动手调优，是在浪费时间。

### 分析顺序

1. **端到端拆解**：一步的时间拆成 前向 / 反向 / 优化器 / 通信 / 数据加载，先看大头。数据加载卡住的情况比想象中多。
2. **看 timeline**：算子间空档是否与 host 下发延迟对应，也要排除事件依赖、通信或数据等待；通信有没有被计算掩盖；有没有意外的同步点。
3. **算子级**：耗时 top N，看是不是 vector 密集、有没有多余的 cast / transpose / 格式转换。
4. **常见收益点**（按性价比排序）：
   - 去掉多余的 device-to-host 同步（`.item()`、每步打印 loss、debug 用的 assert）
   - 消除冗余格式转换
   - 换用融合算子（FlashAttention、融合 RMSNorm、融合 rope、融合优化器）
   - 重计算策略调整（选择性重计算比全量重计算通常更划算）
   - 通信与计算重叠、bucket 大小调整
   - 显存碎片治理，换取更大 batch

工具用 torch profiler + Ascend 侧的 profiling 工具组合，两边的 timeline 对齐着看。

### 验收标准

对着一张 timeline，能讲出三条可执行的优化项，并给出各自的预期收益量级。讲不出量级，说明还没看懂这张图。

---

## 八、怎么学（方法层面，比清单更重要）

1. **以故障为驱动**。每周挑一个真实问题（自己的、同事的、社区 issue 里的）复现到底、定位到根因。**清单式学习在这个岗位上的留存率极低，故障驱动的留存率极高。**
2. **读源码有先后**：torch_npu 的算子适配层 → PyTorch dispatcher 与 ATen → CANN 文档与 Ascend C 样例 → 硬件手册。带着 profiler 里看到的瓶颈查手册，更容易判断要看哪几节。
3. **对照组思维**。任何 NPU 问题，第一反应先问"GPU 上是什么行为"。也可以用 CPU 高精度实现或已验证的旧版本作为对照。
4. **输出倒逼输入**。每解决一个问题，按本库的分层写进来：具体的东西（工具、组件、算子）进 `entity/`，抽象的机制进 `concepts/`，问题和当时的结论进 `queries/`。约定见 [[SCHEMA]]。
5. **建立自己的基准脚本集**。一组能快速跑的小模型 + 固定配置，用来验证任何变更。这套东西攒半年，会变成你个人最值钱的资产。

**不要做的事**：不要一上来啃硬件手册；不要收藏教程当学习；不要只在 demo 上验证（demo 跑通和真实模型跑通之间隔着一整个岗位）；不要在没有 profiling 数据的情况下讨论性能。

---

## 九、资料清单

按重要性排序，标注了可信度：

- **PyTorch 内部机制**：ezyang 的 "PyTorch internals" 和 "Let's talk about the PyTorch dispatcher" 两篇博客——这条线最好的入口，且多年未过时。配合本地仓库源码读。
- **Ascend 侧**：昇腾社区官方文档（CANN 应用开发、Ascend C 编程指南）、Gitee/GitHub 上的 torch_npu、MindSpeed、ATB 等仓库的源码与 issue 区。**issue 区的价值高于文档**，真实问题都在那里。
- **论文**（只读这几篇，够用）：Megatron-LM、ZeRO、GPipe / PipeDream、FlashAttention、Ring Attention。
- **本库已有笔记**：[[tensor-parallel]]、[[context-parallel]]、[[dtensor-placement]]、[[cp-load-balancers]]、[[colwise-vs-rowwise-parallel]]。

具体的文档链接和工具名称随 CANN 版本变动较大，此处不固化（未核实）。以你当前环境安装的版本对应的文档为准。

---

## 十、12 个月时间盘

| 月份 | 主线 | 应该产出的东西 |
|---|---|---|
| 1–2 | PyTorch dispatcher + 假后端 | 一个能跑通 autograd 的 PrivateUse1 玩具后端 |
| 3 | torch_npu 算子适配 | 至少一个合入的算子适配，含测试 |
| 4–5 | 分布式并行 + 通信 | 并行度 × 显存/吞吐 的实测对照表；一次自制 hang 的定位记录 |
| 6 | 精度专题 | 一套自己的逐层比对脚本 + 一份归因 checklist |
| 7–8 | Ascend C + 硬件 | 一个手写算子，与 aclnn 版本的性能对比报告 |
| 9–10 | 性能专题 | 一个真实模型的完整优化案例，带前后 profiling 数据 |
| 11–12 | 图模式 / 编译 | 一个模型从 eager 迁到图模式的完整记录，含踩坑清单 |

节奏建议：每周固定留出两个半天做"非救火"的深入学习，其余时间靠工作中的真实问题喂养。每月回看一次实验、复盘和可复用的工具，根据实际工作量调整节奏。

---

## 十一、一年之后的分叉

三条路，越往后越难兼顾，需要主动选：

| 方向 | 适合什么样的人 | 下一步做什么 |
|---|---|---|
| **算子与微架构** | 喜欢抠极致性能、能忍受和硬件细节缠斗 | 深入 Ascend C、Cube 流水编排、手写高性能融合算子 |
| **框架与编译** | 喜欢抽象和系统设计 | 深入 GE / TorchAir / torch.compile，做图优化和自动融合 |
| **大规模训练系统** | 喜欢做端到端、和模型团队打交道 | 深入并行策略设计、集群稳定性、故障恢复、万卡级调度 |

判断依据很简单：回想过去半年，哪一类问题让你查到半夜还觉得有意思。那就是你的方向。

**共同的长期壁垒**：无论选哪条，最终值钱的都是"跨层"——算子方向的人懂框架，框架方向的人懂硬件。只在一层里做深，天花板来得很快。

---

## 相关

[[linux-debugging-for-npu-adaptation]] · [[cpp-reading-for-pytorch-backends]] · [[python-advanced-mechanisms-for-pytorch]] · [[pip-requirements-file-format]] · [[deep-learning-training-numerics]] · [[floating-point-error-analysis]] · [[tensor-parallel]] · [[context-parallel]] · [[dtensor-placement]] · [[tp-vs-cp-sharding]] · [[SCHEMA]]

扩展学习地图：[[queries/ai-infra-capabilities/README]]（按 C++、体系结构、通信、Kernel、PyTorch 编译、推理引擎和分布式 Infra 拆分，并附项目验收标准）。

待写（本文里提到但还没有笔记的坑）：[[ascend-davinci-architecture]] · [[cann-stack]] · [[torch-dispatcher]] · [[hccl-vs-nccl]] · [[npu-precision-debugging]] · [[ascend-c]] · [[torchair]]
