# Index

本库的内容目录。只列条目和一句话钩子，不写内容。约定见 [[SCHEMA]]。

## Entities

### Papers

- [[paper-reading-guide|文献精读指南]] — 本地检索、精读模板、跨论文对照与每周 arXiv 候选

#### 模型架构

- [[deepseekmoe]] — 细粒度与共享专家、路由归并、负载均衡及不同规模的专家部署
- [[glu-variants-improve-transformer]] — 门控 FFN、张量形状、投影融合与张量并行拆分

#### 生产训练、诊断与容错

- [[megascale|MegaScale]] — 从通信重叠到故障恢复，理解万卡训练的单步与全程效率
- [[llama-3-herd|Llama 3 技术报告]] — Meta 如何维持万卡训练的有效时间
- [[understanding-stragglers|Understanding Stragglers]] — 用反事实分析估算慢节点拖累了多少训练时间
- [[traincheck|TrainCheck]] — 从训练轨迹推断不变量，发现没有报错的训练错误
- [[aegis|AEGIS]] — 在线感知并复核训练中的静默数据损坏
- [[sdchunter|SDCHunter]] — 用出错时的训练输入和算子定位故障 GPU
- [[trainmover|TrainMover]] — 提前准备接替节点，缩短故障切换停顿
- [[opguard|OpGuard]] — 对齐两次训练，定位第一个逐位不一致的算子边界
- [[robustrl|RobustRL]] — 按 trainer 和 rollout 角色隔离后训练故障

#### 并行训练、算子与性能建模

- [[wlb-llm|WLB-LLM]] — 在微批次间和上下文并行组内平衡注意力负载
- [[pipefill|PipeFill]] — 在流水线气泡里调度另一个作业
- [[flextrain|FlexTrain]] — 弹性增减 GPU 时保持训练数值一致
- [[zorse|Zorse]] — 混用不同 GPU 时怎样安排流水线与 ZeRO 分片
- [[hexiscale|HexiScale]] — 跨 DP、PP、TP 为异构设备分配不等量工作
- [[moeblaze|MoEBlaze]] — 减少专家路由和中间激活产生的显存流量
- [[charon|Charon]] — 用算子图模拟大模型训练与推理配置

#### 多智能体训练与编排

- [[dr-mas|Dr. MAS]] — 按智能体归一化优势，稳定协作式强化学习
- [[mas-gpt|MAS-GPT]] — 让模型按问题生成可执行的多智能体系统
- [[malt|MALT]] — 从多角色推理树中学习生成、验证与修订
- [[mas-orchestra|MAS-Orchestra]] — 学习一次性编排，并检验哪些任务受益于多智能体

### PyTorch TP

- [[colwise-parallel]] — Linear 权重按输出维切，输出 `Shard(-1)` 无需归约
- [[rowwise-parallel]] — 按输入维切分，输出待归约部分和，并讨论偏置与通信边界
- [[sequence-parallel]] — norm/dropout 层参数复制、激活按序列维切，省冗余显存
- [[prepare-module-input-output]] — 不切参数，只在模块边界调布局
- [[loss-parallel]] — 词表维分片下直接算 cross entropy，不聚合 logits
- [[micro-pipeline-tp]] — inductor 把通信和 matmul 融合成流水，默认关闭

### PyTorch CP

- [[head-tail-load-balancer]] — CP 头尾配对、局部因果顺序与负载均衡边界
- [[per-document-head-tail-load-balancer]] — 多文档打包场景的变体，rank-major 布局是修出来的
- [[ptrr-load-balancer]] — 按 BlockMask 块数估算工作量并蛇形调度，适用于 flex_attention

## Concepts

- [[training-efficiency-metrics]] — 用 tokens/s、MFU 和有效训练时间占比分别读懂单步与全程效率
- [[hdl-arithmetic-synthesis]] — HDL 算术位宽、有符号数与 FPGA 综合，解读 XAPP215 的适用边界

- [[linux-essential-commands]] — 从终端、文件与日志到进程、远程连接和日常工作练习的 Linux 入门
- [[java-programming-in-ai-era]] — AI 编程时代的 Java 必备知识、场景选型、工程底座与学习路线
- [[linux-debugging-for-npu-adaptation]] — 用 gdb/core、pdb、strace、perf 和 dmesg 按层定位训练崩溃、hang 与 host 性能问题
- [[cpp-reading-for-pytorch-backends]] — 围绕模板、RAII、智能指针、宏、注册和动态链接读懂 ATen/torch_npu C++ 调用链
- [[python-advanced-mechanisms-for-pytorch]] — 装饰器、context、hook/override 协议及 Python 跨入 C/C++ 扩展的完整路径
- [[pipeline-parallel]] — 按层切分模型，用 micro-batch 和 1F1B/Interleaved 调度把大模型流水化
- [[deepseek-v4-architecture-and-execution]] — DeepSeek-V4 的 mHC、混合注意力、MoE、cache 与 PP/TP/CP/EP 执行流程
- [[pip-requirements-file-format]] — requirements 语法、依赖来源与 pip 26.2.1 解析实例
- [[deep-learning-training-numerics]] — 反向传播、fp16/bf16、AMP、loss scaling 和参数/梯度/优化器/激活显存账本
- [[floating-point-error-analysis]] — 非结合律、误差累积、条件数、稳定算法，以及 rtol/atol 何时失效、如何组合
- [[dtensor-placement]] — Shard/Replicate/Partial 与集合通信的映射表，TP 和 CP 共同的底座
- [[tensor-parallel]] — 切权重矩阵，colwise 接 rowwise 中间零通信
- [[tp-module-sharding]] — 声明式：style 挂到模块上，通信由布局不匹配自动推导
- [[context-parallel]] — 沿序列维切分的并行方式，长序列训练的显存解法
- [[cp-sequence-sharding]] — 先重排后等分；切分是死的，灵活性全在重排索引里
- [[ring-attention]] — Q 固定、KV 轮转一圈，用 logsumexp 增量合并

## Comparisons

- [[deepseekmoe-vs-moeblaze|DeepSeekMoE 与 MoEBlaze]] — 专家切分和路由访存各自解决什么问题，怎样验证联合收益
- [[wlb-llm-vs-pipefill|WLB-LLM 与 PipeFill]] — 区分主作业加速与气泡回收，判断应先均衡还是先填充
- [[mas-gpt-vs-mas-orchestra|MAS-GPT 与 MAS-Orchestra]] — 统一执行模型后，对照答题准确率、调用次数与耗时
- [[deepseek-v4-vs-mainstream-architectures]] — DeepSeek-V4 与 Dense、传统稀疏 MoE、DeepSeek-V3 的架构和工程代价对比
- [[tp-vs-cp-sharding]] — 切参数 vs 切序列；为什么只有 CP 需要负载均衡
- [[colwise-vs-rowwise-parallel]] — 输入输出布局、组合条件及三处不对称
- [[cp-load-balancers]] — 三种 CP 均衡策略怎么选，整除条件的严格程度差很多
- [[allgather-vs-alltoall-kv-rotation]] — 用显存换通信次数，默认 allgather

## Queries

- [[how-does-pytorch-tp-shard-modules]] — PyTorch 的 TP 是怎么切分模块的？
- [[how-does-pytorch-cp-shard-sequences]] — PyTorch 的 CP 是怎么切分序列的？
- [[npu-training-adaptation-learning-path]] — NPU 训练适配要学什么、怎么学；护城河是跨层定位，不是会用框架
- [[queries/ai-infra-capabilities/README]] — 面向 NPU 训练、推理和 Infra 的七类能力学习地图与项目验收
- [[queries/ai-infra-capabilities/dp-fsdp-zero-ep-parallelism]] — DP、FSDP、ZeRO、EP 与 TP/CP 的统一并行维度对比

## Raw

- 生产训练、诊断与容错：[[2026-12-01-megascale|MegaScale]]、[[2026-12-01-llama-3-herd|Llama 3 技术报告]]、[[2026-12-01-understanding-stragglers|Understanding Stragglers]]、[[2026-12-01-traincheck|TrainCheck]]、[[2026-12-01-aegis|AEGIS]]、[[2026-12-01-sdchunter|SDCHunter]]、[[2026-12-01-trainmover|TrainMover]]、[[2026-12-01-opguard|OpGuard]]、[[2026-12-01-robustrl|RobustRL]]
- 并行训练、算子与性能建模：[[2026-12-01-wlb-llm|WLB-LLM]]、[[2026-12-01-pipefill|PipeFill]]、[[2026-12-01-flextrain|FlexTrain]]、[[2026-12-01-zorse|Zorse]]、[[2026-12-01-hexiscale|HexiScale]]、[[2026-12-01-moeblaze|MoEBlaze]]、[[2026-12-01-charon|Charon]]
- 多智能体训练与编排：[[2026-12-01-dr-mas|Dr. MAS]]、[[2026-12-01-mas-gpt|MAS-GPT]]、[[2026-12-01-malt|MALT]]、[[2026-12-01-mas-orchestra|MAS-Orchestra]]
- [[2026-11-19-xapp215-hdl-arithmetic]] — Xilinx XAPP215 原始 PDF 与来源信息

- [[2026-08-12-pip-requirements-file-format]] — pip Requirements File Format v26.2.1 官方页面事实摘录
- [[2026-07-30-deepseekmoe]] — DeepSeekMoE arXiv v1 PDF、摘要页面快照与书目信息
- [[2026-07-27-glu-variants-improve-transformer]] — 《GLU Variants Improve Transformer》arXiv v1 PDF 存档与书目信息
- [[2026-07-26-pytorch-tp-source]] — PyTorch TP 源码锚点与关键片段
- [[2026-07-25-pytorch-cp-source]] — PyTorch CP 源码锚点与关键片段，commit a07d9d50489

## 待写

悬空的 `[[链接]]` 指向的选题，攒到这里：

- [[llm-wiki]] — 本库依据的知识库模式本身
- [[cann-stack]] — CANN 的分层：runtime / AscendCL / aclnn / GE / HCCL
- [[ascend-davinci-architecture]] — Cube/Vector/Scalar 与内存层级，NPU 利用率问题的根
- [[torch-dispatcher]] — DispatchKey 与 PrivateUse1，后端接入的落脚点
- [[hccl-vs-nccl]] — 两套集合通信库的差异，NPU 适配的必修差异点
- [[npu-precision-debugging]] — GPU 对 NPU 不对时的分层二分法与归因表
- [[ascend-c]] — 自定义算子开发：tiling 与 double buffer
- [[torchair]] — Ascend 上的图模式后端，与单算子模式的取舍
- [[pipeline-parallel]] — 1F1B、interleaved 与气泡率
- [[zero-and-fsdp]] — 三个阶段各省多少显存、各加多少通信
