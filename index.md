# Index

本库的内容目录。只列条目和一句话钩子，不写内容。约定见 [[SCHEMA]]。

## Entities

### Papers

- [[paper-reading-guide|文献精读指南]] — 从研究问题查找 23 份精读笔记，查看入库规则与每周 arXiv 候选

#### 模型架构

- [[deepseekmoe]] — 从活跃宽度和路由次数区分专家负载与设备负载
- [[glu-variants-improve-transformer]] — 等参数量比较门控 FFN，用 PyTorch 验证投影输出与梯度

#### 生产训练、诊断与容错

- [[megascale|MegaScale]] — 复算万卡训练的 MFU、吞吐和单步耗时，辨别累计消融
- [[llama-3-herd|Llama 3 技术报告]] — 从 8K 到 128K 的四维并行、54 天中断统计与模型能力评测
- [[understanding-stragglers|Understanding Stragglers]] — 反事实重放怎样估算慢节点造成的 GPU 时间损失
- [[traincheck|TrainCheck]] — 从训练轨迹提取不变量，区分未报错的训练错误与误报
- [[aegis|AEGIS]] — 从训练异常预警到复核静默数据损坏
- [[sdchunter|SDCHunter]] — 复用真实算子输入定位故障设备，区分检出率和定位率
- [[trainmover|TrainMover]] — 备用节点如何预热、迁移状态并缩短故障切换停顿
- [[opguard|OpGuard]] — 对齐训练轨迹，从数值分歧追到首个不一致的算子
- [[robustrl|RobustRL]] — 分角色恢复强化学习作业，辨别有效时间与重复生成

#### 并行训练、算子与性能建模

- [[wlb-llm|WLB-LLM]] — 用注意力计算量解释等长微批为何耗时不同
- [[pipefill|PipeFill]] — 在流水线空隙调度另一个作业，分别衡量主作业代价与总收益
- [[flextrain|FlexTrain]] — 扩缩容时如何保持计算顺序与训练数值一致
- [[zorse|Zorse]] — 异构 GPU 上如何共同规划流水线分层与 ZeRO 分片
- [[hexiscale|HexiScale]] — 异构副本如何划分批量、并行度和梯度同步组
- [[moeblaze|MoEBlaze]] — 用双向索引减少专家路由副本，核对单层计时和显存口径
- [[charon|Charon]] — 从算子图和链路争用预测训练与推理时间，辨别误差范围
- [[rsi-kernel|RSI-Kernel]] — 从硬件实测提炼算子优化规则，检验继承规则能否让下一代搜索更有效

#### 多智能体训练与编排

- [[dr-mas|Dr. MAS]] — 用一个回报算例解释按智能体归一化优势
- [[mas-gpt|MAS-GPT]] — 生成可执行的多智能体协作程序，比较同一执行模型的效果
- [[malt|MALT]] — 从多角色推理树中学习生成、验证与修订，核对推理预算
- [[mas-orchestra|MAS-Orchestra]] — 一次性编排能否获益，怎样排除任务难度的干扰

#### 图像处理与硬件设计

- [[infinite-isp|Infinite-ISP]] — 从 Bayer RAW 追踪到 FPGA 相机输出，理解定点验证、时钟预算与画质对比

### PyTorch TP

- [[colwise-parallel]] — Linear 按输出特征切分，默认保留分片输出
- [[rowwise-parallel]] — Linear 按输入特征切分，局部部分和默认归约成复制输出
- [[sequence-parallel]] — norm/dropout 层参数复制、激活按序列维切，省冗余显存
- [[prepare-module-input-output]] — 不切参数，只在模块边界调布局
- [[loss-parallel]] — 词表分片交叉熵的前向和反向，以及多维 mesh 下的归约限制
- [[micro-pipeline-tp]] — Inductor 融合通信与矩阵乘法的条件和开关

### PyTorch CP

- [[head-tail-load-balancer]] — CP 头尾配对、局部因果顺序与负载均衡边界
- [[per-document-head-tail-load-balancer]] — 多文档打包时，如何逐篇配对头尾并按 rank 合并索引
- [[ptrr-load-balancer]] — 按 BlockMask 块数估算工作量并蛇形调度，适用于 flex_attention

## Concepts

- [[training-efficiency-metrics]] — 用 tokens/s、MFU 和有效训练时间占比分别读懂单步与全程效率
- [[hdl-arithmetic-synthesis]] — XAPP215 算术勘误、8 位加法穷举验证与 FPGA 综合资源对照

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
- [[dtensor-placement]] — 六种常见布局转换，何时本地切片或补零，何时需要集合通信
- [[tensor-parallel]] — 分片布局匹配时，列切和行切之间如何省去一次激活聚合
- [[tp-module-sharding]] — 用 ParallelStyle 指定参数切法与模块边界的输入输出布局
- [[context-parallel]] — 沿序列维切分的并行方式，长序列训练的显存解法
- [[cp-sequence-sharding]] — 可选重排、连续分片、BlockMask 块大小约束和原始顺序的还原
- [[ring-attention]] — 以四卡为例，解释 KV 打包、全量缓存、通信重叠和局部 SDPA 的合并

## Comparisons

- [[deepseekmoe-vs-moeblaze|DeepSeekMoE 与 MoEBlaze]] — 专家切分和路由访存各自解决什么问题，怎样验证联合收益
- [[wlb-llm-vs-pipefill|WLB-LLM 与 PipeFill]] — 区分主作业加速与气泡回收，判断应先均衡还是先填充
- [[mas-gpt-vs-mas-orchestra|MAS-GPT 与 MAS-Orchestra]] — 统一执行模型后，对照答题准确率、调用次数与耗时
- [[deepseek-v4-vs-mainstream-architectures]] — DeepSeek-V4 与 Dense、传统稀疏 MoE、DeepSeek-V3 的架构和工程代价对比
- [[tp-vs-cp-sharding]] — 权重分片与序列分片的区别，因果掩码怎样导致负载不均
- [[colwise-vs-rowwise-parallel]] — 输入输出布局、组合条件及三处不对称
- [[cp-load-balancers]] — 三种 CP 均衡策略怎么选，整除条件的严格程度差很多
- [[allgather-vs-alltoall-kv-rotation]] — 比较前向一次收集全部 KV 和逐轮交换分片的缓存与通信开销

## Queries

- [[how-does-pytorch-tp-shard-modules]] — PyTorch 的 TP 是怎么切分模块的？
- [[how-does-pytorch-cp-shard-sequences]] — PyTorch 的 CP 是怎么切分序列的？
- [[npu-training-adaptation-learning-path]] — NPU 训练适配要学什么、怎么学；护城河是跨层定位，不是会用框架
- [[queries/ai-infra-capabilities/README]] — 面向 NPU 训练、推理和 Infra 的七类能力学习地图与项目验收
- [[dp-fsdp-zero-ep-parallelism]] — DP、FSDP、ZeRO、EP 与 TP/CP 的统一并行维度对比

## Raw

- 生产训练、诊断与容错：[[2026-12-01-megascale|MegaScale]]、[[2026-12-01-llama-3-herd|Llama 3 技术报告]]、[[2026-12-01-understanding-stragglers|Understanding Stragglers]]、[[2026-12-01-traincheck|TrainCheck]]、[[2026-12-01-aegis|AEGIS]]、[[2026-12-01-sdchunter|SDCHunter]]、[[2026-12-01-trainmover|TrainMover]]、[[2026-12-01-opguard|OpGuard]]、[[2026-12-01-robustrl|RobustRL]]
- 并行训练、算子与性能建模：[[2026-12-01-wlb-llm|WLB-LLM]]、[[2026-12-01-pipefill|PipeFill]]、[[2026-12-01-flextrain|FlexTrain]]、[[2026-12-01-zorse|Zorse]]、[[2026-12-01-hexiscale|HexiScale]]、[[2026-12-01-moeblaze|MoEBlaze]]、[[2026-12-01-charon|Charon]]、[[2026-12-24-rsi-kernel|RSI-Kernel]]
- 多智能体训练与编排：[[2026-12-01-dr-mas|Dr. MAS]]、[[2026-12-01-mas-gpt|MAS-GPT]]、[[2026-12-01-malt|MALT]]、[[2026-12-01-mas-orchestra|MAS-Orchestra]]
- [[2026-12-24-infinite-isp|Infinite-ISP]] — 开源硬件 ISP 论文原始 PDF 与书目信息
- [[2026-11-19-xapp215-hdl-arithmetic]] — Xilinx XAPP215 原始 PDF 与来源信息

- [[raw/2026-08-12-pip-requirements-file-format]] — pip Requirements File Format v26.2.1 官方页面事实摘录
- [[2026-07-30-deepseekmoe]] — DeepSeekMoE arXiv v1 PDF、摘要页面快照与书目信息
- [[2026-07-27-glu-variants-improve-transformer]] — 《GLU Variants Improve Transformer》arXiv v1 PDF 存档与书目信息
- [[2026-12-23-pytorch-distributed-source]] — PyTorch 2.17.0a0 的 DTensor、TP、CP 源码和测试入口，提交 `1b239e6a4a8`
- [[2026-12-23-ring-attention-checks]] — CPU 验证 KV 视图与四个分片的 24 种 SDPA 合并顺序
- [[2026-07-26-pytorch-tp-source]] — PyTorch 2.14.0a0 的 TP 历史快照，提交 `a07d9d50489`
- [[2026-07-25-pytorch-cp-source]] — PyTorch 2.14.0a0 的 CP 历史快照，提交 `a07d9d50489`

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
