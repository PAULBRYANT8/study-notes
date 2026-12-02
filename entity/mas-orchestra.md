---
title: "MAS-Orchestra：学习一次性编排，并检验哪些任务受益于多智能体"
type: entity
created: 2026-12-01
updated: 2026-12-02
tags: [论文, 多智能体]
sources:
  - "[[raw/2026-12-01-mas-orchestra]]"
  - https://proceedings.mlr.press/v306/ke26c.html
---

MAS-Orchestra 训练一个编排器，在看到题目时一次写出完整的分工和信息传递方案，再用实际执行的结果为方案打分。论文还通过控制实验考察执行模型的强弱、子任务之间的依赖关系怎样影响协作收益。

## 哪些决策交给编排器

输入包括题目和用户指定的协作程度（degree of MAS，简称 DoM）。低 DoM 允许编排器自己作答或委派给至多一个子智能体。高 DoM 还可以配置多个角色，指定各自的目标、上下游连接和汇总方式。每个子智能体只向编排器暴露函数名和可配置参数。解析器读出调用与连接后负责执行，子智能体可以执行自己的多步流程。编排器在计划生成后看不到中间输出，因此不能在这一轮发现检索跑偏后临时增派角色。[图 2 的编排与执行过程](../raw/2026-12-01-mas-orchestra.pdf#page=2)

训练针对同一道题采样一组方案，逐个执行并与真值核对，按 0 或 1 给奖励，具体任务也可要求中间答案一并正确。组相对策略优化（GRPO）用组内相对得分更新生成方案的策略，子智能体权重固定。附录列出的组大小是 32，这意味着训练本身需要执行大量候选方案。公开基准里，AIME 和 GPQA 的编排训练均取自以数学为主的 DeepScaleR，因此 GPQA 属于跨域测试。HotpotQA 用其训练集，BrowseComp+ 则划出 80% 的数据供训练。[第 3.2 节的目标](../raw/2026-12-01-mas-orchestra.pdf#page=4)、[表 B.1 的训练设置](../raw/2026-12-01-mas-orchestra.pdf#page=17) 和[表 A.2 的数据划分](../raw/2026-12-01-mas-orchestra.pdf#page=16)

## 怎样区分题目难和题目适合分工

MASBENCH 用 iGSM 合成有依赖图的数学题，其中每个节点代表一个子问题。深度是通向答案的最长依赖链，跨度计数必须带入后续步骤的中间答案，广度衡量单个节点最多依赖几项输入，可并行程度统计互不依赖的子问题组数。深度和广度只核对终局，跨度还要求交出中间答案。鲁棒性实验固定深度为 4，混入长文取数和虚假的前步答案，观察系统会直接采信提示，还是重新核对原始条件。[表 2 的五轴定义与评分规则](../raw/2026-12-01-mas-orchestra.pdf#page=5)

例如一题同时要求从长文找出指定数字并计算背包里的文件夹数。单智能体接受了干扰提示，答出 7381734 和 42。多智能体方案把取数、计算拆开，最后汇总，得到真值 3499627 和 19。受控实验中，固定执行者为 Qwen2.5-7B 时，多智能体在跨度、广度和可并行任务上通常占优，深度任务收益有限。换成低推理强度的 GPT-OSS-120B 后，前四轴优势缩小。鲁棒性同样取决于训练分布。去掉训练集里的干扰样本，系统在该轴的正确率又接近零。[表 C.1 的同题轨迹](../raw/2026-12-01-mas-orchestra.pdf#page=18)、[图 3 的模型对照](../raw/2026-12-01-mas-orchestra.pdf#page=6) 和[图 C.4 的训练数据消融](../raw/2026-12-01-mas-orchestra.pdf#page=20)

## 公开基准上的收益与代价

公开测试用 Qwen2.5-7B 编排、GPT-OSS-120B 执行。AIME 和 GPQA 采用低 DoM，允许选择辩论或自我修订等已有流程。在 BrowseComp+ 上，编排器采用高 DoM，模型通常并行发起三至四路检索再汇总。以八次采样平均正确率计，AIME24 为 66.25%，AFlow 为 62.50%。BrowseComp+ 为 11.00%，单个 DeepResearchAgent 为 8.56%。GPQA 则由 AFlow 以 65.43% 略高于 MAS-Orchestra 的 65.21%。[表 3 的逐任务结果](../raw/2026-12-01-mas-orchestra.pdf#page=8)

附录成本表按整套任务汇总。AIME24 上 MAS-Orchestra 调用 51 次模型，约用 3 万 token，AFlow 为 1,288 次、347 万 token。同表中直接用 CoT 只调用 30 次，墙钟时间为 380 秒，MAS-Orchestra 为 500 秒。这里的费用按论文当时的服务价格估算，耗时也受异步执行实现影响。[表 D.2 的调用量、token 和时间](../raw/2026-12-01-mas-orchestra.pdf#page=25)

原文见 [[raw/2026-12-01-mas-orchestra|MAS-Orchestra: Understanding and Improving Multi-Agent Reasoning Through Holistic Orchestration and Controlled Benchmarks]]（ICML 2026，PMLR 306）。相关笔记有 [[mas-gpt]]、[[dr-mas]]、[[malt]]。
