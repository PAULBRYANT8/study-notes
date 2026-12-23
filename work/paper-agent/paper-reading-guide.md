# 文献精读指南

在 Obsidian 里打开 [[index]]，从「Papers」进入单篇笔记，从「Comparisons」进入对比。原 PDF 留在 `raw/`，笔记里的「第几页、表几」链接可以直接跳到原文。只想查资料时，下面的本地命令就够用。

## 把文章放进 raw 就能记笔记

本机 Codex 的「新增文献自动精读入库」任务在每小时第 10 分钟扫描 `raw/` 及其子目录，沿用当前 ChatGPT 账号。保持电脑开机、Codex 应用运行并处于登录状态。任务会使用该账号的 Codex 额度。错过检查时，仍在目录中的待处理文件会在后续运行中被发现。

1. 把 PDF、Markdown、网页存档或其他文章复制到 `raw/`，无需启动 Harness。文件稳定至少 90 秒后才进入自动处理。临时文件、隐藏文件和符号链接会跳过。
2. 任务读取 `.dsh/skills/paper-review.md` 的最新版本。完整精读按下方十项核对，普通技术文章用真实示例、实现约束和反例解释适用范围。摘要与实验只在原文提供时记录。
3. 新笔记通常放在 `entity/`，概念资料按库规放入 `concepts/`。同文多版本、PDF 与配套网页或 Markdown 优先合并。保留个人批注并更新相关双链、[[index]] 和 [[log]]。
4. 原文保留原样。按文件内容去重，已读文件改名或复制不会重复生成笔记。旧资料在启用时已建立基线。阅读失败、仍缺附件或笔记核验不通过的文件继续保留待办。已确认的非文章可注明原因排除。

查看当前待办可以运行以下命令。`--now` 会把刚复制的文件也列出来，只做检查，不会改笔记。

```bash
cd /home/zhangwei/文档/study-notes
python3 work/paper-agent/inbox.py pending --now
```

如需马上入库，可以直接在 Codex 中说「现在处理 raw 中的新增文章，按本库 paper-review 模板写回并核验待办」。自动任务的完成记录保存在本机 `work/paper-agent/.local/processed.json`，首次完成新文章后创建，独立于全文检索缓存。不要删除该记录或重新生成 `initial-raw.json`，否则可能重复处理或跳过尚未阅读的文件。

## 每篇精读可以查到什么

完整笔记按十项核对，分别是结论与版本、摘要全译、问题、方法推导、算例或程序、实验与基线、消融与反例、复现条件、应用边界、带答案的自测。各篇按内容设置小标题。原文没有摘要或实验时注明，技术资料可用原文示例和适用范围说明。读到性能数字先看比较双方、工作量和分母，再点页码查看原表。

截至 2026-12-22，库内 23 份 PDF 分别对应 22 篇论文或技术报告和 1 份 FPGA 应用笔记。本轮重读 16 篇论文及 XAPP215，另外保留先前 6 篇的精读正文并补充练习与工程验证。PDF 的配套书目和网页存档按同一来源看待。其他独立网页或 Markdown 资料不计入这个数字。

| 适合先问的问题 | 从这里读起 | 核对重点 |
|---|---|---|
| 模型每步算得快，整周有效训练时间一定高吗？ | [[llama-3-herd]]、[[megascale]]、[[understanding-stragglers]] | 算力利用率、恢复时间与反事实节省量的分母 |
| 发现训练异常，怎样从告警走到具体设备或算子？ | [[traincheck]]、[[aegis]]、[[sdchunter]]、[[opguard]] | 区分不变量、检出率、设备定位与算子定位 |
| 节点异常后，怎样减少需要重做的工作？ | [[trainmover]]、[[robustrl]]、[[flextrain]] | 进程切换、状态恢复和数值一致性 |
| 混合不同硬件时，如何验证并行计划？ | [[hexiscale]]、[[zorse]]、[[charon]] | 负载、显存、通信与模拟误差 |
| 相乘的两条分支能合在一起计算吗？ | [[glu-variants-improve-transformer]] | 从参数预算到输出、梯度和张量并行切分 |
| 多个智能体共用最后一个分数会怎样？ | [[dr-mas]]、[[malt]] | 优势归一化和中间步骤的信用分配 |
| 为什么 8 位进位与有符号溢出会给出不同答案？ | [[hdl-arithmetic-synthesis]] | 四组边界输入、可运行仿真和旧器件综合表 |

## 最早精读的三组对照

| 想弄清的问题 | 两篇精读 | 对照笔记 |
|---|---|---|
| 专家切得更细，为什么可能增加访存？ | [[deepseekmoe]]、[[moeblaze]] | [[deepseekmoe-vs-moeblaze]] |
| 如何判断训练本身变快了，还是空闲时多做了工作？ | [[wlb-llm]]、[[pipefill]] | [[wlb-llm-vs-pipefill]] |
| 编排器的成绩、调用量和耗时怎样公平比较？ | [[mas-gpt]]、[[mas-orchestra]] | [[mas-gpt-vs-mas-orchestra]] |

这 6 篇都保留了原笔记的位置。正文包括摘要全译、实验条件与基线、消融、负结果、证据页和复现要点。对照时先看指标的分母、硬件和工作量。比如 MoEBlaze 第 10 页表 2 与表 4 都列出 6,918 MB，耗时却分别写成 28.7 和 287 ms。笔记保留两处原始读数，等待进一步核实。

## 先在本机找证据

下列命令从知识库根目录运行，仅依赖 Python 3、SQLite FTS5 和 Poppler。

```bash
cd /home/zhangwei/文档/study-notes
python3 work/paper-agent/papers.py list
python3 work/paper-agent/papers.py search '流水线气泡' -n 4
python3 work/paper-agent/papers.py search 'expert specialization' --in deepseekmoe moeblaze
python3 work/paper-agent/papers.py read mas-gpt 1,4-6
python3 work/paper-agent/papers.py render moeblaze 10-11
```

`list` 给出论文短名、PDF 和对应笔记。新 PDF 可放在 `raw/` 顶层或子目录，沿用日期加短名的命名方式。有多个同名版本时，改用带日期的完整文件名。若只有 PDF 且没有笔记，会显示“未配对”。

`search` 搜索本库 PDF 的逐页文字和配对笔记的段落，按关键词相关性排序。中文按相邻双字检索，英文按词检索。没有命中时试试英文原词或近义词。每次检索都会检查增删和内容变化，缓存只在 `work/paper-agent/.cache/`。用 `python3 work/paper-agent/papers.py index` 检查覆盖数。扫描件没有文字层时需要看图或另做 OCR。

`read` 的页码从 PDF 第一页算起。复杂表格、图注、上下标及双栏文字需要看原页，`render` 会输出对应 PNG 的本地路径。

## 在对话中定制阅读要求

让当前 Codex 会话读取 `.dsh/skills/paper-review.md`，再指定短名和任务，即可沿用同一套规则。例如可以直接提出下面的要求。

> 按本库 paper-review 模板精读 flextrain。翻译完整摘要，逐项解释实验解决什么问题、用什么基线、测了什么和结论能否迁移到昇腾。核对表格后更新原笔记，保留我的批注。

如果每次都要看某个问题，把它加入 `.dsh/skills/paper-review.md` 的「可编辑的阅读要求」。一次性问题写在对话或命令的 `--focus` 中即可。更新旧笔记前复查个人批注和最新改动，按 [[SCHEMA]] 更新双链、[[index]] 和 [[log]]。

## 沿用已登录 ChatGPT 的 Codex

默认命令先用 `codex login status` 确认登录方式，再通过官方 `codex exec` 读取同一份精读模板。命令行以只读方式返回草稿，自动任务负责写回知识库。此路径不需要配置 `OPENAI_API_KEY`。使用模型时会将选定的文献材料和相关上下文提交给当前账号的模型服务，只放入适合处理的材料。

```bash
cd /home/zhangwei/文档/study-notes
python3 work/paper-agent/review.py mas-gpt --pages 1,6 --focus '翻译摘要并解释表 1'
python3 work/paper-agent/review.py wlb-llm pipefill --focus '比较实测范围和收益口径'
python3 work/paper-agent/review.py pipefill --search '流水线气泡' --focus '哪些数据来自模拟？'
```

加 `--preview` 可离线查看将提交的任务和原文。命令行不指定页码时提取全文，超过 40 万字符请按章节分段。使用 `--search` 时最多取 6 条命中，并根据笔记的页码链接回查原文。复杂图表请同时检查原页。

如果日后退出 ChatGPT，重新运行 `codex login` 即可。程序不会把登录令牌保存到本库，也不会在账号不可用时自动转用另行计费的 API。

## 可选的 Harness 入口

DeepSeek Harness 独立网页仍可用 `./work/paper-agent/dsh` 启动，项目技能为 `/paper-review`。使用其独立 OpenAI 路由需要另行配置 API 凭据。只有明确使用 `--engine dsh` 时，命令行才会选择 `openai.yml` 中的 API 路由。不要把密钥写进笔记、配置文件或聊天。

## 周一上午 9 点看新论文

Codex 在每周一 09:00（东京时间）检查过去七天首次提交的 arXiv 论文。重点方向包括 MoE、分布式训练、故障诊断、上下文并行、昇腾 NPU 和智能体编排。按编号和题名去重后，最多选 3 篇，优先精读 1 篇。周报保存在 `work/paper-agent/weekly/`。没有值得推荐的新论文且运行正常时保持安静。运行受限时会在原会话说明。

第一份 [[2026-12-21|试运行周报]] 来自 cs.DC 的 20 条样本，候选与已正式归档的论文分开。手动复查时可使用下面的命令。它只向 arXiv 发出公开查询，筛重在本机完成。返回的只是待选清单，仍需人工或模型判断相关性。

```bash
curl -fsSL 'https://export.arxiv.org/api/query?search_query=cat%3Acs.DC&start=0&max_results=20&sortBy=submittedDate&sortOrder=descending' | python3 work/paper-agent/screen.py
```

## 维护与验证

Python 脚本需要 Python 3.11 或更新版本。脚本与测试在 `work/paper-agent/`，运行时、缓存与密钥不参与版本跟踪。本机已安装运行时。仅在新 Linux x86-64 环境需要恢复时使用以下命令，已有环境可只跑最后一行测试。

```bash
cd /home/zhangwei/文档/study-notes
mkdir -p work/paper-agent/.runtime
npm install --prefix "$PWD/work/paper-agent/.runtime" --ignore-scripts --no-audit --no-fund --save-exact node-linux-x64@24.22.3 @deepseek-ai/dsh@0.3.0-rc.4
(cd work/paper-agent && python3 -m unittest -v)
```

已通过当前 ChatGPT 账号实际读取 MAS-GPT 第 6 页表 1，返回 MAS-GPT 65.47 和自洽投票 61.58。新增文章检测与登记通过隔离测试。两项定时任务独立运行。
