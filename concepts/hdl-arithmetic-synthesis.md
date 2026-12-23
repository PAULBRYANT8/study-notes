---
title: HDL 算术运算与 FPGA 综合：XAPP215 阅读笔记
type: concept
created: 2026-11-19
updated: 2026-12-22
tags: [FPGA, HDL, Verilog, VHDL, 算术电路, 综合]
sources:
  - "[[2026-11-19-xapp215-hdl-arithmetic]]"
  - https://docs.amd.com/r/en-US/2026.1/ug901-vivado-synthesis/Verilog-2001-Support?contentId=rjGNguEZ42vocdPUYw1cfA
  - https://docs.amd.com/r/en-US/2026.1/ug901-vivado-synthesis/VHDL-IEEE-Packages?contentId=5O~S5fFdektutxFAzgAMEg
  - https://docs.amd.com/r/en-US/ug901-vivado-synthesis/List-of-Linter-Rules
---

一条 `a + b` 要同时回答两个问题。输入位模式代表什么数，结果需要保留几位？综合工具在目标芯片上用哪些资源实现它？XAPP215 用早期 Virtex 的实例回答了第二个问题。第一个问题可以先用边界值和穷举仿真独立检查。

原文为 Steven Elzinga、Jeffrey Lin 和 Vinita Singhal 的 *Design Tips for HDL Implementation of Arithmetic Functions*，Xilinx XAPP215 v1.0，2000 年 6 月 28 日。[[raw/2026-11-19-xapp215-hdl-arithmetic|归档说明]] · [PDF 第 1 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=1)。页眉已标注产品停产或逐步停产。随文另发的参考设计包未取得，下面的代码为本地独立编写。

## 摘要全译

这份应用笔记就如何用 VHDL 和 Verilog 这两种高级设计语言（HDL）实现算术逻辑功能提供设计建议。

以上译自首页的 *Summary*。文中有综合资源对照，未提供现代器件的速度、功耗或训练任务测试。

## 先从一组相同的输入看出两种错误

将 `a` 和 `b` 当作两个 8 位输入，先问清楚使用方要的是完整数学和，还是截断到 8 位的和。无符号加法范围为 0 到 510，补码加法范围为 −256 到 254。两者都可以保存在 **9 位**中，但扩展方式和报警条件不同。[进位与溢出，第 8 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=8) · [扩位示例，第 9 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=9)

| 输入位模式（十六进制） | 无符号数学和 | 进位 | 有符号数学和 | 超出 8 位有符号范围 | 低 8 位 |
|---|---:|---:|---:|---:|---|
| FF + 01 | 255 + 1 = 256 | 1 | −1 + 1 = 0 | 否 | 00 |
| 7F + 01 | 127 + 1 = 128 | 0 | 127 + 1 = 128 | 是 | 80 |
| 80 + 80 | 128 + 128 = 256 | 1 | −128 − 128 = −256 | 是 | 00 |
| FE + 01 | 254 + 1 = 255 | 0 | −2 + 1 = −1 | 否 | FF |

这四行是按位宽手算的例子，覆盖了进位和有符号溢出的四种组合。第一行的低八位恰好为零，第二行的低八位读成补码却是 −128。只看低八位或只看进位，都会漏掉一种情况。

**为什么异或最高两位能判断有符号溢出？** 若 9 位补码和可无损缩到 8 位，把这 8 位重新符号扩展到 9 位必须得到原值。扩展只复制第 7 位，所以第 8 位必须等于第 7 位。若二者不同，缩窄必然改变值。这个判据用的是先正确扩展并算出的 9 位**有符号**和。无符号进位直接看零扩展之和的第 8 位。

## 实作与本地验证

下面的模块对同一对比特串给出两套解释。拼接后先赋给明确声明的 `signed` 信号，避免后续有符号比较或扩宽依赖隐式转换。

```verilog
module add8(
    input  wire [7:0] a, b,
    output wire [8:0] sum_u,
    output wire signed [8:0] sum_s,
    output wire carry, overflow
);
    wire signed [8:0] sa = {a[7], a};
    wire signed [8:0] sb = {b[7], b};
    assign sum_u = {1'b0, a} + {1'b0, b};
    assign sum_s = sa + sb;
    assign carry = sum_u[8];
    assign overflow = sum_s[8] ^ sum_s[7];
endmodule
```

### 怎样独立检验

下面的 testbench 用整数运算构造参考答案。把 128 到 255 映射到 −128 到 −1，直接以范围判断溢出，避免用被测模块的异或公式生成预期结果。

```verilog
module tb;
    reg [7:0] a, b;
    wire [8:0] u;
    wire signed [8:0] s;
    wire c, ov;
    integer i, j, expected;
    add8 dut(a, b, u, s, c, ov);
    initial begin
        for (i=0; i<256; i=i+1)
            for (j=0; j<256; j=j+1) begin
                a=i; b=j; #1;
                expected = (i < 128 ? i : i-256) + (j < 128 ? j : j-256);
                if (u !== (i+j) || s !== expected || c !== (i+j>255)
                    || ov !== (expected < -128 || expected > 127)) begin
                    $display("FAIL %d %d", i, j);
                    $finish;
                end
            end
        $display("PASS 65536");
        $finish;
    end
endmodule
```

分别保存为 `add8.v` 和 `tb.v`，已装 Icarus Verilog 时可运行以下命令。

```bash
iverilog -g2001 -s tb -o simv add8.v tb.v
vvp simv
```

**本地结果**。Icarus Verilog 12.0 输出 `PASS 65536`。遍历了 $256 \times 256$ 对二值输入，逐对检查完整无符号和、有符号和、进位、溢出。这里没有覆盖未知态 X、高阻态 Z、时序控制、综合映射或布局布线。测试失败时看 `FAIL` 后的输入，不能只看进程退出码。

## 从 RTL 推到 Virtex 的资源

### 为什么相同的加法还要看控制信号

[图 1，第 2 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=2) 和 [图 2，第 3 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=3) 展示了旧 Virtex 的可配置逻辑块（CLB）。一个 CLB 有两个 slice，每个 slice 有两个逻辑单元，单元包含 4 输入查找表（LUT）、进位逻辑与存储单元。以一位加法为例，令 $p_i=a_i\oplus b_i$，则 $s_i=p_i\oplus c_i$。若 $p_i=1$，向上进位取 $c_i$。否则两个输入同值，进位直接取 $a_i$。这正可用 [图 3，第 4 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=4) 中的 XORCY 和 MUXCY 理解。

- 图 3 下方 VHDL 按时钟沿依次判断 `reset`、`set`、`load`、`enable`。同时复位和加载会清零。只有命中加载分支才写入 `load_value`，使能分支才根据 `subtract` 选择两个操作数的差或和。全部无效时保持旧值。
- [第 5 页表 1 与图 4](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=5) 使用另一套控制编码。按 `(LOAD, SUBTRACT)` 排列，00、01、10、11 依次表示 $D$、$-D$、$Q+D$、$Q-D$。把上一段代码中高有效的加载端口直接接过来会选错操作。
- 在文中器件上，同时需要同步置位和复位可能占用 LUT 输入，使组合路径增加一级。把控制信号加回电路后，要重新检查资源与时序。文中 XCV50 的一列有 16 个 slice，按每个 slice 处理两位，一列正好容纳 32 位无符号加法的连续进位链。这是该结构下的布局例子，起因见[第 9 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=9)和[第 10 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=10)。

### 减法、比较和乘法为什么可以复用加法逻辑

1. **减法与大小比较**。按 $n$ 位计算 $A+\mathrm{NOT}_n(B)+1$，未截断的数学值为 $2^n+A-B$。对同宽无符号数，进位为 1 当且仅当 $A\ge B$，即没有借位。若直接查看零扩展后做减法的结果最高位，含义可能相反。以 8 位的 $3-5$ 为例，加补码的和为 254，没有进位，而 9 位差是 510，最高位为 1。[比较器，第 10 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=10)
2. **相等与大小的区别**。同宽二值向量相等只需逐位一致。比较大小还要指定解释方式。`8'hff` 与 1 相比，无符号时 255 更大，补码时 −1 更小。若一边是无符号、另一边有符号，先选择能容纳两边值域的共同有符号宽度，再分别零扩展、符号扩展并显式确定类型。
3. **乘法**。[第 11 页图 5](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=11) 将 $N\times 2$ 无符号乘法拆成 $A b_0+2A b_1$。专用 AND 门形成部分积，移位后再沿进位链相加。手算 $255\times3=255+510=765$，要 10 位才能保存。移位前先扩到所需位宽，防止部分积的高位提前丢失。

## 三种综合工具究竟比较了什么

[第 12 页表 2](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=12) 中每格按 **LUT 数 / slice 数** 记录。[第 1 页](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=1) 列出工具版本。资源少通常有利于面积，但这两项都不直接测量时钟频率。

| 算术功能 | FPGA Express 3.3 | Synplify 5.2.2a | Leonardo Spectrum 1999.1i |
|---|---:|---:|---:|
| 8 位加减 | 8 / 4 | 8 / 4 | 8 / 4 |
| 8 位相等比较 | 5 / 4 | 4 / 2 | 4 / 2 |
| 8 位无符号大小比较 | 8 / 4 | 8 / 4 | 8 / 4 |
| 表中取负写法一，公式存疑 | 9 / 5 | 8 / 12 | 8 / 4 |
| 表中取负写法二，逐位反相加一 | 8 / 4 | 8 / 12 | 8 / 11 |
| 8 位乘 2 位 | 9 / 5 | 9 / 5 | 9 / 5 |

**怎样读这张表**。三个工具都为加减法推断出进位链。相等比较一行中，后两种工具用了进位链，第一个没有。按原表计算，从 5 到 4 个 LUT 少 20%，从 4 到 2 个 slice 少 50%。另看逐位反相加一，三个结果都是 8 个 LUT，却分别占 4、12、11 个 slice。逻辑数量相同，实际打包密度可以不同。原文没有逐项固定布局和工具选项的消融，也没有延迟分布，无法由此推出工具的普遍速度排名。

## 原文勘误与当前工具的适用范围

| 原文位置 | 复核结果 |
|---|---|
| [第 8 页，最小负数](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=8) | 文中写成取负后为零。8 位 `1000_0000` 反相加一仍为 `1000_0000`，解释为 −128。若要得到 +128，先符号扩展到 9 位再取负。 |
| [第 9 页，混合位宽](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=9) | 6 位 `a[5:0]` 的符号位为 `a[5]`，扩为 9 位应写 `{{3{a[5]}},a}`。原例访问了 `a[7]`，若干拼接的右花括号也印成了圆括号。 |
| [第 11 页正文](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=11)及[第 12 页表 2](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=12) | 取负满足 $-A\equiv\mathrm{NOT}_n(A)+1\pmod{2^n}$，也可直接用 $0-A$。原文第一种写法多加了 1。代入 $A=1$ 得 0，正确结果应为全 1。(存疑：缺原始参考 RTL，无法确认工具实际综合的是哪种表达式。) |
| [第 5–7 页，语言支持](../raw/2026-11-19-xapp215-hdl-arithmetic.pdf#page=5) | 针对当年的工具环境。AMD [UG901 里列出的 Verilog-2001 支持](https://docs.amd.com/r/en-US/ug901-vivado-synthesis/Verilog-2001-Support) 包括有符号端口、变量和网络。另见[混合符号检查规则](https://docs.amd.com/r/en-US/ug901-vivado-synthesis/List-of-Linter-Rules)。新 VHDL 工程可用 [IEEE numeric_std](https://docs.amd.com/r/en-US/ug901-vivado-synthesis/VHDL-IEEE-Packages) 明确区分 signed 与 unsigned。 |

## 在自己的工程中怎样复核

- **先验功能**。为每条数据通路列出量程、位宽、符号和溢出策略。仿照上面的整数参考模型，另测最小负数、不同位宽、借位及同时拉高控制端口的情况。需要饱和时明确钳位，直接取低位会回绕。
- **再验实现**。固定目标器件、工具版本、时钟约束、流水级和输入寄存方式，一次只改一项。先确认两版功能等价，再比较 LUT、寄存器、进位链、DSP 用量与布线后时序裕量。原表只能作为设计对照实验的线索。
- **迁移到低精度算子时的类比**。在 PyTorch 或昇腾上验证整数核时，可先用较宽整数做参考，再分别检查乘法、中间累加和输出转型。窄位运算已截断后再扩宽，丢弃的位不会恢复。这是验证思路，本文没有测量 NPU。

## 自测

**为什么同一组输入 `FF + 01` 可以有进位却没有有符号溢出？** 无符号解释得到 256，超过 255。补码解释得到 0，落在 −128 到 127 内。

**看到两个综合结果都用了 8 个 LUT，可以认定面积和频率相同吗？** 不能。表 2 的取反加一行已经给出不同的 slice 占用，频率还需要看实际布线和时序报告。

**想把 −128 变为 +128，先取负还是先扩宽？** 先做符号扩展再取负，否则 8 位结果仍是 −128。

相关基础见 [[Verilog零基础入门与菜鸟教程知识梳理]]，可对照其中的类型、表达式、补码和仿真部分。
