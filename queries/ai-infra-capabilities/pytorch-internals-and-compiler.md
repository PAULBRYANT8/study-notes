---
title: PyTorch 内部机制与 NPU 编译链
type: query
created: 2026-08-31
updated: 2026-12-23
tags: [pytorch, dispatcher, aten, dynamo, inductor, torch-compile, npu]
sources:
  - "[[PyTorch编译问题总结：Dynamo、Inductor与NPU Codegen]]"
  - "[[python-advanced-mechanisms-for-pytorch]]"
  - "[[dtensor-placement]]"
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/compile_fx.py#L3505-L3551
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/compile_fx.py#L3694-L3715
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/codegen/common.py#L842-L876
---

# PyTorch 内部机制与 NPU 编译链

理解 PyTorch 的关键，是把 Python 模块、算子 schema、DispatchKey、Autograd、分布式布局和编译后端串成一条可追踪路径。

## eager 执行路径

```text
Python Module/torch.ops
  → Tensor 与 ATen operator schema
  → Dispatcher / DispatchKey
  → 按当前 dispatch key 处理 Autograd 等逻辑，必要时重新分派
  → torch_npu / CPU / 其他 backend kernel
  → runtime、stream、设备执行
```

重点学习：

- Tensor 的 storage、stride、view、alias 和 device/dtype；
- ATen schema、operator registration、backend kernel 和错误处理；
- DispatchKey 如何选择实现，PrivateUse1/自定义 backend 适配时边界在哪里；
- Autograd、AOTAutograd、forward/backward graph 与自定义算子的梯度注册；
- `torch.distributed`、ProcessGroup、DTensor、DeviceMesh、FSDP 如何表达布局和通信，见 [[dtensor-placement]]。

## `torch.compile` 路径

以下按本地 PyTorch `2.17.0a0`（`1b239e6a4a8`）的常规 Inductor 训练路径核对。Dynamo 把捕获到的 FX 图片段交给选定的后端。训练、推理和导出可以走不同的编译分支。

```text
Python 程序
  → TorchDynamo 捕获 FX graph
  → Inductor 初始化设备后端并选取分解表
  → AOTAutograd 跟踪联合图时做 functionalization，并可按分解表改写算子
  → 划分前向图与反向图
  → Inductor lowering 与调度
  → 根据已注册的设备后端生成代码或调用外部 kernel
  → 编译、缓存和执行
```

沿着 [`_compile_fx_main`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/compile_fx.py#L3505-L3551) 阅读时，先看 `init_backend_registration()`，再看 `get_decomp_fn()`。这样厂商后端初始化时注册的分解规则才来得及进入本次分解表。对于已更名、尚无调度实现的 PrivateUse1 后端，[`init_backend_registration`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/codegen/common.py#L842-L876) 会检查设备模块是否提供 `_inductor_backend_init`。实际 NPU 实现仍要查配套的 `torch_npu`。

随后 [`aot_autograd` 调用点](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_inductor/compile_fx.py#L3694-L3715) 一起传入分解表、划图函数、前后向编译器和 `pre_grad_passes` 回调。分解可以发生在联合图跟踪期间，后续还可能有其他图变换。图中保留外部 kernel 调用也不代表 Dynamo 断图。

每次遇到 graph break、fallback、编译失败或性能回退，都记录：触发的 Python 语句、graph 输入约束、decomposition、lowering、生成的 kernel、设备执行和 fallback 代价。

## NPU 适配的源码阅读任务

1. 找一个现有 `torch_npu` 算子，分别定位 schema、注册、Python 包装和设备 kernel。
2. 对一个无法编译的 DeepSeek-V4 子图，保存 Dynamo/Inductor 日志，标注 graph break 和 unsupported op。
3. 比较 eager、单算子、图模式和自定义 lowering 的正确性、首次编译时间、缓存命中率和稳定吞吐。
4. 把 [[PyTorch编译问题总结：Dynamo、Inductor与NPU Codegen]] 中的案例整理成“症状—层级—证据—修复—回归”表。

## 验收标准

- 能画出一个自定义算子从 Python 到设备 kernel 的调用链。
- 能区分 dispatcher 未命中、Autograd 不支持、Dynamo graph break、Inductor lowering 缺失和设备 kernel 错误。
- 能解释一个 fallback 为什么影响性能，并给出最小复现和回归测试。
