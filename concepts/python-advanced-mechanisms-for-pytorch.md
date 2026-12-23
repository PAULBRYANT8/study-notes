---
title: PyTorch 适配所需的 Python 进阶机制
type: concept
created: 2026-07-26
updated: 2026-12-23
tags:
  - python
  - pytorch
  - 装饰器
  - 上下文管理器
  - torch-function
  - c-extension
  - torch-dispatch
  - autograd
sources:
  - https://docs.python.org/3/glossary.html#term-decorator
  - https://docs.python.org/3/reference/datamodel.html#emulating-callable-objects
  - https://docs.python.org/3/reference/datamodel.html#special-method-lookup
  - https://docs.python.org/3/library/functions.html#callable
  - https://docs.python.org/3/reference/compound_stmts.html#with
  - https://docs.python.org/3/library/contextlib.html
  - https://docs.python.org/3/extending/extending.html
  - https://docs.python.org/3/c-api/intro.html
  - https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
  - https://docs.python.org/3/howto/descriptor.html
  - https://docs.python.org/3/library/functools.html#functools.wraps
  - https://docs.python.org/3/library/inspect.html
  - https://docs.python.org/3/c-api/arg.html
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/autograd.md
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/extending.md
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/overrides.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/utils/_python_dispatch.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/tools/autograd/gen_python_functions.py
  - https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/native/native_functions.yaml
---

**读 PyTorch 适配代码，先确定你要观察哪一层。** `model(x)` 经过模块的调用入口，`torch.add(x, x)` 是一次公开 API 调用，`aten.add.Tensor` 是一个算子重载。三者能出现在同一段前向里，但能回答的问题不同。

假设一个模块的 `forward` 只有 `return torch.add(x, x)`。输入 2，调用者却拿到 5。先给模块装两个 hook，复现这个现象。

```python
import torch
from torch import nn

class Double(nn.Module):
    def forward(self, x):
        return torch.add(x, x)

m = Double()
x = torch.tensor(2.0, requires_grad=True)
pre = m.register_forward_pre_hook(lambda mod, args: (args[0] + 1,))
post = m.register_forward_hook(lambda mod, args, out: out.clamp(max=5))
try:
    y = m(x)
    direct = m.forward(x)
    assert (y.item(), direct.item()) == (5.0, 4.0)
    assert torch.autograd.grad(y, x)[0].item() == 0.0
    assert torch.autograd.grad(direct, x)[0].item() == 2.0
finally:
    pre.remove()
    post.remove()

assert m(x).item() == 4.0
```

| 调用方式 | `forward` 收到的值 | 加法结果 | 调用者收到的值 | 对输入的导数 |
|---|---:|---:|---:|---:|
| `m(x)`，两个 hook 都在 | 3 | 6 | 5 | 0 |
| `m.forward(x)`，直接调用方法 | 2 | 4 | 4 | 2 |
| 移除 hook 后再调用 `m(x)` | 2 | 4 | 4 | 2 |

第一个 hook 把 2 改成了 3，第二个把 6 截成了 5。此时 $2(x+1)>5$，截断函数在这个点附近是常数，梯度自然为 0。**如果只在加法处打断点，会看到它正确算出了 6，却解释不了最终的 5。** 直接调用 `forward` 在这里仅用作对照，日常训练仍用 `m(x)`。

**按问题阅读**

- 想知道 `self`、闭包变量和装饰器参数从哪里来，读 [[#一、对象与调用|一]]、[[#二、装饰器的三个时刻|二]]。
- 想排查推理状态泄漏、hook 重复执行或梯度异常，读 [[#三、上下文与退出路径|三]]、[[#四、模块边界的前向钩子|四]]、[[#六、反向传播时观察什么|六]]。
- 想从 `torch.add` 追到 ATen、C++ 与设备实现，读 [[#五、从公开 API 到 ATen|五]]、[[#七、Python 怎样进入 C 和 C++|七]]、[[#八、沿着 torch.add 查源码|八]]。
- 想写一个只捕获首次调用的探针，直接看 [[#九、只记录第一次前向|九]]。

> [!note] 复现范围
> 源码按 [PyTorch 1b239e6a4a8](https://github.com/pytorch/pytorch/tree/1b239e6a4a8)（`2.17.0a0`）核对。第八节在临时目录用该提交重新生成了 Python 绑定和 ATen CPU 注册代码，未编译运行这一版。更新源码后，旧的 `torch/version.py`、扩展和生成文件仍可能留在本地，先核对导入路径与 `torch.version.git_version`。
>
> 示例以单线程 eager 为主。原记录使用 CPython 3.12.3 和 PyTorch `2.14.0a0+git85c173c` 的 CPU 构建，本次用 CPython 3.11.15 和 PyTorch `2.12.0+cu130` 在 CPU 上复跑了全部 23 个 Python 代码块。各块可独立运行，C 扩展需先编译。涉及 NPU 的内容是排查方法，具体 `torch_npu` 版本和设备执行情况需在目标环境核实。

## 一、对象与调用

### 1. 圆括号左边是谁

函数可以被赋值、放进字典、作为参数传入、从另一个函数返回。注册表保存的是一个对象，真正调用可以发生在很久以后。

```python
from functools import partial
import inspect

def add(a, b):
    return a + b

ops = {"add": add, "increment": partial(add, 1)}
assert ops["add"] is add
assert ops["increment"](5) == 6
assert all(callable(f) for f in [add, len, dict, ops["increment"]])
assert inspect.isfunction(add) and not inspect.isfunction(len)
```

`callable(obj)` 判断对象是否具备调用入口。返回 `True` 时，参数仍可能不匹配，函数体也可能抛异常。排查 `TypeError` 时，先区分「对象不可调用」「参数绑定失败」「进入函数后失败」。

| 写法 | 圆括号左边的对象 | 由谁提供调用行为 |
|---|---|---|
| `add(1, 2)` | Python 函数 | 函数体 |
| `layer.train(False)` | 绑定方法 | 方法中已绑定 `layer` |
| `len(xs)` | 内置函数 | 解释器提供的实现 |
| `Counter()` | 类对象 | 元类的 `__call__`，通常经过 `__new__` 和 `__init__` |
| `counter(fn, x)` | 自定义实例 | `Counter.__call__` |
| `ops["increment"](5)` | `partial` 对象 | 合并预先保存的参数，再调用 `add` |

### 2. 为什么类和实例都能加括号

```python
class Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self, fn, *args, **kwargs):
        self.calls += 1
        return fn(*args, **kwargs)

counter = Counter()
assert counter(str.upper, "npu") == "NPU"
assert counter(abs, -3) == 3
assert counter.calls == 2
```

`Counter()` 创建对象，`counter(...)` 使用已有对象里的状态。把常规实例调用近似展开为 `type(counter).__call__(counter, ...)`，就能看出为什么 `counter` 会成为 `self`。这是理解查找位置的模型，解释器可以使用更快的底层调用路径。

**显式读属性和隐式调用遵循不同的查找规则。** 下面两个断言可以同时成立。

```python
class A:
    pass

a = A()
a.__call__ = lambda: "instance"
assert a.__call__() == "instance"
assert not callable(a)

A.__call__ = lambda self: "class"
assert a() == "class"
assert a.__call__() == "instance"
```

所以调试 `model(x)` 时，先沿 `type(model).__mro__` 查哪个类定义了 `__call__`。只在某个实例上替换同名属性，通常拦不住圆括号调用。对于 `nn.Module`，构造时保存权重和配置，调用时传入批次数据。类似地，`criterion = nn.CrossEntropyLoss()` 构造损失模块，`criterion(logits, target)` 才计算损失。

当多个调用需要共享配置时，可把均值、标准差等保存在实例中。需要共享可变状态时，先明确计数属于一次调用、一个实例、一个线程还是一个训练进程。上面的 `calls` 只统计这个实例收到的调用尝试，包括随后失败的调用。

依据见 [可调用对象](https://docs.python.org/3/reference/datamodel.html#emulating-callable-objects)、[特殊方法查找](https://docs.python.org/3/reference/datamodel.html#special-method-lookup) 与 [`callable`](https://docs.python.org/3/library/functions.html#callable)。

### 3. 闭包里存的是什么

```python
import inspect

def make_logger(prefix):
    count = 0

    def log(message):
        nonlocal count
        count += 1
        return prefix, count, message

    return log

log = make_logger("train")
assert log("start") == ("train", 1, "start")
assert log("end") == ("train", 2, "end")
assert inspect.getclosurevars(log).nonlocals == {"count": 2, "prefix": "train"}
assert make_logger("eval")("start")[1] == 1
```

同一个 `log` 的两次调用访问同一份 `count`。重新调用工厂会创建另一组绑定。`nonlocal` 允许内层函数重新绑定外层的名字。调试时可用 `inspect.getclosurevars` 看名称和值，或对照 `log.__code__.co_freevars` 与 `log.__closure__` 里的单元格。

这能解释给多层注册 hook 时常见的错觉。每个 hook 都被调用了，日志却全写着最后一层的编号。

```python
def build_callbacks():
    late, fixed = [], []
    for i in range(3):
        late.append(lambda: i)
        fixed.append(lambda i=i: i)
    return late, fixed

late, fixed = build_callbacks()
assert [f() for f in late] == [2, 2, 2]
assert [f() for f in fixed] == [0, 1, 2]
```

第一组调用时才读取共享变量，第二组在创建函数时求出默认值。默认参数保存对象引用，可变对象后续仍可能被改动。给 hook 固定层名时，可写 `def hook(module, args, output, *, name=name)`，把额外参数放在关键字专用位置。参见 [Python 名称绑定](https://docs.python.org/3/reference/executionmodel.html#binding-of-names)。

### 4. 方法绑定与描述符

```python
class Scale:
    def __init__(self, k):
        self.k = k

    def apply(self, x):
        return self.k * x

s = Scale(3)
bound = s.apply
assert bound.__self__ is s
assert bound.__func__ is Scale.apply
assert bound(4) == Scale.apply(s, 4) == 12
```

类字典中的普通 Python 函数实现了 `__get__`。通过实例取属性时，描述符把函数和实例配成绑定方法。`classmethod` 绑定类，`staticmethod` 原样提供底层可调用对象。把普通函数直接赋给实例属性也不会自动补 `self`。

这条规则可以直接用于 hook 调试。`recorder.hook` 已经绑定了记录器，框架还会传入被观察的 `module`。因此方法应写为 `def hook(self, module, args, output)`。这里 `self` 和 `module` 可以是两个不同对象。参见 [Descriptor 指南](https://docs.python.org/3/howto/descriptor.html#functions-and-methods)。

## 二、装饰器的三个时刻

### 1. 先预测日志顺序

```python
from functools import wraps
import inspect

events = []

def trace(name):
    events.append("make " + name)

    def decorate(fn):
        events.append("wrap " + name)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            events.append("enter " + name)
            try:
                return fn(*args, **kwargs)
            finally:
                events.append("exit " + name)

        return wrapper
    return decorate

@trace("outer")
@trace("inner")
def step(x):
    events.append("body")
    return x + 1

assert events == ["make outer", "make inner", "wrap inner", "wrap outer"]
assert step(2) == 3
assert events[4:] == ["enter outer", "enter inner", "body", "exit inner", "exit outer"]
assert str(inspect.signature(step)) == "(x)"
assert str(inspect.signature(step, follow_wrapped=False)) == "(*args, **kwargs)"
assert inspect.unwrap(step) is step.__wrapped__.__wrapped__
```

| 时刻 | 顺序 | 适合做什么 |
|---|---|---|
| 执行到 `def`，求值装饰器表达式 | 从上到下，先构造 `outer` | 读取配置、校验参数 |
| 创建函数后应用装饰器 | 从下到上，结果相当于 `outer(inner(step))` | 保存原函数、返回替代对象 |
| 调用装饰后的名字 | 本例从外向内进入，反向退出 | 计时、切换模式、在 `finally` 中清理 |

`@decorator` 省去了工厂这一层。装饰器可以直接返回原对象，也可以在注册后返回其他对象。若它在定义阶段初始化设备，单是导入模块就可能产生设备副作用。

`wraps` 复制常见元数据并建立 `__wrapped__` 链。默认签名通常沿链取原函数，`follow_wrapped=False` 可以检查最外层。它不会重写包装函数的字节码，回溯里仍可能出现 `wrapper`。参考 [函数定义](https://docs.python.org/3/reference/compound_stmts.html#function-definitions)、[`functools.wraps`](https://docs.python.org/3/library/functools.html#functools.wraps)。

### 2. 带参数的装饰器怎样限制副作用

重试适合可以安全重复的操作。把整个训练步包进重试有风险，失败前可能已经执行过部分参数更新或集合通信。

```python
from functools import wraps

def retry(attempts):
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")

    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for n in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except TimeoutError:
                    if n + 1 == attempts:
                        raise
        return wrapper
    return decorate

answers = iter([None, 42])

@retry(2)
def read_value():
    result = next(answers)
    if result is None:
        raise TimeoutError
    return result

assert read_value() == 42
```

`attempts` 来自工厂，`fn` 来自装饰阶段，`args` 和 `kwargs` 来自本次调用。最后一次失败用裸 `raise` 保留原异常。其他异常立即向外传播。实际重试还要考虑超时预算与退避策略。

### 3. 用类包装函数时，谁补上 self

把函数替换成只有 `__call__` 的实例，访问 `obj.method` 时通常不会自动绑定 `obj`。可以实现 `__get__` 恢复普通实例方法的行为。

```python
from functools import update_wrapper
from types import MethodType

class CountCalls:
    def __init__(self, fn):
        update_wrapper(self, fn)
        self.calls = 0

    def __get__(self, obj, owner=None):
        return self if obj is None else MethodType(self, obj)

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.__wrapped__(*args, **kwargs)

class Block:
    @CountCalls
    def forward(self, x):
        return x * 2

a, b = Block(), Block()
assert a.forward(3) == 6
assert b.forward(4) == 8
assert Block.forward.calls == 2
```

`CountCalls` 的实例放在类属性上，所以两个 `Block` 共享计数。要逐层统计，应把计数存在模块实例里，或为每层创建独立回调。这里演示的是**用类装饰函数**。写在 `class Block` 上方、接收类对象的装饰器才直接装饰类。

## 三、上下文与退出路径

### 1. 先看谁负责恢复状态

`with make_manager() as value:` 先求出管理器，调用它的 `__enter__`，把返回值绑定给 `value`。负责退出的是管理器自身。`value` 可以是文件、张量、其他资源，甚至是 `None`。

| 发生的事 | 本层 `__exit__` 会被调用吗 | 结果 |
|---|---|---|
| 求值管理器或 `__enter__` 失败 | 不会 | 进入阶段已经取得的资源要自行回滚 |
| `__enter__` 成功，`as` 解包失败 | 会，带异常信息 | 目标赋值也在保护范围内 |
| 正常结束、`return`、`break` 或 `continue` | 会，参数为三个 `None` | 退出后继续原控制流，返回值的真值无关 |
| 代码块抛出异常 | 会，收到异常类型、实例和回溯 | 返回真值会抑制异常，假值让异常继续传播 |
| `__exit__` 自己抛出异常 | 不会再为同一层调用一次 | 新异常向外传播，原异常通常保留在异常上下文中 |

把清理只写在 `try ... else` 的 `else` 里会漏掉提前返回。下面用类实现一个临时状态，并让同一个管理器实例也能在单线程中嵌套。

```python
from types import SimpleNamespace

class TemporaryMode:
    def __init__(self, state, value):
        self.state = state
        self.value = value
        self.saved = []

    def __enter__(self):
        self.saved.append(self.state.mode)
        self.state.mode = self.value
        return self.state

    def __exit__(self, exc_type, exc, tb):
        self.state.mode = self.saved.pop()
        return False

state = SimpleNamespace(mode="train")
guard = TemporaryMode(state, "eval")

def predict():
    with guard as current:
        with guard:
            assert current.mode == "eval"
        return current.mode

assert predict() == "eval"
assert state.mode == "train"
```

用一个 `previous` 字段保存旧值，第二次进入就会覆盖第一次保存的 `"train"`。另一种简单做法是每次进入都新建管理器。真实资源若在进入阶段分多步获取，还需处理某一步失败时的回滚。详见 [`with` 语言规范](https://docs.python.org/3/reference/compound_stmts.html#the-with-statement)。

### 2. 用生成器写一次进入、一次退出

```python
from contextlib import contextmanager, ExitStack

@contextmanager
def scope(name, events):
    events.append("enter " + name)
    try:
        yield name
    finally:
        events.append("exit " + name)

events = []
try:
    with ExitStack() as stack:
        names = [stack.enter_context(scope(n, events)) for n in ("A", "B")]
        assert names == ["A", "B"]
        raise ValueError("模拟计算失败")
except ValueError:
    events.append("caught")

assert events == ["enter A", "enter B", "exit B", "exit A", "caught"]
```

`@contextmanager` 包装的生成器在成功进入时要恰好 `yield` 一次。`yield name` 给出 `as` 绑定的值，裸 `yield` 给出 `None`。代码块中的异常会被重新抛到 `yield` 处。如果只想记日志，捕获后要重新抛出，否则生成器正常结束可能把异常吞掉。

固定两个资源可以写 `with A() as a, B() as b:`，等价于先嵌套进入 A，再进入 B。B 进入失败时，已经进入的 A 仍会退出。资源数量动态变化时，用 [`ExitStack`](https://docs.python.org/3/library/contextlib.html#contextlib.ExitStack) 逐个登记，退出顺序与注册顺序相反。每次使用生成器式管理器应重新调用工厂。参见 [`contextmanager`](https://docs.python.org/3/library/contextlib.html#contextlib.contextmanager)。

### 3. 为什么 eval 后显存还在增长

```python
import torch
from torch import nn

m = nn.Linear(2, 1).eval()
x = torch.ones(1, 2)
assert not m.training
assert m(x).requires_grad       # 权重仍然需要梯度

with torch.no_grad():
    assert not m(x).requires_grad
    with torch.enable_grad():
        assert m(x).requires_grad

assert m(x).requires_grad       # 已恢复进入前的状态
assert not m.training           # 模块仍处于 eval 模式
```

| 操作 | 改变的状态 | 最容易漏掉的边界 |
|---|---|---|
| `m.eval()` | 递归设置模块的 `training=False` | 影响 Dropout、BatchNorm 等模块，持续到下一次切换 |
| [`torch.no_grad()`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/autograd/grad_mode.py#L22-L49) | 暂停当前线程的反向模式计算图记录 | 显式接受 `requires_grad` 的工厂函数有例外，不禁用前向模式自动微分 |
| `torch.inference_mode()` | 还会禁用前向模式自动微分，减少视图追踪和版本计数开销 | 新建的推理张量在后续需要记录梯度的计算中受限，也不会自动调用 `eval()` |
| `torch.autocast(...)` | 为符合条件的算子选择计算精度 | 具体策略取决于设备和算子，不能假设所有输出都变成半精度 |
| 设备或流上下文 | 改变当前设备或工作下发的流 | 离开上下文并不保证异步工作完成 |

排查推理显存时，先看 `output.requires_grad` 与 `output.grad_fn`，再查日志列表、闭包和 hook 是否持有输出。即使关闭图记录，缓存张量本身仍会占用存储。参考 [Autograd 中的梯度模式与评估模式](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/autograd.md#L232-L349)、[`inference_mode`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/autograd/grad_mode.py#L213-L246)。

## 四、模块边界的前向钩子

### 1. 一个模块的输入、计算与输出

在开头的 `Double` 中，`m(x)` 通过 `nn.Module.__call__` 进入模块。在[本次核对的实现](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py#L1787-L1930)中，`__call__` 指向 `_wrapped_call_impl`。普通 eager 路径进入 `_call_impl`。没有相关钩子时存在直接调用前向方法的快速路径。若已调用 [`m.compile()`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py#L3061-L3070)，包装层优先调用 `_compiled_call_impl`。自定义模块通常只实现 `forward`。确需重写 `__call__` 时，应检查是否仍通过 `super().__call__(*args, **kwargs)` 保留框架的调用逻辑。

```text
m(x)
  → forward pre-hook  可替换参数
  → forward           运行模块本身的计算
  → forward hook      可替换输出
  → 调用者
```

| 观察位置 | 默认回调签名 | `with_kwargs=True` 时 | 需要修改时返回 |
|---|---|---|---|
| `register_forward_pre_hook` | `(module, args)` | `(module, args, kwargs)` | 新的位置参数元组。启用关键字时返回 `(new_args, new_kwargs)` |
| `register_forward_hook` | `(module, args, output)` | `(module, args, kwargs, output)` | 替代原输出的对象 |

默认 pre-hook 会把单个非元组返回值包装成一个参数。如果原函数接收的**唯一参数本身就是元组**，要写 `return (pair,)`，否则它会被解成多个位置参数。两类 hook 返回 `None` 表示沿用原对象。若已经做过原地修改，原对象的内容仍会改变。

### 2. 只改关键字参数，验证移除后的行为

```python
from contextlib import ExitStack
import torch
from torch import nn

class Shift(nn.Module):
    def forward(self, x, *, bias):
        return x + bias

def adjust(module, args, kwargs):
    return args, {**kwargs, "bias": kwargs["bias"] + 1}

seen = []
def observe(module, args, kwargs, output):
    seen.append((kwargs["bias"], tuple(output.shape)))
    # 隐式返回 None，保留输出

m = Shift()
x = torch.tensor([2.0])
with ExitStack() as stack:
    stack.callback(m.register_forward_pre_hook(adjust, with_kwargs=True).remove)
    stack.callback(m.register_forward_hook(observe, with_kwargs=True).remove)
    assert m(x, bias=3).item() == 6
    assert m.forward(x, bias=3).item() == 5

assert m(x, bias=3).item() == 5
assert seen == [(4, (1,))]
```

这里的 `stack.callback(handle.remove)` 保存清理动作，括号写成 `handle.remove()` 会立刻移除。每次成功注册后马上登记清理，即使下一次注册失败，也能释放之前的 hook。

- **作用范围。** 直接调用父模块的 `forward` 绕过父模块这一层的包装。若方法内部仍写 `self.child(x)`，子模块的 hook 依然会执行。函数式 `torch.add` 自身没有 `nn.Module` 的前向钩子。
- **先后顺序。** 同类的全局模块 hook 先于实例上的局部 hook。局部默认按注册顺序执行，`prepend=True` 可将当前 hook 提到局部队列前面。先前替换的参数或结果会传给后续 hook。
- **异常路径。** 普通 eager 下，[异常处理分支](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py#L1886-L1927)捕获 `Exception` 后，会尝试补调尚未执行且设置了 `always_call=True` 的前向后置 hook，输出此时可能是 `None`。`torch.compiler.is_compiling()` 为真时会绕过这段补调逻辑。移除注册仍需单独处理。
- **保存输出。** `out.detach()` 与原张量共享存储，后续原地修改会反映到两者。需要独立快照时用 `out.detach().clone()`，需要主机副本可用 `out.detach().to("cpu", copy=True)`。两种方式都要限制样本数。

接口约定见 [Module 的前向钩子](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py#L1637-L1765) 与 [`Tensor.detach`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_tensor.py#L829-L845)。

## 五、从公开 API 到 ATen

### 1. 先确定要拦截的层次

```text
torch.add(x, y) 等支持覆写的公开 API
  ├─ 有对应的 TorchFunctionMode 或 __torch_function__，可接管并直接返回
  └─ 继续默认实现，可能产生零个、一个或多个 ATen 算子
       ↓ 每个算子分别进入 C++ dispatcher
       ├─ 更高优先级的实现可能直接完成、分解或继续分派
       ├─ 若到达 Python 分派键，可进入 TorchDispatchMode 或 __torch_dispatch__
       └─ 若继续分派，可能到达相应后端的实现
```

**`__torch_dispatch__` 位于 dispatcher 内部的 Python 分派点。** 一个按 `CompositeImplicitAutograd` 实现的复合算子可能在抵达这里前就被拆开，回调只看到组成它的底层算子。反过来，如果高层覆写直接返回，根本不必产生对应的 ATen 调用。

### 2. 同一次加法，在两层分别看到了什么

```python
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

events = []

class PublicTrace(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        events.append(("API", func))
        return func(*args, **(kwargs or {}))

class AtenTrace(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        events.append(("ATen", func))
        return func(*args, **(kwargs or {}))

x = torch.tensor([2.0])
with PublicTrace(), AtenTrace():
    y = torch.add(x, x)

assert events == [("API", torch.add), ("ATen", torch.ops.aten.add.Tensor)]
assert y.item() == 4.0
```

把输入创建和读数放在作用域外，可以排除张量创建和标量读取产生的额外事件。这两个断言只描述本例中普通 CPU 张量的 eager 路径。`torch.utils._python_dispatch` 是内部模块，升级版本后应先重跑探针。

| 想回答的问题 | 优先选择 | 典型限制 |
|---|---|---|
| 调用了哪个模块，模块收到了什么 | Module hook | 看不到所有函数式调用 |
| 哪些高层 API 被调用 | `TorchFunctionMode` | 只覆盖接入该协议的入口，可观察部分没有张量输入的工厂函数 |
| 遇到我的自定义类型时怎么办 | `__torch_function__` | 需要处理参与类型、参数和返回类型 |
| 哪些 ATen 重载抵达了 Python 分派点 | `TorchDispatchMode` 或子类的 `__torch_dispatch__` | 只看得到实际抵达该分派点的操作 |
| 哪段设备代码真正执行 | 后端注册、运行时跟踪与设备 profiler | 算子名字本身无法证明命中了哪一个内核 |

### 3. 为什么有时可以直接调用 func，有时会递归

上面的 **mode** 在执行自身回调期间会临时退出当前层，所以 `func(*args, **kwargs)` 可以继续向下传递。以普通的同类 mode 为例，后进入的先处理。若每层都继续转发，才会轮到相应的类型覆写。

**Tensor 子类**则仍存在于实参中。如果在 `__torch_function__` 内把原参数原封不动地交给同一入口，就可能再次选中当前子类。想沿用 Tensor 的默认语义时，可委托给[父类实现](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_tensor.py#L1556-L1582)。它先检查参与类型，再临时禁用子类的 `__torch_function__` 覆写并调用原入口。

```python
import torch

seen = []
class LoggingTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        seen.append(func)
        return super().__torch_function__(func, types, args, kwargs or {})

x = torch.tensor([2.0]).as_subclass(LoggingTensor)
seen.clear()
out = torch.add(x, x)
assert torch.add in seen
assert isinstance(out, LoggingTensor)
```

`func` 是本次被覆写的入口，`types` 描述参与协商的不同类型，`args` 和 `kwargs` 保存调用参数。多类型协商时，子类先于父类，无继承关系的类型按相关参数从左到右尝试。每种类型尝试一次，首个没有返回 `NotImplemented` 的结果生效。

### 4. 一个只支持同单位加法的包装器

先把契约写窄。仅支持两个带同一单位的对象做 `torch.add`，允许 `alpha`，不支持指定输出缓冲区。用一个带明确形参的内部函数处理位置和关键字参数，防止 `input=` 或 `other=` 带着未解包的对象再次进入原入口。

```python
import torch

class Quantity:
    def __init__(self, value, unit):
        self.value = value
        self.unit = unit

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is not torch.add or any(t is not cls for t in types):
            return NotImplemented

        def add(input, other, *, alpha=1, out=None):
            if out is not None or type(input) is not cls or type(other) is not cls:
                return NotImplemented
            if input.unit != other.unit:
                raise ValueError("unit mismatch")
            value = torch.add(input.value, other.value, alpha=alpha)
            return cls(value, input.unit)

        return add(*args, **(kwargs or {}))

a = Quantity(torch.tensor(2.0), "m")
b = Quantity(torch.tensor(3.0), "m")
assert torch.add(a, b).value.item() == 5
assert torch.add(input=a, other=b, alpha=2).value.item() == 8

try:
    torch.mul(a, b)
except TypeError:
    pass
else:
    raise AssertionError("未支持的操作应当失败")
```

`NotImplemented` 是交给其他参与类型继续尝试的信号。本例只有一种自定义类型，若它拒绝 `torch.mul`，没有其他实现接手，最终就会出现 `TypeError`。抛出 `NotImplementedError` 则立即中断协商。单位不一致属于已识别操作的非法输入，因此示例直接抛 `ValueError`。

若要扩成通用包装器，还需逐项验证嵌套容器、标量与多输出、`out=`、原地更新及视图共享存储。`torch.add(a, b)` 能工作，也不能据此断言 `a + b` 能工作，后者首先涉及 Python 的数值运算协议。

依据见 [多类型协商](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/extending.md#L1017-L1030)、[Python 分派点](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/extending.md#L1106-L1127)、[`TorchFunctionMode`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/overrides.py#L2162-L2207) 与 [`TorchDispatchMode`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/utils/_python_dispatch.py#L93-L214)。

## 六、反向传播时观察什么

### 1. 本次梯度和累积梯度是两个数

同一个参数连续反向两次，中途没有清空 `.grad`。这时问「梯度是多少」，需要先指定观察时刻。

```python
from contextlib import ExitStack
import torch

p = torch.tensor(2.0, requires_grad=True)
incoming, accumulated = [], []

with ExitStack() as stack:
    h1 = p.register_hook(lambda grad: incoming.append(grad.item()))
    stack.callback(h1.remove)
    h2 = p.register_post_accumulate_grad_hook(
        lambda param: accumulated.append(param.grad.item())
    )
    stack.callback(h2.remove)
    (p * 3).backward()
    (p * 5).backward()

assert incoming == [3.0, 5.0]
assert accumulated == [3.0, 8.0]
```

| 接口 | 回调收到什么 | 怎样解释 |
|---|---|---|
| `tensor.register_hook` | 本次传向该张量的梯度 | 可以返回新梯度。只观察时返回 `None`，不要原地改传入值 |
| `register_post_accumulate_grad_hook` | 已更新 `.grad` 的叶张量本身 | 仅用于需要梯度的叶张量，读取 `param.grad` 得到当前累积结果 |
| `module.register_full_backward_hook` | `module, grad_input, grad_output` | 用于观察模块边界的梯度元组，`grad_input` 仅对应位置输入，模块参数梯度另查 |

完整模块反向 hook 通常在位置输入的梯度计算时触发。若没有位置输入需要梯度，则在输出梯度计算时触发。若输出也不需要梯度，就不会触发。关键字实参不计入 `grad_input`。当前的 [`BackwardHook`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/utils/hooks.py#L154-L261) 只检查顶层位置参数和输出中的张量。模块应返回 Tensor 或 Tensor 元组。框架会为参与该 hook 的张量包装视图，原地修改它们可能直接报错。

`torch.autograd.grad` 返回所请求的梯度，默认不会像 `backward` 那样累积到叶子的 `.grad`，不要期待二者产生相同的累积事件。

把 `lambda g: torch.nan_to_num(g)` 放进 `register_hook` 会替换梯度，可能掩盖第一处异常。排查数值问题时，先缩小出现非有限值的层或训练步，再单独测试修复策略。示例使用 CPU 标量，设备训练的高频 hook 中应避免逐次 `.item()`。

依据见 [反向 hook 执行时机](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/autograd.md#L1002-L1081)、[Tensor 梯度钩子](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_tensor.py#L684-L790)、[模块反向钩子](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/nn/modules/module.py#L1473-L1506)。

### 2. saved_tensors_hooks 看的是反向要用的前向中间量

```python
import torch
from torch.autograd.graph import saved_tensors_hooks

events = []
def pack(t):
    events.append("pack")
    return t.detach().clone()

def unpack(saved):
    events.append("unpack")
    return saved

x = torch.tensor(3.0, requires_grad=True)
with saved_tensors_hooks(pack, unpack):
    y = x.square()

assert "pack" in events
y.backward()
assert "unpack" in events
assert x.grad.item() == 6.0
```

`pack` 发生在前向保存张量时，`unpack` 发生在反向或其他代码取回它时。示例在退出 `with` 后才调用 `backward`，取回时仍使用保存时配对的函数。一次保存可能对应多次取回，不能假设第一次读取后就可以销毁数据。

真实卸载或压缩方案要保证恢复张量的值、形状、dtype 和设备符合原计算需求。不要原地更改 hook 输入，也不要让打包结果直接持有输入张量本身，避免引用环。示例中的 `clone` 只为演示独立副本，会额外分配内存。参考 [`saved_tensors_hooks`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/autograd/graph.py#L297-L387)。

## 七、Python 怎样进入 C 和 C++

### 1. 把加载模块和调用函数分开

```text
首次 import example
  → 查 sys.modules，未命中时由查找器和加载器定位扩展
  → 系统加载动态库及其依赖
  → CPython 调用 PyInit_example，完成模块初始化

example.add_one(41)
  → Python 找到已注册的可调用对象
  → 解析参数、执行 C 函数
  → 返回 Python 对象，或设置异常并报告失败
```

Linux 上常见扩展名为 `.so`，Windows 上常见 `.pyd`。下面采用传统的单阶段初始化，`PyInit_example` 直接返回模块。多阶段初始化可以先返回经过 `PyModuleDef_Init` 初始化的模块定义，由解释器继续创建和执行模块。参见 [导入缓存](https://docs.python.org/3/reference/import.html#the-module-cache) 与 [CPython 扩展模块](https://docs.python.org/3/c-api/extension-modules.html)。

### 2. 编译并测试一个 C 扩展

把下面代码保存为 `example.c`。这里刻意把参数和结果限制在 C `long` 范围，便于观察异常如何穿过语言边界。

```c
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>

static PyObject *add_one(PyObject *self, PyObject *args) {
    long value;
    if (!PyArg_ParseTuple(args, "l", &value)) {
        return NULL;
    }
    if (value == LONG_MAX) {
        PyErr_SetString(PyExc_OverflowError, "result exceeds C long");
        return NULL;
    }
    return PyLong_FromLong(value + 1);
}

static PyMethodDef methods[] = {
    {"add_one", add_one, METH_VARARGS, "Add one to a C long."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "example",
    .m_size = -1,
    .m_methods = methods
};

PyMODINIT_FUNC PyInit_example(void) {
    return PyModule_Create(&module);
}
```

在 Linux 上使用与运行解释器配套的开发头文件和 `python3-config`，在源码所在目录执行以下命令。

```bash
cc -O2 -fPIC -shared $(python3-config --includes) example.c \
  -o "example$(python3-config --extension-suffix)"
```

```python
import ctypes
import example

print(example.__file__)
assert example.add_one(41) == 42
long_max = (1 << (ctypes.sizeof(ctypes.c_long) * 8 - 1)) - 1
for value, expected in [("41", TypeError), (long_max, OverflowError),
                        (long_max + 1, OverflowError)]:
    try:
        example.add_one(value)
    except expected:
        pass
    else:
        raise AssertionError(value)
```

- `"41"` 无法按 `"l"` 解析。`PyArg_ParseTuple` 已设置异常，调用者返回 `NULL` 即可。
- `LONG_MAX` 能通过参数解析。必须在加一之前检查，否则 C 有符号溢出已经发生，事后再转成 Python 整数来不及。
- `LONG_MAX + 1` 在 Python 中可以表示，转为 C `long` 时就超出范围。

函数成功时返回调用方拥有的新引用。`PyLong_FromLong` 自身如果失败也会返回 `NULL` 并设置异常。更多约定见 [参数解析](https://docs.python.org/3/c-api/arg.html#numbers) 和 [CPython 扩展教程](https://docs.python.org/3/extending/extending.html)。

### 3. pybind11 和 dispatcher 注册分别解决什么

| 入口 | 提供的能力 | 接下来要检查的事 |
|---|---|---|
| `PYBIND11_MODULE` 内用 `m.def("op", &op)` | 把 C++ 函数暴露成可调用的 Python 属性 | 封装内部是否调用了已有 ATen 算子，参数和异常如何转换 |
| `TORCH_LIBRARY` 的 `m.def` | 声明带命名空间的算子 schema | 输入、返回值、原地修改和别名约定 |
| `TORCH_LIBRARY_IMPL` 的 `m.impl` | 为指定分派键注册实现 | 实际参数和上下文会选中哪个键，目标库是否已加载 |

一个扩展可以同时使用两套接口。仅靠静态注册的共享库还可以用 [`torch.ops.load_library(path)`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_ops.py#L1709-L1736) 加载，再从 `torch.ops.<命名空间>.<算子>` 调用，不要求它能作为同名 Python 扩展导入。

仅注册设备实现不能保证反向传播和图捕获都可用。按需求补充 Autograd、FakeTensor 等规则。[`torch.library.opcheck`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/library.py#L1838-L1929) 验证注册契约与相关子系统的兼容性，梯度数学正确性还要用 `gradcheck` 或可靠参考实现验证。参见 [PyTorch 自定义 C++ 算子教程](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。

### 4. GIL、引用所有权和异常

读原生实现时，在每个跨界点问三个问题。

1. **线程能否操作 Python 对象？** 常规启用 GIL 的 CPython 中，大多数 Python C API 要求线程持有 GIL。长时间纯原生计算可在适当范围内释放 GIL，重新操作 Python 对象前要恢复线程状态。自由线程构建也要求正确的线程状态和对象同步。GIL 不能替代设备流同步。
2. **对象能存活多久？** 新引用或强引用用完需释放或转交。借用引用不归借用方释放。即使容器还活着，元素被替换后，原来的借用指针也可能失效。要跨过可能修改容器的调用，应当在引用仍然有效时取得自己的强引用。
3. **失败如何返回？** Python 参数校验、C API 主动设置异常、绑定层转换 C++ 异常都可能产生 Python 回溯。出现 `SIGSEGV` 或 `abort` 时，可用 `python3 -X faulthandler script.py` 辅助定位，再结合 core 和 GDB 检查原生栈。看到 Python 栈也不能排除原生崩溃。

详见 [线程状态与 GIL](https://docs.python.org/3/c-api/threads.html#threads)、[引用计数](https://docs.python.org/3/c-api/refcounting.html)、[借用引用失效示例](https://docs.python.org/3/extending/extending.html#thin-ice) 与 [[linux-debugging-for-npu-adaptation]]。

## 八、沿着 torch.add 查源码

### 1. 先确认运行的版本和入口

```python
import inspect
import torch

print(torch.__version__, torch.version.git_version)
print(torch.__file__)
print(getattr(torch._C, "__file__", None))

for obj in (torch.nn.Module.__call__, torch.add):
    original = inspect.unwrap(obj)
    print(type(original), getattr(original, "__qualname__", None))
    try:
        print(inspect.signature(original))
    except (TypeError, ValueError):
        print("签名不可用")
    try:
        print(inspect.getsourcefile(original), inspect.getsourcelines(original)[1])
    except (TypeError, OSError):
        print("没有可读取的 Python 源码位置")
```

先核对 `torch.__file__` 所属安装目录和源码版本，再看对象类型。`inspect` 找不到实现可能是因为它来自原生绑定，也可能是交互定义、动态生成或源文件未随包发布。单凭这一个信号无法把原因锁定在 C++。参考 [`inspect` 的源码提取约定](https://docs.python.org/3/library/inspect.html#retrieving-source-code)。

### 2. 从重载查到注册，再查可能的实现

第五节的探针记录了 `torch.ops.aten.add.Tensor`。把这个对象、它的 schema 和对应的注册表放在一起看。

```python
import torch

x = torch.tensor([2.0])
op = torch.ops.aten.add.Tensor
assert torch.equal(op(x, x, alpha=2), torch.add(x, x, alpha=2))
print(op._schema)

dump = getattr(torch._C, "_dispatch_dump_table", None)
if dump is not None:
    for row in dump("aten::add.Tensor").splitlines():
        if row.startswith(("CPU:", "PrivateUse1:", "AutogradCPU:", "Python:")):
            print(row)
```

当前源码中，`aten::add.Tensor` 的 `self` 和 `other` 都声明为 Tensor，`*` 后的 `alpha` 只能按关键字传入，结果为 $x+\alpha y$。

```text
aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

Python 层的 [`torch.add`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_torch_docs.py#L400-L424) 也接受数值型 `other`。[参数绑定规则](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/extending.md#L1133-L1172)允许 [包括 `add` 在内的少数算子](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/ScalarOps.cpp#L72-L107) 把 Python 数值转为带 `wrapped_number` 标记的零维张量。重载选择发生在按分派键选实现之前。直接调用 `torch.ops` 另有[数值转换逻辑](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/csrc/jit/python/pybind_utils.cpp#L86-L132)。在 2.12.0 的 CPU 路径上，用上例的 `x` 调用 `op(x, 3)` 得到 `tensor([5.])`。仅凭重载名无法反推原始 Python 实参的类型。

| 查到的东西 | 本例的具体位置 | 能证明什么 |
|---|---|---|
| Python 绑定 | [绑定生成器](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/tools/autograd/gen_python_functions.py#L298-L310)、[调用目标选择](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torchgen/api/python.py#L1225-L1237) | 本次生成的 `python_torch_functions_2.cpp` 中，`THPVariable_add` 解析参数并检查 `_r.has_torch_function()`。常规双张量且无 `out` 的分支调用 `self.add(other, alpha)`，生成的 `Tensor::add` 再调用 `at::_ops::add_Tensor::call` |
| ATen 声明 | [`native_functions.yaml` 中的 add.Tensor 和 add.out](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/native/native_functions.yaml#L540-L584) | `add.Tensor` 使用 `structured_delegate: add.out`，稀疏等布局另有实现 |
| CPU 注册 | [结构化算子的注册生成器](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torchgen/dest/register_dispatch_key.py#L1072-L1079) | 本次只选 CPU 后端生成的 `RegisterCPU_0.cpp` 中，`TORCH_LIBRARY_IMPL(aten, CPU, m)` 将 `add.Tensor` 注册到 `wrapper_CPU_add_Tensor`。运行时用上面的探针检查实际加载的构建 |
| 内层计算 | [`ufunc/add.h` 中的标量与向量实现](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/aten/src/ATen/native/ufunc/add.h#L12-L25) | 可以核对加法和 `alpha` 的数学语义，无法仅凭源码判断某个输入走了哪条向量化分支 |

`structured_delegate` 描述结构化算子的代码生成复用关系。不能因此推断一次普通 `torch.add` 在运行时又从 Python 调用了一次 `torch.add(..., out=...)`。[`_schema`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/_ops.py#L911-L942) 与 [`_dispatch_dump_table`](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/torch/csrc/utils/python_dispatch.cpp#L2439-L2446) 属于内部诊断接口。后者返回计算后的分派表，可能包含默认实现和后备项。生成文件名、分片和行号会随版本及构建选项变化。

**在 NPU 环境复查时**，先确认扩展已加载，记录实际输入的 `device`、`dtype`、布局和算子重载。若后端使用 `PrivateUse1`，检查该键和后备实现，再用目标设备的 profiler 验证实际执行、设备间拷贝或回退。CPU 表里有一行注册，不能证明另一个环境命中了相同实现。启用 `torch.compile` 后，分解和融合还会改变算子与设备内核的对应关系。参见 [[pytorch-internals-and-compiler]] 和 [[cpp-reading-for-pytorch-backends]]。

### 3. 扩展导入失败时，先查实际加载的库

在第七节的构建目录里，可以直接检查刚编译的文件。以下命令仅针对自己构建的 Linux 扩展。

```bash
so=$(python3 -c 'import example; print(example.__file__)')
printf '%s\n' "$so"
readelf -d "$so" | grep -E 'NEEDED|RPATH|RUNPATH' || true
nm -D -C "$so" | grep PyInit_example
```

若 `import` 已经失败，第一行也无法取得路径。可先用 `importlib.util.find_spec("example")` 看顶层模块的候选位置，找到对应文件后再查依赖和符号。`undefined symbol` 要结合实际载入的依赖版本、导出符号和 C++ ABI 判断。可信的本地构建还可以用 `ldd` 辅助检查依赖解析。重新编译后用新进程复验，避免沿用已经加载的旧扩展。

## 九、只记录第一次前向

目标是每次调用 `step`，只记录目标模块第一次成功前向的输出形状。目标模块在一个训练步中可能被重复使用。只在 `step` 结束时移除 hook，会把第二次调用也记录下来。

```python
from contextlib import contextmanager
from functools import wraps
import torch
from torch import nn

@contextmanager
def first_forward(module, record):
    def hook(mod, args, output):
        handle.remove()        # 先移除，避免后续调用和记录逻辑重入
        record(tuple(output.shape))

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()        # 没执行到模块，或首次 forward 失败时也清理

def capture_first_call(module, record):
    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            with first_forward(module, record):
                return fn(*args, **kwargs)
        return wrapper
    return decorate

layer = nn.ReLU()
seen = []

@capture_first_call(layer, seen.append)
def step(x, *, fail=False):
    if fail:
        raise RuntimeError("前向前中断")
    return layer(layer(x))

x = torch.tensor([-1.0, 2.0])
assert step(x).tolist() == [0.0, 2.0]
assert seen == [(2,)]          # 同一层调用两次，只记录一次

try:
    step(x, fail=True)
except RuntimeError:
    pass
layer(x)                       # 若异常路径没有清理，这次就会被误记
assert seen == [(2,)]

step(x)
assert seen == [(2,), (2,)]    # 新的 step 有自己的第一次
```

这个例子有两个清理时机。回调内移除决定**最多记几次**，`finally` 移除决定**最晚何时失效**。回调只保存形状，也没有把 `record` 的返回值传给框架，因此不会替换模块输出。

该写法假设模块输出为单个 Tensor，调用是同步且串行的。多个请求共享同一模块时，别的请求可能抢先触发这个 hook。协程和生成器还会把实际工作推迟到 `await` 或迭代阶段，注册范围要覆盖实际执行区间。

## 十、按现象选择下一步

| 现象 | 先做的检查 | 判断依据 |
|---|---|---|
| 每一层日志都显示最后一层的名字 | 查看 hook 的闭包和默认参数 | 循环变量可能共用了同一个绑定 |
| 给实例赋了 `__call__`，行为没变 | 比较 `obj()` 和 `obj.__call__()`，沿 MRO 查定义 | 隐式特殊方法查找与普通属性查找不同 |
| 模块挂了 hook 却没有日志 | 分别检查 `m(...)`、`m.forward(...)` 和函数式调用 | 观察点可能从未经过 |
| 每跑一步日志就多一份 | 记录注册与移除次数，再数一次前向里模块被复用了几次 | 重复注册与模块复用都能产生重复日志 |
| 退出推理后梯度仍不对 | 分别检查 `m.training`、`torch.is_grad_enabled()` 和输入、参数的 `requires_grad` | 各自控制的状态不同 |
| hook 看到 5，`p.grad` 却是 8 | 查看上次反向后是否清空了梯度 | 本次增量和累积结果不同 |
| 模型越跑越占显存 | 限制保存次数，检查闭包是否保留 Tensor 或计算图 | `detach` 去掉梯度关联，仍会保留存储 |
| 已看到 ATen 事件，设备时间却对不上 | 分开看主机下发和设备执行，固定流与测量区间 | Python 前后时间差可能主要是提交开销 |
| 一开日志性能或报错行就变了 | 先只记名字、形状、dtype 和设备，去掉完整 Tensor 打印、`.cpu()` 和 `.item()` | 读回数值可能引入同步，较早的异步错误可能在这里暴露 |

对于异步设备，优先用目标平台支持的事件或 profiler。若采用主机计时，明确同步边界及同步带来的扰动。比较时保持输入、预热、精度、流和编译状态一致。CUDA 的具体规则见 [异步执行说明](https://github.com/pytorch/pytorch/blob/1b239e6a4a8/docs/source/notes/cuda.md#L344-L423)。

## 十一、两周学习安排

| 时间 | 动手任务 | 验收标准 |
|---|---|---|
| 第 1–3 天 | 写一个带状态的回调，再故意让三个回调共用层号 | 不运行代码也能预测 `[2, 2, 2]` 和 `[0, 1, 2]` 的区别 |
| 第 4–5 天 | 对调两个装饰器，在函数体内主动抛错 | 说清定义、进入、异常退出的次序，用 `unwrap` 找回原函数 |
| 第 6–7 天 | 给上下文分别加入提前返回、进入失败和嵌套异常 | 指出谁负责回滚，验证最终模式没有泄漏 |
| 第 8–10 天 | 先移除开头的一个 hook，再用两层 mode 追踪加法 | 解释输出和梯度的变化，区分 API 名与 ATen 重载 |
| 第 11–12 天 | 编译 `example.c`，分别传正常值、错误类型和越界值 | 找到初始化符号，并指出每个异常在哪一步产生 |
| 第 13–14 天 | 固定一个模型输入，记录 `torch.add` 的环境、重载、注册和 profiler 事件 | 分清代码声明、运行时观察和仍需验证的后端推断 |

## 十二、自测题

> [!question]- 只保留开头的输入 hook，输出和梯度各是多少？
> 输入 2 被改为 3，模块返回 6。没有截断，$y=2(x+1)$，所以导数为 2。只保留输出 hook 时，原始输出为 4，未达到截断上限，导数仍为 2。

> [!question]- 为什么加了 wraps 之后，回溯仍可能显示 wrapper？
> `wraps` 提供元数据和可追踪的包装链，实际执行的仍有包装函数自身的代码帧。

> [!question]- 如果 with 内部直接 return，退出函数返回 True 会改变返回值吗？
> 不会。正常返回时退出函数接收三个 `None`，其返回值不会替换函数结果。若退出函数自己抛出异常，则原返回流程会被打断。

> [!question]- 为什么 mode 能调用原 func，而 Tensor 子类直接照抄可能递归？
> 当前 mode 在自己的回调里暂时停用。子类实例仍保留在原参数里，重新调用相同入口时可能再次被选中。

> [!question]- 已经看到了 aten.add.Tensor，就能断言启动了一次 NPU 加法内核吗？
> 只能确定在观察点看到了该重载。实际后端、回退、分解、融合和设备执行次数还需目标环境的运行证据。

> [!question]- 如何证明首次前向探针在异常后没有泄漏？
> 在目标模块被调用之前主动抛错。捕获异常后直接运行一次该模块，记录数应保持不变。随后再跑一次正常训练步，记录数应恰好加一。

## 相关

[[npu-training-adaptation-learning-path]] · [[cpp-reading-for-pytorch-backends]] · [[linux-debugging-for-npu-adaptation]] · [[deep-learning-training-numerics]] · [[pytorch-internals-and-compiler]] · [[torch-dispatcher]]
