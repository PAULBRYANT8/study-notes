# Linux 内核 MMU 机制

**CPU 用虚拟地址访问内存，设备用 DMA 地址访问缓冲区，驱动通过内存映射 I/O（MMIO）配置设备寄存器。** 同一块缓冲区可以有多个地址。看到日志里的地址时，先确认谁发起访问、经过哪张映射表、最终访问的是 RAM 还是设备寄存器。

> [!example] 从一次 DMA 故障入手
> 新增 DMA1 后，驱动能写入并读回源地址。搬运 4 KiB 正常，改成 8 KiB 却报错。若设备只映射了第一页，第二页的第一个字节就会越界。寄存器保存了正确的起始地址，仍然无法证明整个传输范围有效。
>
> 以下 DMA1 的地址、位域和故障日志均为教学示例。真实芯片要以地址表、寄存器手册和模型配置为准。OpenTitan、AMD UART 和本机 Linux 数据单独标注。

## 1. 跟踪同一个字节的三种地址

假设 CPU 正在准备一帧图像，DMA1 随后要从内存读取它。CPU 的内存管理单元（MMU）转换 CPU 的虚拟地址，I/O 内存管理单元（IOMMU）转换设备发出的 I/O 虚拟地址。这里假设两侧都启用了地址转换，页大小均为 4 KiB。先看缓冲区起始位置。

| 从哪里看 | 示例地址 | 如何解释 |
|---|---|---|
| CPU 虚拟地址 VA | `0x7F0010000000` | CPU 在当前进程的地址空间里访问缓冲区 |
| 系统物理地址 PA | `0x12345000` | 第一页在系统 RAM 中的位置 |
| I/O 虚拟地址 IOVA | `0x80000000` | DMA1 在所属 IOMMU 地址空间里访问同一页 |
| DMA1 的源地址寄存器 | `0x40010004` | CPU 侧的 MMIO 物理地址，寄存器保存上面的 DMA 地址 |

`0x40010004` 与 `0x80000000` 同时出现在一次写操作中。前者决定**写哪个寄存器**，后者是**写进去的值**，设备稍后用这个值发起另一笔读请求。

```mermaid
flowchart TD
    CPU["CPU"] --> VA["进程 VA · 0x7F0010000000"]
    VA --> MMU["CPU MMU · 当前进程页表"]
    MMU --> RAM["RAM · PA 0x12345000"]
    CPU --> IO["驱动通过 MMIO 映射写寄存器"]
    IO --> REG["DMA1.SRC_ADDR · MMIO PA 0x40010004"]
    REG --> DMA["DMA1 取出地址值 0x80000000"]
    DMA --> IOMMU["IOMMU · DMA1 所属地址域"]
    IOMMU --> RAM
```

### 1.1 CPU 的 MMU 如何查页表

Linux 建立并维护页表，MMU 按当前地址空间完成地址转换和权限检查。以 4 KiB 普通页为例，低 12 位是页内偏移。访问 `0x7F0010000120` 时，若虚拟页映射到 `0x12345000`，最终 PA 就是 `0x12345120`。

1. CPU 先查 TLB（地址转换缓存）。命中且权限满足时，可直接使用缓存的转换结果。
2. TLB 未命中时，需要查页表。以 x86-64 为例，硬件遍历页表。Linux 用 `PGD → P4D → PUD → PMD → PTE` 表示通用层次，架构未使用的层级可折叠，大页也可在较高层结束遍历。
3. 有效映射可以重新填充 TLB。缺少映射或权限不符时可能触发页故障，内核再判断能否按需分配、调页或执行写时复制。非法用户态访问可能收到 `SIGSEGV`。

**TLB 未命中不等于缺页。** 前者只说明没有可用的缓存转换，页表里可能已有完整映射。参见 [Linux 页表、MMU 与缺页处理](https://docs.kernel.org/mm/page_tables.html)。

### 1.2 VA、IOVA 都能连续，PA 可以不连续

假设第二页放在另一段 RAM，CPU 页表和 I/O 页表分别建立如下映射。

| 页号 | CPU VA 页首 | DMA1 IOVA 页首 | PA 页首 |
|---|---|---|---|
| 0 | `0x7F0010000000` | `0x80000000` | `0x12345000` |
| 1 | `0x7F0010001000` | `0x80001000` | `0x56789000` |

两边都能顺序访问 8 KiB，但物理页帧并不相邻。设备访问 `0x80001120` 会落到第二页的 `0x56789120`。连续 IOVA 取决于映射结果，驱动仍要遵守 DMA API 返回的段数、地址和长度。

- **CPU 侧**通过当前进程页表区分同值 VA。不同进程的同一个 VA 可以指向不同的物理页。
- **设备侧**通过发起设备及其转换上下文选择 I/O 页表。例如 Arm SMMU 使用 Stream ID，PCIe 系统常依据 Requester ID 区分请求源，支持时还可用 PASID 选择更细的上下文。IOTLB 缓存 I/O 地址转换。不同域中的同值 IOVA 可映射到不同 PA。
- **没有启用 IOMMU 转换时**，设备 DMA 地址可能和 PA 相等，主桥偏移或弹跳缓冲区也可能让两者不同。Linux 驱动应使用 DMA API 返回的 `dma_addr_t`。
- **共享虚拟地址 SVA** 允许具备相应硬件、内核和驱动支持的设备使用进程虚拟地址。普通 DMA 路径不能据此把用户指针强转后写给设备。

IOMMU 还能限制设备可访问的页和读写权限，并把可用物理页映射到设备寻址能力覆盖的范围。参见 [Linux DMA 地址映射指南](https://docs.kernel.org/core-api/dma-api-howto.html)和 [x86 共享虚拟地址 SVA](https://docs.kernel.org/arch/x86/sva.html)。

## 2. 物理地址空间为什么会出现空洞

物理地址由平台译码。某段地址可能指向 DRAM，也可能选中 PCIe 设备、片上外设、ROM，或没有任何目标。讨论普通 RAM 的空洞时，关心的是两段 RAM 之间有哪些地址没有普通 RAM 覆盖。

以安装 4 GiB DRAM 的简化系统为例，低地址中的 1 GiB 留给设备窗口，内存控制器把受影响的 DRAM 重映射到 4 GiB 以上。

```text
物理区间（左闭右开）    译码目标                RAM 容量
[0, 3 GiB)              低地址 DRAM             3 GiB
[3, 4 GiB)              PCIe / MMIO 窗口        0 GiB
[4, 5 GiB)              重映射的 DRAM           1 GiB
```

RAM 跨度是 5 GiB，实际仍有 4 GiB。若平台没有重映射，或系统无法寻址重映射后的高地址，对应容量就可能不可用。MMIO 窗口占用地址范围，窗口多大并不代表设备消耗了同样多的主存。硬件实例见 [Intel 地址译码与内存回收机制](https://edc.intel.com/content/www/us/en/design/publications/core-ultra-200h-and-200u-series-processors-cfg-and-mem-registers/001/Chapter-2/)。

还需区分几种容易混淆的情况。

| 现象 | 背后发生了什么 |
|---|---|
| 内存控制器的地址窗口相隔很远，或预留了热插拔窗口 | 中间可以没有 DRAM。NUMA 描述访问拓扑，节点也可以连续或交错分布 |
| 固件、内核保留了一部分 RAM | 可能有真实页帧和页描述符，只是普通分配器不能自由分配 |
| 进程虚拟地址中有一段空洞 | 该段没有虚拟内存区域（VMA）覆盖。已有 VMA 也可能因按需分配而暂缺有效 PTE，两种情况都不能说明机器缺少 RAM |
| 物理内存碎片 | 真实页帧存在，但空闲页不连续。规整可迁移部分页面，无法跨过没有 RAM 的区间拼出连续物理页 |

伙伴系统不能跨空洞合并页块。需要连续物理页的高阶分配、大页或某些 DMA 请求会受到限制。普通虚拟映射和支持离散页的设备映射仍能把两边的页面组织起来。

对一个普通内存 Zone，`spanned_pages` 统计起止 PFN 间的跨度，包含空洞。`present_pages` 扣除缺失页，`managed_pages` 再扣除未交给伙伴系统管理的保留页。已分配出去的受管页仍计入 `managed_pages`，空闲页数要另外看。详见 [Linux 进程地址空间](https://docs.kernel.org/mm/process_addrs.html)和 [Linux 的 Node 和 Zone](https://docs.kernel.org/mm/physical_memory.html)。

## 3. 4 KiB 的页为什么需要 64 B 的 struct page

### 3.1 页表项、页帧和页描述符分别解决什么问题

- **PTE** 是页表项。对一个有效的普通页映射，它给出目标页帧和访问属性。多个 PTE 可以指向同一物理页。
- **PFN** 是物理页帧号。4 KiB 页下，`0x12345120 >> 12` 得到 `0x12345`，页内偏移为 `0x120`。
- **`struct page`** 是内核管理页帧的元数据。内核对有有效描述符的 PFN 使用 `pfn_to_page()`，反向用 `page_to_pfn()`。MMU 做普通地址翻译时无须查这个结构。

MMIO 地址也能算出数值上的 PFN，但不能据此把它当成普通 RAM。即便 `pfn_valid()` 为真，也不足以证明该页在线、空闲或可分配。参见 [Linux 对 pfn_valid() 的说明](https://docs.kernel.org/6.8/core-api/mm-api.html#c.pfn_valid)。

### 3.2 本机实测布局

本机 `x86_64`、Linux `7.0.0-44-generic` 的 `getconf PAGE_SIZE` 返回 4096，运行中内核的 BTF 类型信息显示 `sizeof(struct page)` 为 64 B。本机使用 x86-64 内核 ABI，指针 `sizeof(struct page *)` 为 8 B。64 B 是此内核构建的结果，受体系结构、配置、字段和对齐约束影响。

| 字节范围 | 大小 | 典型用途 |
|---|---:|---|
| 0～7 | 8 B | `flags` 保存脏页、写回等标志及部分布局信息 |
| 8～23 | 16 B | `lru` 双向链表节点，也可复用为 `buddy_list` 等 |
| 24～31 | 8 B | `mapping` 关联文件映射或编码其他归属信息 |
| 32～39 | 8 B | `__folio_index` 等，记录在映射中的位置 |
| 40～47 | 8 B | `private` 保存用途相关的私有信息 |
| 48～51 | 4 B | `_mapcount` 或 `page_type`，按页用途解释 |
| 52～55 | 4 B | `_refcount` 跟踪引用，关系到何时可以释放 |
| 56～63 | 8 B | `memcg_data` 记录内存控制组相关信息 |

字节 8～47 是一个 40 B 的 `union`。表中展示一种常见视图，网络页池、复合页尾页等用途会复用这些字节。字段不能按所有用途重复相加。映射计数与引用计数也不等价，内核持有引用时可能没有用户页表映射，原始计数字段还可能使用内部编码。

内核为描述符单独安排存储。**一个普通 4 KiB 数据页仍有完整的 4096 B 容量。** 按每个基础页一个 64 B 描述符估算，管理开销占物理内存的比例和每 GiB 对应的开销如下。

$$
\frac{64}{4096} = \frac{1}{64} = 1.5625\%, \qquad
\frac{1\,\mathrm{GiB}}{4\,\mathrm{KiB}}\times 64\,\mathrm{B}=16\,\mathrm{MiB}.
$$

例如 16 GiB RAM 约需 256 MiB 页描述符。该估算忽略对齐、空洞处理、页表以及特殊大页优化。字段定义见 [Linux 7.0 的 mm_types.h](https://github.com/torvalds/linux/blob/v7.0/include/linux/mm_types.h)。

## 4. 三种物理内存模型如何组织页描述符

内存模型决定 **PFN 如何定位 `struct page`**。CPU 页表决定 VA 如何定位 PA。这两种映射都可能稀疏，管理的对象不同。

| 模型 | 定位描述符的方式 | 空洞成本 |
|---|---|---|
| FLATMEM | 全局 `mem_map`，下标为 `pfn - ARCH_PFN_OFFSET` | 典型实现为整个跨度留槽，部分架构可释放空洞对应的存储 |
| DISCONTIGMEM | 先找 Node，再以 `pfn - node_start_pfn` 索引 `node_mem_map` | 可跳过节点之间的空洞，节点内部仍是平坦数组 |
| SPARSEMEM | 固定大小的 Section 分别管理，经典实现先找段再定位段内页 | 整段缺失时可不分配整段页描述符，段内小洞仍可能有开销 |
| SPARSEMEM_VMEMMAP | SPARSEMEM 的一种实现。预留虚拟连续的 `vmemmap`，对有效页可用 `vmemmap + pfn` 定位 | 需要哪些描述符再为相应虚拟区间建立物理存储和页表映射 |

假设 Node 0 覆盖 `[0, 8 GiB)`，Node 1 覆盖 `[32, 40 GiB)`。按上节的布局，平坦数组若覆盖全部 40 GiB，需要 640 MiB。只为两段 RAM 分配则约需 256 MiB。**差额 384 MiB 是为 24 GiB 空洞保留描述符可能付出的代价。** 若这两段都属于同一个 Node，旧的分节点方案也可能承担这笔开销。

Linux 5.14 已[移除 DISCONTIGMEM](https://github.com/torvalds/linux/commit/bb1c50d3967f69f413b333713c2718d48d1ab7ea)。对照 [Linux 5.10 三种模型](https://docs.kernel.org/5.10/vm/memory-model.html)和[现行物理内存模型文档](https://docs.kernel.org/mm/memory-model.html)，可以看出 NUMA 与 SPARSEMEM 能同时使用。

### 4.1 为什么 Linux 热插拔依赖稀疏内存

内核运行时，页缓存、回收链表和驱动等可能长期持有 `struct page *`。若为新增的高地址 RAM 整体搬迁旧数组，原有指针会失效。若启动时按最大容量预分配全部描述符，仅 1 TiB 覆盖范围按上述比例就需 16 GiB。SPARSEMEM 可只增删目标区段的映射，其他区段的描述符地址保持稳定。

以 x86-64 常见的 128 MiB Section 为例，每段包含 32,768 个 4 KiB 页帧位置。普通系统 RAM 通过一个或多个 Section 组成的 Memory Block 上下线。实际粒度看 `block_size_bytes`，不要把 Section 大小直接当成所有系统的热插拔单位。

| 阶段 | 目标区间的页描述符 | 普通页分配器 |
|---|---|---|
| 添加 Add | 注册内存块，建立必要的映射和元数据 | 尚不分配 |
| 上线 Online | 初始化并关联 Node、Zone | 接收可用页面 |
| 下线 Offline | 仍保留。先隔离、迁移或回收页面，成功后停用 | 不再从该范围分配 |
| 移除 Remove | 注销内存块，撤销相应映射并释放可释放的元数据 | 该范围已移除 |

下线可能因页表、内核对象、长期固定的 DMA 页或迁移空间不足而失败。`ZONE_MOVABLE` 可提高成功率，不能保证热拔成功。配置限制也有版本差异，[Linux 7.0](https://github.com/torvalds/linux/blob/v7.0/mm/Kconfig#L433-L439) 要求 `SPARSEMEM`，[Linux 7.1](https://github.com/torvalds/linux/blob/v7.1/mm/Kconfig#L430-L436) 明确要求 `SPARSEMEM_VMEMMAP`，两者都还要求 64 位和架构支持。参见 [Linux 内存热插拔指南](https://docs.kernel.org/admin-guide/mm/memory-hotplug.html)。

## 5. 新增 Chip 模块时为什么先配寄存器地址

寄存器是电路保存或呈现控制、配置、数据和状态的接口。一个简单的 32 位配置寄存器可由 32 个触发器配合复位、写使能逻辑实现。软件可见的状态位也可能直接来自状态机，写数据端口可能触发 FIFO 入队。CPU 指令中的通用寄存器按寄存器编号选择，下面讨论的是通过 MMIO 访问的设备控制与状态寄存器（CSR）。

### 5.1 两级译码决定写到哪里

集成已有 IP 时，首先要让软件地址表、总线路由和 IP 内部寄存器表相互匹配。假设 DMA0、DMA1 各有一个 64 KiB 窗口，分别从 `0x40000000`、`0x40010000` 开始。这个示例只使用 32 位 DMA 地址寄存器，采用字节寻址和线性映射，寄存器完整地址等于实例基址加寄存器偏移。

| 寄存器 | 字节偏移 | DMA0 系统地址 | DMA1 系统地址 | 访问行为（示例） |
|---|---|---|---|---|
| CTRL | `0x00` | `0x40000000` | `0x40010000` | 写使能和启动位，启动位可自清 |
| SRC_ADDR | `0x04` | `0x40000004` | `0x40010004` | RW，保存源 DMA 地址 |
| DST_ADDR | `0x08` | `0x40000008` | `0x40010008` | RW，保存目的 DMA 地址 |
| LENGTH | `0x0C` | `0x4000000C` | `0x4001000C` | RW，传输字节数 |
| STATUS | `0x10` | `0x40000010` | `0x40010010` | RO，反映忙、完成或错误 |
| INT_ENABLE | `0x14` | `0x40000014` | `0x40010014` | RW，允许中断通知 |
| INT_STATUS | `0x18` | `0x40000018` | `0x40010018` | W1C，对应位写 1 清除 |

寄存器还可以划分位域。假设 CTRL 的 bit 0、1、2、3 分别代表 START、ENABLE、RESET、IRQ_EN，则写入 `0x0B`（低四位 `1011`）会置位启动、使能和中断允许，复位位保持为 0。实际项目必须核对复位值、保留位和触发条件。

下面跟踪一次向 DMA1 配置源地址的事务。互连先按窗口选择实例，再由模块按偏移选择寄存器。此例由互连减去基址。

```text
CPU     WRITE  addr=0x40010004  data=0x80000000  bytes=4
Router  target=DMA1  base=0x40010000  local=0x04
DMA1    SRC_ADDR <- 0x80000000
DMA1    收到启动命令后，作为发起者 READ  addr=0x80000000
```

Linux 驱动通常先从平台资源或 PCI BAR 建立 I/O 映射，用 `writel()`、`readl()` 等接口访问。驱动里的 `regs + 0x04` 是基于已映射 I/O 资源的访问位置，不能直接把裸 PA 当 C 指针解引用。PCIe 的写入还可能是 posted write，必要时按设备规范读同一设备的安全寄存器确认写入到达，任务完成则另查状态。参见 [Linux 设备 I/O 访问](https://docs.kernel.org/driver-api/device-io.html)。

### 5.2 同一个 Chip 上地址相同，如何判断是否冲突

| 看到的现象 | 判断依据 |
|---|---|
| 两个模块都打印 `offset=0x04` | 正常。不同实例可以共用一份寄存器定义，各自保存状态 |
| 两个独立模块在同一地址域、相同操作和路由条件下都命中同一完整地址 | 优先查基址、窗口长度和译码掩码。除非设计明确规定广播或优先级，否则单笔访问目标不明确 |
| 两个 Chip 或 Core 都打印相同地址 | 可能是不同局部地址空间，先看入口端口、发起者、Chip ID 和重映射配置 |
| 同一地址读写不同功能 | 可能按读写方向或 Bank 选择位复用，查寄存器手册 |
| 写 DMA1 的配置，DMA0 跟着改变 | 排查错误路由、两个端口绑定了同一对象、C++ `static` 成员或共享寄存器存储 |

两个实际设计可以交叉验证这些判断。

- [OpenTitan Earl Grey 地址表](https://opentitan.org/book/hw/top_earlgrey/doc/memory_map.html)中 UART0、UART1 基址相差 `0x10000`，但各自的窗口只有 `0x40` 字节。两者的 [WDATA](https://opentitan.org/book/hw/ip/uart/doc/registers.html#wdata) 偏移均为 `0x1C`，完整地址分别是 `0x4000001C`、`0x4001001C`。写入会让对应实例的[发送 FIFO 入队](https://opentitan.org/book/hw/ip/uart/doc/theory_of_operation.html#transmission)。基址间距不能直接当作窗口大小。
- [AMD AXI UART 16550 地址表](https://docs.amd.com/r/en-US/pg143-axi-uart16550/Register-Space?section=can1754464375164__table_o5s_sgm_fgc)中，`DLAB=0` 时，偏移 `0x1000` 的读访问选接收寄存器 RBR，写访问选发送寄存器 THR。`DLAB=1` 时同一偏移选分频寄存器 DLL。

回读测试要选手册允许的普通 RW 位。RO 只读、WO 只写、RC 读后清除、W1S 写 1 置位、W1C 写 1 清除。以 W1C 为例，旧值 `0b1111` 写入 `0b0101` 后变为 `0b1010`（假设期间没有新事件）。普通的读改写可能误清其他中断位。启动位自清、读 FIFO 出队也会使“写什么就应读回什么”的测试失效。

## 6. ESL 和 RTL 分别能验证什么

RTL（Register Transfer Level，寄存器传输级）描述寄存器之间的数据传递、组合逻辑和时钟沿发生的状态更新。ESL（Electronic System Level，电子系统级）从系统行为出发，可以把多个信号交互合并为一次事务。**建模层次与时序精度是两个维度**，不能只看代码用 C++ 还是 SystemVerilog。

| 看同一笔 DMA 访问 | ESL / SystemC TLM | RTL |
|---|---|---|
| 写配置寄存器 | 事务带命令、地址、长度、数据、字节使能和返回状态，经路由触发写回调 | 检查译码、写使能、复位、位域以及时钟沿更新 |
| 发起数据搬运 | 功能模型可复制数据，性能模型可进一步模拟排队、带宽和仲裁 | 地址生成器、FIFO、状态机和总线通道实际握手 |
| 等待响应 | 看事件、延迟、回调和事务响应 | 看 AXI 独立的 AW、W、B、AR、R 通道，逐通道在时钟上升沿检查 VALID 与 READY |
| 确认结论 | 只能覆盖模型确实实现的行为，例如模型是否经过 IOMMU | 可分析逐拍协议和背压，仍需另做物理时序等验证 |

SystemC TLM 常见的松散时序（LT）与近似时序（AT）保留的协议阶段和时延细节不同。无时序功能模型适合验证结果，周期精确模型可以对齐关键接口的逐周期行为。指令集模拟器（ISS）关注指令的架构可见效果，常用来在系统模型中运行固件。ESL 少模拟内部信号变化，通常更快，但不能由功能仿真耗时推断芯片周期数。

**为什么两层日志地址不同？** TLM 互连允许通过 `trans.set_address()` 改写事务地址，向目标传全局地址或相对偏移都能实现。先约定哪一层减基址，再在转换前后分别记日志。漏减、重复减、把字序号当字节偏移都会导致译码错误。`transport_dbg()` 采用非侵入式调试语义，不能用其结果代替正常事务触发的启动或 FIFO 副作用验证。

参见 [Accellera TLM-2.0 规范第 7.9 节](https://www.accellera.org/images/downloads/standards/systemc/TLM_2_0_LRM.pdf#page=85)、[调试传输接口](https://www.accellera.org/images/downloads/standards/systemc/TLM_2_0_LRM.pdf#page=55)和 [Arm AMBA AXI4 握手介绍](https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/Learn%20the%20Architecture/102202_0100_01_Introduction_to_AMBA_AXI.pdf#page=17)。

## 7. DMA 如何搬运数据，驱动要保证什么

DMA（Direct Memory Access，直接内存访问）由控制器或设备内置的搬运引擎发起数据读写，CPU 负责准备任务、同步和处理完成事件，无须逐字节执行读写循环。同一个 DMA 模块在控制通路上是被访问的目标，在数据通路上是发起请求的主设备。

### 7.1 一次传输的生命周期

1. **准备缓冲区。** 确认设备地址位宽和 DMA mask，确定源、目的、长度、步长、对齐及所有权。源由设备读取，方向为 `DMA_TO_DEVICE`。目的由设备写入，方向为 `DMA_FROM_DEVICE`。
2. **取得设备可访问的地址。** 对满足 DMA 约束且物理连续的内核缓冲区调用 `dma_map_single()`，用 `dma_mapping_error()` 检查是否失败。离散物理页可走 `dma_map_sg()`，返回 0 表示失败。成功时按返回的 DMA 段数及每段地址、长度编程，解除映射时传原始条目数。不要直接用任意用户指针、`vmalloc` 指针或 `virt_to_phys()` 的结果替代 DMA 映射。
3. **提交和启动。** 按硬件约定写源、目的、长度或描述符队列，保证描述符内容先于所有权位或 doorbell 对设备可见。地址拆成高低寄存器时按手册规定的顺序和锁存时机写入。使用 Linux DMAengine 时，`dmaengine_submit()` 提交描述符，`dma_async_issue_pending()` 让待处理事务开始执行。
4. **设备执行。** 地址生成器按长度和步长发请求，FIFO 缓冲读写速率差，状态机追踪响应与错误。完成后由状态位、中断或完成队列通知软件。
5. **交回缓冲区。** 收到可靠的完成信号后再同步、读结果或解除映射。超时本身不能证明设备已停，错误路径也要确认访问已停止，才能解除映射并释放内存。

**缓存一致性和执行完成是两件事。** 非一致性平台上，CPU 更新可能还在缓存里，设备写入后 CPU 也可能读到旧副本。对反复使用的 streaming 映射，以单段映射为例，按 DMA API 在 CPU 访问前用 `dma_sync_single_for_cpu()`，交回设备前用 `dma_sync_single_for_device()`，保持设备、长度和方向一致。使用一致性分配也要遵守内存顺序和完成同步，不能让设备读到只写了一半的描述符。

参考 [DMA API 的约束与散列表](https://docs.kernel.org/core-api/dma-api.html)、[DMA 映射与同步示例](https://docs.kernel.org/core-api/dma-api-howto.html)及 [DMAengine 客户端流程](https://docs.kernel.org/driver-api/dmaengine/client.html)。

### 7.2 ISP 与 NPU 中的搬运

- **ISP** 离线路径中，VICAP 把一帧写入 DDR，VIPROC 再读取。检查地址时要把平面起点、每行有效字节、stride、行数和格式一起看。在线直连可能不经过这块帧缓冲区。相关算例见 [[ISP数据通路与格式转换-Sensor到VICAP再到VIPROC]]。
- **NPU** 常用专用搬运引擎在外部存储与片上缓冲区之间移动数据。例如昇腾的向量算例中，MTE2 搬入、Vector 计算、MTE3 搬出。双缓冲让计算单元处理第 $n$ 块时，另一个缓冲区准备第 $n+1$ 块。只有队列可并行、缓冲区足够且依赖同步正确时，才有机会隐藏搬运延迟。不同型号的数据通路应查对应手册。见 [Ascend C 最佳实践，5.4.1](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha001/opdevg/ascendcbestP/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%208.2.RC1.alpha001%20Ascend%20C%E6%9C%80%E4%BD%B3%E5%AE%9E%E8%B7%B5%2001.pdf#page=64)。

## 8. 实战排查：寄存器回读正确，为什么任务仍会失败

### 8.1 从首次失败的字节反推原因

回到第 1 节。现在故意撤掉 DMA1 的第二页 IOVA 映射，保留两页 CPU 映射，假设目的缓冲区和其他条件均正确。源地址寄存器一直读回 `0x80000000`。

```text
映射范围    [0x80000000, 0x80001000)    只覆盖 4096 B
请求范围    [0x80000000, 0x80002000)    共请求 8192 B
首次越界     0x80001000                 距起点 4096 B
```

这解释了小任务成功、大任务失败。具体设备可能提前检查整笔请求，也可能在访问第二页时才返回错误，不能据此断言第一页一定已经写完。修复时核对实际映射长度及设备返回的 DMA 段，不能只改寄存器回读测试。

对逐行读取的图像，假设步长为正、每行读相同数量的有效字节、硬件无额外对齐读取。单平面从起始地址到最后一个有效字节所需的最小跨度为

$$
L_{\mathrm{span}}=(H-1)\times \mathrm{stride}+\mathrm{rowBytes}.
$$

例如 4 行、每行有效 1000 B、步长 1024 B，最小跨度是 4072 B。若起点在页内偏移 64 B，则本页只剩 4032 B，最后 40 B 落到下一页。即使像素数据总计只有 4000 B，也要覆盖第二页。若设备按整突发读取行尾填充，还要按手册扩大检查范围。

### 8.2 按故障出现的位置排查

| 现象 | 优先验证 | 能区分的问题 |
|---|---|---|
| 新增实例收不到访问 | 同时打印发起者、Chip ID、全局地址、路由目标、局部偏移、访问宽度和返回值 | 窗口重叠、掩码错误、重复减基址、权限拒绝 |
| 单 Chip 正常，多 Chip 串写 | 比较 `0x0000000040000004` 与 `0x0000000140000004` 的高位经过每一级后是否还在 | 二者截成 32 位后都变成 `0x40000004`，还要排查共享对象 |
| 配置能回读，没有 DMA 请求 | 看 START 写回调、时钟、复位、队列、使能、门铃和发起端口 | ESL 只保存寄存器值，业务线程未运行，或 PCIe Bus Master 未使能 |
| 出现 IOMMU fault | 看发起设备、域、读写权限、首个故障 IOVA、长度、地址高位、映射生命周期 | 错把 VA 或 PA 写给设备、漏映射、越界、提前解除映射 |
| 没报错但数据错误 | 对照实际目标页，使用已知输入并检查目的数据、边界哨兵、字节序、stride 和缓存同步 | 错误 IOVA 恰好命中其他有效页、格式错、CPU 读到旧副本 |
| 数据正确但软件超时 | 比较状态轮询、设备中断使能、屏蔽位、中断路由、处理函数和完成回调 | 任务已完成，通知链路丢失 |
| DMA 自检通过，业务结果仍错 | 分段检查输入、计算单元参数、中间结果、写回和输出校验 | 搬运正确，计算配置或后处理仍可能错误 |

PCIe 设备能响应 CPU 的 BAR 访问，也可能尚未被允许主动发起 DMA。Linux 的 `pci_set_master()` 用于启用 Bus Master，见 [Linux PCI 驱动文档](https://docs.kernel.org/PCI/pci.html)。

**验证顺序**　先在两个实例中选择手册允许测试的普通 RW 字段，分别写入合法且不同的值，确认互不影响，再搬运一段已知数据并逐字节比较，随后测试跨页、非零起始偏移和多实例并发，最后核对业务输出与完成通知。每一步只能证明当次覆盖的路径。

## 9. Linux 上如何复查

以下命令只读取信息。系统配置、权限和工具安装情况会影响输出。

```bash
# 内核、页大小、内存模型和热插拔配置
uname -rm
getconf PAGE_SIZE
grep -E '^CONFIG_(SPARSEMEM|SPARSEMEM_VMEMMAP|FLATMEM|MEMORY_HOTPLUG|MEMORY_HOTREMOVE|DEBUG_INFO_BTF)=' "/boot/config-$(uname -r)"

# 查看运行内核的 struct page 大小及字段。BTF 的 bits_offset 以位计
bpftool btf dump file /sys/kernel/btf/vmlinux format raw | grep -m1 -A5 "STRUCT 'page' "
bpftool btf dump file /sys/kernel/btf/vmlinux format c | sed -n '/^struct page {$/,/^};$/p'

# RAM、设备窗口、内存块、Zone 统计。block_size_bytes 返回十六进制
sudo cat /proc/iomem
lsmem
cat /sys/devices/system/memory/block_size_bytes
grep -E 'Node [0-9]+, zone|spanned|present |managed ' /proc/zoneinfo

# PCIe 与 IOMMU。将示例设备号换成目标设备的 BDF
lspci -nn
lspci -s 81:00.0 -vv
readlink /sys/bus/pci/devices/0000:81:00.0/iommu_group
sudo dmesg | grep -Ei 'iommu|dmar|smmu|fault'
```

`/proc/iomem` 展示 CPU 侧的资源布局，不能用它直接验证某个 IOVA。IOMMU Group 能说明隔离关系，具体映射要结合驱动的映射记录、请求上下文和故障日志复查。

关于 CPU 寄存器堆和时序逻辑，另见 [[HIRISCV-WFI异常处理旁路与寄存器堆]] 和 [[Verilog零基础入门与菜鸟教程知识梳理]]。
