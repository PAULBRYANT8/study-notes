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

以 Arm 为例，[[#11. Arm SMMU 如何翻译和保护设备的 DMA 访问|第 11 节]]沿用这两页，跟踪 DMA1 如何选择页表、跨页访问，以及第二页失效时如何定位故障。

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

1. **准备缓冲区。** 确认设备地址位宽和 DMA mask，确定源、目的、长度、步长、对齐及所有权。按设备对内存的访问方向选择映射。设备只读源缓冲区时用 `DMA_TO_DEVICE`，设备只写目的缓冲区且 CPU 仅读取结果时用 `DMA_FROM_DEVICE`。同一映射需要双向传输时用 `DMA_BIDIRECTIONAL`。
2. **取得设备可访问的地址。** 对满足 DMA 约束且物理连续的内核缓冲区调用 `dma_map_single()`，用 `dma_mapping_error()` 检查是否失败。离散物理页可走 `dma_map_sg()`，返回 0 表示失败。映射可能合并相邻条目。假设传入 4 项、返回 2 段，就用 `sg_dma_address()` 和 `sg_dma_len()` 取这 2 段来配置设备，调用 `dma_sync_sg_for_cpu()`、`dma_sync_sg_for_device()` 或 `dma_unmap_sg()` 时仍传原始条目数 4。不要直接用任意用户指针、`vmalloc` 指针或 `virt_to_phys()` 的结果替代 DMA 映射。
3. **提交和启动。** 按硬件约定写源、目的、长度或描述符队列，保证描述符内容先于所有权位或 doorbell 对设备可见。地址拆成高低寄存器时按手册规定的顺序和锁存时机写入。使用 Linux DMAengine 时，`dmaengine_submit()` 提交描述符，`dma_async_issue_pending()` 让待处理事务开始执行。
4. **设备执行。** 地址生成器按长度和步长发请求，FIFO 缓冲读写速率差，状态机追踪响应与错误。完成后由状态位、中断或完成队列通知软件。
5. **交回缓冲区。** 收到可靠的完成信号后，对一次性 streaming 映射先调用对应的 `dma_unmap_*()`，再由 CPU 读取结果。若保留映射供下一次传输复用，CPU 访问前先按下文同步。超时本身不能证明设备已停，错误路径也要确认访问已停止，才能解除映射并释放内存。

**缓存一致性和执行完成是两件事。** 非一致性平台上，CPU 更新可能还在缓存里，设备写入后 CPU 也可能读到旧副本。复用单段 streaming 映射时，CPU 访问前用 `dma_sync_single_for_cpu()`，交回设备前用 `dma_sync_single_for_device()`。保持映射设备和方向一致。整段同步用原地址和长度，局部同步可在原映射内指定子区间，需遵守平台的[缓存行对齐要求](https://docs.kernel.org/core-api/dma-api.html#part-ii-non-coherent-dma-allocations)，避免与仍由设备访问的数据共享缓存行。使用一致性分配也要遵守内存顺序和完成同步，不能让设备读到只写了一半的描述符。

参考 [DMA API 的约束与散列表](https://docs.kernel.org/core-api/dma-api.html)、[DMA 映射与同步示例](https://docs.kernel.org/core-api/dma-api-howto.html)及 [DMAengine 客户端流程](https://docs.kernel.org/driver-api/dmaengine/client.html)。

### 7.2 ISP 与 NPU 中的搬运

- **ISP** 离线路径中，VICAP 把一帧写入 DDR，VIPROC 再读取。若两端是独立的 DMA 设备，即使共享同一帧缓冲区，两端的 DMA 地址也可能不同。以 [Linux DMA-BUF](https://docs.kernel.org/driver-api/dma-buf.html#c.dma_buf_map_attachment) 为例，应分别核对各设备的映射段及访问方向，确认写入完成后再让下游读取。对齐帧号后，逐平面核对起点、每行有效字节、stride、行数和格式。在线直连可能不经过这块帧缓冲区。相关算例见 [[ISP数据通路与格式转换-Sensor到VICAP再到VIPROC]]。
- **NPU** 常用专用搬运引擎在外部存储与片上缓冲区之间移动数据。例如昇腾的向量算例中，MTE2 搬入、Vector 计算、MTE3 搬出。双缓冲让计算单元处理第 $n$ 块时，另一个缓冲区准备第 $n+1$ 块。只有队列可并行、缓冲区足够且依赖同步正确时，才有机会隐藏搬运延迟。不同型号的数据通路应查对应手册。见 [Ascend C 最佳实践，5.4.1](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1alpha001/opdevg/ascendcbestP/CANN%E7%A4%BE%E5%8C%BA%E7%89%88%208.2.RC1.alpha001%20Ascend%20C%E6%9C%80%E4%BD%B3%E5%AE%9E%E8%B7%B5%2001.pdf#page=64)。

## 8. 实战排查：寄存器回读正确，为什么任务仍会失败

### 8.1 从首次失败的字节反推原因

回到第 1 节。现在故意撤掉 DMA1 的第二页 IOVA 映射，保留两页 CPU 映射，假设目的缓冲区和其他条件均正确。源地址寄存器一直读回 `0x80000000`。

```text
映射范围    [0x80000000, 0x80001000)    只覆盖 4096 B
请求范围    [0x80000000, 0x80002000)    共请求 8192 B
首次越界     0x80001000                 距起点 4096 B
```

这解释了小任务成功、大任务失败。具体设备可能提前检查整笔请求，也可能在访问第二页时才返回错误。仅凭这个源地址故障，无法断言第一页已读完或对应的数据已全部写入目的缓冲区。修复时要核对实际映射长度和 DMA API 返回的段，不能只改寄存器回读测试。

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

PCIe 设备能响应 CPU 的 BAR 访问，也可能尚未被允许主动发起 DMA。Linux 的 `pci_set_master()` 用于启用 Bus Master，见 [Linux PCI 驱动文档](https://docs.kernel.org/PCI/pci.html)。第 10 节用本机 NVMe SSD 说明如何分别验证寄存器访问、DMA 和完成通知。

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
lspci -s 55:00.0 -vv
readlink /sys/bus/pci/devices/0000:55:00.0/iommu_group
sudo dmesg | grep -Ei 'iommu|dmar|smmu|fault'
```

`/proc/iomem` 展示 CPU 侧的资源布局，不能用它直接验证某个 IOVA。IOMMU Group 能说明隔离关系，具体映射要结合驱动的映射记录、请求上下文和故障日志复查。

关于 CPU 寄存器堆和时序逻辑，另见 [[HIRISCV-WFI异常处理旁路与寄存器堆]] 和 [[Verilog零基础入门与菜鸟教程知识梳理]]。

## 10. PCIe 如何把主机、寄存器和 DMA 连起来

**PCIe（Peripheral Component Interconnect Express，高速外围组件互连）是主机与外设之间的高速串行互连标准。** NVMe SSD、网卡、GPU 或 NPU 加速卡是使用这套标准的设备。芯片框图中的 PCIe 模块通常是控制器，负责在片内互连与 PCIe 链路之间收发事务。

> [!question] 为什么本机 SSD 的寄存器窗口只有 16 KiB？
> 本机 NVMe SSD 的 BAR0 窗口只有 16 KiB。驱动通过这个窗口配置控制器、更新队列指针。读盘时，控制器通过 DMA 把数据写到主机缓冲区。**寄存器窗口大小、单次 I/O 长度和 SSD 容量各有不同的含义。**

### 10.1 谁连接谁

```text
主机 CPU ── 主机互连 ── 内存控制器 ── DDR
                │
          Root Complex
           ├── Root Port ── PCIe 链路 ── NVMe SSD（端点）
           └── Root Port ── PCIe 链路 ── Switch
                                           ├── NPU 0（端点）
                                           └── NPU 1（端点）
```

- **Root Complex（RC，根复合体）** 连接主机的处理器、内存子系统与 PCIe 层次结构。Root Port 是面向下游的根端口。
- **Endpoint（EP，端点）** 提供存储、计算或网络等功能。主机访问设备寄存器时，端点响应请求。设备执行 DMA 时，端点又可以主动发出请求。
- **Switch（交换机）** 扩展下游端口并转发数据包。多个端点访问主机时可能争用同一条上行链路。设备间 P2P 直传还要看拓扑、访问控制、设备和驱动是否支持。
- **AXI 与 NoC** 常用于片内。以独立加速卡为例，主机请求经 PCIe 到达卡上的控制器，再经桥和片内互连到达 DMA 或计算模块。若 CPU 和 ISP 集成在同一 SoC，访问 ISP 寄存器可以直接走片内互连。

上图是示意拓扑。本机实测的 SSD 路径只有一个 Root Port 和一个端点，详见第 10.4 节。参考 [TI PCIe 架构与拓扑](https://www.ti.com/lit/ug/sprugs6d/sprugs6d.pdf#page=28)。

### 10.2 一条链路有多快

一个 Lane 含一对发送差分线和一对接收差分线，可全双工工作。多条 Lane 组成一条 Link。`×4` 表示同时使用四条 Lane。两端在链路训练中协商速率与宽度，排查性能时应同时看最大能力 `LnkCap` 和实际状态 `LnkSta`。

下表为扣除线路编码开销后的**单向理论带宽**，按十进制 GB/s 计。GT/s 表示每秒十亿次传输。数据包头、流控、读响应延迟、设备和软件开销还会降低业务吞吐。

| 代际 | 每 Lane 速率 | 编码 | ×1 | ×4 | ×8 | ×16 |
|---|---:|---|---:|---:|---:|---:|
| PCIe 1.0 | 2.5 GT/s | 8b/10b | 0.25 | 1.00 | 2.00 | 4.00 |
| PCIe 2.0 | 5 GT/s | 8b/10b | 0.50 | 2.00 | 4.00 | 8.00 |
| PCIe 3.0 | 8 GT/s | 128b/130b | 0.985 | 3.94 | 7.88 | 15.75 |
| PCIe 4.0 | 16 GT/s | 128b/130b | 1.97 | 7.88 | 15.75 | 31.51 |
| PCIe 5.0 | 32 GT/s | 128b/130b | 3.94 | 15.75 | 31.51 | 63.02 |

以本机 SSD 的 PCIe 3.0 ×4 为例，先乘 Lane 数和编码效率，再将 bit 换算成 Byte。

$$
B_{\text{单向}}=8\times 10^9\times 4\times\frac{128}{130}\div 8
\approx 3.94\times10^9\ \mathrm{B/s}.
$$

同理，PCIe 4.0 ×16 单向约 31.51 GB/s。两个方向的带宽可以同时使用，但不能相加来估算一次单向拷贝的速度。参考 [PCI-SIG 各代链路带宽表](https://pcisig.com/sites/default/files/files/PCI-SIG-Seamless_Transition_to_PCIe_5.0_in_System_Implementations_FINAL.pdf#page=6)。

### 10.3 主机如何发现设备，再找到业务寄存器

链路建立后，固件与操作系统通过**配置空间**枚举设备。系统读取厂商 ID、设备 ID、类别和能力，分配或确认地址窗口，Linux 再按设备信息匹配驱动。PCIe 还提供链路错误报告、电源管理等能力。热插拔要有平台、端口及软件配合，设备热插拔与第 4 节系统 RAM 的上下线是两套流程。

先区分两种访问。两处都出现 `0x10` 时，仅看这个数值无法确定访问目标。

| 访问对象 | 如何定位 | 偏移 `0x10` 的含义 |
|---|---|---|
| 普通端点的 Type 0 配置空间 | PCI 域、总线号、设备号、功能号和配置偏移 | BAR0 寄存器本身 |
| NVMe 控制器的 MMIO 窗口 | 已分配的 Memory BAR 基址加设备内偏移 | NVMe 的 INTMC（中断屏蔽清除）寄存器 |

PCIe 每个 Function 最多有 4 KiB 配置空间。不同 Function 可以复用同一配置偏移。普通 Type 0 配置头的 `0x00` 为厂商 ID 和设备 ID，`0x04` 起为 Command 和 Status，`0x10` 到 `0x24` 有六个 32 位 BAR 槽。**BAR（Base Address Register）描述设备对外暴露的资源窗口。** 一个 64 位 Memory BAR 连用两个槽，所以下一个独立窗口可能从 BAR2 开始。

以独立 NPU 卡为例，硬件可以用 BAR0 暴露控制寄存器、BAR2 暴露 DMA 寄存器、BAR4 暴露部分 HBM。具体分配由设备设计决定。主桥可能转换 CPU 物理地址和 PCIe 总线地址，不能假定两个地址总相等。驱动应使用 Linux 提供的资源和 `pci_iomap()` 等接口，再按设备手册用 `readl()`、`writel()` 访问。参见 [Linux PCI 配置寄存器定义](https://github.com/torvalds/linux/blob/master/include/uapi/linux/pci_regs.h#L37-L103)和 [Linux DMA 指南中的主桥地址示例](https://docs.kernel.org/core-api/dma-api-howto.html)。

### 10.4 本机实测：按 BDF 找到 BAR，再计算 NVMe 寄存器地址

以下为 2026-12-19 在本机用 `lspci` 和 Linux sysfs 只读核对的结果。BDF 和资源地址是本次枚举结果，换机器或调整拓扑后应重新读取。

| 项目 | 实测结果 |
|---|---|
| 上游根端口 | Intel Tiger Lake-LP Root Port #9，`0000:00:1d.0`，驱动 `pcieport` |
| 端点 | 长江存储 PC005 NVMe SSD，`0000:55:00.0`，厂商及设备 ID 为 `1e49:1001`，驱动 `nvme` |
| 链路 | 两端当前与最大能力均为 8.0 GT/s ×4 |
| BAR0 原始值 | 配置偏移 `0x10` 低 32 位为 `0x5C200004`，`0x14` 高 32 位为 `0x00000000` |
| Linux 资源范围 | `0x5C200000` 到 `0x5C203FFF`，含两端，共 16 KiB |
| Command 与中断 | `0x0406`，Memory Space 和 Bus Master 均启用，传统 INTx 禁用。`msi_irqs` 中另查到 9 个已分配的 MSI-X 向量 |

`0000:55:00.0` 中，`0000` 是 PCI 域，`55`、`00`、`0` 依次是 Bus、Device、Function（BDF），均为十六进制。两个设备都能有配置偏移 `0x10`，因为配置访问还指定了目标 Function。

**为什么原始值比基地址大 4？** Memory BAR 低四位记录属性。低位 `0x4` 表示这是一个 64 位、不可预取的内存窗口。屏蔽属性位后和高 32 位拼接，得到 PCIe 侧基址。本机对应的 CPU 物理资源起点与该值恰好相同。

```text
低位地址部分    0x5C200004 & 0xFFFFFFF0 = 0x5C200000
合并高位        (0x00000000 << 32) | 0x5C200000 = 0x5C200000
窗口大小        0x5C203FFF - 0x5C200000 + 1 = 0x4000 = 16 KiB
```

窗口大小依据 Linux `resource` 中的起止值计算。下面的地址由本机资源基址和 [Linux NVMe 寄存器定义](https://github.com/torvalds/linux/blob/master/include/linux/nvme.h#L120-L150)推算，未直接读写 SSD 业务寄存器。

| 寄存器 | 窗口内偏移 | 本机 CPU 物理地址 | 用途 |
|---|---|---|---|
| CAP | `0x0000` | `0x5C200000` | 控制器能力，包括门铃间距 |
| VS | `0x0008` | `0x5C200008` | NVMe 版本 |
| CC | `0x0014` | `0x5C200014` | 控制器配置 |
| CSTS | `0x001C` | `0x5C20001C` | 控制器状态 |
| AQA | `0x0024` | `0x5C200024` | 管理队列属性 |
| ASQ | `0x0028` | `0x5C200028` | 保存管理提交队列的 DMA 基址 |
| ACQ | `0x0030` | `0x5C200030` | 保存管理完成队列的 DMA 基址 |
| SQ0 Tail Doorbell | `0x1000` | `0x5C201000` | 通知控制器管理提交队列的新尾索引 |

这里再次出现第 1 节的区别。`0x5C200028` 是 ASQ 寄存器所在位置。ASQ 中保存的值才是控制器取管理命令时使用的队列地址。

### 10.5 从一次读盘看清 PCIe 请求的方向

PCIe 的物理层负责链路训练、编码和串行收发，数据链路层负责逐跳可靠传输，事务层用 TLP（Transaction Layer Packet）表达请求和响应。看 ESL 日志时，先找出**谁发起请求、谁的地址被访问**。

| 动作 | 请求经过链路的方向 | 主要事务 |
|---|---|---|
| 主机访问设备配置空间 | 主机 → 端点 | CfgRd / CfgWr，返回带数据或不带数据的完成响应 |
| CPU 读取设备状态 | 主机 → 端点 | Memory Read（MRd），端点返回带数据的 Completion（CplD） |
| CPU 写入门铃 | 主机 → 端点 | Memory Write（MWr），普通投递式写不返回事务层 Completion |
| SSD 取主机内存中的命令或读取待写盘数据 | 端点 → 主机 | SSD 发 MRd，主机用一个或多个 CplD 下传数据 |
| SSD 把读盘数据写回主机缓冲区 | 端点 → 主机 | SSD 发携带数据的 MWr |

**应用程序读盘，对应 SSD 向主机内存写数据。** 应用程序关心从哪个存储设备取数据，PCIe 事务描述的是谁在访问哪段内存。反过来，写盘时 SSD 通常主动读取主机缓冲区。

CPU 直接通过映射窗口搬运数据时，处理器执行具体的读写操作，这类方式常称为 PIO。使用 DMA 时，CPU 准备缓冲区、提交命令，后续数据请求由设备发起。PCIe 链路可以承载这两类访问。

假设一次 4 KiB 读取未命中页缓存，实际到达 NVMe 设备，提交队列（SQ）、完成队列（CQ）和数据缓冲区都位于主机 RAM。以下展示常见的门铃加中断流程。

```mermaid
sequenceDiagram
    participant D as Linux NVMe 驱动
    participant M as 主机内存
    participant E as SSD 控制器
    D->>M: 写入 I/O SQ 命令及数据缓冲区地址
    D->>E: MMIO 写 SQ 尾门铃，提交新尾索引
    E->>M: MRd 读取命令
    M-->>E: CplD 返回命令内容
    E->>E: 取得所请求的存储数据
    E->>M: MWr 把数据写入主机缓冲区
    E->>M: MWr 写入 CQ 完成项
    E-->>D: MSI-X 通知主机处理完成队列
    D->>M: 检查命令标识和完成状态
    D->>E: MMIO 写 CQ 头门铃，归还队列槽位
```

- **队列与门铃**　提交队列存命令，完成队列存完成状态，读出的业务数据写到单独的缓冲区。门铃传递更新后的索引。SQ0/CQ0 专用于管理命令，普通读写使用非零编号的 I/O 队列。相邻门铃间距由 `CAP.DSTRD` 决定。仅当 `DSTRD=0` 时，SQ1 尾门铃和 CQ1 头门铃的偏移才分别为 `0x1008` 和 `0x100C`。本机未实测该字段。
- **完成响应与业务完成**　PCIe CplD 表示某个读请求返回了数据。控制器取到 SQ 命令时，业务可能刚开始。NVMe 的 CQ 条目才记录对应命令的执行状态，完成也可能带错误码。
- **中断与轮询**　MSI/MSI-X 由设备向系统配置的消息地址发起特殊写入来触发中断。MSI-X 可独立配置多个向量，控制器也可能合并通知。驱动可以轮询 CQ，因此中断次数与完成命令数不必一一相等。

参见 [NVMe PCIe 传输规范的门铃布局](https://nvmexpress.org/wp-content/uploads/NVM-Express-PCIe-Transport-Specification-1.0c-2022.10.03-Ratified.pdf#page=10)、[同一规范附录 A 的命令提交流程](https://nvmexpress.org/wp-content/uploads/NVM-Express-PCIe-Transport-Specification-1.0c-2022.10.03-Ratified.pdf#page=36)和 [Linux MSI/MSI-X 指南](https://docs.kernel.org/PCI/msi-howto.html)。

### 10.6 回到 ESL：为什么能读寄存器，DMA 却不动

在第 8 节的排查流程中，先把主机和端点之间的访问分成两个方向。下面采用一张假想 NPU 卡，所有地址都用于说明转换关系，与上面的 SSD 实测值无关。假设主桥对该 BAR 使用相同的 CPU 物理地址和 PCIe 地址。

```text
入站 Inbound（站在端点一侧看）
CPU 写入值 0x80000000 → MMIO PA 0x50000004 → PCIe MWr
→ 端点命中 BAR2，窗口基址 0x50000000，偏移 0x04
→ 入站地址转换 → 片内 0x10000004 → DMA.SRC_ADDR 保存 0x80000000

出站 Outbound
DMA 启动 → 取出源 IOVA 0x80000000 → PCIe MRd
→ 主机 IOMMU 按请求源及地址域翻译 → RAM PA 0x12345000
→ 主机返回 CplD → 端点接收数据并写入本地 HBM
```

这里假设出站地址直接透传，物理地址与 IOVA 的对应关系沿用第 1 节。部分控制器还使用 ATU（Address Translation Unit）把片内出站窗口转换为 PCIe 地址。例如设备可以访问片内 `0x90000000`，由出站 ATU 产生 PCIe 地址 `0x80000000`，再进入主机 IOMMU。应按硬件设计确认这笔请求是否经过出站 ATU。若模型已在互连层完成重映射，目标模块再转换一次就会访问错误位置。参见 [Linux PCI 端点控制器框架](https://docs.kernel.org/PCI/endpoint/pci-endpoint.html)。

| 检查点 | 观察什么 | 可以定位的问题 |
|---|---|---|
| 链路与枚举 | BDF、厂商/设备 ID、实际速率和宽度 | 链路未建立、配置空间未注册、协商降速或降宽 |
| CPU → 设备 | Command bit 1、BAR 范围、命中实例、片内偏移和 RW 回读 | Memory Space 未使能、窗口重叠、入站转换或寄存器回调错误 |
| 设备 → 主机 | Command bit 2、DMA 启动事件、出站请求地址、读写方向及请求源 | Bus Master 未使能、模型只存了寄存器值、出站 ATU 或高位地址错误 |
| 主机内存访问 | 目标域、IOVA 全范围、权限、错误响应和数据校验 | 映射缺页、地址截断、命中其他有效页或缓存同步遗漏 |
| 完成通知 | CQ 内容、门铃索引、中断向量、屏蔽状态和驱动回调 | 任务已完成但通知丢失，或驱动消费了错误队列 |

以普通端点为例，**Memory Space Enable 允许响应主机的 Memory BAR 访问，Bus Master Enable 允许设备主动发起普通 DMA 请求。** 两位可以分别设置。本机的 `0x0406` 同时置位 bit 1、bit 2 和 bit 10。bit 10 只表示禁用传统 INTx，不能凭它判断 MSI-X 是否已启用。功能级 ESL 若省略真实链路训练、TLP 或 IOMMU，要注明哪些步骤由模型简化，避免把寄存器自测结果推广到未覆盖的链路。

### 10.7 在 Linux 上复核这个例子

先用 `lspci -Dnnk` 和 `lspci -tv` 找到目标 BDF。下列命令在本机示例中只读取标准配置字段与 sysfs 元数据，不写配置空间，也不直接访问 BAR 中的业务寄存器。

```bash
bdf=0000:55:00.0
dev="/sys/bus/pci/devices/$bdf"
lspci -Dnnk -s "$bdf"
lspci -s "$bdf" -vv
readlink -f "$dev"
cat "$dev/current_link_speed" "$dev/current_link_width"
cat "$dev/max_link_speed" "$dev/max_link_width"
head -n 1 "$dev/resource"

# 本机为小端 x86-64。依次查看 Command、BAR0 低 32 位和高 32 位
od -An -tx2 -j4 -N2 "$dev/config"
od -An -tx4 -j16 -N8 "$dev/config"

# 按类型统计已分配的中断向量，计数不代表设备最多支持多少向量
if [ -d "$dev/msi_irqs" ]; then
    awk '{count[$1]++} END {for (type in count) print type, count[type]}' "$dev"/msi_irqs/*
fi
```

结合 [Linux PCI sysfs 资源说明](https://docs.kernel.org/PCI/sysfs-pci.html)阅读输出。`resource` 第一行给出 BAR0 对应的主机资源区间，`config` 是 PCI 配置空间。调试前先分清这两个入口，再比较配置寄存器、业务寄存器和 DMA 请求中的地址。

## 11. Arm SMMU 如何翻译和保护设备的 DMA 访问

**SMMU（System Memory Management Unit，系统内存管理单元）是 Arm 的 IOMMU 架构。它为经过它的设备请求选择地址空间、翻译地址并检查访问权限。** 第 1 节中，CPU 向 `0x40010004` 写入 `0x80000000` 时，前者是 DMA1 寄存器的 MMIO 地址。DMA1 启动后，才把后者作为读请求的地址交给 SMMU。两次访问的发起者、地址含义和排查位置都不同。

> [!example] 把第 8 节的故障缩到 32 B
> 从 `0x80000000` 开始读，前 4 KiB 全在第一页。把起点移到 `0x80000FF0`，只读 32 B 就需要两页。先让两页都有效，再撤销第二页并完成失效同步，可以用同一笔小任务分别验证地址拼接、跨页处理和故障定位。

下文假设 DMA1 接入 Arm SMMUv3，使用普通非安全 DMA 请求，未启用 PCIe ATS。页大小、SID、映射和日志均为教学示例，沿用第 1 节的地址。第 10 节的本机 x86-64 实测数据不能用来推断这套 Arm 配置。具体芯片支持哪些功能，应对照 SoC 接线、SMMU 能力寄存器和 ESL 模型规格。

### 11.1 设备为什么能用另一套地址

CPU 的 MMU 根据当前地址空间翻译进程虚拟地址（VA）。DMA1 从寄存器或描述符取得设备地址，启用 I/O 地址转换时，这个地址通常是 I/O 虚拟地址（IOVA）。两条路径可以指向同一物理地址（PA），也可以具有不同的权限。启用虚拟化时还可能经过中间物理地址（IPA）。

- **连续寻址。** 操作系统可以把离散的物理页映射到连续 IOVA，硬件按顺序处理一帧图像。设备只能发出 32 位地址时，合适的低地址 IOVA 窗口还可以让它访问 4 GiB 以上的物理页，前提是下游地址宽度和平台映射允许。
- **限制访问范围。** 例如给 ISP 输入帧只读权限，给输出缓冲区写权限，未分配给它的页保持无效。隔离效果取决于设备能否被可靠地区分，所有相关 DMA 路径是否都受到保护。
- **共享与隔离。** 不同设备可以共享同一物理页，也可以把相同数值的 IOVA 映射到各自的私有页。若设备和系统支持 SVA，设备还可以在绑定的进程地址空间内使用进程 VA。

普通 Linux 驱动按第 7.1 节取得并使用 DMA API 返回的 `dma_addr_t`。设备端地址即使看起来与 PA 相同，也可能经过恒等映射。仅比较地址数值无法判断翻译是否启用。参见 [Linux DMA 地址映射指南](https://docs.kernel.org/core-api/dma-api-howto.html)和 [Arm SMMU Software Guide 第 2、6 章](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=8)。

### 11.2 相同的 IOVA，为什么换个设备结果就变了

在同一个 SMMU 和安全状态下，先用请求携带的标识找到配置，再在选中的地址空间里查 IOVA。以普通 S1 翻译为例，假设三个设备各有一套页表，访问起点都是 `0x40000120`，长度都是 64 B。这里的地址独立于 DMA1 示例。

| 请求源 | 对应虚拟页的映射和权限 | 设备读 | 设备写 |
|---|---|---|---|
| NPU，SID `0x12` | 物理页 `0x80000000`，可读写 | 从 `0x80000120` 读 | 写到 `0x80000120` |
| ISP，SID `0x34` | 物理页 `0x90000000`，只读 | 从 `0x90000120` 读 | `F_PERMISSION` |
| DMA0，SID `0x56` | 配置有效，目标页未映射 | `F_TRANSLATION` | `F_TRANSLATION` |

NPU 的写范围含首尾为 `0x80000120` 到 `0x8000015F`。验证隔离时，可以给两张物理页写入不同的已知数据，交替发送 NPU、ISP、NPU 的读请求，再让 ISP 尝试写入，比较返回数据和两页前后的内容。这样可以发现错误复用另一地址空间翻译结果的问题，即使每次总线访问都返回成功。

| 标识或结构 | 在翻译中做什么 | 观察点 |
|---|---|---|
| StreamID（SID，流标识） | 选择流表项 STE（Stream Table Entry） | 检查设备端口到 SID 的映射。一个设备可以有多个流，不能直接把 AXI `ARID/AWID` 当成 SID |
| STE | 指定流是否有效、拒绝或旁路、启用哪些翻译阶段 | S1 配置指向 CD 或 CD 表，S2 配置可包含页表基址和 VMID |
| SubstreamID（SSID，子流标识） | 在启用子流时，进一步选择同一流中的 S1 上下文 | 同时看 SSID 有效位。没有携带 SSID 时按 STE 规定处理，不能一律当作显式传入 0 |
| CD（Context Descriptor，上下文描述符） | 提供 S1 页表基址、地址空间大小、翻译粒度、ASID、内存属性和故障策略等 | 确认选中的 CD 有效，页表基址与本次任务一致 |
| ASID、VMID | 分别标识地址空间、虚拟机相关上下文，参与翻译缓存的区分与维护 | 检查上下文复用和失效范围，不能假设二者与 SID、SSID 数值相等 |

同一个 NPU 服务多个进程时，可以给不同进程关联不同子流。PCIe PASID 可以参与子流选择，具体对应关系取决于平台。**STE 和 CD 决定使用哪套翻译配置，页表描述符才给出某段地址的映射和权限。** 参见 [Arm SMMU Software Guide 第 3.3 节](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=13)和[第 4.2～4.5 节](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=25)。

### 11.3 一笔 DMA 请求会经过哪些翻译阶段

```mermaid
flowchart TD
    REQ["设备请求 · SID、可选 SSID、地址、读写属性"] --> STE["按 SID 选择 STE"]
    STE -->|配置为拒绝| ABORT["终止请求"]
    STE -->|两阶段都旁路| OUT["输出地址和访问属性"]
    STE -->|启用 S1| CD["按配置选择 CD"]
    CD --> S1["S1 查映射并检查权限"]
    STE -->|仅启用 S2| S2["S2 查映射并检查权限"]
    S1 -->|仅 S1，输出 PA| OUT
    S1 -->|两阶段，输出 IPA| S2
    S2 -->|输出 PA| OUT
    S1 -.->|故障| FAULT["按故障类型和配置终止或暂停"]
    S2 -.->|故障| FAULT
```

图中假设已全局使能，STE 和所需 CD 均有效，箭头表示逻辑依赖。缓存命中时，硬件可以直接使用缓存的配置与翻译结果。

| 流配置 | 地址路径 | 典型用途或检查点 |
|---|---|---|
| Abort | 拒绝该流的请求 | 主动拒绝与无效 STE 的事件行为有区别 |
| Bypass | 输入地址原样通过 | 检查内存类型、缓存性和共享属性是否被配置覆盖 |
| 仅 Stage 1（S1） | IOVA → PA | 操作系统管理设备缓冲区映射和权限 |
| 仅 Stage 2（S2） | IPA → PA | 虚拟机使用其看到的物理地址，Hypervisor 限制可访问的主机物理页 |
| S1 + S2 | IOVA → IPA → PA | Guest OS 管理设备地址空间，Hypervisor 管理该虚拟机可访问的物理内存 |

全局关闭与单个流旁路要分开测。普通非安全流在 `SMMU_CR0.SMMUEN=0` 时还要看 `SMMU_GBPA.ABORT`，可能全局拒绝，也可能旁路。启用翻译后，再由对应流的 STE 决定策略。

**两阶段翻译要检查两次权限，还要检查读表这条路径。** 假设 S1 把 `0x10000120` 映射到 IPA `0x40000120`，S2 再把它映射到 PA `0x80000120`。S1 允许写、S2 只读时，设备写请求会在 S2 失败。即便数据页映射正确，读取 CD 和 S1 页表所用的 IPA 也需要经过 S2。若这些结构所在页漏映射，翻译可能尚未走到最终数据页就失败了。

参见 [Arm SMMU Software Guide 第 3.1 节](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=11)和[第 3.5 节](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=18)。

### 11.4 手算 DMA1 的一次跨页访问

回到第 1.2 节的两张物理页。先只开 S1，使用 AArch64 的 4 KiB 翻译粒度，假设输入地址为 48 位，从 L0 开始，逐级查到 L3 普通页。此时每级用 9 位选择 512 个表项中的一个，每项 8 B。上级表描述符给出下一级表基址，末级页描述符给出物理页基址和属性。这个过程称为页表遍历（Page Table Walk，PTW）。

```text
输入地址位段    [47:39]   [38:30]   [29:21]   [20:12]   [11:0]
含义            L0 索引   L1 索引   L2 索引   L3 索引   页内偏移
0x80000FF0          0         2         0         0       0xFF0
0x80001000          0         2         0         1       0x000
```

两段访问走过相同的 L0、L1、L2 表项，L1 表内字节偏移为 `0x10`。到 L3 时分别读取表基址偏移 `0x00` 和 `0x08` 的描述符。若在允许的层级使用块描述符，遍历可以在 L1 的 1 GiB 块或 L2 的 2 MiB 块提前结束。换用其他粒度或起始层级时要重新划分索引。

低 12 位页内偏移保留不变。首地址的偏移为 `0xFF0`，距页尾还剩 16 B。以下区间均含首尾。

| DMA1 逻辑任务 | IOVA 范围 | 物理地址范围 | 字节数 |
|---|---|---|---|
| 前半段 | `0x80000FF0` 到 `0x80000FFF` | `0x12345FF0` 到 `0x12345FFF` | 16 B |
| 后半段 | `0x80001000` 到 `0x8000100F` | `0x56789000` 到 `0x5678900F` | 16 B |

若后半段落到了 `0x12346000`，优先排查模型是否只翻译了起始地址，然后从第一个 PA 开始连续访问 32 B。可以给 `0x12346000` 和 `0x56789000` 放不同的测试数据，直接从返回内容辨别走了哪条路径。

> [!warning] 区分 DMA 描述符、TLM 事务和 AXI 突发
> 一条 DMA 描述符可以覆盖多页，高层 TLM 模型也可能一次提交整段请求。单个 AXI burst 不能跨 4 KiB 边界。检查 DMA 引擎或适配层实际在哪里拆分，在 SMMU 接口按合法子事务验证。撤销第二页后，若第二段被发出，它会因缺少映射而失败。第一段可能已经完成，不能要求整个 DMA 任务自动回滚。

第 8.1 节的图像也能用同一组页表复现。从 `0x80000040` 开始，4 行、每行 1000 B、步长 1024 B。第四行从 `0x80000C40` 开始，前 960 B 仍在第一页，最后 40 B 落在第二页的 `0x80001000` 到 `0x80001027`。只映射第一页时，检查器应能指出首个未映射的有效字节和它所在的行。

参见 [Arm AMBA AXI 规范 A4.1](https://documentation-service.arm.com/static/651c285c15583d1bff972f94#page=49)及 [SMMUv3 架构规范 16.7.1](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=856)。

### 11.5 TLB 未命中时，为什么会看到额外的内存访问

翻译缓存（TLB，设备侧也常称 IOTLB）保存可以复用的翻译结果和权限等信息。命中时可以跳过相应的读表过程，仍要判断当前请求是否允许。未命中时再查页表。**TLB Miss 只是缺少可用的缓存结果，不能据此判定页表缺项。** 例如先读只读页使缓存命中，再写同一地址，第二笔仍应触发权限检查。

SMMU 还可能缓存 STE、CD 或中间层级的页表信息。一笔设备读可能伴随多笔配置和页表读取，也可能直接命中缓存。不能把“四级页表”写成“每次 DMA 必须恰好出现四笔额外读”的断言。两阶段翻译还会引入读取 S1 页表所需的 S2 翻译。

以 [Arm CoreLink MMU-600](https://documentation-service.arm.com/static/5e7dd5f1a3736a0d2e8616b3#page=25) 为例，设备附近的 TBU（Translation Buffer Unit）缓存翻译结果，缺少结果时通过 DTI（Distributed Translation Interface）向 TCU（Translation Control Unit）请求翻译。TCU 集中处理配置和页表遍历。看波形或 TLM 日志时可分三条路径。

```text
设备数据       DMA1 → TBU → 互连 → 目标物理页
翻译请求       TBU  → DTI → TCU → DTI → TBU
配置及读表     TCU  → 互连 → 流表、上下文描述符、页表所在的内存
```

TBU、TCU 的数量和组织方式由具体 IP 决定。功能级 ESL 可以合并这些模块或省略缓存。先确认模型承诺了哪些可见行为，再决定是否检查命中率、替换策略、遍历延迟、并发上限、背压和吞吐量。

### 11.6 软件如何配置 SMMU，又如何安全切换映射

先辨认版本。**SMMUv2** 用寄存器把流关联到 Context Bank（上下文寄存器组），常见 `SMR`、`S2CR`、`CBAR` 和故障状态寄存器。**SMMUv3** 通常把流表、CD 和队列放在内存中，通过基址寄存器和队列指针管理。两代都可以支持两阶段翻译，但配置接口不同。参见 [Arm IHI 0070 G.a 第 2.1 节](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=25)。

以 SMMUv3 的普通非安全初始化为例，下面是读驱动或跟踪仿真日志时的检查顺序。Linux 设备驱动通常调用 DMA API，SMMU 驱动负责底层配置。

1. 读 `SMMU_IDR*`，确认 S1/S2、SID/SSID 位宽、页粒度、地址宽度、故障模型和一致性能力。准备流表，未使用的 STE 保持无效。检查 `SMMU_STRTAB_BASE` 和 `SMMU_STRTAB_BASE_CFG`。
2. 分配命令和事件队列，设置基址、大小、生产者及消费者指针、访存属性和中断。准备本次请求需要的 STE、CD 及页表，让写入对 SMMU 可见。非一致性访问可能需要额外的数据缓存维护。
3. 用 `SMMU_CR0` 使能所需队列，读 `SMMU_CR0ACK` 确认生效。完成必要的配置缓存和翻译缓存失效，等待同步完成。使能 `SMMUEN` 并检查应答后，再开放相应设备的流量。

| 接口 | 方向 | 验证时关注什么 |
|---|---|---|
| CMDQ，命令队列 | 软件生产，SMMU 消费 | 失效、同步、预取、恢复命令，队列满、回绕、非法命令 |
| EVENTQ，也常写作 EVTQ | SMMU 生产，软件消费 | 事件字段、队列空间、溢出、指针更新、IRQ 使能与屏蔽 |
| PRIQ，页面请求队列 | 支持 PCIe PRI 时向软件传递页面请求 | 与普通 DMA 的翻译故障、Stall 事件分开处理 |
| `GERROR` / `GERRORN` | 全局错误状态及应答寄存器 | 命令队列错误、事件队列写入失败等，不能只轮询 EVENTQ |

**改映射时要区分三件事。** 软件写入的新内容何时对 SMMU 可见，SMMU 何时不再使用旧翻译，以及旧的 DMA 何时真正结束。三者需要各自的同步保证。

假设把 DMA1 的第一页从 PA `0x12345000` 换到 `0x34567000`。先让设备停发并确认相关在途访问已结束，在两个物理页的偏移 `0x120` 放入不同数据。按架构要求更新映射。需要 Break-Before-Make（BBM）时，先撤销旧描述符，确保可见，完成所需失效和同步，再安装新描述符并保证可见。恢复设备后，新发起的 `0x80000120` 读应取自 `0x34567120`。还可以在有写权限时改做写测试，检查旧页 `0x12345120` 未被这笔新写修改。

- **修改页表**时，按阶段、地址、ASID 或 VMID 选择合适的 `CMD_TLBI_*`。嵌套翻译还要覆盖组合缓存，单独使用 `CMD_TLBI_S2_IPA` 不一定足够。
- **修改 STE 或 CD** 时，用 `CMD_CFGI_STE`、`CMD_CFGI_CD` 或适用的 `CMD_CFGI_ALL` 使配置缓存失效。某些字段变化还要求翻译缓存失效。启用 PCIe ATS 后，还要按规定维护端点的地址翻译缓存（ATC）。
- **判断维护完成**时，普通命令的 `CMDQ_CONS` 前进只说明命令已被消费。以同一命令队列后续 `CMD_SYNC` 的完成为界核对相关维护效果。不要断言同步前必定命中旧值，也不要拿这个同步代替设备 DMA 完成信号。

参见 [Arm SMMU Software Guide 第 4.7～4.11 节](https://documentation-service.arm.com/static/64f59fb3bc48b0381ce07226#page=31)、[嵌套翻译的失效范围](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=186)和[命令同步语义](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=200)。

### 11.7 故障发生在哪一步

让 DMA1 只做读操作，第二页只读时仍能成功。要验证写保护，需要让设备真正发起一笔写，例如将这页作为目的页。下表假设每次只注入一个错误，未触发更高优先级的故障，且使用普通 DMA 事务。

| 故障位置 | 注入条件 | 预期分类 |
|---|---|---|
| 找流或上下文 | SID 超出流表范围、STE 无效、SSID 不符合配置、CD 无效 | 分别核对 `C_BAD_STREAMID`、`C_BAD_STE`、`C_BAD_SUBSTREAMID`、`C_BAD_CD` |
| 读配置结构 | 读 STE 或 CD 时收到外部中止 | `F_STE_FETCH` 或 `F_CD_FETCH` |
| 读页表 | 访问页表描述符所在内存时收到外部中止 | `F_WALK_EABT` |
| 解析页表 | 页表内存可读，但末级描述符无效 | `F_TRANSLATION`（`0x10`） |
| 检查地址宽度 | 触发架构规定的地址大小检查 | `F_ADDR_SIZE`（`0x11`） |
| 检查访问标志 | AF 为 0，启用了 AF 检查且不由硬件自动更新 | `F_ACCESS`（`0x12`） |
| 检查权限 | 有效映射只读，当前写操作不允许 | `F_PERMISSION`（`0x13`） |
| 访问最终数据页 | 翻译已成功，下游目标对该 PA 返回总线错误 | 跟踪互连和设备响应，与读页表失败分开 |

**如何读跨页故障日志。** 沿用第 11.4 节的 32 B 跨页任务，按第 8.1 节的条件只映射第一页。设 DMA1 使用 SID `0x21`，只开 S1，未携带 SSID。完成失效同步后，让第二笔读从第二页页首发出。假设终止时报告 Abort、开启故障记录且事件队列有空间。下面是解码后的示意，字段名和格式随模型而异。

```text
DMA1   READ  SID=0x21  IOVA=0x80000FF0  LEN=16  → PA=0x12345FF0
DMA1   READ  SID=0x21  IOVA=0x80001000  LEN=16  → Abort
EVENTQ F_TRANSLATION   SID=0x21  SSV=0  S2=0  RnW=1  ADDR=0x80001000
```

`SSV=0` 时不比较 SSID 数值。此例 `S2=0` 表示 S1 故障，`RnW=1` 表示读。两阶段场景若 `S2=1`，还要结合事件中有效的 `CLASS` 和 IPA 字段，区分读取 CD、读取 S1 页表或翻译最终数据地址时失败。可分别撤掉 S1 页表所在页和数据页的 S2 映射做对照。

- **Terminate（终止）。** 按配置终止当前访问。S1 翻译类故障可能返回 Abort，也可能读零写忽略（RAZ/WI）。S2 翻译故障直接终止时返回 Abort。是否记录事件要结合类型、`CD.R`、`STE.S2R` 及队列状态判断。例如显式配置流为 Abort 本身可以不生成事件。
- **Stall（暂停）。** 在支持并启用该模式的流上，部分翻译故障可暂停请求。软件根据事件定位故障，修复映射并完成必要维护，然后通过 `CMD_RESUME` 对相应 SID 和 STAG 指定的请求重试或终止。验证时检查恢复后没有重复写入，事务最终能结束。

事件写入、设备错误响应和中断通知应分别核对。不要预设每个错误都有一条独立事件或一次中断，也不要把示意日志的行序当成固定的时序要求。参见 [Arm IHI 0070 G.a 第 3.12 节](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=92)及[第 7.3 节事件格式](https://documentation-service.arm.com/static/66c5c097882fec713ef4a8ff#page=685)。

### 11.8 怎样给 ESL 模型写检查器

**先做一套能独立算出目标字节的参考模型。** 小规模定向用例可以直接维护“上下文、IOVA 页、物理页、有效位、权限”的期望表，用它生成测试页表并独立计算期望结果。避免让记分板（scoreboard）调用被测 SMMU 自己的翻译函数，否则同一个地址截断错误可能同时出现在两边。

```mermaid
flowchart LR
    CFG["测试配置与期望映射"] --> REF["独立参考模型"]
    CFG --> DUT["被测 SMMU"]
    IN["设备输入事务"] --> REF
    IN --> DUT
    REF -->|预期 PA、数据或故障| CHECK["记分板"]
    DUT --> OUT["目标数据访问及设备响应"]
    DUT --> EVT["事件、队列与中断"]
    OUT --> CHECK
    EVT --> CHECK
```

| 观察点 | 至少记录什么 | 判定方法 |
|---|---|---|
| SMMU 入口 | 请求标识、SID、SSID 及有效位、安全和特权属性、IOVA、长度、方向、字节使能 | 对照端口接线和描述符，确认请求实际经过 SMMU，地址高位完整 |
| 翻译及配置 | STE、CD、翻译阶段、选中的页表、权限和最终内存属性 | 根据独立映射算出每段 PA 或预期故障，按生效时点区分新旧配置 |
| 下游和内存 | 请求来源、目标 PA、实际有效字节、读写数据、保护区哨兵 | 成功时核对完整数据和边界。失败时确认受保护的目标字节未被非法写入 |
| 响应及报告 | 设备响应、EVENTQ 有效字段、IRQ、恢复或终止状态 | 按请求和上下文关联结果，允许接口规定的乱序与事件合并，检查请求无丢失或重复 |

> [!important] 目标数据流量与 SMMU 自身流量分开统计
> 越权写被拦截时，SMMU 仍可能读取 STE、CD、页表，按配置更新访问标志，或向 EVENTQ 写入故障信息。仅凭 DDR 上出现写事务，无法证明越权写穿透。要核对请求来源、物理地址和字节使能，并比较受保护区域的前后内容。

**建议按以下顺序建立回归用例。**

1. **基本翻译。** 覆盖全局禁用、流旁路、主动拒绝、S1、S2 和嵌套翻译。对支持的 4、16、64 KiB 粒度及块映射，测页首、页尾、非零偏移、高位地址和跨页传输。
2. **隔离和权限。** 交替使用不同 SID、同一 SID 下不同 SSID、不同 VMID 的同值地址，再配置两个流共享一页。分别检查只读页、无效页和不同安全属性。
3. **配置与故障。** 逐项注入第 11.7 节的错误，检查终止、暂停、修复后重试和主动终止。区分无效描述符与读取描述符本身失败。
4. **动态修改。** 先访问旧页，再改页表、STE 或 CD，检查相应失效范围和同步完成后的新访问。若模型实现了缓存，再增加命中、替换及多 TBU 场景。
5. **并发和恢复。** 多个设备同时发请求，覆盖未完成事务、乱序响应、队列满与回绕、事件溢出、中断屏蔽、非法命令、复位和重新初始化。时延、带宽及竞争的判据以性能模型规格为准。

最后单独检查两类容易混淆的问题。PA 正确而数据过旧时，回到第 7.1 节排查 CPU 与设备的数据缓存同步。若 SystemC 模型启用了 DMI（Direct Memory Interface，直接内存接口），还要确认旧指针不会绕过新映射或新权限。改变地址范围、底层存储或权限会使原授权失效时，应按 TLM 规则提前通过 `invalidate_direct_mem_ptr()` 通知相关发起者。可以关闭 DMI 重跑同一重映射用例作对照。架构上的 TLBI 与仿真中的 DMI 指针失效需要分别落实。参见 [Accellera TLM-2.0 LRM 第 4.2.6 节](https://www.accellera.org/images/downloads/standards/systemc/TLM_2_0_LRM.pdf#page=52)。
