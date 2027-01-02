# ROCm 认证 L1 模块5 Part I 蒸馏：性能诊断 · Roofline 模型 · 矩阵转置的合并访问与 LDS 分块

来源：AMD AI Academy《ROCm Certification Program Module 5 Part I CN》字幕（458 条中英双语，视频 19:48，最后字幕 19:40.400；2026-12-28 提取）。本段实际讲到矩阵转置的 LDS 分块；模块导览里的 SAXPY 调 block size、GEMM FP16/BF16 尚未在本段展开，属后续 Part。

## 一、总纲：先诊断，再优化

- 优化起点是 diagnosis，不是改代码。先判断主限制：数据移动太慢（memory bandwidth）、算术吞吐到顶（compute throughput）、还是启动/同步/其他开销占主导。
- 选定能直接针对主限制的优化后，结果要同时评估 performance 与 correctness。
- 优化是迭代的：改完重新测量，主瓶颈可能已转移。
- 模块四主题：① 用 roofline 分析 + profiling 诊断瓶颈；② 用矩阵转置讲如何改善内存访问（合并访问 coalescing + LDS tiling）；③ 用访问模式已干净的 SAXPY 评估 block size / 可用并行度；④ 用 GEMM 评估降低精度（FP16/BF16）——吞吐提高同时数值计算改变，性能与数值影响必须一起看。导览页标注 profiling 工具为 rocprofv3（示例命令 `rocprofv3 --kernel-trace --stats -- ./app`）；字幕正文未展开命令参数。

## 二、Roofline 模型

- 核心问题：在这个 kernel 的 arithmetic intensity（算术强度）下，是内存带宽还是计算吞吐设定了性能上限？
- x 轴：arithmetic intensity，单位 FLOP/byte，即 kernel 在 GPU 与 HBM 之间每搬 1 字节做了多少浮点运算。
- y 轴：达到的计算性能，单位 FLOP/s。
- 斜线 = memory-bandwidth ceiling，斜率代表可用内存带宽；简化形式：上限 ≈ 可用带宽 × 算术强度。算术强度越高，同样带宽可支撑的 FLOP/s 越高。
- 水平线 = compute-throughput ceiling，由所选 datatype 与 instruction path 的最大吞吐决定。
- ridge point = 两条 ceiling 的交点。交点左侧（低强度）memory-bandwidth limited；右侧（高强度）compute-throughput limited。
- 线是 ceiling 不是保证值：实测实现可以远低于对应上限，原因包括指令开销、访问模式不理想、并行度不足或其他低效。
- SAXPY 例（FP32）：每个元素一次乘法加一次加法 = 2 FLOP；读 x、读 y、写 y = 3 × 4 B ≈ 12 B 理论 HBM 流量；算术强度 = 2 / 12 ≈ 0.17 FLOP/byte，远在 ridge point 左侧，memory-bound。
- 大 GEMM：矩阵乘会跨很多乘加复用输入值，每字节能做更多算术；足够大且优化良好的 GEMM 可以进入 compute-limited 区域。

## 三、三类瓶颈与各自优化方向

- Memory-bound：每字节的工作量少，数据移动设定上限。方向：减少搬运字节数、改善 coalescing、从 cache / register / LDS 复用数据。
- Compute-bound：算术吞吐设定上限。方向：高效指令、专用矩阵单元（MFMA 等）、优化库、合适数据类型、去掉不必要计算；数值可接受时考虑降低精度。
- Overhead-dominated：基础 roofline 不直接解释 launch / synchronization 开销。典型表现：GPU 上很多极短 kernel、launch 间大段空等、频繁与 host 同步。方向：batching / fusing 工作、减少 kernel 启动和同步、提高每次 launch 的有用工作量；此时只优化单个 kernel 内部算术可能没打到主问题。
- 关键区分：瓶颈分类 ≠ 当前实现质量。一个 kernel 可以被归为 memory-bound，却仍远低于内存带宽上限。分类说明的是“一个高效实现最终会被哪类资源限制”，不代表现有实现已经高效；实测可能因指令开销、访问不理想或并行不足低于上限。

## 四、Profiling 工作流

1. 先问 GPU 时间花在哪：kernel tracing + summary statistics 看哪些 kernel 平均耗时最大、启动次数最多、总执行时间贡献最大。单次很贵，和单次很便宜但被调用几千次，都可能重要。
2. 找到重要 kernel 后提出 bottleneck hypothesis，只选与问题相关的一组 counter，而不是把所有指标全采一遍。
3. 计算类 counter：已派发 wavefront 数、算术指令活动、lane 参与率/活跃通道利用。内存类 counter：流量体积、memory-unit 活动、因等待内存访问而延迟的周期。具体名称和定义随 GPU 架构变化。
4. 没有单一 counter 能证明 memory-limited 或 compute-limited；要合看 kernel timing、arithmetic intensity、活动测量及多个相关 counter。
5. 实操：先找时间去向 → 形成假设 → 只收能验证该假设的证据。

## 五、诊断决策树（模块给出的 How to Improve Performance）

1. Profile（rocprofv3 等）→ 2. GPU 工作是否碎片化（很多短 kernel / launch 间有空隙）？
   - yes → overhead-dominated：Tell 是短 kernel 多、空隙大、每次 launch 有用工作少；Optimize 是 batch/fuse、减少 launch 和同步、增大每次 launch 有用工作。
   - no → 3. 什么设定性能 ceiling（HBM 带宽还是计算吞吐）？用 roofline。
     - HBM bandwidth → memory-bound：在 ridge 左侧；减少搬运字节、合并访问、数据复用。
     - compute throughput → compute-bound：在 ridge 右侧；优化库/指令、去掉无用计算、数值允许时降低精度。
- 改完性能与正确性都要复查，再迭代。

## 六、矩阵转置：地址模式与合并访问

- 定义：交换行列坐标，输入 A[row][col] 写到输出 B[col][row]；视觉上输入的一行变成输出的一列。无算术，每个元素只读一次写一次，因此是 memory-bound，适合观察地址模式对性能的影响。
- 行主序线性地址：元素(row, col) → row * width + col。行号选行首，列号选行内偏移；列 +1 地址 +1（同一行连续）；行 +1 而列不变地址 +width（同列元素相隔一个 row stride）。所以按行访问天然易合并，按列访问地址分散。
- 二维 HIP launch：x 维通常映射列、y 维映射行。全局列 = blockIdx.x * blockDim.x + threadIdx.x；全局行同理用 .y 的 blockIdx.y / blockDim.y / threadIdx.y。每 block 覆盖矩阵一块矩形，每线程负责其中一个元素。grid 向上取整覆盖全矩阵，右边缘/下边缘的线程坐标可能越界，必须 bounds check 后再读写。
- Baseline kernel：一线程一元素；读用行主序 row*width+col，相邻线程通常列号连续 → 相邻地址，global load 是 coalesced。写用转置索引 col*height+row，相邻线程列不同 → 输出地址相隔整整一个输出行 stride → global write 是 strided。结果：读合并、写跨步。
- 要点：即使一个 kernel 的 load/store 次数已是理论最少，访问模式差仍会低效。要看向量/线程组跨 wavefront 的地址是否连续，不只看总字节数。

### 为什么 coalescing 重要

- Memory coalescing：同一 wavefront 里相邻 lane 发出的内存请求如何被硬件分组。
- 相邻 lane 访问相邻地址：GPU 能用更少、更宽的 memory transaction 服务它们，每个 transaction 中被实际请求的数据占比更高。
- 跨步访问：相邻 lane 地址相距很远，同样多线程需要更多 transaction，且每个 transaction 可能搬了大半用不到的数据。
- 这并不减少 kernel 读写的有用矩阵元素数量（应用层 bytes 不变），改变的是这些字节穿过内存系统的效率。正确性相同、性能不同。

## 七、LDS 分块转置：让全局读和全局写都合并

- 目标：在转置两侧都保持按行（row-wise）的全局访问。Shared memory（AMD 称 LDS）是 block 内的高速片上存储，用来在 global load 与 global store 之间暂存一个矩形 tile。
- 步骤：
  1. 工作组成员（workgroup/block）从 global memory 读一个矩形 tile；相邻线程读相邻输入元素 → 全局 load 合并。
  2. 每线程把元素写入 LDS tile 的对应行列（如 `tile[threadIdx.y][threadIdx.x]`）。
  3. `__syncthreads()` 块内屏障；所有线程必须到达后才能继续。原因：后面线程要读的是别的线程写进 LDS 的值，必须等整块 tile 都就绪。
  4. 线程用交换后的局部索引读 LDS，例如 `tile[threadIdx.x][threadIdx.y]`；同时交换 block 级输出坐标（block-row 与 block-column）。
  5. 这样相邻线程转而在输出矩阵的同一行上写 → global store 也 coalesced。
- 关键澄清：此例 LDS 的主要作用不是减少 HBM 字节数。每个元素仍然只从 HBM 读一次、写一次，总流量没变；变的是先把 tile 按行写入 LDS、再用交换索引按列读 LDS，从而让两次全局内存操作都保持合并访问。
- 实现细节：共享内存 tile 通常多开一列（padding，如 32×33 而非 32×32），改变 LDS 相邻行之间的 stride；在随后按列读 tile 时帮助避免 bank conflict。
- 结果：数学操作没变，每个元素仍写到其转置位置；收益来自 coalesced global reads → 在 LDS 暂存分块 → 交换索引读 tile → coalesced global writes。

## 八、速记

- 先量后改；看时间的去向、看 ridge point 在左在右、看是不是碎片化 overhead；改完重测正确性与性能。
- Roofline：x = FLOP/byte，y = FLOP/s；斜线带宽上限，水平线算力上限，交点 ridge。
- SAXPY FP32：每元素 2 FLOP、约 12 B → ≈0.17 FLOP/byte → 远左，memory-bound。
- 内存访问：相邻线程/相邻 lane 的地址连续性可与总字节数同等重要。
- Transpose baseline：读合并、写跨步；LDS tiled：读合并 + tile 转置 + 写合并；padding +1 降 bank conflict；屏障不可省。
- 本 Part 范围：Roofline、profiling 诊断流程、矩阵转置 baseline 与 LDS tiling。SAXPY block size sweep 与 GEMM FP16/BF16 在本段仅作预告，具体内容待后续 Part。
