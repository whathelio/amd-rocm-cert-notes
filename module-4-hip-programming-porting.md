# 模块 4：HIP 编程、向量加法全流程与 CUDA→HIP 移植

本条为模块 4

一、HIP 定位
- HIP = Heterogeneous-compute Interface for Portability；AMD 的 C++ 运行时 API + 内核语言；可移植对象是**源码**不是二进制（一套源，hipcc 面向 AMD 工具链或 NVIDIA 工具链分别编译）
- CUDA 形状的构造在两边同名：__global__、<<<>>>、threadIdx/blockIdx、hipMalloc/hipMemcpy/hipFree

二、执行层次与索引
- grid（内核全部线程）→ block（≤1024 线程，块内可共享内存 + 同步）→ wavefront（CDNA 64 线程锁步，≈CUDA warp）→ SIMD 16 通道；64 线程 wavefront 分 4 个周期发射，16 通道/周期
- 索引式 i = blockDim.x * blockIdx.x + threadIdx.x
- 例：N=16、每块 4 线程（共 4 块）→ 块 2 的局部线程 3 → 4*2+3 = 11

三、显式内存模型
- host = CPU 端（系统 DRAM），device = GPU 端（AMD 上 HBM）；两块物理内存，数据不自动移动
- 前缀约定：h_ / d_
- 流程：new[] 分配 h_ 并初始化 → hipMalloc 分配 d_ → hipMemcpy(HostToDevice) → 启动 → hipMemcpy(DeviceToHost) → CPU 验证 → hipFree 释放 d_ / delete[] 释放 h_（两套分配必须两套释放）

四、向量加法全流程（N = 1<<20 = 1,048,576 元素，每向量 4 MiB）
- thr_per_blk = 256；blk_in_grid = (N + thr_per_blk - 1) / thr_per_blk 向上取整
- 目标不是恰好 N 个线程，是**至少** N 个线程；多余线程靠内核内 if (i < N) 挡掉（N=15、块4×4 → 16 线程，线程 15 空跑，否则越界访问 A[15]/B[15]/C[15]）
- 启动形式 <<<blk_in_grid, thr_per_blk, dynamic_smem=0, stream=0>>>，启动对 host **异步**
- hipMemcpy 本身是阻塞的（等前面 GPU 工作完成再继续），所以这次拷贝前不需要额外显式同步
- 验证：h_A[i]=i、h_B[i]=2i → 预期 h_C[i]=3i；errs 计数，0 返回 0 否则 1；先验对再计时

五、错误检查三段对应三个 API
- API 调用返回 hipError_t → HIP_CHECK 宏，打印 file/line/错误串后退出
- 启动配置类错误 → 启动后 hipGetLastError()
- 内核异步执行错误 → hipDeviceSynchronize() 之后才能暴露

六、HIP 事件计时
- hipEventCreate(start/stop) → hipEventRecord(start) → 启动 → hipEventRecord(stop) → hipEventSynchronize(stop) → hipEventElapsedTime(ms)
- 测的是 GPU 时间线，不是 CPU wall-clock（异步启动下 wall-clock 无意义）
- stream = 有序 GPU 队列；同流有序，不同流可重叠；stream 0 = 默认流

七、HIPIFY
- hipify-perl：正则替换（CUDA API / 类型 / 关键字 / include / 启动语法）；不要求装 CUDA；简单、处理常见用法
- hipify-clang：Clang 把 CUDA 当 C++ 解析；能处理模板 / 命名空间等复杂构造；需 CUDA 头文件
- 转换内容：cuda_runtime 头 → hip_runtime.h；cudaMalloc/cudaMemcpy/cudaFree → hip*；memcpy 方向枚举；内核源码（__global__、索引式、<<<>>>）不变
- 实际流程：看转换统计 → 写出 HIP 源 → hipcc 构建运行 → 审查 / 测试 / 调优（两个工具都替代不了这一步）

八、模块4 三句话 + 下节
① HIP 把 host 与 device 分开：host 管内存与启动，GPU 跑组织成 grid/block/wavefront 的线程
② 向量加法 = 分配·复制入·启动·查错·事件计时·验证·清理 的完整模板
③ HIPIFY 加速迁移但不是终点，转换后仍需审查/构建/测试/调优
下节：profiling 与性能优化
