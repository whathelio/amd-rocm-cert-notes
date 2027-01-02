# 模块 3（上）：ROCm 计算库层与 Triton/HIP 选择层级

栈位置：应用/PyTorch 之下、HIP runtime 与 ROCr/HSA 之上。

一、7 组库（能力 → 对应领域）
- rocBLAS / hipBLASLt：BLAS L1 向量-向量（AXPY/dot/norm）、L2 矩阵-向量（GEMV）、L3 GEMM D=αAB+βC；hipBLASLt 支持 fused epilogue（bias/ReLU/GELU/SiLU/clamp）与 FP8（需 CDNA3+）
- MIOpen：卷积、BN、池化、激活、RNN、softmax；卷积求解器可选 direct/GEMM/implicit-GEMM/Winograd/FFT；Find 过程基准后记结果
- MIOpen 三层记忆：FindDb（哪个方案跑得好，按实测排序）/ PerfDb（可调优参数如 tiling 的值）/ kernel cache（已编译 GPU 代码）。FindDb 命中 ≠ 所需代码已编译，仍可能触发一次编译
- rocFFT：1D/2D/3D、实↔复/复↔复、批量 FFT、FP16/FP32/FP64
- rocSOLVER：LU（带主元）、Cholesky（对称正定，单三角因子）、QR（最小二乘）、SVD（PCA/压缩/去噪/低秩）、特征值
- rocRAND：PRNG（同种子同序列，可复现）+ QRNG（低差异，Q=quasi 非 quantum；Sobol 32/64 位含 scrambled）
- rocSPARSE：SpMV/SpMM/SpGEMM/SDDMM/稀疏三角求解 + 格式转换；6 种格式 CSR/CSC/COO/ELL/BSR/HYB，无一种通吃
- rocPRIM / hipCUB：reduce/scan/sort/select/histogram/partition/transform，块-warp-线程三级；hipCUB 在 AMD 底层走 rocPRIM、NVIDIA 走 CUB

二、量级数据
10000×10000 FP32 稠密矩阵 ≈ 400 MB；非零率 0.1% 时 CSR（FP32 值 + 32 位索引）≈ 840 KB。理想化估计。

三、命名约定（非铁律）
roc* = AMD 原生实现；hip* = 可移植接口（hipBLAS 在 AMD 派 rocBLAS、NVIDIA 派 cuBLAS）。hipBLASLt 是独立的 GEMM 专用库，不符合该一对一模式。

四、选择层级
操作已存在 → 用优化库（不等于快过一切定制内核，但免重复造）→ 大量自定义/融合内核 → Triton（@triton.jit，仍要管 block/tile、掩码、精度、autotune）→ 需架构特定行为/最大底层控制 → HIP。
补充：PyTorch 的 TorchInductor 在 AMD GPU 上编译受支持工作负载时会生成 Triton 内核——不写 Triton 的人也在用。

五、可迁移的系统映射
三层缓存分离存（选方案 / 调参数 / 存编译产物）≈ 本地 academic_search 自动写 SQLite 学术缓存、记忆里的参数偏好、list_snapshots 代码快照——三类分表，别混一张。
