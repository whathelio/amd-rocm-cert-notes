# 模块 3（下）：PyTorch 层、torch.compile、RCCL 与推理路径

本条接 PyTorch 层及以上

一、兼容性的真实边界
- 设备串仍是 torch.cuda / "cuda"，无 torch.rocm 或 torch.hip 命名空间；torch.distributed 后端名仍是 "nccl"，AMD 上底层实现是 RCCL
- 这是 API 兼容，不是源码兼容：自定义 CUDA 扩展、直接 CUDA runtime 调用、NVIDIA 专有库依赖仍需移植 HIP 或替换 ROCm 组件
- 结论：改个设备字符串能跑 ≠ 双向可移植

二、训练循环各调用落到哪一层
model(inputs) → 卷积 MIOpen；GEMM rocBLAS 或 hipBLASLt；其余走 HIP 或生成内核
loss.backward() → autograd 沿计算图遍历，反向算子同样调库或作为内核
optimizer.step() → 参数更新，SGD/AdamW 有融合实现
inputs.to(device) → 主机到设备拷贝
末端：kernel 启动，线程块网格 = AMD/HSA 术语 workgroup，线程编为 wavefront 排到 CU

三、torch.compile()（一行 model = torch.compile(model)）
四个收益：①算子融合（如 bias+激活合一，避免中间张量落显存）②减少内核启动次数 → 降 CPU 侧 dispatch 开销 ③内存规划：临时值用完即可复用存储 ④可选 autotune（max-autotune 按输入形状基准候选实现/Triton 配置）
四个前提：首次执行有编译开销；新形状或程序行为变化会再编译；图断裂只断局部（两侧兼容区仍编译，断点处 eager）；不保证每个模型加速
TorchInductor（默认后端）在 AMD GPU 上：可生成 Triton 内核，也可保留 MIOpen/rocBLAS/hipBLASLt 调用

四、RCCL 五个集合操作（1 rank = 1 GPU，图是逻辑结果非物理路径）
all-reduce → 数据并行同步梯度（每 rank 拿到完整归约结果）
all-gather → 收集参数分片（FSDP / ZeRO-3 算某层前 gather）
reduce-scatter → 归约后各取不同分片（FSDP/ZeRO 同步梯度并存分片态）
broadcast → 一份源数组发全体（初始参数/共享状态）
all-to-all → 按目标重分发（MoE 路由 token 到对应专家所在 rank）
传输：节点内 xGMI（Infinity Fabric）或 PCIe；跨节点 InfiniBand / RoCE / TCP-IP；RCCL 按拓扑、消息大小、集合类型选算法与路径

五、推理两条路
直接 PyTorch：最灵活，覆盖 LLM 与其他模型，开发者掌控加载/预处理/执行流程/后处理/输出；但 PyTorch 自身不规定服务架构，请求处理、调度、批处理、扩展、容错、API 都得外围应用补 → 适合研究、原型、离线、自定义应用
vLLM：专为 LLM，用 PyTorch 模型定义+张量+算子+编译基础设施，但自带执行与服务引擎：PagedAttention 分页管理 KV cache、连续批处理（完成的请求先走、容量空出即进）、量化（降权重内存，部分配置也降 KV 内存）、OpenAI 兼容 API
启动例：官方上游 ROCm 版 vLLM 容器（vLLM+PyTorch+ROCm 组合已配好）
选择：执行自定义模型/应用逻辑优先 → PyTorch；并发负载下服务受支持 LLM → vLLM

六、模块三三句话 + 下节
①库优先；无现成实现才上 Triton（高层）或 HIP（底层控制）；TorchInductor 在 AMD 上生成 Triton，不写 Triton 的人也在用
②PyTorch on ROCm 保留编程模型，经 ROCm 后端映射到优化库与 GPU 内核，compile 可选
③RCCL 支撑多卡/多节点，PyTorch 直接推理与 vLLM 互补
模块 4：HIP 编程、GPU 内核、CUDA→HIP 移植

七、可迁移到本地系统
- TorchInductor 的按形状 autotune 缓存 ≈ SFT 固定长度桶（128/256/512/1024）的手工版——同一原理，避免形状变化触发重编译（已录为经验）
- max-autotune 与 set_to_none 梯度清空冲突易崩 → 默认用 default 模式（已录为经验）
