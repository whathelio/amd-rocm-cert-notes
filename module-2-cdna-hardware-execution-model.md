# 模块 2：CDNA 硬件与执行模型

【ROCm 认证一级 · 模块 2：CDNA 硬件与执行模型（规格快照 + 口径标注）】
来源：ROCm Certification Program Level 1, Module 2 字幕（2026-12-28 整理）。⚠️ 全部型号名在字幕中被自动字幕吞成 "AMD GPU"，型号↔规格对照不可用，需回原始 slide 补。

【层级结构（相对排序，可信）】
VGPR 寄存器（≤256/线程）> LDS 共享内存（64KB/CU）> L1（32KB/CU）> L2（4MB/XCD，全卡 32MB）> Infinity Cache（256MB，内存侧、不参与一致性）> HBM
带宽：L2 ≈34TB/s（官方）→ Infinity 17TB/s（官方）→ HBM 5.3TB/s（官方）。延迟数字为约数，仅可用于排序。

【CDNA3 示例规格（192GB 那代）】
8 XCD × 38 活动 CU = 304 CU；每 CU 4 SIMD × 16 lane = 64 ALU；MFMA 矩阵核心每 SIMD 配 1 个。
HBM3 8 栈 192GB / 5.3TB/s；FP8 ≈5 PFLOPS。
代际峰值 FP8：CDNA3 5 → CDNA4 10 → 下一代 ~20 PFLOPS（厂商公布，口径未注明稠密/稀疏）。
内存代际：192GB 5.3TB/s → 432GB ~20TB/s。节奏：两年 → 年更，下一代 2026 H2。

【代际归属已按 AMD 官方代际表消解（2026-12-28）】
CDNA4 = Instinct MI350 系列（MI350X / MI355X）：HBM3E 288GB，峰值带宽 8TB/s，FP16/BF16 约 2.5 PFLOPS。字幕里"CDNA4 内存升至 432GB"是错的（跨代错配）。
CDNA5 = Instinct MI400 系列（MI455X，2026 H2）：HBM4 432GB，峰值带宽 23.3 TB/s（官方代际表），FP8 峰值 ~20 PFLOPS。
另有 MI325X（CDNA3.5）：HBM3E 256GB / 6TB/s。
引用必须带具体型号（MI350X / MI355X / MI455X），只写代际名不足为凭——同一份资料里「CDNA4」被跨代用过。

【带宽口径三分法（不可互换）】
23.3 TB/s — AMD 官方 CDNA 代际对比表「Memory Bandwidth (Peak)」栏，MI400 产品页同值 → 引用格式：CDNA5 峰值带宽 23.3 TB/s（官方代际表，as_of 2026-12-28）
~19.6 TB/s — 媒体报道值（如快科技描述 MI455X "带宽从 8TB/s 跃升至 19.6TB/s"；另有报道在 MI450 上用同值），属转述/早期传闻
~20 TB/s — 字幕口语取整，不能作精确规格
三者只能视为同一量级；正式笔记里若写 23.3，须加注：部分媒体报道 ~19.6 TB/s，字幕近似 ~20 TB/s，口径不一致，不宜混用。

【执行模型数字】
block ≤1024 线程；wavefront = 64 线程锁步（CDNA 64 / RDNA 32）；SIMD 16 lane → 一条指令 4 周期、每周期 16 线程。
CDNA3 每 CU 最多 32 个 wavefront 驻留 → 全卡 ~1200 SIMD ≈ 逼近 20,000 线程同时在飞。
因此块大小应恒为 64 的倍数。

【架构分野】
CDNA 无图形流水线，不能驱显，HBM，MFMA，64-wide wavefront。
RDNA 含光栅化/光追/显示输出，GDDR + 大 on-die cache，WMMA，32-wide。
同一份 HIP 源码、同一 ROCm 栈，选 gfx 目标即可跨两者编译。

【纪律】凡引用 PFLOPS/带宽，必须带 as_of + 精度口径 + 是否厂商公布值。讲师自述 latencies/register-LDS-L1 带宽是 rough numbers，不得作为断言。
[未验证] 19.6 TB/s 与 MI455X 型号名来自用户转述的媒体，本轮网络不通未自行核验。
