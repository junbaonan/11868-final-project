# Attention 前向实验：关键结论

本项目先比较包含 CPU/GPU 传输和分配的完整调用，再比较数据常驻 GPU 的前向计算。两轮都使用课程普通 attention、HW4 fused softmax attention 和项目自实现的 FP32 FlashAttention。

本轮主要发现：在排除计时内 CPU/GPU 传输和显存分配后，FlashAttention 对课程普通/fused 实现仍有明显优势；此前完整调用的一百多倍收益，不能解释成纯 GPU 计算或单项 IO 优化收益。

证据来自 [GPU 常驻结果](attention-resident-20261102T203321Z-RfwCof/results/results.json) 和 [此前三组完整调用结果](attention-threeway-20261102T180604Z-hvAst5/summary.md)。完整配置、11 行结果和复现步骤见 [GPU 常驻实验说明](ATTENTION_RESIDENT_BENCHMARK.md)。

## 1. 加速比必须同时说明测了什么

固定 B=128、H=8、N=512、D=32、FP32、causal：

| 实验范围 | 普通 ms | fused ms | Flash ms | 普通/Flash |
|---|---:|---:|---:|---:|
| 原 MiniTorch 完整调用 | 15345.5271 | 12107.2975 | 100.5854 | 152.56x |
| GPU 常驻前向序列 | 164.3965 | 89.9185 | 7.4993 | 21.92x |

完整调用包含分配、CPU/GPU 传输、mask 准备和输出整理；GPU 常驻版本提前准备输入和工作空间，用 CUDA events 测量前向序列。两个比值分别描述不同接口和计时范围，都保留为项目结果。

这不是只改一个变量的消融实验：新版本还复用了中间空间、预计算 mask 和元数据、通过步长读取 K 的转置、减少 Python 调度，并返回 GPU `[B,H,N,D]`，旧版本返回合并 head 后的 CPU `[B,N,H*D]`。两轮运行节点和上下文设置也不同。因此不能把两行时间相减后全部归为 CPU/GPU 传输成本。

## 2. 数据常驻 GPU 后，Flash 的优势仍然存在

同一轮 GPU 常驻实验，H=8、D=32、FP32、causal，使用 12 次样本的中位数：

| B | N | 普通 ms | fused ms | Flash ms | 普通/Flash | fused/Flash |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 39 | 1.3865 | 1.1182 | 0.1208 | 11.47x | 9.25x |
| 128 | 512 | 164.3965 | 89.9185 | 7.4993 | 21.92x | 11.99x |
| 1 | 1024 | 4.9741 | 3.3039 | 0.3021 | 16.47x | 10.94x |

11 组形状中，Flash 相对普通为 7.13–21.92x，相对 fused 为 5.04–11.99x。B128/N39 对应此前训练使用的 attention 尺寸，但本实验使用随机输入，只测核心前向，不能直接推导整个模型的训练加速。

这些结果说明，本项目 Flash 的收益不仅依赖于避免旧后端的 CPU/GPU 往返。它们仍是对课程实现的结果，不能推广为相对 cuBLAS、PyTorch 高性能 attention 或官方 FlashAttention 实现的结论。

## 3. 局部 softmax 融合有效，完整 attention 的组织方式也重要

在 B128/N512 上，HW4 softmax 融合把普通路径的 164.40 ms 降到 89.92 ms，约减少 45.30% 时间；Flash 进一步降到 7.50 ms。

从实现可以解释这种差别：普通路径分多个 kernel 处理完整分数矩阵；fused 合并 softmax 内的操作，但仍生成完整分数矩阵；Flash 分块计算并在线累计输出，避免在全局显存中保存完整分数矩阵。

剩余加速仍不能全部称为 HBM/SRAM IO 收益。三条路径的 kernel 数量、线程组织和访存方式不同；当前 causal Flash 还跳过完全位于未来的 K/V 块，而普通/fused 先算完整 QKᵀ，再加 mask。以上是源码能确认的结构差异，本轮没有 profiler 数据来量化各项贡献。

## 4. 加速比随形状变化，不能当作常数

固定 B=128 时，普通/Flash 在 N=128、256、512 上分别约为 15.05x、19.76x、21.92x，长序列下优势更明显。但 N=39 的 11.47x 到 N=64 会下降至 10.37x，所以不能声称加速比在所有尺寸上都单调增加。

Flash 在 N=256 到 N=512 时，耗时从 2.0429 ms 增加到 7.4993 ms，约为 3.67 倍。分块和在线 softmax 减少中间存储及读写，并不把稠密 attention 的计算量变成线性；这几组时间也不能用来严格拟合复杂度。

## 5. 小尺寸下，CPU 调用和等待开销值得单独记录

B1/N39 的 GPU 时间为普通 0.109568 ms、Flash 0.015360 ms，对应 7.13x；主机记录 event、调用并等待完成的时间为普通 0.1201135 ms、Flash 0.026342 ms，对应 4.56x。

这说明很短的 GPU 计算中，调用和计时本身的开销会影响使用者看到的收益。报告保留两种时间，各自计算比值。GPU event 时间是整条前向序列在 GPU 时间线上的间隔，可能包含启动间隙，不是各 kernel 独立执行时间的简单相加。

## 6. 性能结论有正确性检查支持，也有明确边界

本轮在 V100-SXM2-32GB 上完成 30 项 CPU 协议检查、9 项原生接口非法参数检查、41 组 GPU 边界/特殊输入检查和 11 组测速。三条路径分别对照独立的分块 FP64 CPU 参考，不只是相互比较。测速输入上的最大绝对误差不超过 1.50e-6；边界用例最大误差为 3.8524e-5，均通过事先设定的容差。

每形状每方法正式测量 12 次，六种执行顺序各两次；所有 132 轮配对均为 Flash < fused < 普通，原始样本和波动全部保留。552 次输出检查包含重复输入，不代表 552 组独立随机输入。这是单次作业的结果，尚未完成跨作业重复统计。

目前证据只覆盖这些输入上的 FP32 前向。没有测量每条路径独立的显存峰值，没有验证 Flash 反向、完整模型训练或生产级 baseline；公共 workspace 字节数不能当成 Flash 自身的显存需求。后续若要进一步归因或推广，应补充更强的 GPU 常驻 baseline、分阶段 profiling、独立显存测量，以及反向与训练验证。

## 结果与复现材料

- [完整结果表](attention-resident-20261102T203321Z-RfwCof/results/results.md)、[原始样本及误差](attention-resident-20261102T203321Z-RfwCof/results/results.json)、[CSV](attention-resident-20261102T203321Z-RfwCof/results/results.csv)。
- [环境、源码哈希和运行命令](attention-resident-20261102T203321Z-RfwCof/context.json)、[构建日志](attention-resident-20261102T203321Z-RfwCof/build.log)、[测试库哈希](attention-resident-20261102T203321Z-RfwCof/build-artifact.json)。
- [一键运行入口](run_attention_resident.sh)、[CUDA 接口](../src/attention_resident.cu)、[测速脚本](benchmark_attention_resident.py)、[CPU 协议检查](check_attention_resident.py)。

源码、报告、日志和构建记录纳入 Git。运行生成的 `.so` 保留在 PSC 和本地原始归档中，由构建记录中的 SHA-256 标识；Git 不保存该编译产物。重跑时由入口重新编译，原始报告和源码快照保持不变。
