# GPU 常驻 attention 前向对照

这一轮让 Q、K、V、输出和中间结果都留在 GPU，比较普通、fused softmax、FlashAttention 三条路径。它回答的是：去掉每个算子的 CPU/GPU 往返，并提前准备显存以后，这三种实现各需要多长时间。

本实验独立于之前的 [完整调用对照](ATTENTION_FORWARD_BENCHMARK.md)。没有重写 MiniTorch 的 Tensor 存储，也没有接入训练。原 MiniTorch、教学版 CUDA 文件和历史实验结果保持原样。

## 三条路径

| 报告名称 | 计算方式 |
|---|---|
| `unfused` | 复用课程版矩阵乘法、逐元素操作和 reduction kernel；softmax 仍分成多个 kernel |
| `fused` | 使用同样的矩阵乘法、缩放和 mask，再调用 HW4 的 fused softmax kernel |
| `flash` | 调用已有 FP32 FlashAttention 的 device 接口，不生成完整分数矩阵 |

新文件 [attention_resident.cu](../src/attention_resident.cu) 将已有 CUDA kernel 接到一个预分配的执行计划上。创建计划时准备中间数组、causal mask、形状和步长等信息；执行前向时只启动 GPU 计算；结束后统一释放计划拥有的空间。普通和 fused 路径安全地原地复用分数矩阵空间，普通 softmax 的多个操作仍分别启动 kernel。

三条路径使用相同 FP32 Q/K/V、相同 causal 语义，均输出连续的 GPU `[B,H,N,D]`。普通和 fused 的矩阵乘法通过步长信息直接把原始连续 K 当作转置矩阵读取，不另外生成一份连续的 Kᵀ。不计 Q/K/V 投影、输出投影、head 合并、dropout、反向传播或完整训练。这里的 fused 指 softmax 融合，attention 前向内没有 LayerNorm。

这是课程 kernel 的独立 GPU 指针接口对照；矩阵乘法仍是课程实现，不是 cuBLAS 或其他生产级 attention baseline。PyTorch 用于准备数据、分配 GPU Tensor、计时和校验，不代替被测三条 CUDA 路径的计算。

## 计时和正确性

准备工作在计时外完成：生成输入、上传 Q/K/V、创建计划与分配显存、准备 CUDA events、预热。三条方法的正式前向调用内没有 CPU/GPU 数据传输、显存分配或同步。

报告分别保存两种时间，不能混在一起计算比值：

- **CUDA event 时间：**在同一 CUDA stream 上包住整条前向 kernel 序列，测量 GPU 时间线上的间隔，也可能包含 kernel 启动之间的空隙。它是整条计算序列的时间，不是某一个 kernel 的独立时间或各 kernel 时间的简单相加。
- **主机等待完成时间：**从主机记录起始 event，到等待结束 event 完成的耗时，包含 event 记录、主机调用与同步开销；仍不包含输入输出传输和显存分配。

每方法默认预热 3 次、正式测量 12 次。正式测量轮换三种方法的全部 6 种顺序，每种顺序使用两次。结果保留原始样本、中位数、最小值和最大值；较慢结果照常记录。

运行先执行 CPU 协议检查，再执行 GPU 数值检查和正式形状扫描。CPU 检查只验证测试脚本的控制流程、计时边界和报告规则，不证明 CUDA 算法正确。

GPU 预检查包括 9 项原生接口非法参数检查，以及 41 组输入的三路径数值检查：causal/非 causal、不同 head 维度、分块边界与非整块长度、相同分数、零 V、大 logits 和未来位置屏蔽。三条路径分别与显式 FP64 CPU attention 参考计算比较，并检查 Q/K/V 未被修改。一般输入使用 `atol=rtol=2e-4`，大 logits 用例使用 `atol=2e-3、rtol=2e-4`，没有根据运行结果动态放宽容差。

正式测速的 11 组形状同样各自计算 FP64 CPU 参考，每条路径在预热前和每次正式计时后验证输出；参考计算、输出下载和验证均在计时外。错误会停止后续测速并保留日志。

报告中的预分配 workspace 大小是本次执行计划持有的公共空间，不能当成三条方法各自的显存峰值。此轮没有测量每条路径独立的峰值显存。

## 默认形状

固定 8 个 head、每个 head 32 维、FP32、causal：

| Batch | 序列长度 N |
|---|---|
| 1 | 39、64、128、256、512、1024 |
| 128 | 39、64、128、256、512 |

总共 11 组。`[128,8,39,32]` 对应之前训练使用的 attention 尺寸，但这里使用固定种子的随机输入，并非真实训练激活。B128/N1024 不在默认扫描中；不能因为取消了 CPU 往返，就认为所有更大尺寸都能安全运行。

## 在 PSC 运行

**PSC 登录节点：**如果还没有 GPU 分配，由你亲自申请：

```bash
srun --partition=GPU-shared --gres=gpu:v100:1 --time=00:30:00 --pty bash
```

**进入 GPU 作业后：**切换项目、加载已使用的 CUDA module、激活项目环境并运行入口：

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
module load cuda/12.4.0
source .venv/bin/activate
bash experiments/run_attention_resident.sh
```

入口要求已有 `SLURM_JOB_ID`，不会申请 GPU。它自动保存源码和环境，编译独立的 `attention_resident.so`，运行 CPU 检查，再运行 GPU 正确性检查与 11 组测速。已有 FlashAttention 和 MiniTorch 的 `.so` 不会被这次编译覆盖。

编译目标是 V100 的 `sm_70`，保留 `compute_70` PTX；不启用 `--use_fast_math`。编译日志记录实际 nvcc 版本和命令。构建失败时保留上一次成功的 resident 库，入口立即停止，不会拿旧库继续测速。

## 查看结果

每次创建一个新目录，不覆盖旧实验：

```text
experiments/attention-resident-<UTC 时间>-<随机后缀>/
    context.json                 # Source, environment and command
    source/                      # Exact source snapshots
    build.log                    # Compiler output
    build-artifact/              # The tested shared library
    build-artifact.json          # Library hash and size
    preflight.log                # CPU protocol checks
    benchmark.log                # GPU checks and timing
    results/results.json         # Raw samples and numerical checks
    results/results.csv          # Result table
    results/results.md           # Readable result table
    *-exit-code.txt               # Stage exit codes
    *-tee-exit-code.txt           # Log-writing exit codes
    exit-code.txt                # Overall exit code
    completed.json               # Written only after final verification
```

只有最终显示 `PASS`、总退出码为 0，且 `results.json` 中全部 11 组通过，才能称这一轮完成。目录存在或打印报告路径不代表测试已完成。中途失败时检查对应阶段日志；未运行的形状不能算通过。

新旧表格的计时范围、输出布局和调用方式不同。可以分别展示“原 MiniTorch 完整调用”和“GPU 常驻计算”的结果，但不能把两个时间简单相减，就宣称差额全部是 CPU/GPU 传输。新实现还改变了中间空间的原地复用、mask 和元数据的预计算、Python 调度与输出整理；通过步长读取 K 的转置，也省去了旧 Python 矩阵乘法路径将转置视图转换成连续存储的步骤。新输出为 GPU `[B,H,N,D]`，旧输出为合并 head 后的 CPU `[B,N,H*D]`。此轮结果也不能直接称为 FlashAttention 论文加速比或完整训练加速比。

实现交付时，实际 GPU 正确性和性能结果仍待你运行后确认；没有预设哪条路径一定更快。
