# 独立 FlashAttention 前向测试

这一版提供完整的前向 CUDA kernel、CPU/GPU 调用接口和数值对照脚本，保留教学文件 `src/flash_attention.cu`。它独立于现有 MiniTorch 后端，不需要先编译原来的三个共享库，也不会启动训练。

## 支持范围

| 项目 | 当前范围 |
|---|---|
| 输入 | 连续存储的 FP32 Q/K/V，形状均为 `[B, H, N, D]` |
| 输出 | 相同形状的 O，可选 `[B, H, N]` 的 log-sum-exp |
| 尺寸 | 正整数 B/H/N，`1 <= D <= 128`，允许非整块长度和奇数 D |
| mask | 无 mask，或包含对角线的 causal mask（key 位置不大于 query 位置） |
| 暂未实现 | dropout、反向传播、自动求导、MiniTorch 模型接入、不同 Q/K 长度 |

这是本项目自己的 FP32 SIMT 实现。计算融合在一个 kernel 中，使用共享 K/V 块、warp 内归约、寄存器中的 Q/累计输出和稳定在线 softmax，不生成全局 `N×N` 分数或概率矩阵。一个 block 固定一组 Q，再遍历 K/V 块；它采用论文的分块与在线合并原理，但执行安排不是逐行照搬原论文 Algorithm 1。

这不是官方 `flash-attn` 库，也没有宣称达到论文或其他成熟实现的性能。本版没有使用 Tensor Cores。数学依据见 [FlashAttention 论文 v2 §3.1](https://arxiv.org/html/2205.14135v2#S3.SS1)。

## 文件

| 文件 | 用途 |
|---|---|
| `src/flash_attention_forward.cu` | 完整前向实现及 C 接口 |
| `compile_flash_attention.sh` | 独立编译脚本 |
| `minitorch/cuda_kernels/flash_attention_forward.so` | 编译产物 |
| `experiments/test_flash_attention_forward.py` | 独立正确性测试及可选计时 |

构建脚本使用当前环境的 `nvcc`，生成 V100 的 `sm_70` 代码和 `compute_70` PTX，启用 C++17、`-O3`、行号信息与 PIC，不使用 `--use_fast_math`。先生成临时库，成功后原子替换目标库；编译失败时保留上一次的库。脚本不申请 GPU，编译本身不执行 kernel。编译选项见 [CUDA 12.4 NVCC 文档](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-compiler-driver-nvcc/index.html)。

## 在 PSC 运行

以下 GPU 申请命令由用户在 **PSC 登录节点**亲自执行；如果已经处于有效的 GPU 作业环境，直接使用当前作业，不重复申请：

```bash
srun --partition=GPU-shared --gres=gpu:v100:1 --time=00:20:00 --pty bash
```

分配成功后，在 **PSC GPU 作业环境**执行下面这一组命令。沿用项目现有 `.venv` 和已确认存在的 CUDA 模块，不重建环境。

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
module load cuda/12.4.0
source .venv/bin/activate

FA_RUN_DIR="$(mktemp -d experiments/flash-forward-$(date +%Y%m%d-%H%M%S)-XXXXXX)"
set -o pipefail

{
    git rev-parse HEAD
    git status --short --branch
    nvidia-smi
} > "$FA_RUN_DIR/context.log" 2>&1

bash compile_flash_attention.sh 2>&1 | tee "$FA_RUN_DIR/build.log" &&
python experiments/test_flash_attention_forward.py \
    --report "$FA_RUN_DIR/results.json" 2>&1 | tee "$FA_RUN_DIR/test.log"
```

编译失败时，`&&` 会阻止测试运行，避免误测上次的库。`pipefail` 保留编译或测试失败的状态；日志同时显示在终端并写入本次独立目录。`results.json` 使用新文件，已有报告不会被覆盖。以上测试脚本不导入 MiniTorch 或 PyCUDA，因此不用执行 `pytest` 收集原有测试。

测试通过后，退出当前交互式 GPU 作业时可运行 `exit`。

## 怎样判断结果

测试以独立的 **PyTorch CPU FP64 显式 attention** 为数值参考，分别检查 host/device 接口输出和 log-sum-exp。覆盖多 batch/head、causal、tile 边界、奇数 D、超过 1024 的序列、零输入、大分数、重复调用和非法参数等情况。具体用例和误差见 JSON。

- 测试脚本正常退出、最终报告 `status` 为 `passed`，才记为本次正确性测试通过。
- GPU 不可用、库不存在、CUDA 调用失败或数值不符，均返回非零退出状态，不能算跳过后通过。
- 编译成功只证明这份代码通过了本次编译；不能代替 GPU 正确性测试。
- 本次结果不代表反向传播、模型训练或长序列性能已经验证。

报告记录源码提交、工作区状态、相关文件与库的哈希、环境、每个用例的结果；运行前未提交的源码以文件哈希区分。保存 `context.log`、`build.log`、`test.log` 和 `results.json`，便于重现本次测试。

## 可选计时

正确性测试先完成后，可以在 **同一个 PSC GPU 作业环境**执行：

```bash
python experiments/test_flash_attention_forward.py --benchmark \
    --report "$FA_RUN_DIR/benchmark.json" 2>&1 | tee "$FA_RUN_DIR/benchmark.log"
```

这会重新执行正确性用例，再计时；默认预热 5 次、测量 20 次，计时输入为 `[1, 4, 256, 64]`。可通过 `--benchmark-length` 改变 N，通过 `--warmup` 和 `--repeats` 改变次数。

| 报告字段 | 计时范围 |
|---|---|
| `device_api_cuda_event_ms` | 预分配 GPU 输入/输出，使用同一 CUDA stream 的 events 计时，不包含 H2D/D2H 或输入输出分配 |
| `host_api_wall_ms` | CPU 数组接口的整体墙钟耗时，包含 GPU 分配、双向复制、计算、同步和释放 |

这是两种不同范围的耗时，不能直接混为 kernel 加速比。CUDA event 结果是 device 接口在 GPU 时间线上的耗时，可能包含启动间隙，不等同于 profiler 提取的纯 kernel 指令执行时间。这里没有测 HBM 流量或峰值显存，也不把相对不同框架的耗时差全部归因于 HBM/SRAM 优化。

## 验证状态

本文是运行说明，不预先声明 GPU 测试通过。编译与 GPU 运行的实际状态以对应运行目录中的日志和报告为准。AI 不执行 `git commit` 或 `git push`；是否归档到个人分支由用户亲自决定并执行。
