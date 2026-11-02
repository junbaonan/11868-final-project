# Attention 前向整体耗时对照

`experiments/benchmark_attention_forward.py` 比较现有 MiniTorch 普通 `self_attention` 路径与独立 FlashAttention host 接口。两边使用同一组 CPU FP32 Q/K/V，均执行 causal attention，并返回合并多头后的 CPU NumPy 数组，形状为 `[B, N, H*D]`。

此前 FlashAttention 的 27/27 GPU 数值用例已通过；首轮新旧路径配对测速也已在 V100 上完成，7/7 组通过。原始[结果表](attention-forward-run-20261101-234825-YsX5UN/results/results.md)、[详细报告](attention-forward-run-20261101-234825-YsX5UN/results/results.json)和[运行日志](attention-forward-run-20261101-234825-YsX5UN/run.log)已归档。结果针对本项目现有 MiniTorch 普通路径的完整前向调用，不代表纯 kernel 或整轮训练加速。本文提供重现方法，后续运行以各自新报告为准。

固定 B=128 的第二轮扫描也已完成，5/5 组通过，退出码为 0；见该轮[结果表](attention-forward-b128-run-20261102T051131Z-1p4ek2/results/results.md)、[详细报告](attention-forward-b128-run-20261102T051131Z-1p4ek2/results/results.json)和[运行日志](attention-forward-b128-run-20261102T051131Z-1p4ek2/run.log)。两轮均归档了与各自报告哈希一致的 benchmark 源码快照：[首轮](attention-forward-run-20261101-234825-YsX5UN/source/benchmark_attention_forward.py)、[B=128 扫描](attention-forward-b128-run-20261102T051131Z-1p4ek2/source/benchmark_attention_forward.py)。

## 已归档的长度扫描

两组均为 H=8、D=32、causal=True。下表是完整前向调用的中位数，单位为毫秒；比值为普通路径中位数除以 FlashAttention 中位数。B=1 来自首轮，B=128 来自第二轮。

| N | B=1 普通 → Flash（ms） | B=1 比值 | B=128 普通 → Flash（ms） | B=128 比值 |
|---:|---:|---:|---:|---:|
| 39 | 9.643 → 0.460 | 20.977x | 120.016 → 5.453 | 22.011x |
| 64 | 10.588 → 0.496 | 21.331x | 293.525 → 11.019 | 26.638x |
| 128 | 14.589 → 0.595 | 24.521x | 1076.788 → 22.081 | 48.765x |
| 256 | 33.434 → 0.804 | 41.595x | 3913.567 → 42.935 | 91.151x |
| 512 | 123.336 → 1.363 | 90.480x | 14916.137 → 87.134 | 171.186x |
| 1024 | 499.666 → 2.146 | 232.822x | 未运行：主机内存估算超限 | — |

首轮还单独测了 `[128,8,39,32]` 的 `train_shape`，结果为 **124.928 → 6.532 ms，19.126x**；第二轮同形状的 `batch_128_length_39` 为 **120.016 → 5.453 ms，22.011x**。两者分别保留，没有合并样本或只选较快结果。两轮该用例的随机种子不同（305825836 与 1838300920），CUDA 源码与 Flash 共享库哈希相同；这不是一次 kernel 优化前后的比较。

B=128 扫描的 50 对测量均为 Flash 更快，最大输出绝对差为 `1.1920928955078125e-6`。报告记录普通路径的 max reduction 来自 `minitorch.cuda_kernel_ops`。这些结果只支持相对于本项目当前完整调用路径的结论，不能泛化为纯 kernel、其他 attention 实现或整轮训练的加速比。

## 测什么

| 项目 | 范围 |
|---|---|
| 普通路径 | `MultiHeadAttention.self_attention`，`use_fused_kernel=False` |
| FlashAttention 路径 | FP32 CUDA host 接口，关闭可选 LSE 输出 |
| 计时 | Python 墙钟耗时，包含调用内的分配、CPU/GPU 传输、计算、同步和输出合并 |
| causal mask | 两边语义一致；普通路径每次创建 mask 的开销计入耗时 |
| 计时外 | 固定输入生成、输入类型包装、K 转置视图、模块初始化、正确性对照和预热 |
| 不包含 | Q/K/V 投影、输出投影、dropout、自动求导、反向传播和训练 |

普通路径预先准备不需要梯度的 MiniTorch Q/kT/V，FlashAttention 预先准备连续 NumPy Q/K/V，数据值一致。普通路径在 `self_attention` 内完成输出合并；新路径的 `[B,H,N,D]` 转置、连续化及多头合并也计入耗时。两边复用 MiniTorch/PyCUDA 的当前 CUDA context，不调用 `torch.cuda` 创建另一个 context；每次调用前后同步，结束时已有 CPU 输出，结束同步的开销计入耗时。

这是 attention 前向整体调用的比较。普通后端的多个算子可能反复分配与传输，新实现将 attention 融合成一次调用；耗时差包含这些因素，不能全部归因于 kernel 本身或 HBM/SRAM 优化。本实验不测纯 kernel 时间或峰值显存，也不能用它与之前整轮训练的 3438 秒直接计算加速比。

默认每条路径预热 3 次，再进行 10 组配对测量，并交替先运行普通路径或 FlashAttention，减少固定执行顺序的影响。正式测量前，以及每组配对测量后，都在计时外检查输出一致性和输入未被改动。对照使用当前普通 FP32 路径，`atol=2e-4`、`rtol=2e-4`；这不是再次执行独立 FP64 参考测试。

| suite | 用例 | `[B, H, N, D]` |
|---|---|---|
| `train` | `train_shape`，此前训练中的 attention 形状 | `[128, 8, 39, 32]` |
| `sweep` | `length_39` 等，固定 batch/head/head dimension，改变长度 | 默认 `[1, 8, N, 32]`，N 为 39、64、128、256、512、1024 |
| `all` | 上述全部用例，默认选择 | 默认共 7 个形状 |

`train_shape` 使用固定随机 Q/K/V，复用训练形状；它没有重跑模型或读取训练中间激活。默认长度扫描固定 B=1，不能与 B=128 的训练形状之间的差异单独归因为 N 的影响。

`--sweep-batch-size` 修改扫描组的 B，默认 1；`--lengths` 指定扫描长度及执行顺序，默认 `39 64 128 256 512 1024`。B 和 N 必须为正 int32，长度不能重复。这两个选项只改变 `sweep` 部分，`train_shape` 保持 `[128,8,39,32]`；B=128 的扫描用例名为 `batch_128_length_39` 等。

## 固定 B=128 的扩展

经用户授权，该轮已在作业 `50117343`（`v014`）完成 B=128、H=8、D=32，N=39、64、128、256、512 的扫描，每路径 3 次预热、10 组配对测量。[进程资源记录](attention-forward-b128-run-20261102T051131Z-1p4ek2/process-resources.txt)显示整个 Python 进程 wall time 为 **5 分 11.75 秒**，包含初始化、预热、校验与所有测量；进程峰值主机 RSS 为 **7537976 KiB，约 7.19 GiB**。这不是单次调用耗时，也不是各方法分别的峰值内存或 GPU 峰值显存。

本作业分配的主机内存为 22750 MiB，约 22.2 GiB。B=128、N=1024 时，一个 FP32 `[B,H,N,N]` 数组就占 4 GiB；根据普通路径同时存活的中间数组，主机内存峰值估算至少约 24 GiB，已经超过分配量。因此本轮没有选择 N=1024，在[延期记录](attention-forward-b128-run-20261102T051131Z-1p4ek2/deferred_cases.json)中标为 `not_run_memory_estimate`。这是源码分析后的资源选择，没有实际运行该形状，也不是已发生 OOM；GPU 的 32 GiB 显存不能替代主机内存。脚本仍支持选择 N=1024，后续需在合适的内存分配下验证。

在 **PSC 登录节点**可先查看本轮形状，不启动 GPU：

```bash
python experiments/benchmark_attention_forward.py --suite sweep \
    --sweep-batch-size 128 --lengths 39 64 128 256 512 --list-cases
```

在 **已获授权的 PSC GPU 作业环境**复现本轮配置：

```bash
ATTN_B128_RUN_DIR="$(mktemp -d experiments/attention-forward-b128-$(date +%Y%m%d-%H%M%S)-XXXXXX)"
set -o pipefail
python experiments/benchmark_attention_forward.py --suite sweep \
    --sweep-batch-size 128 --lengths 39 64 128 256 512 \
    --warmup 3 --repeats 10 --output-dir "$ATTN_B128_RUN_DIR/results" \
    2>&1 | tee "$ATTN_B128_RUN_DIR/run.log"
```

以上命令沿用下方的项目目录、CUDA 模块和 `.venv` 设置。历史作业号只用于标识本轮，不能假设以后仍有效。

## 在 PSC 运行

先保证新脚本已在 PSC 项目目录中。它依赖现有环境，以及 `minitorch/cuda_kernels/` 下已编译的 `combine.so`、`softmax_kernel.so`、`layernorm_kernel.so` 和 `flash_attention_forward.so`。前三个库是 MiniTorch 导入所需，最后一个是新前向实现。

在 **PSC 登录节点**可以安全查看用例；此模式不导入 GPU 后端，不申请 GPU：

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
source .venv/bin/activate
python experiments/benchmark_attention_forward.py --list-cases
```

实际测速需要 **PSC GPU 作业环境**。若当前没有有效 GPU 分配，由用户在 **PSC 登录节点**亲自执行：

```bash
srun --partition=GPU-shared --gres=gpu:v100:1 --time=00:20:00 --pty bash
```

分配成功后，在 **PSC GPU 作业环境**执行：

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
module load cuda/12.4.0
source .venv/bin/activate

ATTN_RUN_DIR="$(mktemp -d experiments/attention-forward-run-$(date +%Y%m%d-%H%M%S)-XXXXXX)"
set -o pipefail
python experiments/benchmark_attention_forward.py --suite all \
    --output-dir "$ATTN_RUN_DIR/results" 2>&1 | tee "$ATTN_RUN_DIR/run.log"
```

这组命令为本次运行建立独立目录，把终端输出也保存为 `run.log`，结果放在其 `results/` 子目录。`pipefail` 保留程序的失败退出状态。若不传 `--output-dir`，脚本默认创建 `experiments/attention-forward-benchmark-<UTC 时间戳>/`，终端会显示位置。只测训练形状可用 `--suite train`，只做长度扫描可用 `--suite sweep`。如需指定结果位置，使用尚不存在的新目录：

```bash
python experiments/benchmark_attention_forward.py --suite all \
    --output-dir experiments/attention-forward-my-run
```

已有目录不会被覆盖。`--warmup` 至少为 1，`--repeats` 至少为 2；默认 `--seed 11111`，同一用例的输入不随 suite 选择改变。`--library` 可指定另一份 FlashAttention 共享库，报告会记录其路径及哈希。不要在登录节点直接执行测速模式：MiniTorch 的 CUDA 后端导入会初始化 GPU。

`python -B experiments/check_attention_benchmark.py` 可以在 Mac 或 PSC 登录节点运行。它包含 20 项 CPU 检查，覆盖自定义 B/长度、计时顺序、报告和失败处理，不导入 GPU 依赖，不产生真实性能结果。

## 阅读报告

每次运行生成 `results.json`、`results.csv` 和 `results.md`。先看 Markdown 表格，再用 JSON 核对原始 `samples_ms`、执行顺序 `measurement_order`、`correctness`、`sweep_batch_size`/`sweep_lengths`、环境及源码/库哈希；CSV 方便后续画图。新报告的 `baseline_max_reduce_module` 记录普通路径实际选择的 max reduction 模块，不能笼统假定所有普通算子都在 GPU 执行。保留失败、较慢和无明显提升的结果。

表格的耗时是每条路径各次测量的中位数，单位为毫秒；JSON 还保存最小值、最大值和样本数。`speedup_unfused_over_flash` 为“普通路径中位数 / FlashAttention 中位数”，大于 1 表示新路径更快，小于 1 表示新路径更慢。只比较同一形状下的两条路径，并查看重复样本的波动，避免只选最快的一次。

只有退出码为 0、总报告 `status=passed` 且所选用例全部通过，才记录为本次测速成功。某用例失败会停止后续测量，保留已取得的样本与错误；未开始的用例标为 `not_run`，失败用例不输出加速比。缺库、GPU 不可用、数值不符或中途失败都不能当作通过。GPU 由用户申请；AI 不执行 `git commit` 或 `git push`。
