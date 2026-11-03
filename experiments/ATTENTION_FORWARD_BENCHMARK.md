# Attention 前向整体耗时对照

当前 `experiments/benchmark_attention_forward.py` 在同一次运行中比较三条路径：MiniTorch 普通 `self_attention`、现有 fused `self_attention` 和独立 FlashAttention host 接口。三条路径使用相同 CPU FP32 Q/K/V、相同 causal 语义，并返回连续 CPU `[B,N,H*D]` 数组。

**本轮三组对照已在 V100 上完成，11/11 个形状全部通过，整轮退出码为 0。** GPU 由用户申请并运行，助手核对结果后取回归档；没有运行新的训练或执行 commit/push。完整[三组结果表](attention-threeway-20261102T180604Z-hvAst5/summary.md)、[汇总 CSV](attention-threeway-20261102T180604Z-hvAst5/summary.csv)、[B1 原始报告](attention-threeway-20261102T180604Z-hvAst5/batch_1/results/results.json)和[B128 原始报告](attention-threeway-20261102T180604Z-hvAst5/batch_128/results/results.json)均已保存。

准备阶段曾遇到登录节点项目 Python 读取标准库超时，系统 Python 3.6 的辅助检查也有一项因缺少 `perf_counter_ns` 失败。这些历史失败保留。随后用户在计算节点 `v002` 使用项目 Python 3.12.14，30 项 CPU 检查在 1.044 秒内全部通过，见[预检查日志](attention-threeway-20261102T180604Z-hvAst5/preflight.log)，并成功完成以下 GPU 实验；这不代表此前登录节点问题已经修复。

## 最新三组结果

固定 H=8、D=32、FP32、causal，三种时间均为完整前向调用的中位数，单位为毫秒。每条路径预热 3 次、测量 12 次；六种执行顺序各出现两次。

| B | N | 普通 ms | Fused ms | Flash ms | 普通 / Fused | Fused / Flash |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 10.5595 | 8.1235 | 0.4764 | 1.300x | 17.051x |
| 1 | 64 | 11.2923 | 8.9624 | 0.5083 | 1.260x | 17.633x |
| 1 | 128 | 15.3999 | 12.0053 | 0.6090 | 1.283x | 19.714x |
| 1 | 256 | 36.1370 | 27.6087 | 0.8122 | 1.309x | 33.993x |
| 1 | 512 | 122.8875 | 92.1675 | 1.2250 | 1.333x | 75.239x |
| 1 | 1024 | 515.5404 | 404.5580 | 2.1348 | 1.274x | 189.505x |
| 128 | 39 | 122.0597 | 97.2202 | 6.5335 | 1.255x | 14.880x |
| 128 | 64 | 307.8062 | 246.4551 | 11.5859 | 1.249x | 21.272x |
| 128 | 128 | 1118.8104 | 904.7639 | 24.9886 | 1.237x | 36.207x |
| 128 | 256 | 4107.5746 | 3285.7519 | 52.4424 | 1.250x | 62.654x |
| 128 | 512 | 15345.5271 | 12107.2975 | 100.5854 | 1.267x | 120.368x |

按各行中位数计算，现有 fused 比普通路径减少约 19%–25% 的耗时。B128/N512 从普通的 15.346 秒降到 fused 的 12.107 秒，而 Flash 为 0.100585 秒：Flash 相对普通为 152.562x，相对 fused 为 120.368x。fused 有收益，但局部 softmax 融合未消除两次矩阵乘法、完整分数矩阵以及算子之间的传输和分配。本结果仍包含这些整体调用开销，没有分别量化每个因素的贡献；不能解释为纯 kernel 或训练的加速比。

11 个形状均通过输出一致性及输入未修改检查，每形状 13 轮验证（同一输入的首次与重复验证，共 143 轮，不是 143 组独立随机输入）。fused 对普通输出最大绝对误差为 `1.0132789611816406e-6`，Flash 对普通为 `1.1920928955078125e-6`，容差保持 `atol=rtol=2e-4`。已从原始样本复算中位数、范围、三个比值与执行顺序，JSON/CSV/汇总表一致。

保留测量波动：132 轮配对中，fused 有 4 轮慢于普通（B1/N39 与 B1/N256 各两轮），但每个形状的中位数都更快；Flash 在全部 132 轮都快于 fused。B128/N39 的 Flash 有一次 17.544262 ms，其余样本影响由中位数减弱；B128/N512 的 Flash 范围为 99.235–101.376 ms。当前结论来自本次作业，不是跨作业统计结论。

运行环境为作业 `50131454`、节点 `v002.ib.bridges2.psc.edu`、V100-SXM2-32GB、CUDA toolkit 12.4.99、驱动 580.178.04、Python 3.12.14、NumPy 2.3.5、torch 2.9.1+cu128。B1 记录跨度 UTC 18:06:06–18:07:45，B128 为 18:08:02–18:18:41；这些跨度包含初始化和校验，不是单次前向耗时。实际共享 primary context/stream 检查通过，普通 max reduction 来自 `minitorch.cuda_kernel_ops`。

原始 22 个文件（147240 字节）已从 PSC 按原路径保存到 Mac 并逐字节核对 SHA-256，包括源码快照、环境、日志、退出码和结果；CSV 保留原始换行。原始报告及源码快照未因本次说明更新而改写。此前两组实验的 171.186x 等结果仍在下文单独保留；本轮同时重新测量三种方法，节点、上下文设置和测量顺序有变化，不将两轮差异称为 CUDA 源码优化或退化。

## 本轮完整运行

入口 `bash experiments/run_attention_threeway.sh` 依次完成以下两个扫描，共 11 个形状，每个形状都重新测量三条路径：

| batch size | 序列长度 N | H | D |
|---:|---|---:|---:|
| 1 | 39、64、128、256、512、1024 | 8 | 32 |
| 128 | 39、64、128、256、512 | 8 | 32 |

B=128、N=39 覆盖此前训练真正使用的 attention 形状；输入仍是固定随机 Q/K/V，没有读取训练激活或重新训练。

在 **PSC 登录节点**，由用户申请一张 V100，预留 30 分钟：

```bash
srun --partition=GPU-shared --gres=gpu:v100:1 --time=00:30:00 --pty bash
```

进入 **PSC GPU 作业环境**后执行：

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
module load cuda/12.4.0
source .venv/bin/activate
bash experiments/run_attention_threeway.sh
```

入口固定使用该项目 `.venv/bin/python`，并要求已有 `SLURM_JOB_ID`。它创建全新 `experiments/attention-threeway-<UTC 时间戳>-<随机后缀>/`，先在当前节点执行限时 90 秒的 CPU 检查，保存 `preflight.log` 与退出码；检查失败或超时就停止，不启动测速。通过后保存源码快照、Git/工具链/GPU 信息，以及两个子目录 `batch_1/`、`batch_128/` 的原始报告、`run.log` 和退出码。任一组失败就停止，保留已完成结果与错误，不把剩余组视为通过。

两组都成功后，入口生成顶层 **`summary.md` 和 `summary.csv`**，合并实际测得的 11 行；不会将旧两组对照的时间拼进新表。顶层 `exit-code.txt` 为 0 且汇总和两份报告均通过，才算整轮成功。无需为本轮 Python 测速脚本的改动重新编译 CUDA；现有四份共享库仍需存在。

## 三条路径与计时范围

| 名称 | 实际调用 | 完整 N×N 分数矩阵 |
|---|---|---|
| `unfused` | `MultiHeadAttention.self_attention`，模块设置 `use_fused_kernel=False` | 生成 |
| `fused` | 同一现有方法，模块设置 `use_fused_kernel=True`，调用融合 softmax | 生成 |
| `flash` | FP32 FlashAttention host API，`with_lse=False` | 不生成 |

普通和 fused 路径沿用原实现，包括各自 mask、临时张量和 CPU/GPU 传输。这里的 fused 是已有 softmax 局部融合；它仍会物化完整分数矩阵，并未将中间数据全程留在 GPU。因此 `fused / flash` 也包含减少传输和分配的收益，不能全部解释为 FlashAttention 分块本身的加速。

三条路径的计时都从准备好的 CPU 输入开始，直到连续 CPU 输出已经可用。计时包含调用内分配、CPU/GPU 传输、attention 计算、causal mask、多头合并和结束同步；调用前同步在计时外。输入生成与包装、K 转置视图、模块初始化、正确性检查、预热、Q/K/V 与输出投影、dropout、autograd、backward 和训练均不计时。普通/fused 输出直接读取连续 CPU storage，避免 `to_numpy()` 额外触发 CUDA contiguous。

现有 fused 接口会调用 `torch.cuda.current_stream()`。本轮先正常导入 MiniTorch，再保留并压入同一 GPU 的 primary context，让三条路径都在该 context 下运行；PyTorch CUDA 与 stream 初始化在计时外完成。每个方法调用前后也在计时外通过 CUDA driver 检查当前 context 与 PyTorch stream 所属 context 是否一致；结束时同步，并释放本脚本压入的 context 引用。该互操作流程已在本轮覆盖的 GPU 用例中通过，实际 context/stream 信息保存在 JSON 报告中。此前两轮只使用 MiniTorch/PyCUDA 的 autoinit context，未调用 `torch.cuda`；新旧两轮的环境处理有区别，不把跨轮时间差称为 kernel 优化收益。现有 CUDA kernel 未因本轮准备而修改。

默认每条路径预热 **3 次**，正式测量 **12 次**。三条路径的六种执行顺序轮流出现，每种顺序执行两次，使每种方法在第一、第二、第三位置各出现四次，并平衡两两先后关系。`--repeats` 仍接受不少于 2 的自定义值；不是 6 的倍数时报告会标明顺序未完全平衡，推荐正式实验保留 12。

首次调用之后、每组三条路径测量之后，在计时外分别比较 `fused` 与 `unfused`、`flash` 与 `unfused`，并检查输入没有被修改。容差均为 `atol=2e-4`、`rtol=2e-4`；JSON 分别保存两项误差，也保存整体最大误差。这是对当前普通 FP32 路径的对照，不是再次执行独立 FP64 参考测试。某项不通过就停止，失败形状不输出任何加速比。

## 形状限制与单独运行

当前三组对照保留 `--suite train`、`--suite sweep` 和默认 `--suite all`：

| suite | 选中的形状 |
|---|---|
| `train` | `[128,8,39,32]`，名称为 `train_shape` |
| `sweep` | 默认 `[1,8,N,32]`，N=39、64、128、256、512、1024 |
| `all` | 上述训练形状和默认扫描，共 7 个形状 |

`--sweep-batch-size` 和 `--lengths` 只改变扫描部分，训练形状不变。B 与 N 必须是正 int32，长度不得重复。三组对照还会在导入 GPU 后端和创建结果目录前检查选中形状：

- 现有 fused launcher 只支持 `N <= 1024`。
- 其输入字节数使用有符号 int，要求 `B*H*N*N*4 <= 2^31-1`。
- 旧 kernel 的 grid 还要求 `B <= 65535` 和 `B*H <= 65535`；本轮选择的形状均满足。
- 因此 B=1/N=1024、B=128/N=512 可选；B=128/N=1024 的 4 GiB score 数组会超出该整数范围，直接拒绝。此前两组实验还因主机内存估算超额度而延期，两个原因分别保留，均不是已观察到 OOM。

在 **PSC 登录节点**可安全列出本轮形状，不导入 CUDA 后端：

```bash
cd /ocean/projects/cis260267p/cliu68/11868-final-project
.venv/bin/python -B experiments/benchmark_attention_forward.py \
    --suite sweep --sweep-batch-size 1 --lengths 39 64 128 256 512 1024 --list-cases
.venv/bin/python -B experiments/benchmark_attention_forward.py \
    --suite sweep --sweep-batch-size 128 --lengths 39 64 128 256 512 --list-cases
```

`python -B experiments/check_attention_benchmark.py` 可在 **Mac 或 PSC 登录节点**运行。它检查形状参数、三条路径的执行顺序、计时边界、输出报告、失败与中断处理，不导入 GPU 依赖；这些检查不代表 CUDA 数值验证或测速通过。

只测一组时，在 **PSC GPU 作业环境**使用新的输出目录，例如：

```bash
python -u -B experiments/benchmark_attention_forward.py --suite train \
    --output-dir experiments/attention-threeway-training-shape
```

已有目录会被拒绝。默认 seed 为 11111，同一用例名称的输入不随 suite 选择改变。`--library` 可指定另一份 FlashAttention 共享库，报告记录路径与哈希。原始报告的源码快照用于保存当时实现；不要从归档 `source/` 子目录直接启动快照，因为脚本的 ROOT 依赖所在位置。

## 阅读新报告

每个扫描生成 `results.json`、`results.csv` 和 `results.md`。完整入口另生成两组共用的 `summary.md`、`summary.csv`。三条路径的时间均是中位数毫秒；JSON 还保留全部原始 `samples_ms`、执行顺序、最小值、最大值、样本数、两项正确性比较、源码/共享库哈希和环境。

| 比值字段 | 分子 / 分母 | 大于 1 的含义 |
|---|---|---|
| `speedup_unfused_over_fused` | 普通 / fused | fused 更快 |
| `speedup_unfused_over_flash` | 普通 / FlashAttention | FlashAttention 更快 |
| `speedup_fused_over_flash` | fused / FlashAttention | FlashAttention 更快 |

比值小于 1 的结果也保留。只比较同一行的三种方法；观察长度趋势时固定 batch size。总报告 `status=passed`、所选形状全部通过并且退出码为 0，才记录为成功。未开始的形状为 `not_run`；缺库、GPU/context 不可用、数值不符、中断和部分样本均不算通过。

本实验没有测纯 kernel 时间、各方法峰值显存、反向或完整训练速度，不能将任何一项比值与之前训练的 3438 秒直接相乘。后续数据全程驻留 GPU 的对照是另一个阶段。

## 历史两组对照结果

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


## 历史 B=128 运行与延期记录

经用户授权，该轮已在作业 `50117343`（`v014`）完成 B=128、H=8、D=32，N=39、64、128、256、512 的扫描，每路径 3 次预热、10 组配对测量。[进程资源记录](attention-forward-b128-run-20261102T051131Z-1p4ek2/process-resources.txt)显示整个 Python 进程 wall time 为 **5 分 11.75 秒**，包含初始化、预热、校验与所有测量；进程峰值主机 RSS 为 **7537976 KiB，约 7.19 GiB**。这不是单次调用耗时，也不是各方法分别的峰值内存或 GPU 峰值显存。

本作业分配的主机内存为 22750 MiB，约 22.2 GiB。B=128、N=1024 时，一个 FP32 `[B,H,N,N]` 数组就占 4 GiB；根据普通路径同时存活的中间数组，主机内存峰值估算至少约 24 GiB，已经超过分配量。因此本轮没有选择 N=1024，在[延期记录](attention-forward-b128-run-20261102T051131Z-1p4ek2/deferred_cases.json)中标为 `not_run_memory_estimate`。这是源码分析后的资源选择，没有实际运行该形状，也不是已发生 OOM；GPU 的 32 GiB 显存不能替代主机内存。这是历史两组对照的延期原因。当前三组对照还受到上述 fused 接口整数范围限制，不能仅增加主机内存就直接运行该形状。
