# HolisticTraceAnalysis-hcu

[English](README.md)

HolisticTraceAnalysis-hcu 是 Meta 开源工具 Holistic Trace Analysis（HTA）的 HCU 适配版。它读取 PyTorch Profiler 保存的训练或推理 trace，离线汇总 HCU kernel 耗时、通信与计算的重叠时间以及执行流的空闲时间。本仓库增加了带可编辑图表的 Excel 报告，以及利用 DTK `hipprof` 记录分析 HCU 执行流之间等待关系的功能。[Meta 上游仓库](https://github.com/facebookresearch/HolisticTraceAnalysis)

## 安装与快速上手

需要 Python 3.10 或更新版本。采集 HCU trace 的示例使用装有 DTK 的 Linux 环境。已有 trace 时，可以在 Windows 上离线导出 Excel、带任务等待连线的 trace 和带高频 kernel 序列标记的 trace，这三项导出已验证。

如果使用 Conda，可以先创建并激活环境。

```sh
conda create -n env_name python=3.12 pip
conda activate env_name
```

克隆仓库并安装 Excel 导出依赖。

```sh
git clone --recurse-submodules https://github.com/lyt-ghub/HolisticTraceAnalysis-hcu.git
cd HolisticTraceAnalysis-hcu
python -m pip install -e ".[excel]"
```

将 `./trace` 替换为一个 PyTorch Profiler 导出的 `.json` 或 `.json.gz` 文件，或者替换为存放同一次运行各个 Rank 的 trace 目录。已有 trace 就可以直接运行。

```sh
python -m hta.excel_report ./trace ./report/hta.xlsx
```

打开 `./report/hta.xlsx`，从 **图表** 工作表开始。要加入损失、吞吐或对比两次采集，可使用下文的导出参数。[导出带图表的 Excel 报告](#导出带图表的-excel-报告)

## 导出带图表的 Excel 报告

工作簿中的图表引用同一文件内的数据表。首页按 Rank 汇总 HCU 计算、通信、内存操作和流空闲时间，展示通信与计算的重叠率以及 AllReduce 次数。重叠率以通信总时间为分母，表示有多少通信时间也在执行计算。没有可计时的通信时，重叠率留空。

热点图每个 Rank 最多展示 8 个 kernel，并针对同一组 kernel 展示累计耗时、调用次数、平均单次耗时和最长单次耗时。数据表保留完整 kernel 名称，汇总时保留微秒的小数部分。

### 训练阶段、损失和吞吐

trace 含有 CPU 线程上的 `ProfilerStep#N` 标记时，报告会标明采样了哪些训练步，并按步展示耗时。要生成前向、反向和优化器更新图表，采集时可用 `torch.profiler.record_function` 包裹相应代码，使用以下标记。

| 框架或模型 | 前向阶段 | 反向传播 | 优化器更新 |
| --- | --- | --- | --- |
| BERT | `BERT.forward_and_loss`（包含损失计算） | `BERT.backward` | `BERT.optimizer` |
| ResNet50 | `ResNet50.forward`（包含损失计算） | `ResNet50.backward` | `ResNet50.optimizer` |

**训练阶段明细** 分别记录 CPU 标记的持续时间，以及在该标记内由 CPU 提交并成功匹配到的 HCU kernel 耗时之和。CPU 和 HCU 可以同时工作，这两列应分别阅读。

```sh
python -m hta.excel_report ./trace ./report/hta.xlsx --training-log ./train.log
```

`--training-log` 接受同一次训练的 Megatron 文本日志、BERT DLLLogger JSON 或 ResNet50 文本日志。HTA 把可读取的损失值和训练吞吐绘制到同一工作簿的 **图表** 页。吞吐数据取决于日志内容。

| 框架或模型 | 逐步吞吐数据来源 |
| --- | --- |
| Megatron | 训练时开启 `--log-throughput`，读取日志中每卡的 `TFLOP/s/HCU`。 |
| BERT | DLLLogger 逐步记录需包含 `training_step_sequences` 和 `training_step_seconds`，用于计算序列/秒。 |
| ResNet50 | 日志同目录需有本次运行的 `capture.json`，提供 `batch_size` 和 `train_images`，用于计算图像/秒。 |

如需加入同一框架另一轮运行的逐步吞吐，例如关闭 Profiler 后的性能测试，可额外传入 `--throughput-log`。

### 推理阶段

当 trace 含有 HTA 可识别的 vLLM 或 SGLang CPU 标记时，报告会加入 Prefill 和 Decode 耗时图，并保留原始标记名。图中的耗时取自框架标记覆盖的时间。若要测量单条请求的响应延迟，还需要请求的时间戳。

### 对比两次采集

```sh
python -m hta.excel_report ./trace-a ./report/compare.xlsx --label baseline --compare ./trace-b --compare-label candidate
```

如果对比 Megatron 的两种梯度分桶配置，可以用 `--bucket-size` 和 `--compare-bucket-size` 在图表标签中注明各自的梯度元素数量。

## 导出 Megatron 明细

```sh
python -m hta.megatron_analysis ./trace ./report
python -m hta.megatron_profile ./trace ./report/megatron_profile.xlsx
```

两个命令均接受一个 PyTorch Profiler trace 文件或同一次训练的 trace 目录。先看 `hta.megatron_analysis` 在输出目录中生成的 `megatron_analysis_guide.md`，它列出了各明细文件的用途。

| 输出文件 | 适合查看的内容 |
| --- | --- |
| `hcu_time_breakdown_by_rank.xlsx` | 各 Rank 的计算、其他活动及空闲时间。 |
| `hcu_activity_time_by_type.xlsx` | 各 Rank 的计算、通信、内存操作以及重叠时间。 |
| `hcu_kernel_hotspots_by_rank.xlsx` | 按 Rank 和活动类型汇总累计耗时较高的 HCU kernel。 |
| `hcu_stream_idle_time_by_cause.xlsx` | 每条 HCU 执行流按原因汇总的空闲时长和占比。 |
| `hcu_stream_idle_gap_statistics.csv` | HCU 执行流的空档次数和时长分布。 |
| `communication_compute_overlap_by_rank.csv` | 各 Rank 的通信与计算重叠率。 |

给 `hta.megatron_analysis` 加上 `--compare ./trace-b` 可额外导出 `gradient_bucket_overlap_comparison.xlsx` 和对应 CSV。用 `--label` 和 `--compare-label` 为两份 trace 指定不同的名称。

`hta.megatron_profile` 单独生成 `megatron_profile.xlsx`，每个输入文件对应一个工作表。它按名称、事件类别和已记录的输入形状汇总采样窗口内的 CPU 算子、运行时调用、HCU kernel、内存拷贝和内存设置事件，耗时单位为微秒。

CPU 总耗时包含嵌套调用，CPU 自身耗时扣除嵌套调用占用的时间。HCU 耗时有独立的行，能够通过外部 ID 或运行时关联 ID 唯一匹配的 HCU 事件也会归入相应 CPU 算子。报告从 trace 重算耗时，因此数值可能与 PyTorch Profiler 的文本表不同。

## 分析 HCU 执行流之间的等待关系

要分析 HCU 上一条执行流等待另一条执行流上的任务完成的情况，在**同一次训练运行**中同时采集 PyTorch Profiler trace 和 DTK `hipprof` trace。像平常一样开启 Megatron 的 PyTorch Profiler，然后用 `hipprof` 启动训练。将示例中的占位命令换成实际训练命令。

```sh
mkdir -p ./run
/opt/dtk/bin/hipprof --hip-trace --barrier --trace-args --follow-fork \
  --output-type 0 -o ./run/hipprof <megatron-training-command>
```

为每个 Rank 生成一份补充了等待关系的 trace。如果 `hipprof` 生成多个 JSON 文件，要一起传入。然后让 `TraceAnalysis` 读取补充后的 trace 所在目录。

```sh
mkdir -p ./enriched
python -m hta.hip_sync ./trace/trace_rank0.json ./run/hipprof*.json ./enriched/trace_rank0.json
```

HTA 根据进程和线程 ID、运行时关联 ID 及时间戳核验记录，再把等待操作与对应的 HIP 事件记录或通过 `stopEvent` 发出完成信号的 kernel 配对。确认后生成 `hip_sync` 标记，用于把有先后等待关系的任务连起来。`kernel_completion_waits` 已计入 `added`。

如果信号经过一条没有记录到 kernel 或内存操作的执行流后返回原执行流，两个 API 调用计入 `round_trip_waits`，分析中沿用原执行流的任务顺序。缺少事件句柄等配对依据的等待仍会标为未配对。在已验证的 HCU 环境中，只启用 PyTorch 的同步采集选项时，记录的 HIP 调用缺少配对所需的事件句柄。

## Python API 和 Jupyter 示例

Python 接口保留上游 HTA 的命名。常用分析包括 HCU 耗时分布、热点 kernel 和耗时分布、流空闲原因、通信与计算重叠、kernel 启动耗时和高频序列、内存带宽和流队列长度。上游还提供 trace 对比及实验性的 CUPTI 计数器分析，后者需要 CUDA 计数器数据。[上游 API 文档](https://hta.readthedocs.io/en/latest/index.html)

```python
from pathlib import Path

from hta.trace_analysis import TraceAnalysis

analyzer = TraceAnalysis(trace_dir="./trace")

temporal_breakdown = analyzer.get_temporal_breakdown()
kernel_breakdown = analyzer.get_gpu_kernel_breakdown()
idle_time = analyzer.get_idle_time_breakdown()
comm_comp_overlap = analyzer.get_comm_comp_overlap()
launch_stats = analyzer.get_cuda_kernel_launch_stats()
memory_bw_series = analyzer.get_memory_bw_time_series()
memory_bw_summary = analyzer.get_memory_bw_summary()
queue_length_series = analyzer.get_queue_length_time_series()
queue_length_summary = analyzer.get_queue_length_summary()

overlay_dir = Path("./report/overlays")
overlay_dir.mkdir(parents=True, exist_ok=True)
frequent_sequences = analyzer.get_frequent_cuda_kernel_sequences(
    operator_name="aten::linear", output_dir=str(overlay_dir)
)
```

将 `aten::linear` 换成 trace 中实际出现的算子。HTA 会生成以 `overlaid_` 开头、保留原扩展名的带标记 trace。已安装 Jupyter 时，可运行 `jupyter notebook`，查看 `examples/` 下的 `trace_analysis_demo` 和 `trace_diff_demo`。

## 代码与配置

| 路径 | 用途 |
| --- | --- |
| `hta/trace_analysis.py` | 单次 trace 分析的 Python 接口。 |
| `hta/trace_diff.py` | 对比两次 trace 的 Python 接口。 |
| `hta/analyzers/` | 耗时、重叠、空闲和高频 kernel 等分析逻辑。 |
| `hta/excel_report.py` | 带图表的 Excel 报告入口。 |
| `hta/megatron_analysis.py`、`hta/megatron_profile.py` | Megatron 明细报告入口。 |
| `hta/hip_sync.py` | 补充 HCU 执行流之间的等待关系。 |
| `examples/`、`tests/` | 示例和测试。 |

在 `hta/configs/logging.config` 的 `[logger_hta]` 节中调整日志级别。可通过 `hta/configs/trace_analyzer.json` 指定另一份日志配置。

## 反馈与许可证

HCU 适配和 Excel 报告问题可在本仓库反馈。[本仓库 Issues](https://github.com/lyt-ghub/HolisticTraceAnalysis-hcu/issues)

上游功能问题可提交给 Meta HTA 项目。英文 README 保留了上游维护者和贡献者名单。[上游 Issues](https://github.com/facebookresearch/HolisticTraceAnalysis/issues) · [上游贡献指南](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/CONTRIBUTING.md)

本项目采用 MIT 许可证。[LICENSE](LICENSE)
