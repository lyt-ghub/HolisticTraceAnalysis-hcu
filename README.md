# HolisticTraceAnalysis-hcu

[简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

HolisticTraceAnalysis-hcu is an HCU adaptation of Meta's
[Holistic Trace Analysis](https://github.com/facebookresearch/HolisticTraceAnalysis).
It analyzes saved PyTorch Profiler traces from training and inference. The HCU
adaptation adds editable Excel reports, training-stage and inference-phase
charts, and cross-stream wait analysis using DTK `hipprof` traces.

Start with [installation and the first Excel report](#installation-and-quick-start).

## Features

The original HTA analysis APIs remain available. Their names and the features
below follow upstream HTA terminology.

1. __Temporal Breakdown__ - Breakdown of time taken by the GPUs in terms of time spent in
   computation, communication, memory events, and idle time across all ranks.
1. __Kernel Breakdown__ - Finds kernels with the longest duration on each rank.
1. __Kernel Duration Distribution__ - Distribution of average time taken by longest kernels across
   different ranks.
1. __Idle Time Breakdown__ - Breakdown of GPU idle time into waiting for the host, waiting for
   another kernel or attribution to an unknown cause.
1. __Communication Computation Overlap__ - Calculate the percentage of time when communication
   overlaps computation.
1. __Frequent CUDA Kernel Patterns__ - Find the CUDA kernels most frequently launched by any given
   PyTorch or user defined operator.
1. __CUDA Kernel Launch Statistics__ - Distributions of GPU kernels with very small duration, large
   duration, and excessive launch time.
1. __Augmented Counters (Queue length, Memory bandwidth)__ - Augmented trace files which provide
   insights into memory bandwidth utilized and number of outstanding operations on each CUDA stream.
1. __Trace Comparison__ - A trace comparison tool to identify and visualize the differences between
   traces.
1. __CUPTI Counter Analysis__ - An experimental API to get GPU performance counters. By attributing
   performance measurements from kernels to PyTorch operators roofline analysis can be performed and
   kernels can be optimized.

## Installation and quick start

Use Python 3.10 or newer. The HCU trace collection examples use Linux with
DTK. On Windows, offline Excel export, critical-path trace export, and
frequent kernel sequence overlay export have been verified with saved traces.

### Setup a Conda environment (optional)

See [here](https://docs.conda.io/en/latest/miniconda.html) to install Miniconda.

Create the environment `env_name`
``` bash
conda create -n env_name python=3.12 pip
```

Activate the environment
``` bash
conda activate env_name
```

Deactivate the environment
``` bash
conda deactivate
```

### Install the HCU adaptation from source

```sh
git clone --recurse-submodules https://github.com/lyt-ghub/HolisticTraceAnalysis-hcu.git
cd HolisticTraceAnalysis-hcu
python -m pip install -e ".[excel]"
```

### Generate your first Excel report

```sh
python -m hta.excel_report ./trace ./report/hta.xlsx
```

Replace `./trace` with one saved PyTorch Profiler `.json` or `.json.gz` file, or
the directory containing the per-rank files from one run. Open `./report/hta.xlsx`
and start on the **图表** sheet. See [Excel report options](#export-an-excel-report-with-charts)
for training logs, throughput and comparing captures.

## Documentation

See the [upstream documentation](https://hta.readthedocs.io/en/latest/index.html)
for the original HTA analysis APIs.

## Usage

### Data Preparation
All traces collected from a job must reside in a unique folder.

### Analysis in a Jupyter notebook

Activate the Conda environment and launch a Jupyter notebook.
```
conda activate env_name
jupyter notebook
```

Import HTA, and create a `TraceAnalysis` object
``` python
from hta.trace_analysis import TraceAnalysis
analyzer = TraceAnalysis(trace_dir = "/path/to/folder/containing/the/traces")
```

#### Basic Usage

``` python
# Temporal breakdown
temporal_breakdown_df = analyzer.get_temporal_breakdown()

# Kernel breakdown
kernel_breakdown_df = analyzer.get_gpu_kernel_breakdown()

# Idle time breakdown
idle_time_df = analyzer.get_idle_time_breakdown()

# Communication computation overlap
comm_comp_overlap_df = analyzer.get_comm_comp_overlap()

# Frequent CUDA kernel patterns
from pathlib import Path

overlay_dir = Path("./report/overlays")
overlay_dir.mkdir(parents=True, exist_ok=True)
frequent_patterns_df = analyzer.get_frequent_cuda_kernel_sequences(
    operator_name="aten::linear", output_dir=str(overlay_dir)
)

# CUDA kernel launch statistics
cuda_launch_kernel_stats = analyzer.get_cuda_kernel_launch_stats()

# Memory bandwidth time series
memory_bw_series = analyzer.get_memory_bw_time_series()

# Memory bandwidth summary
memory_bw_summary = analyzer.get_memory_bw_summary()

# Queue length time series
ql_series = analyzer.get_queue_length_time_series()

# Queue length summary
ql_summary = analyzer.get_queue_length_summary()
```

For a detailed demo run the `trace_analysis_demo` and `trace_diff_demo` notebooks in the examples folder.
For the overlay example, use an operator present in the trace. HTA writes an
`overlaid_` trace with the original extension into the output directory.

#### Export an Excel report with charts

```sh
python -m hta.excel_report ./trace-a ./report/compare.xlsx --label baseline --compare ./trace-b --compare-label candidate
```

Pass a PyTorch Profiler `.json` or `.json.gz` file or a directory containing
one capture's per-rank traces. HTA analyzes the input and creates one workbook
with editable charts linked to the corresponding tables. It includes device
time, activity and stream idle breakdowns in milliseconds and percentages,
as well as communication overlap and AllReduce kernel counts by rank. The
chart sheet groups total duration, call counts, and mean and maximum single-call
durations for the same hotspot kernels. Use `--bucket-size` and
`--compare-bucket-size` to show the configured Megatron bucket thresholds in the
capture labels.

Training reports show per-step activity when the trace contains CPU-side
`ProfilerStep#N` markers. For stage charts, wrap the forward and loss computation,
backward pass, and optimizer step with `torch.profiler.record_function` using
the names below. These markers need to be recorded during trace collection.

| Model | Forward and loss | Backward | Optimizer step |
| --- | --- | --- | --- |
| BERT | `BERT.forward_and_loss` | `BERT.backward` | `BERT.optimizer` |
| ResNet50 | `ResNet50.forward` | `ResNet50.backward` | `ResNet50.optimizer` |

The **训练阶段明细** sheet reports the CPU marker span and the sum of the HCU
kernel durations matched to launches submitted within that span. The CPU and
HCU timings can overlap.

Pass `--training-log` with a Megatron text log, BERT DLLLogger JSON file, or
ResNet50 text training log from the first capture's run to include training loss
and available throughput. For ResNet50 throughput, the log's directory must also
have the same run's `capture.json` with `batch_size` and `train_images`.
HTA places the loss and throughput charts on the trace report's overview sheet.
Use `--throughput-log` to overlay measurements from a separate run of the same
framework, such as an unprofiled benchmark. Enable Megatron's `--log-throughput`
for per-HCU TFLOP/s. BERT throughput requires DLLLogger step records with
`training_step_sequences` and `training_step_seconds`.

For inference traces with recognized vLLM or SGLang CPU annotations, HTA
adds Prefill and Decode timing charts and a table with the original marker
names. These durations are the recorded annotation spans. Request latency
requires request timestamps.
The hotspot charts show up to eight kernels per
rank and preserve full names in the source sheet. Capture timestamps retain
fractional microseconds. The overlap rate is blank for ranks without measured
communication. To export the separate Megatron-style CPU/HCU operator table,
use `hta.megatron_profile` below.

#### Export Megatron profiler traces to Excel

```sh
python -m hta.megatron_analysis ./trace ./report
python -m hta.megatron_profile ./trace ./report/megatron_profile.xlsx
```

`hta.megatron_analysis` writes separate reports such as
`hcu_time_breakdown_by_rank.xlsx`, `hcu_kernel_hotspots_by_rank.xlsx`, and
`communication_compute_overlap_by_rank.csv`. Start with
`megatron_analysis_guide.md` in the output directory. Add `--compare ./trace-b`
to export `gradient_bucket_overlap_comparison.xlsx` and its CSV version.
`--label` and `--compare-label` set the names of the two captures.

Both commands accept one PyTorch Profiler Chrome trace (`.json` or `.json.gz`) or
a directory of traces from the training job. `hta.megatron_profile` writes one
worksheet per file with the Megatron profiler table headers. This workbook
includes all recorded CPU operator and runtime activities and HCU kernels,
copies, and sets in the trace window. Entries are grouped by name, event
category, and recorded input shapes.
Durations are numeric microseconds, and unrecorded input shapes are blank.

Timing is reconstructed from the trace. CPU totals include nested operations,
and CPU self time excludes their intervals. Device durations are also recorded
on their own rows. For CPU rows, linked device durations are attributed by
external ID or runtime correlation when the owner is unambiguous, and device
totals include nested operations. These figures can differ from the native
PyTorch Profiler text table.

#### Analyze HIP cross-stream waits on HCU

Capture the PyTorch Profiler trace and the DTK `hipprof` trace in the same
training run. Enable PyTorch Profiler in Megatron as usual and run the training
command under `hipprof`.

```sh
mkdir -p ./run
/opt/dtk/bin/hipprof --hip-trace --barrier --trace-args --follow-fork \
  --output-type 0 -o ./run/hipprof <megatron-training-command>
```

Generate one enriched trace per Rank and point `TraceAnalysis` to the directory
of enriched traces. Pass all JSON files if `hipprof` split the capture.

```sh
mkdir -p ./enriched
python -m hta.hip_sync ./trace/trace_rank0.json ./run/hipprof*.json ./enriched/trace_rank0.json
```

The command uses process and thread IDs, runtime correlation IDs, and
timestamps to verify matches. It pairs each wait with an explicit HIP event
record or a kernel launch that signals the event through `stopEvent`. A
zero-duration `hip_sync` marker uses the CPU wait submission time and links
the confirmed tasks for critical path analysis. The reported `added` count
includes `kernel_completion_waits`.

When DTK barriers show that a signal goes through a queue with no recorded
kernel or memory work and returns to the originating task queue, both API
calls count toward `round_trip_waits`. The graph keeps the existing order
on the originating queue. Waits with insufficient evidence remain unresolved.
On the tested HCU stack, PyTorch's synchronization option produced HIP API
calls without the event handles needed for these matches.

#### Advanced Usage

__Logging Level__

Logging level is set through a configuration file in HTA. The default logging level is set in
`hta/configs/logging.config` and can be changed in the `[logger_hta]` section of the file.
If needed, a different logging file can be configured to use by modifying
`hta/configs/trace_analyzer.json`.

#### Repo Map

```
├── examples                       # folder containing demo notebooks
│         ├── ...
├── hta
│         ├── analyzers            # core logic for each analysis
│         │       ├── ...
│         ├── common               # code common to multiple analysis
│         │       ├── ...
│         ├── configs              # config files
│         │       ├── ...
│         ├── trace_analysis.py    # entrypoint for TraceAnalysis API
│         ├── trace_diff.py        # entrypoint for TraceDiff API
│         └── utils                # utility files
│                 └── ...
├── scripts                        # generic tools for traces
│         └── ...
│── tests                          # unittests
│         └── ...
```

## Contributing

Report issues with the HCU adaptation and Excel reporting here. [HCU repository issues](https://github.com/lyt-ghub/HolisticTraceAnalysis-hcu/issues)

For the original HTA features, contact the upstream project. [Upstream issues](https://github.com/facebookresearch/HolisticTraceAnalysis/issues) · [Upstream contribution guide](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/main/CONTRIBUTING.md)

## Upstream HTA team

Upstream maintainers include [Xizhou Feng](https://github.com/fengxizhou), [Wei Sun](https://github.com/HugeEngine), [Chenguang Zhu](https://github.com/Chenguang-Zhu), [Yifan Liu](https://github.com/yifanliu112), [Louis Feng](https://github.com/louisfeng) and [Michael Au-Yeung](https://github.com/michaelay). Past contributors include [Brian Coutinho](https://github.com/briancoutinho), [Sung-Han Lin](https://github.com/sunghlin), and [Yuzhen Huang](https://github.com/Yuzhen11).

## License
Holistic Trace Analysis is licensed under the [MIT License](LICENSE).
