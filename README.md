# Program Profiling

**Program Profiling** 是一个可复现、可参数化、可观测的 **program 生命流生成器**：它让真实 LLM 进行推理，同时用可控的假工具产生工作流，从而在不同并发度、不同“性格”、不同上下文长度的合成 program 负载上测试推理服务与控制面。

> 旧称 **Harness** 自此统一改称 **Program Profiling**。为兼容已有事件流、字段名与脚本，包内仍保留 `harness-events/v3`、`harness_version` 等旧标识；详见[命名与兼容](#命名与兼容)。

## 目录

- [它是什么、解决什么问题](#它是什么解决什么问题)
- [核心概念与边界](#核心概念与边界)
- [安装](#安装)
- [五分钟上手](#五分钟上手)
- [命令参考](#命令参考)
- [旋钮：能构造什么、如何改](#旋钮能构造什么如何改)
- [内置负载与参考数据](#内置负载与参考数据)
- [输出与事件模型](#输出与事件模型)
- [真实推理服务与自定义负载](#真实推理服务与自定义负载)
- [基准套件与自动化验证](#基准套件与自动化验证)
- [项目结构](#项目结构)
- [边界与诚实结论](#边界与诚实结论)
- [命名与兼容](#命名与兼容)
- [许可证](#许可证)

## 它是什么、解决什么问题

Agent 推理面对的不是单条请求，而是一整条 **program 生命流**：模型多轮推理、调用工具、等待工具返回、上下文逐轮增长，多个任务以不同到达方式同时运行。评估推理服务或控制面（RTC、MORI、KV 卸载、调度策略）时，常见的三类手段各有盲区：

| 手段 | 能拿到什么 | 局限 |
|---|---|---|
| 真实 Agent trace 回放 | 真实系统的一次观测 | 不能改任务、工具时长、上下文、失败率，无法做敏感性分析与反事实对照 |
| 单请求推理 benchmark | 单请求时延/吞吐 | 看不到多轮结构、工具耗时、上下文增长与程序间交错 |
| 纯合成 sleep 脚本 | 便宜的负载压力 | 没有真实 token、真实模型决策与完整事件 |

Program Profiling 的取舍是：**推理是真的，工具是假但形状可信**。

- 每个 program 调用真实 OpenAI 兼容推理服务，记录 prompt/completion/cached tokens、TTFT、请求耗时、finish reason 与上下文；
- 假工具维护内存文件与测试状态，按工具名和参数返回格式合理的结果，但不执行 shell 命令、不访问真实仓库、不改真实文件；
- 工具耗时由分布模型生成，支持失败注入、重试与协议错误；
- 全部行为写入统一、严格校验的事件流，可复算、可回放、可对照。

典型用途：构造可重复的多 program 并发负载，做控制面 A/B 对照（如 RTC vs MORI）、参数敏感性分析、上下文/工具耗时压力测试、回归门禁与故障注入。

## 核心概念与边界

```text
program = 若干 step
step    = 真实推理请求（携带此前上下文）
        + 假工具调用（可等待、可失败，或直接 final）
        + [可选] pause / control 记录事件
```

| 对象 | 含义 |
|---|---|
| `program` | 一次完整的 Agent 任务执行，拥有独立任务、seed、profile、内存工作区与事件流 |
| `step` | 一次推理请求及其后续动作；一个 program 可包含几轮到几十轮 |
| `profile` | 对某个 program 的覆盖参数组（如 `tool_time_model=heavy`、`max_steps=20`） |
| `tool_time_model` | 假工具耗时的分布模型：`short` / `heavy` / `mixed` / `j1v3` / `formula` |
| `fake tool` | `view_file` / `grep` / `edit_file` / `run_pytest` / `run_build` / `batch_script` 等内存模拟器 |
| `event` | 统一 schema（`harness-events/v3`）的事件流：`req` / `tool` / `pause` / `control` / `final` / `summary` 等 |
| `load` | 一次实验的负载定义 JSON（内置或自定义） |

**两条硬边界：**

1. **左侧不碰真实系统**：不执行真实工具、不访问真实仓库、不模拟 KV/显存/调度；`pause` 默认只记录（record-only），不冻结时间轴。控制面（RTC/MORI、ETA 预测、KV offload 等）在 Program Profiling 之外实现，通过事件与外部接口观测。
2. **右侧只对接推理接口**：任意 OpenAI 兼容 chat completions 端点；流式模式记录 `first_token`/`ttft`，非流式模式把 `first_token` 显式记为 `null`。

## 安装

### 要求

- Python **3.11+**（核心运行只需标准库；数值分析/部分研究脚本可选使用 `numpy`、`scikit-learn`、`joblib`、`matplotlib`）
- Linux / macOS / WSL / Git Bash / Windows
- 无需联网；使用真实引擎时需可访问 OpenAI 兼容 HTTP 端点

### 方式一：安装为 shell 命令（推荐）

```sh
cd program-profiling
./install.sh
program-profiling doctor
```

默认安装到 `~/.local/bin/program-profiling`，并安装 bash 补全到 `~/.local/share/bash-completion/completions/`。可用 `--prefix DIR` 或 `--bin-dir DIR` 指定位置，`./install.sh --uninstall` 卸载。若 `~/.local/bin` 不在 `PATH` 中，按安装输出提示加入即可。

**Git Bash / MSYS 注意**：若系统 `python3` 指向 WindowsApps 占位符或不是有效 Python 3.11+，设置：

```sh
export PROGRAM_PROFILING_PYTHON=/d/ProgramData/anaconda3/python.exe
program-profiling version
```

**Windows CMD / PowerShell**：可直接使用仓库中的 `bin\program-profiling.cmd`（加入 `PATH` 或在仓库内调用）：

```bat
set PROGRAM_PROFILING_PYTHON=D:\ProgramData\anaconda3\python.exe
bin\program-profiling.cmd version
```

或通过 `python -m program_profiling <command>` 调用。

### 方式二：pip 安装（可选）

```sh
python -m pip install .
program-profiling --help
```

数据文件（loads、models、benchmarks 等）会随包一起安装；若使用 editable install 或源码目录，直接运行 `bin/program-profiling` 更省事。

### 验证安装

```sh
program-profiling doctor          # 检查 Python、核心脚本、内置 loads、J1 参考数据
program-profiling loads --names | head
```

`doctor` 的 `ok: true` 表示核心运行条件满足；可选依赖缺失不会阻塞 CLI。

## 五分钟上手

### 1. 查看内置负载

```sh
program-profiling loads
program-profiling loads heterogeneous-flow
```

### 2. 用本地模板创建自定义负载

```sh
program-profiling init --load heterogeneous-flow --out pro.json
# 编辑 pro.json 后运行
```

### 3. 用 mock 引擎跑通闭环

```sh
program-profiling run --load heterogeneous-flow --engine mock \
  --out-dir logs --run-id demo --no-fidelity
program-profiling validate --run logs/demo
program-profiling report summary logs/demo
```

`mock` 不访问网络，秒级返回完整事件流，适合验证参数、协议与事件 schema。

### 4. 用合成 multi 引擎做大规模实验

```sh
program-profiling run --load multi-hetero --engine multi \
  --out-dir logs --run-id demo-multi --no-fidelity
program-profiling validate --run logs/demo-multi
```

`multi` 使用线程模拟推理与工具时间轴，适合并发、到达、长轨迹和 pause 记录的快速研究。

### 5. 用真实 LLM 服务运行

```sh
program-profiling run --load heterogeneous-flow --engine real \
  --out-dir logs --run-id demo-real \
  --api http://127.0.0.1:8110/v1 --model Qwen2.5-14B-Instruct \
  --transcript --request-timeout -1
```

> `--request-timeout -1` 表示禁用业务请求超时（底层转换为 `None`）；仅在确认你的客户端库与服务端支持该语义时使用。真实引擎默认使用流式请求，`--non-stream` 时 `first_token` 记为 `null`。

### 6. 查看与对照

```sh
program-profiling fidelity --run logs/demo-real --summary
program-profiling report view logs/demo-real --program p2
```

内置 J1 参考数据已随包打包，默认无需额外路径；也可用 `--j1 PATH` 指向自己的真实 trace。

## 命令参考

| 命令 | 作用 | 常用形式 |
|---|---|---|
| `run` | 运行一个 load（mock / multi / real） | `program-profiling run --load NAME --engine mock --out-dir DIR --run-id ID` |
| `loads` | 列出内置 load 或打印单个 load JSON | `program-profiling loads [NAME] [--names\|--json]` |
| `init` | 复制内置 load 到本地作为模板 | `program-profiling init --load NAME --out FILE [--force]` |
| `validate` | 校验 run 目录或事件文件的 schema v3 | `program-profiling validate --run DIR` / `--events GLOB` |
| `fidelity` | 与 J1 真实 trace 对照（fake 工具分布/上下文增长/结果） | `program-profiling fidelity --run DIR --summary` |
| `report` | 人类可读摘要或单 program 详情 | `program-profiling report summary DIR` / `view DIR --program p0` |
| `benchmark` | 基准套件：`list` / `run` / `check` / `update-baseline` | `program-profiling benchmark list` |
| `replay` | 回放已有事件 / trace | `program-profiling replay --help` |
| `outcome-report` | 生成与 J1 对照的 outcome 报告 | `program-profiling outcome-report --help` |
| `doctor` | 环境、数据与可选依赖自检 | `program-profiling doctor [--json]` |
| `version` | 打印版本（当前 `1.0.0`） | `program-profiling version` |
| `completion` | 输出 bash 补全脚本 | `program-profiling completion bash` |
| `help` | 打印帮助 | `program-profiling --help` |

`run` 的完整参数可通过 `program-profiling run --help` 查看。常用参数：

| 参数 | 说明 |
|---|---|
| `--load NAME\|PATH` | 内置 load 名或 JSON 路径；CLI 自动解析内置名与 `.json` 后缀 |
| `--engine mock\|multi\|real` | 引擎选择；不指定时遵循 load 或默认 mock |
| `--out-dir DIR --run-id ID` | 输出目录与运行名；同一 run 默认拒绝覆盖，用 `--overwrite` |
| `--seed N` / `--programs N` / `--jobs N` | 覆盖 seed、program 数与并发数 |
| `--max-steps N` | 覆盖最大轮数 |
| `--api URL --model NAME` | 真实引擎的 OpenAI 兼容端点与模型 |
| `--request-timeout SECONDS` | 真实请求超时；`-1` 禁用（转 `None`） |
| `--max-retries N --retry-backoff S` | 请求失败重试策略 |
| `--non-stream` | 非流式请求（无 TTFT）；默认流式 |
| `--transcript` | 保存完整请求/响应 JSONL 与完整假工具输出（体积会增大） |
| `--j1 PATH` / `--no-fidelity` | 指定 J1 参考数据或跳过保真度对照 |
| `--arrival-model sync\|poisson\|bursty`、`--arrival-rate`、`--arrival-shape`、`--arrival-offsets` | 程序到达方式与偏移 |
| `--dry-run` | 只打印解析后的命令，不执行 |

`validate` 示例：

```sh
program-profiling validate --run logs/demo
program-profiling validate --events "logs/demo/p*/events.jsonl" --json
program-profiling validate --run logs/demo --allow-legacy-schema
```

## 旋钮：能构造什么、如何改

所有旋钮既写在 load JSON 中，也可以用 `run` 参数覆盖。九类旋钮：

| 类别 | 代表旋钮 | 作用 |
|---|---|---|
| 1. 任务与配对 | `task_set`、`task_ids`、`programs`、`pairing`（`cycle`/`cross`）、`repeats`、`seed` | 选择任务模板、程序数量、任务×profile 配对方式 |
| 2. 推理轮次 | `max_steps`、`min_requests`、`min_tools`、`max_tools_per_turn` | 最大轮数、最低请求/工具数，以及拒绝过早 final 的规则 |
| 3. 上下文增长 | `growth_words`、`ctx_prefix`、`growth`（multi）、`l0` | 每轮增量、初始前缀、合成路径初始/增长长度 |
| 4. 工具时间 | `tool_time_model`、`tool_time_scale`、`long_tool_prob`、`long_tool_threshold`、`long_tool_median`、`long_tool_sigma` | 工具耗时分布形状、长尾比例与长尾尺度 |
| 5. 时间缩放 | `time_scale` | 只缩放实际工具耗时与到达间隔；不改变模型推理耗时与模型时长统计 |
| 6. 失败与协议 | `p_fail`、`joint_outcome`、协议错误/重试设置 | 工具失败注入、失败与模型自然失败的区分、坏 JSON 处理 |
| 7. 并发与到达 | `jobs`、`--arrival-model`（`sync`/`poisson`/`bursty`）、`arrival_rate`、`arrival_shape`、`arrival_offsets` | 并发度、起始偏移与同步/泊松/突发到达 |
| 8. 运行接口 | `--engine`、`--api`、`--model`、`--non-stream`、`--request-timeout`、`--max-retries`、`--retry-backoff`、`--transcript` | 选择路径、真实服务、流式/非流式、超时重试与记录量 |
| 9. 证据与门禁 | `events_schema`、`validation.json`、`run.json`、`manifest.json`、`fidelity.py`、`benchmark.py`、`--dry-run` | 校验、复现、保真度对照与回归保护 |

### 工具时间模型

| `tool_time_model` | 行为 | 适用 |
|---|---|---|
| `short` | 短工具耗时，类快速 view/grep/pytest | 推理受限、工具短的负载 |
| `heavy` | 以 `long_tool_prob` 概率抽长工具（阈值 `long_tool_threshold`、中位 `long_tool_median`、sigma 控制尾部） | 长工具耗时/acting 主导的负载 |
| `mixed` | 短/长混合 | 均衡负载 |
| `j1v3` | 按工具族从 J1 真实样本经验抽样 | 与真实工具时长分布对齐的负载 |
| `formula` | 由 load 中 `tool_time_scale` 等参数控制的解析模型 | 兼容旧 load |

### 负载形状与“性格”

- 四种典型 profile：`reasoning-heavy-short`（几乎一直在推理）、`acting-heavy-short`（工具多但短）、`acting-heavy-long`（长工具耗时占程序总耗时大头）、`balanced-mixed`（推理耗时/工具耗时各半）；
- 也可构造：短而偏推理、执行型、重执行、均衡混合、长轨迹（最多可达 29–48 轮）、长上下文（`ctx_prefix`/`growth_words` 构造到约 29k context）、失败/重试、同步/错峰/突发到达与 `jobs` 并发；
- 每组 profile 的推理总耗时相近时，差异几乎都来自假工具耗时；`time_scale` 只压缩实际工具耗时与到达间隔，不改变模型推理耗时，因此不能把缩放后的等待时间当作原始时延分布。

## 内置负载与参考数据

- `program_profiling/loads/`：**58** 个内置 load，覆盖单 loop、多 program、异构 profile、基准套件、真实 NPU 场景与工具时长分布示例；
- `program_profiling/models/`：`dur_q_harness.pkl`、`dur_q_j1.pkl`、`park_gbdt.joblib`、`pred_model.json`、`pred_model_v2.pkl`、`feature_spec.json` 等；
- `program_profiling/data/j1-real-tools-v3.jsonl`：默认 J1 真实工具参考数据（约 5.5 MB）；
- `program_profiling/benchmarks/`：基准套件 `suite.json`、基线 `baseline.json`、说明；
- `docs/report.html` 与 `docs/images/`：设计、实验与边界汇报（`Program Profiling` 总分结构版）。

## 输出与事件模型

运行目录布局（`--out-dir OUT --run-id RUN`）：

```text
OUT/RUN/
  run.json                  # 顶层 run 级元数据、加载/覆盖参数、seed、指纹、校验/保真结果
  validation.json           # 事件 schema v3 校验摘要
  run.log                   # 运行日志
  p0/                       # loop 引擎：每个 program 一个目录
    events.jsonl            # 统一事件流（核心事实源）
    manifest.json           # program 身份、任务/seed/profile、时间基准等
    transcript.jsonl        # 可选（--transcript）：完整请求/响应
    tool_outputs.jsonl      # 可选：完整假工具输出
  p1/ ...

# multi 引擎改为单个 OUT/RUN/events.jsonl + manifest.json
```

事件流（schema `harness-events/v3`）的核心事件类型包括：

- `req`：一次推理请求（时间、模型/服务信息、prompt/completion/cached tokens、TTFT、请求耗时、finish reason 等）；
- `tool`：一次假工具调用（工具名、参数、工具耗时、是否失败、输出摘要、阶段等）；
- `pause` / `control`：暂停/控制点的**记录**（不冻结时间轴，不等同于真实控制面）；
- `final` / `summary`：程序正常结束或诊断汇总；
- `retry`、`protocol_error` 等：重试与协议错误路径。

`validate` 使用严格 v3 schema；旧日志可用 `--allow-legacy-schema` 容错。报告与分析可基于 `events.jsonl` 复算，不依赖内存中间状态。

## 真实推理服务与自定义负载

### 真实引擎

1. 启动任意 OpenAI 兼容 chat completions 服务（如 vLLM），确认 `/v1/models` 可达；
2. 用 `--engine real --api http://HOST:PORT/v1 --model MODEL` 运行；
3. 默认流式解析 SSE 的 `delta` / `usage` / `finish_reason`；`--non-stream` 则 `first_token` 为 `null`；
4. 真实服务只负责推理；工具仍是假工具。建议使用 `--transcript` 保存可审计对话；
5. 业务请求如需禁用超时，用 `--request-timeout -1`（请先确认真实服务/客户端语义确为无超时）。

### 自定义负载

最简单的方式：

```sh
program-profiling init --load heterogeneous-flow --out my-load.json
program-profiling run --load my-load.json --engine mock --out-dir logs --run-id my-run
```

`examples/custom-load.json` 提供了一个最小可复制模板；改完先用 `--engine mock` 验证，再用 `multi` 或 `real` 运行。关键字段见[旋钮](#旋钮能构造什么如何改)，完整字段可参考任一内置 load。

## 基准套件与自动化验证

```sh
program-profiling benchmark list
program-profiling benchmark run --out-dir logs/benchmark
program-profiling benchmark check --out-dir logs/benchmark --allow-skip
```

- `suite.json` 包含 10 个场景：9 个 CPU 可复现的 mock/multi 场景，加上 1 个真实 NPU 场景（无真实端点时默认跳过，`--allow-skip` 允许其非致命）；
- `benchmark run` 会逐场景运行并通过 `run.py` 产生结果与摘要；`check` 对比当前结果与 `baseline.json` 的语义 digest、指标与校验结果；
- 更新基线（维护者，仅在确认行为变化可接受时）：

  ```sh
  program-profiling benchmark run --out-dir logs/benchmark
  program-profiling benchmark update-baseline --out-dir logs/benchmark --drop-skipped
  ```

- 单元/集成测试（需要 `pytest`，属于开发依赖）：

  ```sh
  python -m pytest -q tests
  ```

本项目自带的 CLI 测试覆盖：version/help、loads 与 init、mock 运行 + 校验 + 报告、自定义示例 load、multi 运行、doctor、benchmark list、未知命令。

## 项目结构

```text
program-profiling/
├── bin/
│   ├── program-profiling          # POSIX / Git Bash / WSL 入口
│   └── program-profiling.cmd      # Windows CMD 入口
├── program_profiling/
│   ├── cli.py                     # 统一 CLI：loads/init/run/validate/fidelity/report/benchmark/...
│   ├── run.py                     # 统一运行器：load 解析、seed 派生、fan-out、manifest、校验
│   ├── loop.py                    # mock/real 循环引擎
│   ├── multi.py                   # 合成多线程引擎
│   ├── sim.py, tools.py, tool_time.py, tasks.py, arrival.py, pauses.py, ...
│   ├── events_schema.py           # 严格 v3 事件校验
│   ├── fidelity.py                # J1 保真度对照
│   ├── report.py                  # 文本报告/单 program 视图
│   ├── benchmark.py               # 基准套件与基线门禁
│   ├── replay.py, outcome_report.py, export_trace.py, stress.py, ...
│   ├── loads/                     # 58 个内置负载
│   ├── models/                    # 时长/上下文/停放模型工件
│   ├── data/                      # 打包的 J1 真实参考数据
│   └── benchmarks/                # suite.json / baseline.json
├── completions/program-profiling.bash
├── docs/
│   ├── report.html                # 设计、实验与边界汇报
│   └── images/                    # 关键图
├── examples/custom-load.json
├── tests/test_cli.py
├── install.sh
├── pyproject.toml
├── LICENSE / NOTICE
└── README.md
```

## 边界与诚实结论

- **工具是假的**：输出形状、状态转换和失败可参数化，但不是真实 shell/仓库操作，也没有在所有任务上校准到真实世界分布。J1 参考数据只覆盖有限的真实样本，默认 mock 运行的 `fidelity` 通常为 `fail` 是预期行为。
- **`completed` 不等于真实任务成功**：它只表示模型给出了被规则接受的 final；`protocol_error` 与 `req_error` 需分开统计。
- **不能证明生产系统结论**：本工具不模拟 KV 缓存、显存淘汰、请求排队/调度或真实集群；`pause` 默认只是记录，时间轴不冻结。控制面（RTC/MORI、ETA、KV offload 等）必须外接实现并用记录型接口观测。
- **模型与任务强相关**：同一负载换模型/换任务，完成率与时延可显著变化；结论必须附带配置、seed、模型与边界。
- **时间语义**：`loop.py` 使用 Unix epoch 秒，`multi.py` 使用相对单调秒；`time_scale` 只压缩实际工具耗时与到达间隔，不压缩模型推理耗时，跨路径比较前请先统一时间口径。
- **真实接口兼容性**：Program Profiling 只假设 OpenAI chat completions 的基本语义；不同服务的 usage/TTFT 细节可能不同，请以事件字段为准并保留原始响应（`--transcript`）。

## 命名与兼容

- 项目、CLI、文档与新增代码统一使用 **Program Profiling**（命令 `program-profiling`、包 `program_profiling`）。
- 为不破坏已有事件、分析脚本和历史日志，schema 标识仍为 `harness-events/v3`，部分字段仍保留 `harness_version`、`harness_*` 命名；`events_schema` 与 `fidelity` 兼容旧日志。
- 环境变量支持新的 `PROGRAM_PROFILING_*`（如 `PROGRAM_PROFILING_PYTHON`、`PROGRAM_PROFILING_REQUEST_TIMEOUT`、`PROGRAM_PROFILING_MAX_RETRIES`），并回退兼容旧 `HARNESS_*`。
- 旧 Harness 报告与实验资料仍位于上游研究仓库（不在本包内）；本包的 `docs/report.html` 为 Program Profiling 设计/实验汇报。

## 许可证

本项目使用 **Apache License 2.0**，并保留原始 `NOTICE` 归属声明。详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

---

*Program Profiling v1.0.0 — reproducible program life-flow generation for LLM serving evaluation.*
