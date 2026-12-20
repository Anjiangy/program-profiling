# Harness 可复现基准套件（P1/P2）

这一目录把“参数化生成器”固化为可复现评测基准：固定负载（`loads/*.json` 由
`suite.json` 引用）、固定入口（`run.py`）、语义化摘要与指标（`benchmark.py`）、
版本化基线（`baseline.json`）。CPU 可复现场景不需要 NPU；真实后端场景通过
`check_policy="contract"` 纳入同一套基线，跑的时候需要可达的 vLLM 端点。

## 套件内容

`suite.json`（schema `harness-benchmark-suite/v2`）包含 10 个场景：

| id | 引擎 | 负载 | 覆盖点 | check_policy |
|---|---|---|---|---|
| `loop-unit-short` | mock | `loads/loop-unit-short.json` | 短工具、单任务、8 轮 × 2 program | exact |
| `loop-pytest-heavy` | mock | `loads/loop-pytest-heavy.json` | 长工具（heavy，≥30 s 配额）、失败注入、12 轮 × 2 program | exact |
| `loop-full-noise` | mock | `loads/loop-full-noise.json` | 4 program × 10 轮、混合工具时长/失败率/时间缩放 | exact |
| `loop-reasoning-heavy` | mock | `loads/loop-reasoning-heavy.json` | 16 轮长程序、上下文快速增长 | exact |
| `loop-short-tasks` | mock | `loads/loop-short-tasks.json` | 短任务（1–2 次工具）、自然结束与零工具 final | exact |
| `loop-natural-stop` | mock | `loads/loop-natural-stop.json` | 允许自然截断（contract 声明 2 completed/2 incomplete/0 error） | contract |
| `multi-hetero` | multi | `loads/multi-hetero.json` | 4 个异质 program（推理偏重/工具偏重/长工具/均衡），10 轮 | exact |
| `multi-bursty-pause` | multi | `loads/multi-bursty-pause.json` | bursty 到达、pause 窗口、profile 混合 | exact |
| `multi-fidelity-equiv` | multi | `loads/equiv-j1v3.json` | J1 v3 经验工具时长（`tool_time_model=j1v3`）、70 program × 80 轮；`fidelity_gate=equiv`，检验样本量门槛下的等价判定 | exact |
| `loop-real-npu` | real | `loads/loop-real-npu.json` | vLLM + Qwen2.5-14B-Instruct 真实流式 reasoning，fake 工具，2 program × 3–6 轮 | contract |

`suite.json` 顶层 `real.api` / `real.model` 是默认真实后端配置，可用环境变量
`HARNESS_API` / `HARNESS_MODEL` 或命令行 `--api` / `--model` 覆盖。

- 前 9 个 CPU 场景验证“生成器契约 + 统计口径 + 确定性”；它们不代表真实引擎或真实 J1 分布。
  真实/预测偏差由 `fidelity.py` 单独对照 J1 报告；每个场景在 suite 里显式声明
  `fidelity_gate`（off/record/warn/fail/equiv）；代码默认 mock/multi 为 `record`、真实为
  `fail`；**当前 `suite.json` 中 8 个 CPU 场景为 `record`、`multi-fidelity-equiv` 为 `equiv`、
  `loop-real-npu` 为 `record`**。`record` 仅要求 fidelity 报告存在，`verdict`（含 fail/warn/untested）
  会完整记录在 `check` 的每行与 `summary.fidelity` 中，但**不阻断 check**。因此
  `check ok=true`（real 可达时 10-of-10；当前 CPU 环境 real skipped 时 checked=10、complete=false）
  是**生成器契约结果，不是 fidelity 通过**；当前 fresh CPU 检查的
  fidelity verdict 计数是 `fail:6, warn:3`、equivalence 为 `equivalent:1, deviates:2, insufficient_n:6`
  （9 个 CPU 场景；`multi-fidelity-equiv` 是唯一 equivalent，详见基线生成时的 `check` 输出）。
  `warn` 拒绝 fail/untested，`fail` 要求 pass，`equiv` 额外要求样本量门槛下的
  TOST-style 等价检验 verdict 为 `equivalent`（每个 harness 实际调用的参考族中
  95% bootstrap CI 都落在预注册 median/p90/KS 边界内；未使用的参考族列在
  `equivalence.not_exercised_families`）；`record/warn/fail/equiv` 都要求报告存在。
- `loop-real-npu` 不比较 digest（真实模型输出不可逐字复现），走 `contract`：固定
  programs 数、protocol/req 错误为 0、请求/工具/first_token/stream/fake_tool 的下限、
  请求上限、`final_events>=2` 与 `all_programs_completed=true`（loop 的 completed 要求
  summary.status=completed 且每个 program 有 final），并要求 `require_backend="real"`、
  `require_model="Qwen2.5-14B-Instruct"`（probe ok 且 served model 精确匹配）。
  baseline 仍记录它的参考 digest、指标和 `backend_info`（服务端版本/模型）；digest/metrics
  与基线不同不会失败，只会在 `check` 行里标 `digest_differs_from_baseline=true`。
- 真实后端不可达时：`run` 会跳过真实场景并写 `<out-dir>/_skipped.json`；
  `check` / `check --run` 在 CPU 环境把跳过的真实场景标为 `skipped=true`（需要 `--require-real`
  时才失败；`--allow-skip` 允许该显式跳过，否则缺失/跳过会报错）。skipped 永远不算 pass；
  `update-baseline` 默认拒绝把 skipped 写入基线，必须显式 `--keep-skipped`（保留旧条目）
  或 `--drop-skipped`（从基线移除该场景并写 notes）。

## 快速使用

```bash
# 列出场景
python harness/benchmark.py list

# 跑全套（每个场景调用 harness/run.py，结果写 logs/benchmark/<id>/）
python harness/benchmark.py run --out-dir logs/benchmark

# 真实 NPU 场景（先启动 vLLM 并做端口转发到 18110）
python harness/benchmark.py run --out-dir logs/benchmark --only loop-real-npu

# 把当前结果固化为基线（基线文件可进版本库）
python harness/benchmark.py update-baseline --out-dir logs/benchmark

# CI/回归门禁：检查磁盘上的结果与基线是否一致（不重跑）
python harness/benchmark.py check --out-dir logs/benchmark

# 先重跑再检查（适合本地/CI 一键）；没有 NPU 时真实场景会被跳过
python harness/benchmark.py check --out-dir logs/benchmark --run

# 覆盖真实后端地址 / 模型；没有 NPU 时要求必须跑通真实场景
python harness/benchmark.py check --out-dir logs/benchmark --run \
      --api http://127.0.0.1:18110/v1/chat/completions --model Qwen2.5-14B-Instruct \
      --require-real

# 只跑一个场景（默认场景 fidelity_gate=record，--no-fidelity 会因缺报告失败；
# 仅供调试或 suite 中显式 fidelity_gate=off 时使用）
python harness/benchmark.py run --only multi-hetero --no-fidelity
```

`check` 退出码为 0 当且仅当所有非跳过场景满足：结果存在、`run.json` 存在、returncode=0、
`validation_ok=true`、harness 版本/events_schema/source_sha256/suite_sha256/负载 sha256/config_fp 与
基线一致、fidelity_gate 满足，且按各自 policy 通过（`--allow-skip` 时显式 skipped 场景
不计入失败，但 `complete=false` 且永不视为 pass）：
- `exact`：语义事件 digest 一致，所有确定性指标一致；
- `contract`：contract 通过（含 all_programs_completed/final_events/require_model/
  require_backend），load sha256 / validation 一致，contract 与 policy 未变。

任何一项不符都会打印差异并以退出码 1 结束；`--only` 里未知 id 直接报错。`check` 还会
比对基线的 `harness_version`（当前 1.0.0）与 `events_schema`，跨版本需要重新固化基线。

## 确定性与边界

- **语义事件摘要**（`semantic_digest`）：对事件做规范化后排序再哈希，排除运行相关字段
  （`t/t_start/t_end/ts/time/started_at/finished_at`、`run_id`、`api`、`load`、`argv`、
  `out_dir`、`transcript*`、`config_fp`、`wall_clock_s/wall_s`、`replay_source_run/replayed`
  等），并排除 pause 的 `from/to`（multi 线程运行时的 monotonic 时钟噪声，1 ms 级变化
  不应导致 digest 变化）；pause 的存在性、`reason`、`mode/applied` 仍保留在 digest 中，
  `first_token`（含 `after_s` 时序）属于语义并保留。
  loop 路径按文件内顺序规范化；multi 路径按 program 分组后再按事件语义排序，
  因此多线程事件写入耗时交错不影响 digest。
- **确定性指标**（`summarize_run`）：事件/请求/工具/暂停计数、模型工具时长和、
  失败数、≥30 s 长工具数、上下文最大值、推理模型时长和、工具族计数等；
  loop 指标另含 `first_token_non_null`、`streamed_req`、`fake_tool_events`、
  `retries`、`attempts`、`final_events`、`completed_programs`、`incomplete_programs`；
  不含真实 wall time 汇总（`tool_actual_s_sum` 是睡眠时长汇总）。
- **不保证逐字节复现的部分**：loop 真实引擎的 TTFT/缓存命中、multi 的线程完成顺序与
  wall 时间；`resume` 前会先将 `events.jsonl` 修复为与 `state.jsonl` 一致的前缀
  （丢弃截断坏行、未写入 state 的步骤事件、重复 run 行；见 multi `_repair_events_for_resume`
  与对应回归测试）。
- **fidelity 集成**：`run.py` 默认在运行后生成 `<run>/fidelity.json` 和 `fidelity.md`，
  与 J1 对照（工具时长 KS/分位比 + bootstrap 95% CI、失败率、工具族比例、上下文、推理等）；
  J1 缺失时 verdict=`untested` 且 `--strict` 非零；`run.py --no-fidelity` 可跳过（仅供
  单独调试，benchmark gate=record/warn/fail 时会因此失败）；`--j1` 可替换参考文件。
- **trace replay**（`harness/replay.py`）：把归档 run 的事件（以及可选 transcript /
  tool outputs）回放为当前 schema 的可校验 trace，输出到 `<out>/<run-id>/`，
  带 `replay` provenance；不重跑模型，也不需要引擎。

## 与 P0/P2 契约的关系

- 所有场景都通过 `run.py` 的统一入口，应用 load base + `program_profiles`；
  `loop` 走 v3 事件 schema，`multi` 用 P0 补齐 manifest/配置指纹。
- 基线 `baseline.json` 由 `update-baseline` 生成，schema
  `harness-benchmark-baseline/v2`，顶层含 `source_sha256`（生成器源码哈希）、
  `suite`/`suite_sha256`、`generated_at`、`harness_version`、`events_schema` 与
  `benchmarks`；每条含 `digest`、`metrics`、`check_policy`、`load_sha256`、`validation_ok`、
  `fidelity` 摘要、`config_fp` 与 `harness_version`；
  真实场景另含 `contract`、`backend_info`、`request`。**修改任何 load 或生成器行为后应重新
  生成基线并在 PR 中说明差异**。
- `run.py --engine real` 会记录 `backend_info`（`harness/backend_info.py`：GET
  `/version` 与 `/v1/models`）、`request`、`duration_s`、Python/平台版本和 harness 版本；
  `loop.py` 支持 `--request-timeout` / `--max-retries` / `--retry-backoff`
  （HTTP 429/5xx 与网络错误指数退避，其他 4xx 立即失败）。

## 已验证记录（2026-12-17 fresh run）

- `python harness/benchmark.py run --out-dir logs/benchmark`：9 个 CPU 场景 rc=0、
  `validation_ok=true`；`loop-real-npu` 因本地 18110 连接被拒而 skip（原因写入 `_skipped.json`，
  不算通过）。
- `python harness/benchmark.py update-baseline --out-dir logs/benchmark --drop-skipped`：
  baseline schema v2 重新固化（harness 1.0.0 / events v3 / suite sha256
  `704ceb154839…` / 9 条 CPU 记录 / `generated_at=2026-12-17T15:44:30+0800` / 20 个源文件
  `source_sha256` / notes 记录显式 dropped `loop-real-npu`）。
- `python harness/benchmark.py check --out-dir logs/benchmark --allow-skip`：
  `ok=true, complete=false, checked=10, skipped={loop-real-npu: ...}`, `errors=[]`，
  9 个 CPU 场景全部 `ok=true` 且 `digest_differs_from_baseline=false`；
  fidelity gate 为 `["equiv","record"]`、`blocking_gates=["equiv"]`、verdict 计数 **fail:6 / warn:3**、
  equivalence 计数 **equivalent:1 / deviates:2 / insufficient_n:6**（不是 fidelity 通过）。
  J1 参考为 `docs/data/j1-real-tools-v3.jsonl`（sha256 `f5e47cc8b092…`）。
- `python -m pytest harness/tests -q`：**93 passed**（2026-12-17；含 program 差异化、交叉配对、
  KV 钩子移除后的回归、J1 v3 与 fidelity 等价门槛测试）。
- 历史：2026-12-16 为 81/89 passed、9 场景、fail:7/warn:1；2026-12-15 第二轮 review 后为
  61 passed、7 场景。当前记录以上述 2026-12-17 结果为准。

## 风险与未覆盖

- 真实 NPU 场景是“真实 reasoning + fake acting”：工具执行与输出仍是 `sim.py` 假目录，
  不产生磁盘/命令副作用；单次运行成本受 NPU 队列与服务端配置影响。
- 真实场景 contract 只保证结构/协议与少量计数，不保证模型输出内容或工具选择稳定；
  因此不能据此判断生成器质量，质量偏差看 fidelity/replay 与已有报告。
- `fidelity_gate=record` 不阻断 check（当前 8 个 CPU 场景 + real 为 record，只有
  `multi-fidelity-equiv` 为 `equiv`），因此 `check ok=true` 绝不能解读为“fidelity 通过”；
  需要质量门禁时把对应场景显式改为 `warn`/`fail`/`equiv` 后重新固化基线。
- 当前 suite 规模、跨后端（SGLang/vLLM 版本）泛化尚未系统测试。
- 旧 `loop-real-npu` 归档缺少 strict v3 新字段，已从当前 baseline 显式 dropped；需要在当前
  代码+可达 vLLM 端点下重跑并写回基线；在此之前全量 check 的真实场景不会被当作通过。
