# ReplayMem

ReplayMem is a LangGraph agent that looks up what worked in past tasks and updates its strategy when it learns something new. It can pause before a tool action for approval, then pick up where it left off in a new process. The project also includes a resumable ALFWorld pipeline that ran **3,553 episodes to collect experience** and completed **2,466 evaluation episodes** on a single RTX 5070.

[![CI](https://github.com/zimingwu18/ReplayMem/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/ReplayMem/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![Release v0.1.0](https://img.shields.io/badge/release-v0.1.0-purple)](https://github.com/zimingwu18/ReplayMem/releases/tag/v0.1.0)

[Quickstart](#run-the-first-example) · [Agent memory](#agent-memory) · [Benchmarks](#packing-benchmark-on-rtx-5070) · [Engineering report](docs/technical-report.md) · [中文版](docs/README.zh-CN.md)

![Recorded Qwen trace: inspect and rinse a parcel, pause before dispatch, and approve in a new process to complete the same task](docs/assets/resume-trace.png)

ReplayMem uses a local packing simulator to make each decision, tool call, and recovery step inspectable. The image summarizes a [recorded Qwen run](benchmarks/packing-resume.json). The [single-GPU ALFWorld run](#alfworld-evaluation) completed **6,019 episodes** across training-set trajectory collection and paired evaluation, with resumable batches on one RTX 5070.

## Run the first example

From the source directory, use Python 3.11. The example runs with a deterministic fixture. It needs no GPU, model weights, or API credentials.

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Bash**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Use the activated environment for the following commands.

```sh
python -m pip install -r requirements-graph.txt
python -m replaymem.graph_agent start --db results/packing.db --thread-id demo-01 --task eval-01 --backend fixture --mode gated --review-dispatch
python -m replaymem.graph_agent status --db results/packing.db --thread-id demo-01
python -m replaymem.graph_agent resume --db results/packing.db --thread-id demo-01 --approve
```

`start` exits at an approval checkpoint. Its JSON shows `environment.stage = 2`, `environment.success = false`, `next = ["review"]`, and a pending `dispatch alternate`. `status` shows the saved checkpoint. `resume` starts a new process and reports `status = "succeeded"`, `environment.success = true`, and three tool steps. Use a new thread ID for another run. To exercise rejection, start a fresh thread and replace `--approve` with `--reject`.

```sh
python -m replaymem.bench --runner graph --backend fixture --limit 6 --output results/graph-fixture.jsonl
python -m unittest discover -s tests -v
```

The fixture benchmark runs 24 episodes. Each mode succeeds on all six tasks and reports `null` for model tokens. Use a new JSONL path when repeating it. The crash test stops the child process after the simulated dispatch commits, then checks that a new process reuses its receipt and that only one dispatch was recorded.

## Agent memory

ReplayMem builds a read-only bank of 12 successful packing trajectories from the training tasks. Static retrieval matches the task goal against complete trajectories. Both dynamic modes match the current observation against individual historical steps using Jaccard similarity. The selected steps and current observation go to Qwen, which writes a short strategy for the action prompt.

The gated mode skips the first refresh and refreshes later only when the observation changes and the episode still has refresh budget. It keeps the current strategy between refreshes. The four-mode benchmark compares no memory, static retrieval, every-step refresh, and gated refresh.

| Observation in the recorded episode | Retrieved history | Strategy supplied to the action model |
|---|---|---|
| The instruction card is face down | None | The first step skips refresh |
| The card says to rinse the vase | `train-00` | `rinse` |
| The procedure is finished and the alternate station is required | `train-01` | `dispatch alternate` |

The [recorded Qwen trace](benchmarks/packing-resume.json) exposes `retrieved_ids`, `refresh_reason`, `strategy`, and the resulting tool action for each step. See the [retrieval and refresh policy](replaymem/bench.py) and [LangGraph strategy node](replaymem/graph_agent.py) for the implementation.

## Trace a decision or recover a task

The graph validates model-generated action text and routes valid actions to three LangChain tools. A `thread_id` locates the current episode checkpoint. A stable operation ID locates the SQLite receipt for a simulated state change. A separate read-only trajectory bank supplies experience from earlier tasks. See the [recorded Qwen approval trace](benchmarks/packing-resume.json) for the three actions, two strategy refreshes, and the saved pre-dispatch state. External tools require their own idempotency guarantees.

<details>
<summary>View the execution graph</summary>

![Execution flow from task loading to optional strategy refresh, tool approval, execution, and completion](docs/execution-flow.png)

</details>

## Packing benchmark on RTX 5070

Qwen3-4B-Instruct-2507 Q4_K_M served by llama.cpp. All four modes used the same 48 tasks. Token counts include prompt and completion tokens. The benchmark uses in-memory SQLite and skips manual approval.

![Mean tokens per episode: no memory 240.7, static retrieval 477.7, refresh every step 540.4, gated refresh 437.3](docs/assets/memory-benchmark.png)

| Mode | Completed | Requests per task | Refreshes per task | Tokens per task | P95 episode |
|---|---:|---:|---:|---:|---:|
| No memory | 48/48 | 3 | 0 | 240.7 | 0.198 s |
| Static retrieval | 48/48 | 3 | 0 | 477.7 | 0.234 s |
| Refresh every step | 48/48 | 6 | 3 | 540.4 | 0.464 s |
| Gated refresh | 48/48 | 5 | 2 | 437.3 | 0.354 s |

Gated refresh used **16.7% fewer requests and 19.1% fewer tokens** than refreshing every step. All modes reached the task ceiling, so these episodes establish the cost difference. [Configuration and measured results](benchmarks/packing-graph-qwen-q4.json)

To run the model benchmark, serve the [Qwen GGUF model](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) from a local [llama.cpp server](https://github.com/ggml-org/llama.cpp/releases/tag/b9000), then open a second terminal with the environment activated. Replace the model path with the downloaded Q4_K_M file. The original benchmark reused an 8192-context server.

```sh
llama-server -m /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias qwen-local --jinja -ngl 99 -c 8192 -np 1 --host 127.0.0.1 --port 8080
```

```sh
python -m replaymem.bench --runner graph --backend openai --url http://127.0.0.1:8080/v1 --model qwen-local --output results/graph-qwen-q4.jsonl
```

Use `--limit 1` for a quick endpoint check. Set `REPLAYMEM_API_KEY` in the shell if your local server requires authentication. Keep a fresh output path for each run.

## ALFWorld evaluation

The single-GPU pipeline adapts the AdaMEM runner for local Windows CUDA inference and WSL2 evaluation. It fixes the protocol and game manifests, verifies ordered task IDs, atomically saves complete batches, and resumes from disk after an interruption. Both retrieval modes use the same successful-trajectory bank.

| Stage | Completed on one RTX 5070 |
|---|---|
| Training-set trajectory collection | **3,553 episodes**, yielding **849 successful trajectories** for indexing |
| Paired evaluation | **2,466 episodes** across official seen and unseen splits, three modes, and three seeds |
| Checkpointed execution | **513 completed batches**. About **64.5 hours elapsed** between the first saved training batch and the final summary, including pauses and restarts |

AdaMEM-LOW was 7.14 percentage points above Synapse on seen and 3.98 points above it on unseen. The full three-way ranking differed from the paper. [Results, protocol differences, and runner setup](docs/alfworld.md)

## License and attribution

ReplayMem is distributed under the [Apache License 2.0](LICENSE). The memory study draws on Zhang et al., [AdaMEM: Test-Time Adaptive Memory for Language Agents](https://proceedings.mlr.press/v306/zhang26cn.html), and the [AdaMEM upstream code](https://github.com/yunx-z/AdaMEM). Dataset, model, and inference engine distributions have their own terms.
